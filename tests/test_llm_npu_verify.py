"""`verify --backend npu` for an LLM bundle `convert litertlm --npu` wrote: the phone run against a
stand-in phone (`phone_fakes`), how its rows become the candidate's answers and the rendering
check's runtime side, and what `verify` refuses before the phone is used."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from conftest import FakeBackend
from phone_fakes import PID, FakeAdb, fake_build, fake_ids, fake_render, npu_logcat

from litetune import llm_npu, llm_npu_verify, npu_qualcomm
from litetune.evaluate import BACKEND_OBSERVED, GREEDY
from litetune.events import EventStream
from litetune.prompt_mode import PromptMode
from litetune.rendering import RenderingProbeError
from litetune.storage import hash_file
from litetune.verify import (
    CONTRACT_CHECK,
    NPU_DECISION_REFUSAL,
    NPU_PICTURES,
    NPU_PROMPT_MODE,
    BackendPair,
    Status,
    VerifyRequest,
    _limit_npu,
    build_backends,
    run_verify,
)

PROMPTS = ["What is my balance?", "Card lost", "Exchange rate"]


def _bundle(tmp_path: Path, **report: Any) -> llm_npu.NpuBundle:
    model = tmp_path / "npu-SM8750" / "model.litertlm"
    model.parent.mkdir(exist_ok=True)
    model.write_bytes(b"npu bundle")
    data = {
        "schema": llm_npu.LLM_NPU_SCHEMA,
        "kind": "npu",
        "family": "qwen-2.5",
        "prompt_mode": "runtime_rendered",
        "cache_length": 1024,
        "longest_calibrated_tokens": 884,
        "npu": {"soc": "SM8750", "sha256": hash_file(model).removeprefix("sha256:")},
        **report,
    }
    (model.parent / llm_npu.REPORT_NAME).write_text(json.dumps(data))
    bundle = llm_npu.npu_bundle(model)
    assert bundle is not None
    return bundle


def _answer(prompt: str, constrained: bool) -> dict[str, Any]:
    return {"role": "assistant", "content": [{"type": "text", "text": f"intent:{len(prompt)}"}]}


@pytest.fixture
def phone(tmp_path, monkeypatch):
    adb = FakeAdb(root=tmp_path / "phone", vectors_for=lambda d, k: [1.0], reply_for=_answer)
    adb.root.mkdir()
    monkeypatch.setattr(npu_qualcomm, "find_adb", lambda env=None: "/sdk/platform-tools/adb")
    return adb


def _generation(phone: FakeAdb, tmp_path: Path, modes=((llm_npu_verify.TEXT_MODE, False),),
                declarations=None, bundle=None) -> llm_npu_verify.PhoneGeneration:  # fmt: skip
    return llm_npu_verify.PhoneGeneration(
        bundle=bundle or _bundle(tmp_path),
        modes=modes,
        max_tokens=32,
        declarations=declarations,
        adb_run=phone,
        build=fake_build(tmp_path / "apks"),
        environ={},
    )


def _left(phone: FakeAdb) -> bool:
    root = phone.path(npu_qualcomm.DEVICE_ROOT)
    return root.exists() and any(p.name.startswith("litetune-") for p in root.iterdir())


def _specs(phone: FakeAdb) -> list[dict[str, Any]]:
    """Every spec the runner is run with, read as each `am instrument` starts."""
    seen: list[dict[str, Any]] = []
    real = phone._answer

    def answer(args):
        if args[0] == "shell" and args[1].startswith("am instrument"):
            spec_path = args[1].split("-e spec ")[1].split()[0]
            seen.append(json.loads(phone.path(spec_path).read_text()))
        return real(args)

    phone._answer = answer  # type: ignore[method-assign]
    return seen


# -- the run on the phone --------------------------------------------------------------------


def test_a_text_run_pushes_once_runs_reads_every_row_and_leaves_nothing(phone, tmp_path):
    gen = _generation(phone, tmp_path)
    gen.run(PROMPTS)
    run = gen.mode(llm_npu_verify.TEXT_MODE)
    assert run.failure is None, run.failure
    assert [r.index for r in run.rows] == [0, 1, 2]
    assert run.rows[1].reply == _answer("Card lost", False)
    assert run.rows[1].ids == tuple(fake_ids(fake_render("Card lost")))
    assert run.rows[1].prefill_tokens == len(fake_ids(fake_render("Card lost")))
    assert run.report["device"]["npu"]["npu_signatures"] == sorted(llm_npu_verify.NPU_SIGNATURES)
    assert phone.ran == [llm_npu_verify.TEXT_MODE]
    pushes = [c for c in phone.calls if c[0] == "push" and c[1].endswith(".litertlm")]
    assert len(pushes) == 1
    assert not _left(phone) and phone.packages == set() and gen.device["cleaned"] is True


def test_the_spec_carries_the_bundles_cache_the_cap_the_tools_and_a_fresh_mark(phone, tmp_path):
    seen = _specs(phone)
    _generation(phone, tmp_path, bundle=_bundle(tmp_path, cache_length=768)).run(PROMPTS)
    declarations = [{"type": "function", "function": {"name": "f", "x": 1.0}}]
    _generation(phone, tmp_path, llm_npu_verify.TOOL_MODES, declarations).run(PROMPTS)
    text, off, on = seen
    assert text["kind"] == "generate" and text["backend"] == "npu"
    assert text["max_num_tokens"] == 768 and text["max_output_tokens"] == 32
    assert text["prompts"] == PROMPTS and text["tools_json"] is None
    assert text["constrained"] is False and (off["constrained"], on["constrained"]) == (False, True)
    # The declarations as the host's json.dumps writes them, 1.0 kept as 1.0.
    assert off["tools_json"] == json.dumps(declarations) == on["tools_json"]
    assert len(text["mark"]) == 16 and text["mark"] != off["mark"] and off["mark"] == on["mark"]


def test_the_instrument_timeout_grows_with_the_prompts(phone, tmp_path):
    _generation(phone, tmp_path).run(PROMPTS)
    assert phone.instrument_timeouts == [
        llm_npu_verify.LOAD_ALLOWANCE_S + llm_npu_verify.ROW_ALLOWANCE_S * len(PROMPTS)
    ]


def test_the_phone_runs_once_for_the_rendering_check_and_the_candidate(phone, tmp_path):
    gen = _generation(phone, tmp_path)
    gen.run(PROMPTS)
    gen.run(PROMPTS)
    assert phone.ran == [llm_npu_verify.TEXT_MODE]
    with pytest.raises(ValueError):
        gen.run(PROMPTS[:1])


@pytest.mark.parametrize("missing", ["prefill_128", "decode", "prefill_mask_128", "decode_mask"])
def test_a_signature_not_shown_on_the_npu_fails_the_run(phone, tmp_path, missing):
    phone.logcat_for[llm_npu_verify.TEXT_MODE] = npu_logcat(
        {"kind": "generate"}, no_context=(missing,)
    )
    gen = _generation(phone, tmp_path)
    backend = llm_npu_verify.NpuTextBackend(phone=gen)
    out = backend.generate(PROMPTS)
    assert all(g.harness_error and missing in g.harness_error for g in out)
    assert backend.backend_observed is False
    assert backend.describe()[BACKEND_OBSERVED] is False
    assert not _left(phone)


def test_a_failure_with_the_first_prompt_line_gone_says_logcat_may_have_rotated(phone, tmp_path):
    real = phone._answer

    def answer(args):
        out = real(args)
        if args[0] == "shell" and args[1].startswith("am instrument"):
            phone._log = ""  # the ring buffer dropped everything the run wrote
        return out

    phone._answer = answer
    gen = _generation(phone, tmp_path)
    gen.run(PROMPTS)
    assert "ring buffer" in gen.mode(llm_npu_verify.TEXT_MODE).failure


def test_a_runner_refusal_is_the_runs_failure_and_the_later_modes_do_not_run(phone, tmp_path):
    phone.runner_error["unconstrained"] = "the runtime did not build the engine: x"
    gen = _generation(phone, tmp_path, llm_npu_verify.TOOL_MODES, [{"name": "f"}])
    gen.run(PROMPTS)
    assert "did not build the engine" in gen.mode("unconstrained").failure
    assert "it did not run" in gen.mode("constrained").failure
    assert phone.ran == ["unconstrained"]


def test_a_phone_of_another_soc_is_refused_before_anything_is_installed(phone, tmp_path):
    phone.props["ro.soc.model"] = "SM8650"
    gen = _generation(phone, tmp_path)
    gen.run(PROMPTS)
    assert gen.failure is not None and "SM8650" in gen.failure
    assert not [c for c in phone.calls if c[0] == "install"]


def test_a_bundle_changed_after_verify_read_its_report_is_not_run(phone, tmp_path):
    bundle = _bundle(tmp_path)
    bundle.path.write_bytes(b"another bundle")
    gen = _generation(phone, tmp_path, bundle=bundle)
    gen.run(PROMPTS)
    assert "changed after verify started" in gen.failure
    assert phone.ran == [] and not _left(phone)


def test_a_phone_run_that_raises_is_remembered(phone, tmp_path, monkeypatch):
    def boom(*a, **k):
        raise OSError("disk")

    monkeypatch.setattr(npu_qualcomm, "phone_session", boom)
    gen = _generation(phone, tmp_path)
    with pytest.raises(OSError):
        gen.run(PROMPTS)
    assert "OSError: disk" in gen.mode(llm_npu_verify.TEXT_MODE).failure


@pytest.mark.parametrize(
    "hook, says",
    [
        (lambda rows: rows.__setitem__(slice(0, 2), [rows[1], rows[0]]), "row 0"),
        (lambda rows: rows.pop(), "2 rows for 3 prompts"),
        (lambda rows: rows[0].__setitem__("ids", [True]), "has ids"),
        (lambda rows: rows[0].__setitem__("index", False), "row 0"),
        (lambda rows: rows[0].__setitem__("ms", True), "has no time"),
    ],
)
def test_rows_that_do_not_line_up_with_the_prompts_fail_the_run(phone, tmp_path, hook, says):
    phone.rows_hook[llm_npu_verify.TEXT_MODE] = hook
    gen = _generation(phone, tmp_path)
    out = llm_npu_verify.NpuTextBackend(phone=gen).generate(PROMPTS)
    assert says in gen.mode(llm_npu_verify.TEXT_MODE).failure
    assert all(g.harness_error for g in out)


def test_a_generations_file_shorter_than_the_runners_count_fails(phone, tmp_path):
    phone.rows_hook[llm_npu_verify.TEXT_MODE] = lambda rows: rows.pop()
    phone.report_hook[llm_npu_verify.TEXT_MODE] = lambda report: report.update(rows=3)
    gen = _generation(phone, tmp_path)
    gen.run(PROMPTS)
    assert (
        "generations.jsonl holds 2 rows for 3 prompts" in gen.mode(llm_npu_verify.TEXT_MODE).failure
    )


@pytest.mark.parametrize(
    "change, says",
    [
        ({"rows": 2}, "reports 2 rows for 3 prompts"),
        ({"rows": True}, "reports True rows"),
        ({"kind": "texts"}, "of kind 'texts'"),
    ],
)
def test_a_run_json_that_does_not_describe_this_run_fails(phone, tmp_path, change, says):
    phone.report_hook[llm_npu_verify.TEXT_MODE] = lambda report: report.update(change)
    gen = _generation(phone, tmp_path)
    gen.run(PROMPTS)
    assert says in gen.mode(llm_npu_verify.TEXT_MODE).failure


def _thinking(prompt: str, constrained: bool) -> dict[str, Any]:
    # Qwen3-0.6B's reply on the NPU with its thought turned off: an empty thought, two newlines.
    return {**_answer(prompt, constrained), "channels": {"thought": "\n\n"}}


def test_the_prompts_prefill_is_every_turn_but_the_one_after_the_thought(phone, tmp_path):
    phone.reply_for = _thinking
    phone.benchmark_for[llm_npu_verify.TEXT_MODE] = {
        "prefill": [{"tokens": 41, "tps": 1.0}, {"tokens": 5, "tps": 1.0}]
    }
    gen = _generation(phone, tmp_path)
    gen.run(PROMPTS)
    rows = gen.mode(llm_npu_verify.TEXT_MODE).rows
    assert {(r.prefill_tokens, r.prefill_turns, r.after_thought) for r in rows} == {
        (41, (41, 5), 5)
    }
    assert llm_npu_verify._engine(gen, llm_npu_verify.TEXT_MODE)[
        "rows_prefilling_after_the_thought"
    ] == len(PROMPTS)


def test_a_later_turn_without_a_thought_counts_as_the_prompts(phone, tmp_path):
    phone.benchmark_for[llm_npu_verify.TEXT_MODE] = {
        "prefill": [{"tokens": 41, "tps": 1.0}, {"tokens": 3, "tps": 1.0}]
    }
    gen = _generation(phone, tmp_path)
    gen.run(PROMPTS)
    rows = gen.mode(llm_npu_verify.TEXT_MODE).rows
    assert {(r.prefill_tokens, r.after_thought) for r in rows} == {(44, None)}
    assert (
        llm_npu_verify._engine(gen, llm_npu_verify.TEXT_MODE)["rows_prefilling_after_the_thought"]
        == 0
    )


def test_a_thinking_reply_with_one_prefill_turn_counts_that_turn(phone, tmp_path):
    phone.reply_for = _thinking
    phone.benchmark_for[llm_npu_verify.TEXT_MODE] = {"prefill": [{"tokens": 41, "tps": 1.0}]}
    gen = _generation(phone, tmp_path)
    gen.run(PROMPTS)
    rows = gen.mode(llm_npu_verify.TEXT_MODE).rows
    assert {(r.prefill_tokens, r.after_thought) for r in rows} == {(41, None)}


def test_an_empty_channel_is_no_thought(phone, tmp_path):
    phone.reply_for = lambda p, c: {**_answer(p, c), "channels": {"thought": ""}}
    phone.benchmark_for[llm_npu_verify.TEXT_MODE] = {
        "prefill": [{"tokens": 41, "tps": 1.0}, {"tokens": 3, "tps": 1.0}]
    }
    gen = _generation(phone, tmp_path)
    gen.run(PROMPTS)
    rows = gen.mode(llm_npu_verify.TEXT_MODE).rows
    assert {(r.prefill_tokens, r.after_thought) for r in rows} == {(44, None)}


def _row(**over: Any) -> dict[str, Any]:
    return {"index": 0, "rendered": "r", "ids": [1, 2], "reply": None, "ms": 1.0, **over}


@pytest.mark.parametrize(
    "prefill",
    [
        [],
        [{"tps": 1.0}, {"tokens": 5}],
        [{"tokens": None}, {"tokens": 5}],
        [{"tokens": True}, {"tokens": 5}],
        [{"tokens": "128"}, {"tokens": 5}],
        [5, {"tokens": 5}],
        {"tokens": 5},
        None,
    ],
)
def test_a_prefill_turn_without_a_count_is_said_and_no_other_turn_stands_in(prefill):
    row = llm_npu_verify.PhoneRow.read(0, _row(benchmark={"prefill": prefill}), {})
    assert row.prefill_tokens is None and row.prefill_turns == ()
    assert row.benchmark_error and "names no prefill count" in row.benchmark_error


def test_a_prefill_turn_of_no_tokens_is_a_count():
    row = llm_npu_verify.PhoneRow.read(0, _row(benchmark={"prefill": [{"tokens": 0}]}), {})
    assert row.prefill_tokens == 0 and row.benchmark_error is None


def test_the_turn_after_the_thought_is_the_last_one():
    reply = json.dumps({"role": "assistant", "content": "x", "channels": {"thought": "t"}})
    turns = [{"tokens": 41}, {"tokens": 3}, {"tokens": 5}]
    row = llm_npu_verify.PhoneRow.read(0, _row(reply=reply, benchmark={"prefill": turns}), {})
    assert (row.prefill_tokens, row.prefill_turns, row.after_thought) == (44, (41, 3, 5), 5)


def test_the_runners_own_benchmark_error_is_kept():
    row = llm_npu_verify.PhoneRow.read(
        0, _row(benchmark={"prefill": []}, benchmark_error="get_benchmark_info failed"), {}
    )
    assert row.benchmark_error == "get_benchmark_info failed"
    row = llm_npu_verify.PhoneRow.read(0, _row(benchmark=None, conversation_error="no memory"), {})
    assert row.benchmark_error is None and row.prefill_tokens is None


@pytest.mark.parametrize("later", [None, "5", {"tps": 1.0}, "garbage"])
def test_a_later_turn_without_a_count_is_said(phone, tmp_path, later):
    phone.reply_for = _thinking
    turn = later if not isinstance(later, str) or later == "garbage" else {"tokens": later}
    phone.benchmark_for[llm_npu_verify.TEXT_MODE] = {"prefill": [{"tokens": 41}, turn]}
    gen = _generation(phone, tmp_path)
    gen.run(PROMPTS)
    rows = gen.mode(llm_npu_verify.TEXT_MODE).rows
    assert all(r.prefill_tokens is None and r.benchmark_error for r in rows)


def test_a_missing_benchmark_is_said(phone, tmp_path):
    other = tmp_path / "b"
    other.mkdir()
    phone.benchmark_for[llm_npu_verify.TEXT_MODE] = None
    backend = llm_npu_verify.NpuTextBackend(phone=_generation(phone, other, bundle=_bundle(other)))
    backend.generate(PROMPTS)
    rows = backend.phone.mode(llm_npu_verify.TEXT_MODE).rows
    assert all(r.prefill_tokens is None and r.benchmark_error for r in rows)
    assert backend.describe()["rows_without_benchmark"] == 3


def test_rows_read_only_the_lines_between_their_own_marks():
    mark = "0123456789abcdef"
    line = "12-05 04:43:15.342 {pid:5d} {pid:5d} I tag     : {msg}"
    log = "\n".join(
        line.format(pid=pid, msg=msg)
        for pid, msg in [
            (PID, f"{mark} started prompt 0"),
            (PID, "zero"),
            (PID + 1, "another process"),
            (PID, f"{mark} finished prompt 0"),
            (PID, "between"),
            (PID, "fedcba9876543210 started prompt 1"),
            (PID, f"{mark} started prompt 1"),
            (PID, "one started prompt 0"),
            (PID, f"{mark} finished prompt 1"),
        ]
    )
    spans = llm_npu_verify.row_logs(log, PID, mark)
    assert spans[0].endswith("zero") and "another" not in spans[0] and "between" not in spans[0]
    assert spans[1].endswith("one started prompt 0")
    assert llm_npu_verify.row_logs(log, PID, "not hex") == {}
    # A mark that is not one of this run's would read any prompt's lines.
    assert llm_npu_verify.row_logs(log, PID, "") == {}
    assert llm_npu_verify.row_logs(log, "x", mark) == {}
    assert llm_npu_verify.row_logs(log, True, mark) == {}


# -- the text candidate ----------------------------------------------------------------------


def test_the_text_candidate_answers_with_the_replys_text_and_its_time(phone, tmp_path):
    def times(rows):
        for r, ms in zip(rows, (100.0, 110.0, 400.0), strict=True):
            r["ms"] = ms

    phone.rows_hook[llm_npu_verify.TEXT_MODE] = times
    backend = llm_npu_verify.NpuTextBackend(phone=_generation(phone, tmp_path))
    out = backend.generate(PROMPTS)
    assert [g.text for g in out] == [f"intent:{len(p)}" for p in PROMPTS]
    assert all(g.ok for g in out)
    engine = backend.describe()
    assert engine["backend"] == "npu" and engine[BACKEND_OBSERVED] is True
    assert engine["ms_per_row"]["rows"] == 3
    assert engine["ms_per_row"]["median"] == 110.0 and engine["ms_per_row"]["mean"] == 203.3
    assert engine["soc"] == "SM8750" and engine["runtime_version"] == "0.21.0"
    assert backend.prompt_mode is PromptMode.RUNTIME_RENDERED


def test_the_runtime_version_is_the_native_archives():
    assert npu_qualcomm.NATIVE_TAG == f"native-v{llm_npu_verify.RUNTIME_VERSION}"
    assert llm_npu_verify.RUNTIME_VERSION == "0.21.0"


@pytest.mark.parametrize(
    ("tag", "version"),
    [("native-v0.21.0", "0.21.0"), ("native-v0.18.0-h", "0.18.0"), ("native-v1.2", "1.2")],
)
def test_a_native_tag_names_its_release_with_or_without_a_suffix(tag, version):
    assert llm_npu_verify.runtime_version(tag) == version


@pytest.mark.parametrize("tag", ["v0.21.0", "native-v", "native-v0.21.0-", "native-v0..1"])
def test_a_tag_that_is_not_a_native_tag_is_refused(tag):
    with pytest.raises(ValueError, match="not a flutter_edge_ai native tag"):
        llm_npu_verify.runtime_version(tag)


def test_a_prompt_with_no_reply_is_a_harness_error_not_a_wrong_answer(phone, tmp_path):
    phone.reply_for = lambda p, c: None if p == "Card lost" else _answer(p, c)
    out = llm_npu_verify.NpuTextBackend(phone=_generation(phone, tmp_path)).generate(PROMPTS)
    assert out[0].ok and out[2].ok
    assert not out[1].ran and "(send_message failed (status 13))" in out[1].harness_error
    assert "parse" in out[1].harness_error


def test_a_send_error_quoting_the_model_is_read_and_not_kept(phone, tmp_path):
    # From 0.21.0 the runner's error carries the runtime's last message, which for a call the
    # parser could not read quotes the model's text; the report keeps the call and status.
    phone.no_reply_log = "I0000 nothing to read here"
    phone.send_error = (
        "send_message failed (status 13): Failed to parse tool calls: SECRET-MODEL-TEXT"
    )
    phone.reply_for = lambda p, c: None if p == "Card lost" else _answer(p, c)
    out = llm_npu_verify.NpuTextBackend(phone=_generation(phone, tmp_path)).generate(PROMPTS)
    assert "SECRET-MODEL-TEXT" not in out[1].harness_error
    assert "(send_message failed (status 13))" in out[1].harness_error
    assert "parse" in out[1].harness_error


@pytest.mark.parametrize(
    "error, kept",
    [
        ("send_message failed (status 13): any text", "send_message failed (status 13)"),
        ("send_message failed (status 13)", "send_message failed (status 13)"),
        ("get_api_version failed (status 3): x", "get_api_version failed (status 3)"),
        # The runner's own sentences carry no runtime message and pass whole.
        ("the reply is not valid UTF-8", "the reply is not valid UTF-8"),
        ("dlopen: libLiteRtLm.so: not found", "dlopen: libLiteRtLm.so: not found"),
        (
            "missing symbol litert_lm_get_api_version",
            "missing symbol litert_lm_get_api_version",
        ),
        ("the library's C API is 2.0.0, not 1.x", "the library's C API is 2.0.0, not 1.x"),
        ("json_response_get_string gave no string", "json_response_get_string gave no string"),
        # Nothing the shims write: not kept.
        ("send_message returned NULL", "the runner's error is not kept: it can quote the model"),
        ("Failed to parse tool calls: x", "the runner's error is not kept: it can quote the model"),
        (
            "the reply is not valid UTF-8: x",
            "the runner's error is not kept: it can quote the model",
        ),
        ("dlopen: x\nmodel text", "the runner's error is not kept: it can quote the model"),
        # The first call and status only, never a later one the runtime's message quotes.
        (
            "send_message failed (status 13): Failed to parse: x failed (status 2)",
            "send_message failed (status 13)",
        ),
        # A runner sentence is one line of the runner's, whatever it holds: dlopen's error
        # is dlerror(), a path and a reason, and carries no runtime message.
        (
            "dlopen: y send_message failed (status 1)",
            "dlopen: y send_message failed (status 1)",
        ),
        (
            "the reply was empty: send_message failed (status 1)",
            "the runner's error is not kept: it can quote the model",
        ),
    ],
)
def test_only_the_call_and_status_of_a_runner_error_are_kept(error, kept):
    assert llm_npu_verify._call_and_status(error) == kept


def test_a_prompt_whose_conversation_was_refused_carries_the_runners_reason(phone, tmp_path):
    phone.prompt_conversation_refused[(llm_npu_verify.TEXT_MODE, 2)] = "no memory"
    out = llm_npu_verify.NpuTextBackend(phone=_generation(phone, tmp_path)).generate(PROMPTS)
    assert out[2].harness_error == (
        "the runtime did not create the prompt's conversation: no memory"
    )


@pytest.mark.parametrize(
    "reply, text",
    [
        ({"content": "plain"}, "plain"),
        ({"content": [{"type": "text", "text": "a"}, "b", {"type": "image"}]}, "ab"),
        ({"content": [], "channels": {"thought": "hm"}}, "[thought] hm [/thought]\n"),
        ({"content": {"x": 1}}, ""),
        (None, ""),
    ],
)
def test_a_reply_is_composed_as_the_cpu_path_composes_a_stream(reply, text):
    assert llm_npu_verify.compose_text(reply) == text


# -- the tool path ---------------------------------------------------------------------------

DECLARATIONS = [{"type": "function", "function": {"name": "balance", "parameters": {}}}]


def _call_reply(prompt: str, constrained: bool) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": [],
        "tool_calls": [{"type": "function", "function": {"name": "balance", "arguments": {}}}],
    }


def _tool_backend(phone, tmp_path) -> llm_npu_verify.NpuToolPathBackend:
    gen = _generation(phone, tmp_path, llm_npu_verify.TOOL_MODES, DECLARATIONS)
    return llm_npu_verify.NpuToolPathBackend(
        model=gen.bundle.path, declarations=DECLARATIONS, backend_flag="npu", phone=gen
    )


def test_the_tool_path_runs_both_modes_and_reads_the_calls(phone, tmp_path):
    phone.reply_for = _call_reply
    backend = _tool_backend(phone, tmp_path)
    out = backend.generate(PROMPTS)
    assert phone.ran == ["unconstrained", "constrained"]
    assert all(g.ok for g in out)
    assert sorted(backend.rows) == ["constrained", "unconstrained"]
    assert [c.name for c in backend.rows["unconstrained"][0].handed] == ["balance"]
    assert backend.backend_observed is True and backend.unavailable == {}
    assert backend.describe()["modes"] == ["constrained", "unconstrained"]


@pytest.mark.parametrize(
    "function, name, arguments",
    [
        ({"name": "f", "arguments": '{"a": 1}'}, "f", {"a": 1}),
        ({"name": "f", "arguments": "[1]"}, "f", {}),
        ({"name": "f", "arguments": "not json"}, "f", {}),
        ({"arguments": {"a": 1}}, "", {"a": 1}),
        ({"name": None, "arguments": {}}, None, {}),
    ],
)
def test_calls_are_rebuilt_as_the_cpu_paths_binding_rebuilds_them(function, name, arguments):
    reply = {"tool_calls": [{"type": "function", "function": function}, {"function": "x"}]}
    (call,) = llm_npu_verify.normalised_calls(reply)["tool_calls"]
    assert call["function"]["name"] == name and call["function"]["arguments"] == arguments


def test_a_parse_failure_is_a_refused_row_of_kind_parse(phone, tmp_path):
    phone.reply_for = lambda p, c: None if p == "Card lost" else _call_reply(p, c)
    backend = _tool_backend(phone, tmp_path)
    backend.generate(PROMPTS)
    row = backend.rows["unconstrained"][1]
    assert row.refused and row.kind == "parse"


def test_a_grammar_the_runtime_refuses_leaves_only_that_mode_unmeasured(phone, tmp_path):
    phone.reply_for = _call_reply
    phone.conversation_refused["constrained"] = "conversation_create returned NULL"
    backend = _tool_backend(phone, tmp_path)
    out = backend.generate(PROMPTS)
    assert all(g.ok for g in out)
    assert "conversation_create returned NULL" in backend.unavailable["constrained"]
    assert sorted(backend.rows) == ["unconstrained"]


def test_a_grammar_on_run_off_the_npu_ends_the_run(phone, tmp_path):
    phone.reply_for = _call_reply
    phone.logcat_for["constrained"] = npu_logcat({"kind": "generate"}, no_context=("decode",))
    backend = _tool_backend(phone, tmp_path)
    out = backend.generate(PROMPTS)
    assert all(g.harness_error and "grammar on" in g.harness_error for g in out)
    assert "the run ended" in backend.unavailable["constrained"]


def test_no_conversation_with_the_grammar_off_ends_the_run(phone, tmp_path):
    phone.conversation_refused["unconstrained"] = "conversation_create returned NULL"
    backend = _tool_backend(phone, tmp_path)
    out = backend.generate(PROMPTS)
    assert all(g.harness_error for g in out)
    assert "the run ended" in backend.unavailable["unconstrained"]
    assert backend.backend_observed is False and phone.ran == ["unconstrained"]


def test_a_row_whose_conversation_was_refused_leaves_the_mode_unscored(phone, tmp_path):
    phone.reply_for = _call_reply
    phone.prompt_conversation_refused[("constrained", 1)] = "no memory"
    backend = _tool_backend(phone, tmp_path)
    out = backend.generate(PROMPTS)
    assert all(g.ok for g in out)
    assert "constrained" in backend.unavailable and sorted(backend.rows) == ["unconstrained"]
    assert "no conversation was created: no memory" in backend.unavailable["constrained"]


def test_an_unread_reason_ends_the_grammar_off_run(phone, tmp_path):
    phone.reply_for = lambda p, c: None
    phone.no_reply_log = "E0000 something else went wrong"
    phone.send_error = "send_message failed (status 13): something else went wrong"
    backend = _tool_backend(phone, tmp_path)
    out = backend.generate(PROMPTS)
    assert all(g.harness_error for g in out)
    assert "the run ended" in backend.unavailable["unconstrained"]


def test_a_parse_failure_said_only_in_the_send_error_is_read_and_not_kept(phone, tmp_path):
    """The kind comes from the runner's error when the log does not repeat it; the error's
    runtime message, which quotes the model, is in no row."""
    phone.reply_for = lambda p, c: None
    phone.no_reply_log = "I0000 nothing"
    phone.send_error = "send_message failed (status 13): Failed to parse tool calls: MODEL"
    backend = _tool_backend(phone, tmp_path)
    backend.generate(PROMPTS)
    assert "unconstrained" not in backend.unavailable, "scored, not ended"
    rows = backend.rows["unconstrained"]
    assert len(rows) == len(PROMPTS) and all(r.kind == "parse" for r in rows)
    assert not any("MODEL" in (r.error or "") for mode in backend.rows.values() for r in mode)


# -- the rendering check ---------------------------------------------------------------------


def _probe(phone, tmp_path, reference_rows, gen=None) -> llm_npu_verify.NpuRenderingProbe:
    gen = gen or _generation(phone, tmp_path)
    probe = llm_npu_verify.NpuRenderingProbe(
        model=gen.bundle.path, reference="ref", phone=gen, auto_provision=False
    )
    probe._run = lambda env, source, spec, events, sections=False: (  # type: ignore[method-assign]
        reference_rows(spec["prompts"]),
        None,
    )
    return probe


def _reference(prompts):
    return [
        {"index": i, "rendered": fake_render(p), "ids": fake_ids(fake_render(p))}
        for i, p in enumerate(prompts)
    ]


def test_equal_renderings_and_prefill_counts_pass_on_every_prompt(phone, tmp_path):
    comparison = _probe(phone, tmp_path, _reference).observe(PROMPTS)
    check = comparison.check()
    assert check.outcome.value == "passed", check.detail
    assert comparison.prefill_sent == 3 and len(comparison.prefill) == 3


def test_a_prefill_after_the_thought_channel_closes_is_not_read_as_the_prompts(phone, tmp_path):
    # Qwen3-0.6B on the NPU (LiteRT-LM 0.21.0): every reply's benchmark held the prompt's turn,
    # then one of 4-5 tokens after its thought channel closed.
    phone.reply_for = _thinking
    phone.later_prefills[llm_npu_verify.TEXT_MODE] = [5]
    comparison = _probe(phone, tmp_path, _reference).observe(PROMPTS)
    check = comparison.check()
    assert check.outcome.value == "passed", check.detail
    assert comparison.prefill_sent == 3 and len(comparison.prefill) == 3


@pytest.mark.parametrize(
    ("thinking", "extra", "later"),
    [
        (False, 0, [3]),  # a turn of its own with no thought to explain it
        (True, 1, [5]),  # a token outside the rendering, then the thought's turn
        (True, 0, [3, 5]),  # a turn of its own before the thought's
    ],
)
def test_tokens_the_runtime_prefills_in_a_later_turn_fail(phone, tmp_path, thinking, extra, later):
    if thinking:
        phone.reply_for = _thinking
    phone.extra_prefill[llm_npu_verify.TEXT_MODE] = extra
    phone.later_prefills[llm_npu_verify.TEXT_MODE] = later
    comparison = _probe(phone, tmp_path, _reference).observe(PROMPTS)
    assert comparison.check().outcome.value == "failed"
    assert {m.kind for m in comparison.mismatches} == {"prefill"}


def test_a_token_the_runtime_prefills_outside_the_rendering_fails(phone, tmp_path):
    phone.extra_prefill[llm_npu_verify.TEXT_MODE] = 1
    comparison = _probe(phone, tmp_path, _reference).observe(PROMPTS)
    assert comparison.check().outcome.value == "failed"
    assert {m.kind for m in comparison.mismatches} == {"prefill"}


def test_a_different_rendering_fails(phone, tmp_path):
    def other(prompts):
        return [{**row, "ids": [*row["ids"], 9]} for row in _reference(prompts)]

    comparison = _probe(phone, tmp_path, other).observe(PROMPTS)
    assert {m.kind for m in comparison.mismatches} == {"ids"}


def test_a_rendering_the_runtime_returned_none_for_is_unrendered_with_its_reason(phone, tmp_path):
    def unrendered(rows):
        rows[0].update(rendered="", ids=[], render_error="render_message_to_string returned NULL")

    phone.rows_hook[llm_npu_verify.TEXT_MODE] = unrendered
    comparison = _probe(phone, tmp_path, _reference).observe(PROMPTS)
    (first,) = comparison.mismatches
    assert first.kind == "unrendered" and "returned NULL" in first.render_error
    assert comparison.prefill_sent == 3


def test_a_prompt_with_no_conversation_is_not_counted_as_sent(phone, tmp_path):
    phone.prompt_conversation_refused[(llm_npu_verify.TEXT_MODE, 1)] = "no memory"
    comparison = _probe(phone, tmp_path, _reference).observe(PROMPTS)
    assert comparison.prefill_sent == 2 and len(comparison.prefill) == 2


def test_a_failed_phone_run_is_a_rendering_probe_error(phone, tmp_path):
    phone.props["ro.soc.model"] = "SM8650"
    with pytest.raises(RenderingProbeError):
        _probe(phone, tmp_path, _reference).observe(PROMPTS)


# -- verify ----------------------------------------------------------------------------------


def _rows(path: Path, n: int = 3) -> Path:
    path.write_text(
        "".join(json.dumps({"prompt": p, "target": f"intent:{len(p)}"}) + "\n" for p in PROMPTS[:n])
    )
    return path


def _checkpoint(tmp_path: Path, **record: Any) -> Path:
    ref = tmp_path / "ref"
    ref.mkdir(exist_ok=True)
    (ref / "config.json").write_text(json.dumps({"model_type": "qwen2"}))
    (ref / "litetune.json").write_text(
        json.dumps(
            {
                "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
                "prompt_mode": "runtime_rendered",
                **record,
            }
        )  # fmt: skip
    )
    return ref


def _request(tmp_path, backend="npu", model=None, reference=None, data=None, **kwargs):
    return VerifyRequest(
        model=model or _bundle(tmp_path).path,
        reference=str(reference or _checkpoint(tmp_path)),
        data=data or _rows(tmp_path / "held.jsonl"),
        backend=backend,
        scorer="exact-text",
        **kwargs,
    )


def _verify(tmp_path, **kwargs):
    return run_verify(_request(tmp_path, **kwargs), EventStream(echo_json=False))


def _detail(result, name: str) -> str:
    return next(c["detail"] for c in result.manifest["checks"] if c["name"] == name)


def test_an_npu_bundle_asked_for_on_the_cpu_is_refused_with_the_npu_named(tmp_path):
    result = _verify(tmp_path, backend="cpu")
    assert result.status is Status.FAILED_HARNESS
    assert "Pass --backend npu" in _detail(result, "candidate")


def test_a_decision_checkpoint_on_the_npu_is_refused_with_the_rollback(tmp_path):
    reference = _checkpoint(tmp_path, decision={"options": ["a", "b"]})
    result = _verify(tmp_path, reference=reference)
    assert result.status is Status.FAILED_HARNESS
    # Refused as the candidate, before anything routes by the reference.
    assert _detail(result, "candidate") == NPU_DECISION_REFUSAL


def test_a_decision_checkpoint_with_a_cpu_bundle_and_backend_npu_is_refused_too(tmp_path):
    other = tmp_path / "cpu.litertlm"
    other.write_bytes(b"cpu bundle")
    reference = _checkpoint(tmp_path, decision={"options": ["a", "b"]})
    from dataclasses import replace

    # No --scorer: a decision run is not scored from the rows, and says so.
    request = replace(_request(tmp_path, model=other, reference=reference), scorer=None)
    result = run_verify(request, EventStream(echo_json=False))
    assert result.status is Status.FAILED_HARNESS
    assert _detail(result, "request") == NPU_DECISION_REFUSAL
    # A decision run is not scored from the rows, so its early stop says so.
    from litetune.verify import NOT_CHOSEN_BY_KIND

    assert result.manifest["scorer"] == {"name": None, "chosen_by": NOT_CHOSEN_BY_KIND}


def test_an_npu_llm_file_with_an_embedding_reference_is_refused(tmp_path):
    reference = _checkpoint(tmp_path, direction="embedding")
    result = _verify(tmp_path, reference=reference)
    assert "is an embedding checkpoint: the two are not the same model" in _detail(
        result, "candidate"
    )


def test_backend_npu_on_a_plain_bundle_names_both_npu_files(tmp_path):
    other = tmp_path / "cpu.litertlm"
    other.write_bytes(b"cpu bundle")
    result = _verify(tmp_path, model=other)
    assert result.status is Status.FAILED_HARNESS
    assert "LLM file `convert litertlm --npu` wrote" in _detail(result, "request")


def test_pre_rendered_prompts_are_refused_on_the_npu(tmp_path):
    result = _verify(tmp_path, reference=_checkpoint(tmp_path, prompt_mode="prerendered"))
    assert result.status is Status.FAILED_HARNESS
    assert _detail(result, CONTRACT_CHECK) == NPU_PROMPT_MODE.format(
        runtime="runtime_rendered", mode="prerendered"
    )


def test_a_bundle_converted_for_pre_rendered_prompts_is_refused(tmp_path):
    model = _bundle(tmp_path, prompt_mode="prerendered").path
    result = _verify(tmp_path, model=model)
    assert "'prerendered' by the bundle's convert.json" in _detail(result, "candidate")


@pytest.mark.parametrize("cache", [0, None, "1024", True])
def test_a_report_without_a_cache_length_is_refused(tmp_path, cache):
    model = _bundle(tmp_path, cache_length=cache).path
    assert llm_npu.npu_bundle(model).cache_length is None
    result = _verify(tmp_path, model=model)
    assert "names no cache length" in _detail(result, "candidate")


def test_a_lora_file_is_refused_on_the_npu(tmp_path):
    lora = tmp_path / "a.lora"
    lora.write_bytes(b"x")
    result = _verify(tmp_path, lora_file=lora)
    assert _detail(result, "candidate") == (
        "--lora-file is not measured on the NPU: `convert litertlm --npu` compiles no LoRA slots"
    )


def test_rows_with_pictures_are_refused_on_the_npu(tmp_path):
    picture = tmp_path / "a.png"
    picture.write_bytes(b"png")
    sha = hashlib.sha256(b"png").hexdigest()
    data = tmp_path / "held.jsonl"
    data.write_text(
        json.dumps({"prompt": "p", "target": "t", "image": "a.png", "image_sha256": sha}) + "\n"
    )
    result = _verify(tmp_path, data=data)
    assert _detail(result, "candidate") == NPU_PICTURES


@pytest.mark.parametrize("declarations", [None, DECLARATIONS])
def test_backend_npu_builds_one_phone_run_for_the_candidate_and_the_rendering(
    tmp_path, monkeypatch, declarations
):
    # Whether the tool path is chosen is the family's and the declarations' rule
    # (`_tool_path_reason`); here it chooses whenever there are declarations.
    monkeypatch.setattr("litetune.verify._tool_path_reason", lambda request, d: (d is not None, ""))
    request = _request(tmp_path, prompt_mode=PromptMode.RUNTIME_RENDERED)
    pair = build_backends(request, declarations)
    phone = pair.candidate.phone
    assert pair.rendering.phone is phone
    assert phone.max_tokens == request.decode.max_tokens == GREEDY.max_tokens
    if declarations is None:
        assert isinstance(pair.candidate, llm_npu_verify.NpuTextBackend)
        assert phone.modes == ((llm_npu_verify.TEXT_MODE, False),)
        assert pair.rendering.mode == llm_npu_verify.TEXT_MODE and phone.declarations is None
    else:
        assert isinstance(pair.candidate, llm_npu_verify.NpuToolPathBackend)
        assert phone.modes == llm_npu_verify.TOOL_MODES
        assert pair.rendering.mode == "unconstrained" and phone.declarations == declarations


def test_backend_npu_on_a_file_without_its_report_is_not_built(tmp_path):
    other = tmp_path / "cpu.litertlm"
    other.write_bytes(b"cpu bundle")
    with pytest.raises(ValueError):
        build_backends(_request(tmp_path, model=other, prompt_mode=PromptMode.RUNTIME_RENDERED))


def _pair(phone, tmp_path, bundle, texts) -> BackendPair:
    gen = _generation(phone, tmp_path, bundle=bundle)
    reference = FakeBackend(texts=texts, prompt_mode=PromptMode.RUNTIME_RENDERED)
    return BackendPair(
        candidate=llm_npu_verify.NpuTextBackend(phone=gen),
        reference=reference,
        rendering=_probe(phone, tmp_path, _reference, gen),
    )


def _verify_with(phone, tmp_path, texts, **report):
    bundle = _bundle(tmp_path, **report)
    pair = _pair(phone, tmp_path, bundle, texts)
    result = run_verify(_request(tmp_path, model=bundle.path), EventStream(), backends=pair)
    return result, pair


def test_verify_scores_the_phones_answers_against_the_reference(phone, tmp_path):
    result, _ = _verify_with(phone, tmp_path, [f"intent:{len(p)}" for p in PROMPTS])
    assert result.status is Status.PASSED, result.manifest["checks"]
    manifest = result.manifest
    assert manifest["harness"]["npu"]["soc"] == "SM8750"
    assert manifest["harness"]["npu"]["longest_calibrated_tokens"] == 884
    assert manifest["harness"]["rendering_check"]["prompts_compared"] == 3
    candidate = manifest["measurements"]["candidate"]
    assert (
        candidate["engine"]["backend"] == "npu" and candidate["engine"]["ms_per_row"]["rows"] == 3
    )
    assert any("what a reply held to on a device" in t for t in manifest["limitations"])
    assert phone.ran == [llm_npu_verify.TEXT_MODE]


def test_verify_scores_a_wrong_answer_on_the_phone_as_wrong(phone, tmp_path):
    phone.reply_for = lambda p, c: _answer(p + "!", c) if p == "Card lost" else _answer(p, c)
    result, _ = _verify_with(phone, tmp_path, [f"intent:{len(p)}" for p in PROMPTS])
    quality = result.manifest["quality"]
    assert quality["reference"]["exact_match"]["value"] == 1.0
    assert quality["candidate"]["exact_match"]["value"] == pytest.approx(2 / 3)


def test_what_was_left_on_the_phone_is_a_limitation(phone, tmp_path):
    phone.fail["uninstall"] = "Failure [DELETE_FAILED_INTERNAL_ERROR]"
    result, _ = _verify_with(phone, tmp_path, [f"intent:{len(p)}" for p in PROMPTS])
    assert any(
        t.startswith("litetune could not remove everything") for t in result.manifest["limitations"]
    )


def test_what_was_left_on_the_phone_is_said_when_the_rendering_check_fails(phone, tmp_path):
    phone.fail["uninstall"] = "Failure [DELETE_FAILED_INTERNAL_ERROR]"
    phone.extra_prefill[llm_npu_verify.TEXT_MODE] = 1
    result, _ = _verify_with(phone, tmp_path, [f"intent:{len(p)}" for p in PROMPTS])
    assert result.status is Status.FAILED_HARNESS
    assert any(
        t.startswith("litetune could not remove everything") for t in result.manifest["limitations"]
    )


def _limitations(bundle, backend) -> list[str]:
    said: list[str] = []

    class Run:
        def limitation(self, text):
            said.append(text)

    _limit_npu(Run(), bundle, backend)
    return said


def test_only_prompts_longer_than_the_calibration_are_counted(phone, tmp_path):
    # As the calibration counts it: the rendered text's tokens, the session's start token not.
    longest = len(fake_ids(fake_render("Card lost"))) - 1
    bundle = _bundle(tmp_path, longest_calibrated_tokens=longest)
    backend = llm_npu_verify.NpuTextBackend(phone=_generation(phone, tmp_path, bundle=bundle))
    backend.generate(PROMPTS)
    said = _limitations(bundle, backend)
    assert any(f"1 of 3 prompts are longer than the {longest} tokens" in s for s in said)


def test_the_tool_paths_calibration_count_reads_its_grammar_off_rows(phone, tmp_path):
    phone.reply_for = _call_reply
    bundle = _bundle(tmp_path, longest_calibrated_tokens=1)
    gen = _generation(phone, tmp_path, llm_npu_verify.TOOL_MODES, DECLARATIONS, bundle)
    backend = llm_npu_verify.NpuToolPathBackend(
        model=bundle.path, declarations=DECLARATIONS, backend_flag="npu", phone=gen
    )
    backend.generate(PROMPTS)
    assert any("3 of 3 prompts are longer" in s for s in _limitations(bundle, backend))


def test_no_calibration_length_in_the_report_is_said(phone, tmp_path):
    bundle = _bundle(tmp_path, longest_calibrated_tokens=None)
    backend = llm_npu_verify.NpuTextBackend(phone=_generation(phone, tmp_path, bundle=bundle))
    backend.generate(PROMPTS)
    said = _limitations(bundle, backend)
    assert any("names no longest calibration prompt" in s for s in said)
    assert not any("of 3 prompts are longer" in s for s in said)


def test_the_npu_reference_stops_where_the_family_bundle_does(tmp_path, monkeypatch):
    """The NPU float reference gets the rule's bundle stop tokens, as on the CPU and GPU."""
    import types as _types

    from litetune import verify as verify_mod

    rules = _types.SimpleNamespace(bundle_stop_tokens=("<|im_end|>",))
    monkeypatch.setattr(verify_mod, "_model_rules", lambda request: (None, rules))
    pair = build_backends(_request(tmp_path), None)
    assert pair.reference.stop_tokens == ("<|im_end|>",)
