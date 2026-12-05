"""`verify --backend npu` for an LLM bundle `convert --npu` wrote: the phone run against a
stand-in phone (`phone_fakes`), how its rows become the candidate's answers and the rendering
check's runtime side, and what `verify` refuses before anything runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from conftest import FakeBackend
from phone_fakes import PID, FakeAdb, fake_build, fake_ids, fake_render, npu_logcat

from litetune import llm_npu, llm_npu_verify, npu_qualcomm
from litetune.evaluate import BACKEND_OBSERVED
from litetune.events import EventStream
from litetune.prompt_mode import PromptMode
from litetune.rendering import RenderingProbeError
from litetune.storage import hash_file
from litetune.verify import (
    NPU_DECISION_REFUSAL,
    BackendPair,
    Status,
    VerifyRequest,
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
        "max_prompt_tokens": 884,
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


def test_the_spec_carries_the_bundles_cache_the_cap_and_a_fresh_mark(phone, tmp_path):
    seen = []
    real = phone._answer

    def answer(args):
        if args[0] == "shell" and args[1].startswith("am instrument"):
            spec_path = args[1].split("-e spec ")[1].split()[0]
            seen.append(json.loads(phone.path(spec_path).read_text()))
        return real(args)

    phone._answer = answer
    _generation(phone, tmp_path, bundle=_bundle(tmp_path, cache_length=768)).run(PROMPTS)
    (spec,) = seen
    assert spec["kind"] == "generate" and spec["backend"] == "npu"
    assert spec["max_num_tokens"] == 768 and spec["max_output_tokens"] == 32
    assert spec["prompts"] == PROMPTS and spec["tools"] is None and spec["constrained"] is False
    assert len(spec["mark"]) == 16 and int(spec["mark"], 16) >= 0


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


def test_a_runner_refusal_is_the_runs_failure(phone, tmp_path):
    phone.runner_error[llm_npu_verify.TEXT_MODE] = "the runtime did not build the engine: x"
    gen = _generation(phone, tmp_path)
    gen.run(PROMPTS)
    assert "did not build the engine" in gen.mode(llm_npu_verify.TEXT_MODE).failure


def test_a_phone_of_another_soc_is_refused_before_anything_is_installed(phone, tmp_path):
    phone.props["ro.soc.model"] = "SM8650"
    gen = _generation(phone, tmp_path)
    gen.run(PROMPTS)
    assert gen.failure is not None and "SM8650" in gen.failure
    assert not [c for c in phone.calls if c[0] == "install"]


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
    assert llm_npu_verify.row_logs(log, "x", mark) == {}


# -- the text candidate ----------------------------------------------------------------------


def test_the_text_candidate_answers_with_the_replys_text_and_its_time(phone, tmp_path):
    backend = llm_npu_verify.NpuTextBackend(phone=_generation(phone, tmp_path))
    out = backend.generate(PROMPTS)
    assert [g.text for g in out] == [f"intent:{len(p)}" for p in PROMPTS]
    assert all(g.ok for g in out)
    engine = backend.describe()
    assert engine["backend"] == "npu" and engine[BACKEND_OBSERVED] is True
    assert engine["ms_per_row"]["rows"] == 3 and engine["ms_per_row"]["median"] == 101.0
    assert engine["soc"] == "SM8750" and engine["runtime_version"] == "0.18.0"
    assert backend.prompt_mode is PromptMode.RUNTIME_RENDERED


def test_a_prompt_with_no_reply_is_a_failed_generation_with_the_runtimes_reason(phone, tmp_path):
    phone.reply_for = lambda p, c: None if p == "Card lost" else _answer(p, c)
    out = llm_npu_verify.NpuTextBackend(phone=_generation(phone, tmp_path)).generate(PROMPTS)
    assert out[0].ok and out[2].ok
    assert out[1].ran and not out[1].ok and "parse" in out[1].stderr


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
    assert "constrained" in backend.unavailable and sorted(backend.rows) == ["unconstrained"]


def test_an_unread_reason_ends_the_grammar_off_run(phone, tmp_path):
    phone.reply_for = lambda p, c: None
    phone.no_reply_log = "E0000 something else went wrong"
    backend = _tool_backend(phone, tmp_path)
    out = backend.generate(PROMPTS)
    assert all(g.harness_error for g in out)
    assert "the run ended" in backend.unavailable["unconstrained"]


# -- the rendering check ---------------------------------------------------------------------


def _probe(phone, tmp_path, reference_rows) -> llm_npu_verify.NpuRenderingProbe:
    gen = _generation(phone, tmp_path)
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


def _verify(tmp_path, backend="npu", model=None, reference=None, **kwargs):
    return run_verify(
        VerifyRequest(
            model=model or _bundle(tmp_path).path,
            reference=str(reference or _checkpoint(tmp_path)),
            data=_rows(tmp_path / "held.jsonl"),
            backend=backend,
            scorer="exact-text",
            **kwargs,
        ),
        EventStream(echo_json=False),
    )


def test_an_npu_bundle_asked_for_on_the_cpu_is_refused_with_the_npu_named(tmp_path):
    result = _verify(tmp_path, backend="cpu")
    assert result.status is Status.FAILED_HARNESS
    assert "Pass --backend npu" in json.dumps(result.manifest)


def test_a_decision_checkpoint_on_the_npu_is_refused_with_the_rollback(tmp_path):
    reference = _checkpoint(tmp_path, decision={"options": ["a", "b"]})
    result = _verify(tmp_path, reference=reference)
    assert result.status is Status.FAILED_HARNESS
    assert "rolls back one token only" in json.dumps(result.manifest)


def test_a_decision_checkpoint_with_a_cpu_bundle_and_backend_npu_is_refused_too(tmp_path):
    other = tmp_path / "cpu.litertlm"
    other.write_bytes(b"cpu bundle")
    reference = _checkpoint(tmp_path, decision={"options": ["a", "b"]})
    result = _verify(tmp_path, model=other, reference=reference)
    assert result.status is Status.FAILED_HARNESS
    assert NPU_DECISION_REFUSAL in [c["detail"] for c in result.manifest["checks"]]


def test_backend_npu_on_a_plain_bundle_names_both_npu_files(tmp_path):
    other = tmp_path / "cpu.litertlm"
    other.write_bytes(b"cpu bundle")
    result = _verify(tmp_path, model=other)
    assert result.status is Status.FAILED_HARNESS
    assert "convert --npu" in json.dumps(result.manifest)


def test_pre_rendered_prompts_are_refused_on_the_npu(tmp_path):
    result = _verify(tmp_path, reference=_checkpoint(tmp_path, prompt_mode="prerendered"))
    assert result.status is Status.FAILED_HARNESS
    assert "runtime_rendered" in json.dumps(result.manifest)


def test_a_lora_file_is_refused_on_the_npu(tmp_path):
    lora = tmp_path / "a.lora"
    lora.write_bytes(b"x")
    result = _verify(tmp_path, lora_file=lora)
    assert result.status is Status.FAILED_HARNESS
    assert "LoRA" in json.dumps(result.manifest)


def test_verify_scores_the_phones_answers_against_the_reference(phone, tmp_path):
    bundle = _bundle(tmp_path)
    gen = _generation(phone, tmp_path, bundle=bundle)
    probe = llm_npu_verify.NpuRenderingProbe(
        model=bundle.path, reference="ref", phone=gen, auto_provision=False
    )
    probe._run = lambda env, source, spec, events, sections=False: (
        _reference(spec["prompts"]),
        None,
    )
    reference = FakeBackend(
        texts=[f"intent:{len(p)}" for p in PROMPTS], prompt_mode=PromptMode.RUNTIME_RENDERED
    )
    pair = BackendPair(
        candidate=llm_npu_verify.NpuTextBackend(phone=gen), reference=reference, rendering=probe
    )
    result = run_verify(
        VerifyRequest(
            model=bundle.path,
            reference=str(_checkpoint(tmp_path)),
            data=_rows(tmp_path / "held.jsonl"),
            backend="npu",
            scorer="exact-text",
        ),
        EventStream(echo_json=False),
        backends=pair,
    )
    manifest = json.dumps(result.manifest)
    assert result.manifest["harness"]["npu"]["soc"] == "SM8750"
    assert result.manifest["harness"]["rendering_check"]["prompts_compared"] == 3
    assert '"backend": "npu"' in manifest and "ms_per_row" in manifest
    assert "what a reply held to on a device" in manifest
    assert phone.ran == [llm_npu_verify.TEXT_MODE]


def test_prompts_past_the_calibrated_length_are_a_limitation(phone, tmp_path):
    bundle = _bundle(tmp_path, max_prompt_tokens=3)
    gen = _generation(phone, tmp_path, bundle=bundle)
    gen.run(PROMPTS)

    class Run:
        def __init__(self):
            self.said = []

        def limitation(self, text):
            self.said.append(text)

    from litetune.verify import _limit_npu

    run = Run()
    _limit_npu(run, bundle, llm_npu_verify.NpuTextBackend(phone=gen))
    assert any("3 of 3 prompts are longer than the 3 tokens" in s for s in run.said)
