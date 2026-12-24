"""Whether the runtime and the reference put the same prompt tokens in front of the model.

No runtime and no transformers in this process. The comparison is a pure
function; the two scripts are `exec`'d against fake `litert_lm` and
`transformers` modules, the way `test_tune.py` runs the training script's body;
and `verify` is driven with a fake observer.
"""

from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest
from conftest import FakeBackend, correct_texts, labelled_rows

from litetune import envs
from litetune.prompt_mode import PromptMode
from litetune.rendering import (
    _REFERENCE_SCRIPT,
    _RUNTIME_SCRIPT,
    RENDERING_CHECK,
    RenderingComparison,
    RenderingProbe,
    RenderingProbeError,
    compare_renderings,
)
from litetune.verify import BackendPair, Status, VerifyRequest, build_backends, run_verify

PROMPTS = ["what is 2+2?", "classify: it was fine"]


def rows(ids_by_prompt, prefill=None, rendered="rendered"):
    return [
        {
            "index": i,
            "ids": ids,
            "rendered": rendered,
            "prefill_tokens": None if prefill is None else prefill[i],
        }
        for i, ids in enumerate(ids_by_prompt)
    ]


# ---------------------------------------------------------------------------
# The comparison
# ---------------------------------------------------------------------------


def test_identical_ids_and_prefill_counts_agree():
    comparison = compare_renderings(
        PROMPTS,
        rows([[1, 2, 3], [4, 5]], prefill=[3, None]),
        rows([[1, 2, 3], [4, 5]]),
        prefill_sent=1,
    )

    assert comparison.agrees
    check = comparison.check()
    assert check.name == RENDERING_CHECK
    assert check.outcome.value == "passed"
    record = comparison.as_dict()
    assert record["prompts_compared"] == 2
    assert record["prefill_sampled"] == [{"index": 0, "prefill_tokens": 3, "reference_tokens": 3}]
    assert record["mismatches"] == 0


def test_differing_ids_name_the_prompt_the_counts_and_where_they_split():
    comparison = compare_renderings(
        PROMPTS,
        rows([[1, 2, 3], [4, 9, 5, 6]], rendered="...<|im_start|>assistant\n"),
        rows([[1, 2, 3], [4, 5, 6]], rendered="...<|im_start|>assistant\n<think>"),
        prefill_sent=0,
    )

    assert not comparison.agrees
    (mismatch,) = comparison.mismatches
    assert (mismatch.index, mismatch.kind) == (1, "ids")
    assert (mismatch.runtime_tokens, mismatch.reference_tokens) == (4, 3)
    assert mismatch.first_difference == 1
    assert mismatch.reference_tail.endswith("<think>")
    check = comparison.check()
    assert check.outcome.value == "failed"
    assert "1 of 2 prompts differ" in check.detail
    assert "runtime renders 4 tokens and the reference 3" in check.detail
    assert "position 1" in check.detail


def test_a_difference_that_keeps_the_prompt_names_no_cause():
    comparison = compare_renderings(
        PROMPTS[:1],
        [{"index": 0, "ids": [1, 2], "rendered": "user: what is 2+2?\n", "prefill_tokens": None}],
        [
            {
                "index": 0,
                "ids": [1, 3],
                "rendered": "<s>user: what is 2+2?\n",
                "prefill_tokens": None,
            }
        ],
        prefill_sent=0,
    )
    (mismatch,) = comparison.mismatches
    assert not mismatch.prompt_missing
    assert "0.18.0" not in comparison.check().detail


def test_a_rendering_that_lost_the_prompt_names_the_018_cause():
    """What a Qwen3 bundle with its checkpoint's template rendered on
    litert-lm 0.18.0 (2026-10-08): the turn, without the user's text."""
    comparison = compare_renderings(
        PROMPTS[:1],
        [
            {
                "index": 0,
                "ids": [1, 2, 3],
                "rendered": "<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n",
                "prefill_tokens": None,
            }
        ],
        [
            {
                "index": 0,
                "ids": [1, 2, 9, 9, 3],
                "rendered": "<|im_start|>user\nwhat is 2+2?<|im_end|>\n<|im_start|>assistant\n",
                "prefill_tokens": None,
            }
        ],
        prefill_sent=0,
    )
    (mismatch,) = comparison.mismatches
    assert (mismatch.kind, mismatch.prompt_missing) == ("ids", True)
    assert comparison.as_dict()["first_mismatches"][0]["prompt_missing"] is True
    detail = comparison.check().detail
    assert "does not contain the prompt's text" in detail
    assert "One known cause: from LiteRT-LM 0.18.0" in detail
    assert "converting it again" in detail
    # Not only 0.3.0's: 0.4.0 gave no block to a name its rules did not claim.
    assert "or litetune 0.4.0 under a name 0.4.0 did not claim" in detail
    # The larger sizes went unclaimed, so without a block, until after 0.5.1.
    assert (
        "1.7B or Qwen2.5 1.5B Instruct bundle with no template of the caller's when litetune "
        "0.5.1 or earlier converted it" in detail
    )


def test_a_rendering_the_runtime_could_not_make_is_not_a_short_one():
    """The binding returns "" when the template fails; `runtime_ids` of "" is
    the session's BOS alone, which used to read as "renders 1 tokens"."""
    comparison = compare_renderings(
        PROMPTS[:1],
        [{"index": 0, "ids": [2], "rendered": "", "prefill_tokens": None}],
        [{"index": 0, "ids": [2, 9, 9], "rendered": "<s>what is 2+2?", "prefill_tokens": None}],
        prefill_sent=0,
    )
    (mismatch,) = comparison.mismatches
    assert mismatch.kind == "unrendered"
    detail = comparison.check().detail
    assert "the runtime's rendering is empty" in detail
    assert "renders 1 tokens" not in detail
    assert "converting it again" in detail


def test_a_prompt_neither_side_shows_verbatim_is_not_called_lost():
    """Both sides rewrite the text (lower-case) and differ elsewhere (a BOS):
    the runtime did not lose the prompt, so no cause is named."""
    comparison = compare_renderings(
        ["What is 2+2?"],
        [{"index": 0, "ids": [1, 2], "rendered": "user: what is 2+2?", "prefill_tokens": None}],
        [
            {
                "index": 0,
                "ids": [0, 1, 2],
                "rendered": "<s>user: what is 2+2?",
                "prefill_tokens": None,
            }
        ],
        prefill_sent=0,
    )
    (mismatch,) = comparison.mismatches
    assert not mismatch.prompt_missing
    assert "converting it again" not in comparison.check().detail


def test_a_prompt_with_surrounding_whitespace_is_still_found_lost():
    """A template that trims content puts the stripped text in the reference."""
    comparison = compare_renderings(
        ["  what is 2+2?\n"],
        [
            {
                "index": 0,
                "ids": [1, 3],
                "rendered": "<|im_start|>user\n<|im_end|>\n",
                "prefill_tokens": None,
            }
        ],
        [
            {
                "index": 0,
                "ids": [1, 9, 3],
                "rendered": "<|im_start|>user\nwhat is 2+2?<|im_end|>\n",
                "prefill_tokens": None,
            }
        ],
        prefill_sent=0,
    )
    (mismatch,) = comparison.mismatches
    assert mismatch.prompt_missing


def test_the_note_counts_the_lost_prompts_not_every_mismatch():
    comparison = compare_renderings(
        ["what is 2+2?", "classify: it was fine"],
        [
            {"index": 0, "ids": [1, 2], "rendered": "user: what is 2+2?", "prefill_tokens": None},
            {"index": 1, "ids": [1], "rendered": "user: ", "prefill_tokens": None},
        ],
        [
            {
                "index": 0,
                "ids": [0, 1, 2],
                "rendered": "<s>user: what is 2+2?",
                "prefill_tokens": None,
            },
            {
                "index": 1,
                "ids": [0, 1, 9],
                "rendered": "<s>user: classify: it was fine",
                "prefill_tokens": None,
            },
        ],
        prefill_sent=0,
    )
    detail = comparison.check().detail
    assert "2 of 2 prompts differ" in detail
    assert "On 1 of them the runtime's rendering is empty or lacks the prompt's text" in detail


@pytest.mark.parametrize("sample", [0, 1, 2, -1, 100])
def test_the_probe_counts_what_the_script_sent_when_a_prompt_is_skipped(
    sample, tmp_path, monkeypatch
):
    """The real runtime script, a first prompt the template cannot render, and
    every sample shape: what the probe records as sent is what was sent."""
    engine = FakeEngine(bos=2)
    engine.unrenderable = {"a"}
    prompts = ["a", "bb", "ccc"]
    script_rows = _run_script(
        _RUNTIME_SCRIPT,
        tmp_path,
        monkeypatch,
        {"litert_lm": _fake_litert_lm(engine)},
        {"model": "m.litertlm", "prompts": prompts, "prefill_sample": sample},
    )

    def run(self, args, timeout=3600, **kwargs):
        spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
        if "prefill_sample" in spec:
            written = script_rows
        else:
            written = [{"index": r["index"], "ids": r["ids"], "rendered": "x"} for r in script_rows]
        Path(spec["out"]).write_text(json.dumps(written), encoding="utf-8")
        return subprocess.CompletedProcess(args, 0, "", "")

    probe = _probe(monkeypatch, tmp_path, run)
    probe.prefill_sample = sample
    assert probe.observe(prompts).prefill_sent == len(engine.sent)


def test_ids_of_the_same_length_are_still_compared_id_by_id():
    comparison = compare_renderings(
        PROMPTS[:1], rows([[4, 9, 6]]), rows([[4, 5, 6]]), prefill_sent=0
    )
    (mismatch,) = comparison.mismatches
    assert (mismatch.runtime_tokens, mismatch.reference_tokens) == (3, 3)
    assert mismatch.first_difference == 1


def test_one_list_that_is_a_prefix_of_the_other_splits_where_the_shorter_ends():
    # The shape an extra BOS, or a missing generation prompt, takes.
    comparison = compare_renderings(
        PROMPTS[:1], rows([[2, 2, 7]]), rows([[2, 2, 7, 8]]), prefill_sent=0
    )
    assert comparison.mismatches[0].first_difference == 3


def test_a_prefill_count_the_rendering_does_not_explain_is_a_mismatch():
    # The rendered ids agree, and the runtime still prefilled one more token when
    # it sent the prompt: a BOS the session prepends outside the rendered text.
    comparison = compare_renderings(
        PROMPTS[:1], rows([[2, 7, 8]], prefill=[4]), rows([[2, 7, 8]]), prefill_sent=1
    )

    (mismatch,) = comparison.mismatches
    assert mismatch.kind == "prefill"
    assert mismatch.prefill_tokens == 4
    assert "prefilled 4 tokens" in comparison.check().detail


@pytest.mark.parametrize("side", ["runtime", "reference"])
def test_a_script_that_did_not_cover_every_prompt_is_not_a_comparison(side):
    full, short = rows([[1], [2]]), rows([[1]])
    runtime, reference = (short, full) if side == "runtime" else (full, short)
    with pytest.raises(RenderingProbeError, match=f"the {side} rendering script returned 1"):
        compare_renderings(PROMPTS, runtime, reference, prefill_sent=0)


# ---------------------------------------------------------------------------
# The runtime's script, against a fake `litert_lm`
# ---------------------------------------------------------------------------


class FakeEngine:
    """One id per character, `<bos>` read as literal text the way the tokenizer reads it."""

    def __init__(self, bos: int | None, prefill_extra: int = 0, opens_a_channel: bool = False):
        self.bos_token_id = bos
        self.prefill_extra = prefill_extra
        # A reply whose first token opens a channel (a thinking model's `<think>`).
        self.opens_a_channel = opens_a_channel
        self.sent: list[str] = []
        self.rendered: list[str] = []
        # Every `create_conversation` call, by the arguments it was given. What
        # the runtime is asked for is the thing under test once declarations are
        # in play, and a rendered string cannot show whether they were passed.
        self.conversations: list[dict] = []
        # Prompts whose template fails: the binding renders them as "".
        self.unrenderable: set[str] = set()
        # From LiteRT-LM 0.19 the same native failure raises RuntimeError.
        self.render_raises: set[str] = set()
        # What a template that would not apply raises with on 0.19.1 (`_ffi.py`
        # `check_status`; LiteRT-LM v0.19.0 `prompt_template.cc`, L144-L146).
        self.render_error = (
            "litert_lm_conversation_render_message_to_string failed with status "
            "INTERNAL (13): Failed to apply template: undefined value"
        )

    def tokenize(self, text: str) -> list[int]:
        return [ord(c) for c in text]

    def detokenize(self, ids: list[int]) -> str:
        return "<bos>" if ids == [self.bos_token_id] else "".join(chr(i) for i in ids)


def _exec(source: str, name: str) -> dict:
    namespace: dict = {"__name__": name}
    exec(compile(source, f"{name}.py", "exec"), namespace)
    return namespace


def test_prefill_ids_turn_a_leading_bos_string_into_the_bos_id():
    prefill_ids = _exec(_RUNTIME_SCRIPT, "runtime_script")["prefill_ids"]
    engine = FakeEngine(bos=2)

    assert prefill_ids(engine, "<bos>hi") == [2, ord("h"), ord("i")]
    # Only a leading one, the way `StringToProcessedInputText` checks.
    assert prefill_ids(engine, "hi<bos>") == [ord(c) for c in "hi<bos>"]


def test_prefill_ids_leave_text_alone_for_a_model_without_a_bos():
    prefill_ids = _exec(_RUNTIME_SCRIPT, "runtime_script")["prefill_ids"]
    assert prefill_ids(FakeEngine(bos=None), "<bos>hi") == [ord(c) for c in "<bos>hi"]


def test_a_first_turn_starts_with_the_bos_the_session_prepends():
    runtime_ids = _exec(_RUNTIME_SCRIPT, "runtime_script")["runtime_ids"]

    # gemma-3-270m: the rendering carries no <bos>; the session adds it.
    assert runtime_ids(FakeEngine(bos=2), "hi") == [2, ord("h"), ord("i")]
    # A rendering that brings its own gets two, as the runtime would give it.
    assert runtime_ids(FakeEngine(bos=2), "<bos>hi") == [2, 2, ord("h"), ord("i")]
    # Qwen3: no BOS at all, nothing added.
    assert runtime_ids(FakeEngine(bos=None), "hi") == [ord("h"), ord("i")]


def _fake_litert_lm(engine: FakeEngine) -> Any:
    module: Any = types.ModuleType("litert_lm")

    class Conversation:
        def __init__(self, **kwargs: Any):
            self.kwargs = kwargs
            self.prefill: int | None = None
            engine.conversations.append(kwargs)

        def __enter__(self) -> Conversation:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def render_message_to_string(self, prompt: str) -> str:
            engine.rendered.append(prompt)
            if prompt in engine.render_raises:
                raise RuntimeError(engine.render_error)
            return "" if prompt in engine.unrenderable else f"[{prompt}]"

        def send_message(self, prompt: str) -> dict:
            engine.sent.append(prompt)
            self.prefill = len(prompt) + 2 + engine.prefill_extra
            if engine.opens_a_channel and self.kwargs.get(
                "filter_channel_content_from_kv_cache", True
            ):
                # What LiteRT-LM 0.20.0 reports after taking the channel text out of its cache.
                self.prefill = 2
            return {"content": []}

        def get_benchmark_info(self) -> Any:
            return types.SimpleNamespace(last_prefill_token_count=self.prefill)

    class Engine:
        def __init__(
            self, model: str, backend: object, enable_benchmark: bool, cache_dir: Any = "unset"
        ):
            module.opened = (model, enable_benchmark)
            module.cache_dir = cache_dir

        def __enter__(self) -> FakeEngine:
            engine.create_conversation = Conversation  # type: ignore[attr-defined]
            return engine

        def __exit__(self, *exc: object) -> None:
            return None

    module.Engine = Engine

    class Tool:
        """The base `create_conversation` requires: it takes `Tool` instances or
        callables, never raw JSON, and asks each for `get_tool_description()`."""

        def get_tool_description(self) -> dict:
            raise NotImplementedError

        def execute(self, param: Any) -> Any:
            raise NotImplementedError

    module.Tool = Tool
    module.Backend = types.SimpleNamespace(CPU=lambda: "cpu")
    module.SamplerConfig = lambda **kwargs: kwargs
    module.ThinkingConfig = lambda enable_thinking: {"enable_thinking": enable_thinking}
    module.LogSeverity = types.SimpleNamespace(ERROR="error")
    module.set_min_log_severity = lambda level: None
    return module


def _run_script(source, tmp_path, monkeypatch, modules, spec) -> list[dict]:
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    out = tmp_path / "rows.json"
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps({**spec, "out": str(out)}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["render.py", str(spec_path)])
    assert _exec(source, "render_script_under_test")["main"]() == 0
    return json.loads(out.read_text(encoding="utf-8"))


def test_the_runtime_script_renders_every_prompt_and_sends_only_the_sample(tmp_path, monkeypatch):
    engine = FakeEngine(bos=2)
    prompts = ["a", "bb", "ccc"]

    written = _run_script(
        _RUNTIME_SCRIPT,
        tmp_path,
        monkeypatch,
        {"litert_lm": _fake_litert_lm(engine)},
        {"model": "m.litertlm", "prompts": prompts, "prefill_sample": 2},
    )

    assert engine.rendered == prompts
    assert engine.sent == ["a", "bb"]
    assert [row["prefill_tokens"] for row in written] == [3, 4, None]
    assert written[1]["rendered"] == "[bb]"
    assert written[1]["ids"] == [2, ord("["), ord("b"), ord("b"), ord("]")]


def test_the_prefill_sample_keeps_channel_text_in_the_cache(tmp_path, monkeypatch):
    """Measured on LiteRT-LM 0.20.0: a model whose reply opens a channel reported the
    re-prefill that takes the channel text out of the cache (2 tokens), not the prompt's."""
    engine = FakeEngine(bos=None, opens_a_channel=True)

    written = _run_script(
        _RUNTIME_SCRIPT,
        tmp_path,
        monkeypatch,
        {"litert_lm": _fake_litert_lm(engine)},
        {"model": "m.litertlm", "prompts": ["abc"], "prefill_sample": 1},
    )

    assert written[0]["prefill_tokens"] == len("abc") + 2
    sent = [c for c in engine.conversations if "filter_channel_content_from_kv_cache" in c]
    assert [c["filter_channel_content_from_kv_cache"] for c in sent] == [False]


def test_a_binding_without_the_channel_argument_is_asked_as_before(tmp_path, monkeypatch):
    engine = FakeEngine(bos=2)
    module = _fake_litert_lm(engine)
    original = module.Engine.__enter__

    def refusing_enter(self):
        made = original(self)
        plain = made.create_conversation

        def create_conversation(**kwargs):
            if "filter_channel_content_from_kv_cache" in kwargs:
                raise TypeError("unexpected keyword argument")
            return plain(**kwargs)

        made.create_conversation = create_conversation
        return made

    module.Engine.__enter__ = refusing_enter

    written = _run_script(
        _RUNTIME_SCRIPT,
        tmp_path,
        monkeypatch,
        {"litert_lm": module},
        {"model": "m.litertlm", "prompts": ["a"], "prefill_sample": 1},
    )

    assert written[0]["prefill_tokens"] == 3
    assert engine.sent == ["a"]


def test_a_prompt_the_template_could_not_render_is_not_sent(tmp_path, monkeypatch):
    """What an old Qwen2.5 bundle does on litert-lm 0.18.0: the rendering comes
    back empty and the send raises. The script keeps the empty rendering for
    the comparison and does not send the prompt."""
    engine = FakeEngine(bos=2)
    engine.unrenderable = {"bb"}
    module = _fake_litert_lm(engine)
    written = _run_script(
        _RUNTIME_SCRIPT,
        tmp_path,
        monkeypatch,
        {"litert_lm": module},
        {"model": "m.litertlm", "prompts": ["a", "bb", "ccc"], "prefill_sample": 3},
    )

    assert engine.sent == ["a", "ccc"]
    assert written[1]["rendered"] == "" and written[1]["prefill_skipped"] is True
    assert "prefill_skipped" not in written[0]


def test_a_render_exception_is_one_unrendered_row_and_later_rows_continue(tmp_path, monkeypatch):
    """LiteRT-LM 0.19 raises for the failure for which 0.18 returned an empty string."""
    engine = FakeEngine(bos=2)
    engine.render_raises = {"bb"}

    written = _run_script(
        _RUNTIME_SCRIPT,
        tmp_path,
        monkeypatch,
        {"litert_lm": _fake_litert_lm(engine)},
        {"model": "m.litertlm", "prompts": ["a", "bb", "ccc"], "prefill_sample": 3},
    )

    assert engine.rendered == ["a", "bb", "ccc"]
    assert engine.sent == ["a", "ccc"]
    assert written[1]["rendered"] == "" and written[1]["prefill_skipped"] is True
    error = engine.render_error
    assert written[1]["render_error"] == error
    assert written[2]["rendered"] == "[ccc]"

    runtime = [dict(row) for row in written]
    for row in runtime:
        if row["prefill_tokens"] is not None:
            row["prefill_tokens"] = len(row["ids"])
    reference = [dict(row) for row in runtime]
    reference[1] = {"index": 1, "ids": [2, 92], "rendered": "reference"}
    comparison = compare_renderings(["a", "bb", "ccc"], runtime, reference, prefill_sent=2)
    assert comparison.mismatches[0].render_error == error
    assert error in comparison.check().detail
    assert comparison.as_dict()["first_mismatches"][0]["render_error"] == error


TOOLS = [{"type": "function", "function": {"name": "open_app", "description": "d"}}]


def test_the_runtime_script_declares_the_tools_it_was_given(tmp_path, monkeypatch):
    """The runtime renders the declaration turn itself, from the tools it is
    handed. Nothing else in this check would notice their absence: the ids would
    simply agree on a prompt neither side carries declarations in.
    """
    engine = FakeEngine(bos=2)

    _run_script(
        _RUNTIME_SCRIPT,
        tmp_path,
        monkeypatch,
        {"litert_lm": _fake_litert_lm(engine)},
        {"model": "m.litertlm", "prompts": ["hi"], "prefill_sample": 1, "tools": TOOLS},
    )

    assert engine.conversations, "no conversation was created at all"
    for call in engine.conversations:
        assert [t.get_tool_description() for t in call["tools"]] == TOOLS
        # The prefill sample sends a message for real; executing a declared tool
        # to measure a prompt is not something a check may do.
        assert call["automatic_tool_calling"] is False


def test_without_declarations_the_conversation_is_the_one_it_always_made(tmp_path, monkeypatch):
    """The no-declarations path must not acquire arguments. A runtime whose
    Python API has no `Tool` at all -- an older one, or a fake in a suite that
    never needed it -- still has to render."""
    engine = FakeEngine(bos=2)

    _run_script(
        _RUNTIME_SCRIPT,
        tmp_path,
        monkeypatch,
        {"litert_lm": _fake_litert_lm(engine)},
        {"model": "m.litertlm", "prompts": ["hi"], "prefill_sample": 1},
    )

    assert engine.conversations
    for call in engine.conversations:
        assert "tools" not in call
        assert "automatic_tool_calling" not in call


def test_both_sides_are_asked_about_the_same_declarations(monkeypatch, tmp_path):
    """The check compares what two renderers produce. Asking them different
    questions would compare two different prompts and report the difference as a
    rendering fault."""
    seen: list[tuple[str, dict]] = []

    def run(self, args, timeout=3600, **kwargs):
        spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
        seen.append((self.name, spec))
        Path(spec["out"]).write_text(json.dumps(rows([[1, 2]])), encoding="utf-8")
        return subprocess.CompletedProcess(args, 0, "", "")

    probe = _probe(monkeypatch, tmp_path, run)
    probe.declarations = TOOLS

    probe.observe(["hi"])

    assert [name for name, _ in seen] == [envs.RUNTIME.name, envs.TRAIN.name]
    assert seen[0][1]["tools"] == TOOLS
    assert seen[1][1]["tools"] == TOOLS


def test_the_runtime_engine_writes_no_file_cache(monkeypatch, tmp_path):
    """Not beside --model: LiteRT-LM's default CPU cache is an XNNPACK file next to the model
    (audit 2)."""
    seen: list[tuple[str, dict]] = []

    def run(self, args, timeout=3600, **kwargs):
        spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
        seen.append((self.name, spec))
        Path(spec["out"]).write_text(json.dumps(rows([[1, 2]])), encoding="utf-8")
        return subprocess.CompletedProcess(args, 0, "", "")

    probe = _probe(monkeypatch, tmp_path, run)
    probe.observe(["hi"])

    name, spec = seen[0]
    assert name == envs.RUNTIME.name and spec["cache_dir"] == ":nocache"
    # Inside a verify run, that run's own cache folder (`evaluate.cpu_engine_cache`).
    from litetune.evaluate import cpu_engine_cache

    monkeypatch.setenv("LITETUNE_CACHE_DIR", str(tmp_path / "litetune-cache"))
    with cpu_engine_cache() as folder:
        probe.observe(["hi"])
    assert seen[-2][1]["cache_dir"] == str(folder)

    engine = FakeEngine(bos=2)
    fake = _fake_litert_lm(engine)
    _run_script(
        _RUNTIME_SCRIPT,
        tmp_path,
        monkeypatch,
        {"litert_lm": fake},
        {"model": "m.litertlm", "prompts": ["hi"], "prefill_sample": 0, "cache_dir": "/c"},
    )
    assert fake.cache_dir == "/c"


@pytest.mark.parametrize(
    "sample, sent",
    [(0, []), (2, ["a", "bb"]), (-1, ["a", "bb"]), (100, ["a", "bb", "ccc"])],
)
def test_the_script_sends_what_the_probe_counts_for_every_sample(
    sample, sent, tmp_path, monkeypatch
):
    """`RenderingProbe.observe` records `len(prompts[: prefill_sample])` as the
    number sent, and never sees the script's own `rows[: prefill_sample]`. The
    two are the same expression over the same length only as long as this holds
    for every value the public field can take -- a zero, a negative, and a
    sample larger than the split."""
    engine = FakeEngine(bos=2)
    prompts = ["a", "bb", "ccc"]

    _run_script(
        _RUNTIME_SCRIPT,
        tmp_path,
        monkeypatch,
        {"litert_lm": _fake_litert_lm(engine)},
        {"model": "m.litertlm", "prompts": prompts, "prefill_sample": sample},
    )

    assert engine.sent == sent
    assert len(engine.sent) == len(prompts[:sample])


# ---------------------------------------------------------------------------
# The reference's script, against a fake `transformers`
# ---------------------------------------------------------------------------


def _fake_transformers() -> Any:
    class Tokenizer:
        bos_token_id = 2

        def __call__(self, text: str, add_special_tokens: bool = True) -> dict:
            ids = [2 if word == "<bos>" else 10 + n for n, word in enumerate(text.split())]
            return {"input_ids": [2, *ids] if add_special_tokens else ids}

        def apply_chat_template(
            self,
            messages,
            tokenize=False,
            add_generation_prompt=False,
            tools=None,
            enable_thinking=None,
        ):
            # Without tools this renders exactly what it rendered before they
            # were an input, word for word, so the test below still pins the
            # same ids.
            declarations = "".join(f"decl:{t['function']['name']} " for t in (tools or []))
            said = "" if enable_thinking is None else f" thinking={enable_thinking}"
            return "<bos> " + declarations + "user " + messages[0]["content"] + " model" + said

    module: Any = types.ModuleType("transformers")
    module.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda model: Tokenizer())
    return module


def test_the_reference_script_gives_the_ids_the_reference_generates_from(tmp_path, monkeypatch):
    written = _run_script(
        _REFERENCE_SCRIPT,
        tmp_path,
        monkeypatch,
        {"transformers": _fake_transformers()},
        {"model": "org/reference", "prompts": ["hi"]},
    )

    # One BOS: the template's. The same ids the generation script is given --
    # `test_evaluate.py` pins that side with the same tokenizer shape.
    assert written == [{"index": 0, "rendered": "<bos> user hi model", "ids": [2, 11, 12, 13]}]


def test_the_reference_script_renders_the_declarations_the_spec_carries(tmp_path, monkeypatch):
    """The spec is how the declarations reach this side, and the shared source
    renders them here exactly as it does in training.

    Without this, a script that stopped passing them would leave both sides
    agreeing on a prompt no serving caller sends, and every other test in this
    suite would stay green: the others render `render_prompt` directly or supply
    no tools at all.
    """
    written = _run_script(
        _REFERENCE_SCRIPT,
        tmp_path,
        monkeypatch,
        {"transformers": _fake_transformers()},
        {
            "model": "org/reference",
            "prompts": ["hi"],
            "tools": [{"type": "function", "function": {"name": "open_app", "description": "d"}}],
        },
    )

    assert "decl:open_app" in written[0]["rendered"]
    # The declaration is part of what the model is measured on, not a label
    # beside it: one more rendered word is one more id.
    assert written[0]["ids"] == [2, 11, 12, 13, 14]


def _picture_transformers() -> Any:
    """A tokenizer whose template writes a picture's part as `<a><img><b>`, then the text."""

    class Tokenizer:
        def __call__(self, text, add_special_tokens=True):
            return {"input_ids": [len(word) for word in text.split()]}

        def apply_chat_template(
            self, messages, chat_template=None, tokenize=False, add_generation_prompt=False
        ):
            assert chat_template == "bundle"
            return "User: <a><img><b> " + messages[0]["content"][1]["text"] + " Assistant:"

    module: Any = types.ModuleType("transformers")
    module.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda model: Tokenizer())
    return module


def test_the_reference_script_writes_the_image_part_the_folder_writes(tmp_path, monkeypatch):
    """A folder in litetune's own layout writes a picture's part otherwise than the bundle
    template `tune` trained with, and the spec's `image_form` is how the reference side
    gives the ids that folder gives."""
    written = _run_script(
        _REFERENCE_SCRIPT,
        tmp_path,
        monkeypatch,
        {"transformers": _picture_transformers()},
        {
            "model": "org/reference",
            "prompts": ["q"],
            "template": "bundle",
            "image_form": ["<a><img><b>", "<b> <img>"],
        },
    )
    assert written[0]["rendered"] == "User: <b> <img> q Assistant:"
    assert written[0]["ids"] == [5, 3, 5, 1, 10]


def test_the_reference_script_leaves_the_image_part_alone_without_a_form(tmp_path, monkeypatch):
    written = _run_script(
        _REFERENCE_SCRIPT,
        tmp_path,
        monkeypatch,
        {"transformers": _picture_transformers()},
        {"model": "org/reference", "prompts": ["q"], "template": "bundle"},
    )
    assert written[0]["rendered"] == "User: <a><img><b> q Assistant:"


@pytest.mark.parametrize("part", ["<missing>", "><"])
def test_the_reference_script_refuses_a_form_whose_part_is_not_written_once(
    tmp_path, monkeypatch, part
):
    """A part the template does not write, or writes more than once, would leave a
    rendering that compares equal by accident or replaces text that is not the picture."""
    with pytest.raises(ValueError, match="wrote the image part [02] times"):
        _run_script(
            _REFERENCE_SCRIPT,
            tmp_path,
            monkeypatch,
            {"transformers": _picture_transformers()},
            {
                "model": "org/reference",
                "prompts": ["q"],
                "template": "bundle",
                "image_form": [part, "x"],
            },
        )


# ---------------------------------------------------------------------------
# The probe, against a fake environment
# ---------------------------------------------------------------------------


def _probe(monkeypatch, tmp_path, run) -> RenderingProbe:
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))
    monkeypatch.setattr(envs.StageEnv, "run", run)
    return RenderingProbe(model=tmp_path / "m.litertlm", reference="org/ref", auto_provision=False)


def test_the_probe_runs_one_script_per_environment_and_compares(monkeypatch, tmp_path):
    seen: list[tuple[str, dict]] = []

    def run(self, args, timeout=3600, **kwargs):
        spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
        seen.append((self.name, spec))
        written = rows([[1, 2]], prefill=[2] if "prefill_sample" in spec else None)
        Path(spec["out"]).write_text(json.dumps(written), encoding="utf-8")
        return subprocess.CompletedProcess(args, 0, "", "")

    comparison = _probe(monkeypatch, tmp_path, run).observe(["hi"])

    assert comparison.agrees
    assert [name for name, _ in seen] == [envs.RUNTIME.name, envs.TRAIN.name]
    assert seen[0][1]["prefill_sample"] == 8
    assert seen[1][1]["model"] == "org/ref"


def test_a_skipped_prompt_is_not_counted_as_sent(monkeypatch, tmp_path):
    def run(self, args, timeout=3600, **kwargs):
        spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
        if "prefill_sample" in spec:
            written = [
                {"index": 0, "ids": [2, 5], "rendered": "[hi]", "prefill_tokens": 2},
                {
                    "index": 1,
                    "ids": [2],
                    "rendered": "",
                    "prefill_tokens": None,
                    "prefill_skipped": True,
                },
            ]
        else:
            written = rows([[2, 5], [2, 6]], rendered="<s>hi")
        Path(spec["out"]).write_text(json.dumps(written), encoding="utf-8")
        return subprocess.CompletedProcess(args, 0, "", "")

    comparison = _probe(monkeypatch, tmp_path, run).observe(["hi", "there"])

    assert comparison.prefill_sent == 1
    assert comparison.prefill_skipped == 1
    assert [m.kind for m in comparison.mismatches] == ["unrendered"]


def test_a_sample_that_could_not_be_sent_is_not_called_unasked():
    """Both renderings empty agree, and the whole prefill sample was skipped:
    the pass must not say no prefill count was asked for."""
    comparison = compare_renderings(
        PROMPTS[:1],
        [{"index": 0, "ids": [2], "rendered": "", "prefill_tokens": None, "prefill_skipped": True}],
        [{"index": 0, "ids": [2], "rendered": "", "prefill_tokens": None}],
        prefill_sent=0,
    )
    check = comparison.check()
    assert check.outcome.value == "could_not_check"
    assert "no prefill count asked for" not in check.detail
    assert "none of the 1 prompts sampled for a prefill count was sent" in check.detail


def test_a_script_that_fails_says_where_and_why(monkeypatch, tmp_path):
    def run(self, args, timeout=3600, **kwargs):
        return subprocess.CompletedProcess(
            args, 1, "", "AttributeError: no render_message_to_string"
        )

    with pytest.raises(RenderingProbeError, match="exited 1: AttributeError"):
        _probe(monkeypatch, tmp_path, run).observe(["hi"])


def test_a_script_that_exits_non_zero_after_writing_is_not_believed(monkeypatch, tmp_path):
    def run(self, args, timeout=3600, **kwargs):
        spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
        Path(spec["out"]).write_text(json.dumps(rows([[1]])), encoding="utf-8")
        return subprocess.CompletedProcess(args, 3, "", "died on the way out")

    with pytest.raises(RenderingProbeError, match="exited 3"):
        _probe(monkeypatch, tmp_path, run).observe(["hi"])


def test_a_script_that_hangs_is_reported_not_waited_on(monkeypatch, tmp_path):
    def run(self, args, timeout=3600, **kwargs):
        raise subprocess.TimeoutExpired(args, timeout)

    with pytest.raises(RenderingProbeError, match="no result after"):
        _probe(monkeypatch, tmp_path, run).observe(["hi"])


# ---------------------------------------------------------------------------
# verify
# ---------------------------------------------------------------------------


class FakeObserver:
    def __init__(self, runtime_ids=None, prefill=None, raises: Exception | None = None):
        self.runtime_ids = runtime_ids
        self.prefill = prefill
        self.raises = raises
        self.calls: list[list[str]] = []

    def observe(self, prompts, events=None) -> RenderingComparison:
        self.calls.append(list(prompts))
        if self.raises is not None:
            raise self.raises
        reference = [[i, 100] for i in range(len(prompts))]
        runtime = self.runtime_ids(reference) if self.runtime_ids else reference
        prefill = [None] * len(prompts)
        if self.prefill is not None:
            prefill[0] = self.prefill
        # This observer sends exactly the prompt it answers for, and none when
        # it answers for none. Saying so is the point of the argument.
        return compare_renderings(
            prompts,
            rows(runtime, prefill=prefill),
            rows(reference),
            prefill_sent=1 if self.prefill is not None else 0,
        )


def _verify(write_split, observer, prompt_mode=PromptMode.RUNTIME_RENDERED):
    labelled = labelled_rows(8)
    return run_verify(
        VerifyRequest(
            model=Path("m.litertlm"),
            reference="org/reference",
            data=write_split(labelled),
            prompt_mode=prompt_mode,
        ),
        backends=BackendPair(
            candidate=FakeBackend(texts=correct_texts(labelled), prompt_mode=prompt_mode),
            reference=FakeBackend(
                model="org/reference", texts=correct_texts(labelled), prompt_mode=prompt_mode
            ),
            rendering=observer,
        ),
    )


def _rendering_check(result):
    return next(c for c in result.manifest["checks"] if c["name"] == RENDERING_CHECK)


def test_agreeing_renderings_are_recorded_and_the_measurement_goes_on(write_split):
    observer = FakeObserver(prefill=2)
    result = _verify(write_split, observer)

    assert result.status is Status.PASSED
    assert len(observer.calls[0]) == 8
    assert _rendering_check(result)["outcome"] == "passed"
    record = result.manifest["harness"]["rendering_check"]
    assert record["applied"] is True
    assert record["prompts_compared"] == 8
    assert record["prefill_sampled"] == [{"index": 0, "prefill_tokens": 2, "reference_tokens": 2}]


def test_differing_ids_end_the_run_before_anything_is_generated(write_split):
    def extra_bos(reference):
        return [[2, *ids] for ids in reference]

    result = _verify(write_split, FakeObserver(runtime_ids=extra_bos))

    assert result.status is Status.FAILED_HARNESS
    assert result.exit_code == 4
    check = _rendering_check(result)
    assert check["outcome"] == "failed"
    assert "8 of 8 prompts differ" in check["detail"]
    assert "position 0" in check["detail"]
    assert "candidate" not in result.manifest["measurements"]
    assert result.manifest["attribution"] == {}


def test_a_differing_prefill_count_ends_the_run_too(write_split):
    result = _verify(write_split, FakeObserver(prefill=3))

    assert result.status is Status.FAILED_HARNESS
    assert "prefilled 3 tokens" in _rendering_check(result)["detail"]
    assert "candidate" not in result.manifest["measurements"]


def test_a_check_that_could_not_run_is_not_a_pass(write_split):
    result = _verify(write_split, FakeObserver(raises=RenderingProbeError("runtime died")))

    assert result.status is Status.FAILED_HARNESS
    assert _rendering_check(result)["outcome"] == "could_not_check"
    assert "candidate" not in result.manifest["measurements"]


def test_a_prerendered_measurement_does_not_run_the_check(write_split):
    observer = FakeObserver(runtime_ids=lambda reference: [[] for _ in reference])
    result = _verify(write_split, observer, prompt_mode=PromptMode.PRERENDERED)

    assert result.status is Status.PASSED
    assert observer.calls == []
    record = result.manifest["harness"]["rendering_check"]
    assert record["applied"] is False
    assert record["reason"].startswith("prerendered")


def test_backends_without_an_observer_say_the_check_was_not_run(write_split):
    result = _verify(write_split, None)

    record = result.manifest["harness"]["rendering_check"]
    assert record["applied"] is False
    assert any("without a rendering observer" in text for text in result.manifest["limitations"])


def test_the_real_backends_carry_the_real_probe(tmp_path):
    pair = build_backends(
        VerifyRequest(
            model=tmp_path / "m.litertlm",
            reference="org/reference",
            data=tmp_path / "d.jsonl",
            prompt_mode=PromptMode.RUNTIME_RENDERED,
        )
    )
    assert isinstance(pair.rendering, RenderingProbe)
    assert pair.rendering.model == tmp_path / "m.litertlm"
    assert pair.rendering.reference == "org/reference"


def test_a_run_that_reported_no_prefill_count_is_not_a_pass():
    """Equal ids are half the check; the prefill count is the half that catches
    tokens added outside the rendered text, which is how the session BOS was
    found. If the runtime returned no count for any prompt it was sent, that
    half did not run and the check must not vouch for it."""
    comparison = compare_renderings(
        PROMPTS,
        rows([[1, 2, 3], [4, 5, 6]]),
        rows([[1, 2, 3], [4, 5, 6]]),
        prefill_sent=2,
    )

    assert comparison.agrees
    check = comparison.check()
    assert check.outcome.value == "could_not_check"
    assert "no prefill count" in check.detail
    assert check.observed["prompts_compared"] == 2


def _answers_every_prompt_without_a_prefill_count(self, args, timeout=3600, **kwargs):
    """A runtime that renders every prompt and reports no prefill count at all."""
    spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
    written = rows([[1, 2, 3] for _ in spec["prompts"]])
    Path(spec["out"]).write_text(json.dumps(written), encoding="utf-8")
    return subprocess.CompletedProcess(args, 0, "", "")


def test_the_count_in_the_message_is_the_prompts_the_runtime_was_sent(monkeypatch, tmp_path):
    """The runtime script prefills `rows[: prefill_sample]`, so a split shorter
    than the sample sends fewer prompts than the sample names. Reporting the
    sample instead would put a number of sends that never happened into the
    message and into the manifest -- the defect this check exists to catch,
    committed by the check itself."""
    comparison = _probe(
        monkeypatch, tmp_path, _answers_every_prompt_without_a_prefill_count
    ).observe(["hi"])

    assert comparison.prefill_sent == 1
    check = comparison.check()
    assert check.outcome.value == "could_not_check"
    assert "any of the 1 prompts it was sent" in check.detail
    assert check.observed["prefill_sent"] == 1


def test_asking_for_no_prefill_sample_is_not_a_failed_check(monkeypatch, tmp_path):
    """Zero is a caller's choice, not a runtime that went quiet.

    `RenderingProbe.prefill_sample` is public and slicing by 0 sends nothing,
    so treating that as an unanswered comparison would fail a run whose ids
    agree over every prompt.
    """
    probe = _probe(monkeypatch, tmp_path, _answers_every_prompt_without_a_prefill_count)
    probe.prefill_sample = 0

    check = probe.observe(PROMPTS).check()

    assert check.outcome.value == "passed"
    assert check.observed["prefill_sent"] == 0


def test_a_negative_prefill_sample_reports_what_the_slice_sent(monkeypatch, tmp_path):
    """`prefill_sample` is public and unvalidated, and `rows[:-1]` sends every
    prompt but the last. Following the slice rather than the number keeps the
    recorded count from going negative or naming sends that did not happen."""
    probe = _probe(monkeypatch, tmp_path, _answers_every_prompt_without_a_prefill_count)
    probe.prefill_sample = -1

    comparison = probe.observe(PROMPTS)

    assert comparison.prefill_sent == 1
    # The message is where a wrong number would be read, so pin it there too.
    check = comparison.check()
    assert check.outcome.value == "could_not_check"
    assert "any of the 1 prompts it was sent" in check.detail


def test_the_comparison_will_not_guess_what_the_runtime_was_sent():
    """`prefill_sent` has no default, and that is a contract rather than a style.

    A default of zero lets a caller that never established the number record
    "none were sent" in the manifest, and zero also switches off the guard at
    the top of `check()` -- so an observer whose runtime answered nothing would
    read as passed, which is the one thing that guard exists to prevent. Nothing
    else in the suite fails if the default comes back, because every call site
    passes the argument; this test is what holds the signature.
    """
    with pytest.raises(TypeError, match="prefill_sent"):
        compare_renderings(PROMPTS, rows([[1], [2]]), rows([[1], [2]]))


def test_a_partly_answered_sample_does_not_call_the_answers_the_sends():
    """Eight prompts sent, three answered: the passing message must not put the
    word "sent" on the number that answered.

    The five that were sent and said nothing are the half of the check that
    catches tokens added outside the rendered text, and a reader comparing the
    detail against `prefill_sent` in the same record would otherwise get two
    different answers to how many the runtime got.
    """
    prompts = [f"prompt {i}" for i in range(10)]
    ids = [[1, 2, 3] for _ in prompts]
    answered = [3, 3, 3] + [None] * 7

    comparison = compare_renderings(prompts, rows(ids, prefill=answered), rows(ids), prefill_sent=8)

    check = comparison.check()
    assert check.outcome.value == "passed"
    assert "on 3 of the 8 prompts it was sent" in check.detail
    assert check.observed["prefill_sent"] == 8
    assert len(check.observed["prefill_sampled"]) == 3


# ---------------------------------------------------------------------------
# The runtime script's CPU threads on a CPU with SME2
# ---------------------------------------------------------------------------


def _counting_cpu(module: Any) -> list[dict]:
    """Make the fake's `Backend.CPU` record the keyword arguments of each call."""
    calls: list[dict] = []

    def cpu(**kwargs: Any) -> str:
        calls.append(kwargs)
        return "cpu"

    module.Backend = types.SimpleNamespace(CPU=cpu)
    return calls


@pytest.mark.parametrize(
    ("given", "passed"), [({"thread_count": 1}, {"thread_count": 1}), ({}, {})]
)
def test_the_runtime_script_passes_a_thread_count_only_when_given(
    tmp_path, monkeypatch, given, passed
):
    module = _fake_litert_lm(FakeEngine(bos=2))
    calls = _counting_cpu(module)
    _run_script(
        _RUNTIME_SCRIPT,
        tmp_path,
        monkeypatch,
        {"litert_lm": module},
        {"model": "m.litertlm", "prompts": ["a"], "prefill_sample": 1, **given},
    )
    assert calls == [passed]


def _answering_run(seen: list[dict]):
    def run(self, args, timeout=3600, **kwargs):
        spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
        seen.append(spec)
        written = rows([[1, 2]], prefill=[2] if "prefill_sample" in spec else None)
        Path(spec["out"]).write_text(json.dumps(written), encoding="utf-8")
        return subprocess.CompletedProcess(args, 0, "", "")

    return run


def test_on_a_cpu_with_sme2_the_probe_asks_for_one_thread_and_records_it(
    monkeypatch, tmp_path, sme2_host
):
    seen: list[dict] = []
    comparison = _probe(monkeypatch, tmp_path, _answering_run(seen)).observe(["hi"])

    assert seen[0]["thread_count"] == 1
    assert "thread_count" not in seen[1], "the reference's script runs no LiteRT-LM"
    record = comparison.as_dict()["runtime_cpu_threads"]
    assert record["threads"] == 1 and record["requested"] is None
    assert "this CPU has SME2" in record["reason"]


def test_off_such_a_cpu_the_probe_leaves_the_runtime_its_default(monkeypatch, tmp_path):
    seen: list[dict] = []
    comparison = _probe(monkeypatch, tmp_path, _answering_run(seen)).observe(["hi"])

    assert seen[0]["thread_count"] is None
    assert comparison.as_dict()["runtime_cpu_threads"] == {
        "threads": None,
        "requested": None,
        "reason": None,
    }


def test_verify_says_the_rendering_check_ran_on_one_thread(write_split, sme2_host):
    import dataclasses

    from litetune import devices

    class OneThread(FakeObserver):
        def observe(self, prompts, events=None) -> RenderingComparison:
            compared = super().observe(prompts, events)
            return dataclasses.replace(compared, cpu_threads=devices.runtime_cpu_threads(None))

    result = _verify(write_split, OneThread(prefill=2))

    said = [t for t in result.manifest["limitations"] if t.startswith("the rendering check ")]
    assert len(said) == 1
    assert said[0].startswith(
        "the rendering check ran LiteRT-LM on the CPU on one thread (no count asked for"
    )
    assert "generated text" not in said[0]


def test_verify_says_nothing_of_threads_for_a_rendering_check_that_kept_them(write_split):
    from litetune import devices

    class Default(FakeObserver):
        def observe(self, prompts, events=None) -> RenderingComparison:
            import dataclasses

            compared = super().observe(prompts, events)
            return dataclasses.replace(compared, cpu_threads=devices.runtime_cpu_threads(None))

    result = _verify(write_split, Default(prefill=2))
    assert not any("one thread" in t for t in result.manifest["limitations"])


def test_a_render_failure_that_is_not_the_template_ends_the_script(tmp_path, monkeypatch):
    """Only a template that would not apply is a row's mismatch; any other failed
    status is the harness's, not the bundle's."""
    engine = FakeEngine(bos=2)
    engine.render_raises = {"bb"}
    engine.render_error = (
        "litert_lm_conversation_render_message_to_string failed with status "
        "INVALID_ARGUMENT (3): Message must be a JSON object."
    )
    with pytest.raises(RuntimeError, match="INVALID_ARGUMENT"):
        _run_script(
            _RUNTIME_SCRIPT,
            tmp_path,
            monkeypatch,
            {"litert_lm": _fake_litert_lm(engine)},
            {"model": "m.litertlm", "prompts": ["a", "bb", "ccc"], "prefill_sample": 3},
        )
    assert engine.rendered == ["a", "bb"]


def test_a_render_error_is_a_mismatch_even_where_the_reference_renders_nothing():
    """The runtime raised: that row was not rendered, whatever the reference made of it."""
    ours = rows([[2], [2]], rendered="")
    ours[1]["render_error"] = "INTERNAL (13): Failed to apply template: undefined value"
    theirs = rows([[2], [2]], rendered="")
    comparison = compare_renderings(PROMPTS, ours, theirs, prefill_sent=0)

    assert not comparison.agrees
    [mismatch] = comparison.mismatches
    assert mismatch.kind == "unrendered" and mismatch.render_error == ours[1]["render_error"]


def test_an_empty_rendering_without_an_error_is_described_as_only_that():
    ours = rows([[2], [2]], rendered="")
    theirs = rows([[2, 7], [2, 8]])
    comparison = compare_renderings(PROMPTS, ours, theirs, prefill_sent=0)

    described = comparison.mismatches[0].describe()
    assert described == "prompt 0: the runtime's rendering is empty and it reported no error"


@pytest.mark.parametrize("thinking", [False, None])
def test_both_scripts_are_handed_the_rules_thinking(monkeypatch, tmp_path, thinking):
    """`ModelRules.enable_thinking`: both sides render with it, or neither is handed it."""
    seen: list[dict] = []

    def run(self, args, timeout=3600, **kwargs):
        spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
        seen.append(spec)
        written = rows([[1, 2]], prefill=[2] if "prefill_sample" in spec else None)
        Path(spec["out"]).write_text(json.dumps(written), encoding="utf-8")
        return subprocess.CompletedProcess(args, 0, "", "")

    probe = _probe(monkeypatch, tmp_path, run)
    probe.enable_thinking = thinking
    probe.observe(["hi"])

    if thinking is None:
        assert all("enable_thinking" not in spec for spec in seen)
    else:
        assert [spec["enable_thinking"] for spec in seen] == [False, False]


@pytest.mark.parametrize("thinking", [False, None])
def test_the_reference_script_renders_with_the_setting_it_is_handed(
    tmp_path, monkeypatch, thinking
):
    """The rendering check's reference side hands the template `enable_thinking` as training
    did, or nothing where it was handed none."""
    extra = {} if thinking is None else {"enable_thinking": thinking}
    written = _run_script(
        _REFERENCE_SCRIPT,
        tmp_path,
        monkeypatch,
        {"transformers": _fake_transformers()},
        {"model": "org/reference", "prompts": ["hi"], **extra},
    )
    said = "" if thinking is None else f" thinking={thinking}"
    assert written[0]["rendered"] == "<bos> user hi model" + said


@pytest.mark.parametrize("thinking", [False, None])
def test_the_runtime_script_asks_every_conversation_for_the_setting(
    tmp_path, monkeypatch, thinking
):
    """The rendering check's runtime side asks the conversation what the candidate asks."""
    engine = FakeEngine(bos=2)
    extra = {} if thinking is None else {"enable_thinking": thinking}
    _run_script(
        _RUNTIME_SCRIPT,
        tmp_path,
        monkeypatch,
        {"litert_lm": _fake_litert_lm(engine)},
        {"model": "m.litertlm", "prompts": ["a"], "prefill_sample": 1, **extra},
    )
    assert engine.conversations
    for kwargs in engine.conversations:
        expected = None if thinking is None else {"enable_thinking": thinking}
        assert kwargs.get("thinking_config") == expected
