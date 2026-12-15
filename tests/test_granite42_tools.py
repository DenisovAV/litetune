"""Granite 4.2 on the runtime's tool path, with thinking off.

The facts these hold, and where they were read:

- ibm-granite/granite-4.2-3b's own chat template
  (`fixtures/granite-4.2-3b-4e9c275.chat_template.jinja`) and LiteRT-LM's
  (`fixtures/litert-lm-03c9acd-granite4_2.chat_template.jinja`, packaged as
  `models.GRANITE42_CANONICAL_TEMPLATE`) open a think block in the generation prompt
  unless `enable_thinking` is false, when both write `<think></think>`. litetune
  trains and measures with it false (`ModelRules.enable_thinking`).
- LiteRT-LM's Granite 4.2 metadata carries Qwen 3.5's tool_call_config field for field,
  so the runtime reads a call as Qwen 3.5's (tests/test_qwen35_tools.py holds the
  reader, the writer and the repack).

Training renders with the first through Jinja2, as transformers does; the runtime
renders the bundle's with MiniJinja (`minijinja_runtime`).
"""

from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest
from minijinja_runtime import minijinja_render
from test_lfm_tools import _transformers
from test_qwen35_tools import ACCEPTED_SHAPES, TIMER, _turn
from test_tune import train_data, trainer  # noqa: F401 - fixtures

from litetune import models
from litetune.declarations import DeclarationsError, read_declarations
from litetune.evaluate import RUNTIME_ENGINE_SOURCE, HuggingFaceBackend, LiteRtLmBackend
from litetune.export import ExportRequest
from litetune.metrics import (
    GRANITE42_CALLS,
    QWEN35_CALLS,
    ToolCall,
    runtime_calls,
    tool_call_config_bytes,
    tool_call_config_fields,
)
from litetune.prepare import render_call
from litetune.prompt_mode import RENDERING_SOURCE, PromptMode
from litetune.toolpath import ToolPathBackend
from litetune.tune import CALL_PROBE_NAME, TuneRequest, run_tune

FIXTURES = Path(__file__).parent / "fixtures"
GRANITE42 = "ibm-granite/granite-4.2-3b"
OWN = FIXTURES / "granite-4.2-3b-4e9c275.chat_template.jinja"
UPSTREAM = FIXTURES / "litert-lm-03c9acd-granite4_2.chat_template.jinja"


def _declared(tools: list, tmp_path: Path) -> list:
    path = tmp_path / "tools.json"
    path.write_text(json.dumps(tools), encoding="utf-8")
    return read_declarations(path, "granite42")[0]


def _bundle_template() -> str:
    return models.canonical_template_text(models.GRANITE42_CANONICAL_TEMPLATE)


def _trained(messages: list, tools: list | None, add_generation_prompt: bool) -> str:
    hf = []
    for message in messages:
        if message["role"] == "tool":
            hf.append({"role": "tool", "content": json.dumps(message["json"], ensure_ascii=False)})
        else:
            hf.append(message)
    return _transformers(
        OWN.read_text(encoding="utf-8"),
        hf,
        tools=tools,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=False,
    )


def _served(messages: list, tools: list | None, add_generation_prompt: bool) -> str:
    runtime = []
    for message in messages:
        if message["role"] == "tool":
            runtime.append(
                {
                    "role": "tool",
                    "content": [
                        {"type": "tool_response", "name": "f", "response": message["json"]}
                    ],
                }
            )
            continue
        parts = [{"type": "text", "text": message["content"]}] if message.get("content") else []
        runtime.append({**{k: v for k, v in message.items() if k != "content"}, "content": parts})
    return minijinja_render(
        _bundle_template(),
        runtime,
        add_generation_prompt=add_generation_prompt,
        tools=tools,
        enable_thinking=False,
    )


# -- the templates ------------------------------------------------------------------


def test_the_fixtures_and_the_package_are_the_files_they_name():
    upstream = UPSTREAM.read_bytes()
    blob = hashlib.sha1(b"blob %d\0" % len(upstream) + upstream).hexdigest()
    assert blob == "f3751164d83a81b08e690c7d93202b1865ff29da"
    header, found, body = _bundle_template().partition(models.CANONICAL_HEADER_END)
    assert found and body.encode("utf-8") == upstream
    for fact in ("03c9acd68df04111d6a93166ff58713faa897757", blob, "Apache-2.0"):
        assert fact in header
    digest = hashlib.sha256(OWN.read_bytes()).hexdigest()
    assert list(models.CANONICAL_UPSTREAM[models.GRANITE42_CANONICAL_TEMPLATE]) == [digest]


@pytest.mark.parametrize("name", sorted(ACCEPTED_SHAPES))
def test_a_prompt_with_declarations_renders_as_training_rendered_it(name, tmp_path):
    tools = _declared(ACCEPTED_SHAPES[name], tmp_path)
    messages = [{"role": "user", "content": "Turn the flashlight on."}]

    served = _served(messages, tools, add_generation_prompt=True)

    assert served == _trained(messages, tools, add_generation_prompt=True)
    assert served.startswith("<|im_start|>system\n# Tools\n\nYou have access to the following")
    assert served.endswith(
        "<|im_start|>user\nTurn the flashlight on.<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>"
    )


@pytest.mark.parametrize("thinking", [None, True])
def test_both_templates_think_unless_asked_not_to(thinking):
    """Why the rule asks: left to themselves, both open a think block."""
    context = {} if thinking is None else {"enable_thinking": thinking}
    messages = [{"role": "user", "content": "hi"}]

    own = _transformers(
        OWN.read_text(encoding="utf-8"), messages, add_generation_prompt=True, **context
    )
    served = minijinja_render(
        _bundle_template(),
        [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        **context,
    )

    assert own == served
    assert own.endswith("<|im_start|>assistant\n<think>\n")


def test_the_rule_trains_and_serves_with_thinking_off():
    rules = models.identify(GRANITE42)

    assert rules.enable_thinking is False
    assert "enable_thinking false" in rules.enable_thinking_reason
    assert rules.as_dict()["enable_thinking"] is False


def test_a_call_turn_renders_as_prepare_writes_it(tmp_path):
    tools = _declared(TIMER, tmp_path)
    call = ToolCall("set_timer", {"label": "tea", "minutes": 5, "tags": ["a"]})
    written = render_call(call, "granite42")
    messages = [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "", "tool_calls": [_turn(call)]},
    ]

    trained = _trained(messages, tools, add_generation_prompt=False)
    served = _served(messages, tools, add_generation_prompt=False)

    # Both templates write a call of the history after `<think></think>` and a newline,
    # and end it with a newline and `<|im_end|>`.
    history = "<|im_start|>assistant\n<think></think>\n" + written + "\n<|im_end|>\n"
    assert trained.endswith(history)
    assert served.endswith(history)
    # Trained after the generation prompt, which ends at `<think></think>`: the call, then
    # what the template writes after it (`tune`'s call probe). The runtime reads it alike
    # with or without the newline in front.
    assert runtime_calls(written + "\n", "granite42", tools) == [call]
    assert runtime_calls("\n" + written + "\n", "granite42", tools) == [call]


def test_the_probe_call_tune_asks_the_template_for_is_granites():
    probe = render_call(ToolCall(CALL_PROBE_NAME, {}), "granite42")
    rendered = _transformers(
        OWN.read_text(encoding="utf-8"),
        [
            {"role": "user", "content": "x"},
            {
                "role": "assistant",
                "tool_calls": [
                    {"type": "function", "function": {"name": CALL_PROBE_NAME, "arguments": {}}}
                ],
            },
        ],
        add_generation_prompt=False,
    )

    assert rendered.split(probe)[-1] == "\n<|im_end|>\n"


def test_what_the_runtime_appends_for_a_tool_response_is_what_training_renders(tmp_path):
    tools = _declared(TIMER, tmp_path)
    call = ToolCall("set_timer", {"label": "tea"})
    history = [
        {"role": "user", "content": "A tea timer."},
        {"role": "assistant", "content": "", "tool_calls": [_turn(call)]},
    ]
    response = {"role": "tool", "json": {"status": "started"}}

    before = _served(history, tools, add_generation_prompt=False)
    after = _served([*history, response], tools, add_generation_prompt=True)
    trained = _trained([*history, response], tools, add_generation_prompt=True)

    assert after.startswith(before)
    sent = after[len(before) :]
    assert sent == (
        '<|im_start|>user\n<tool_response>\n{"status": "started"}\n</tool_response>\n'
        "<|im_end|>\n<|im_start|>assistant\n<think></think>"
    )
    assert trained.endswith("\n<|im_end|>\n" + sent)


def test_the_next_message_is_sent_as_training_renders_it(tmp_path):
    tools = _declared(TIMER, tmp_path)
    history = [
        {"role": "user", "content": "A tea timer."},
        {"role": "assistant", "content": "It is set."},
    ]
    nxt = {"role": "user", "content": "And eggs?"}

    before = _served(history, tools, add_generation_prompt=False)
    after = _served([*history, nxt], tools, add_generation_prompt=True)

    sent = after[len(before) :]
    assert after.startswith(before)
    assert sent == "<|im_start|>user\nAnd eggs?<|im_end|>\n<|im_start|>assistant\n<think></think>"
    assert _trained([*history, nxt], tools, add_generation_prompt=True).endswith(sent)


def test_text_before_the_call_is_the_replys_and_the_call_is_read():
    """Granite 4.2's template invites reasoning before a call, and one probe of
    litert-community's bundle wrote a sentence there."""
    call = ToolCall("set_timer", {"label": "tea"})
    reply = "I'll set it.\n" + render_call(call, "granite42") + "\n"

    assert runtime_calls(reply, "granite42", TIMER) == [call]


# -- the call format, the rules, the declarations --------------------------------------


def test_the_call_format_is_qwen35s_config_under_its_own_name():
    assert GRANITE42_CALLS.name == "granite42"
    assert tool_call_config_fields(GRANITE42_CALLS) == tool_call_config_fields(QWEN35_CALLS)
    assert tool_call_config_bytes(GRANITE42_CALLS) == tool_call_config_bytes(QWEN35_CALLS)


def test_the_3b_records_the_tool_path():
    rules = models.identify(GRANITE42)

    assert rules.family == "granite-4.2"
    assert rules.wire_format == "granite42" and rules.bundle_call_config == "granite42"
    assert rules.tool_path_template == models.GRANITE42_CANONICAL_TEMPLATE
    assert rules.canonical_template == models.GRANITE42_CANONICAL_TEMPLATE
    assert models.wire_format_for(GRANITE42).name == "granite42"
    assert models.renders_declarations_for(GRANITE42)[0]


@pytest.mark.parametrize(
    "model",
    [
        "ibm-granite/granite-4.2-3b-GGUF",
        "ibm-granite/granite-4.2-3b-fp8",
        "ibm-granite/granite-4.2-3b-mxfp4",
        "ibm-granite/granite-4.2-3b-nvfp4",
        "mlx-community/granite-4.2-3b-mlx",
        "litert-community/granite-4.2-3b",
        "ibm-granite/granite-4.2-8b",
        "ibm-granite/granite-4.2-3b-base",
    ],
)
def test_another_granite_42_build_is_not_claimed(model):
    rules = models.identify(model)

    assert rules is None or rules.family != "granite-4.2"


def test_granite_41_keeps_its_own_rule():
    rules = models.identify("ibm-granite/granite-4.1-3b")

    assert rules.family == "granite-4.1"
    assert rules.wire_format is None and rules.enable_thinking is None


def test_a_local_checkpoint_of_the_3b_is_claimed(tmp_path):
    ckpt = tmp_path / "model"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(
        json.dumps({"model_type": "granite", "architectures": ["GraniteForCausalLM"]}),
        encoding="utf-8",
    )
    (ckpt / models.PROVENANCE_NAME).write_text(
        json.dumps({"base_model": GRANITE42}), encoding="utf-8"
    )

    assert models.identify(str(ckpt)).family == "granite-4.2"


@pytest.mark.parametrize("text", ["<|im_start|>", "<|im_end|>", "</tools>"])
def test_declarations_granites_templates_cannot_render_are_refused(text, tmp_path):
    path = tmp_path / "tools.json"
    tools = [
        {
            "type": "function",
            "function": {"name": "f", "description": f"x{text}y"},
        }
    ]
    path.write_text(json.dumps(tools), encoding="utf-8")

    with pytest.raises(DeclarationsError, match="Granite 4.2's chat templates"):
        read_declarations(path, "granite42")
    read_declarations(path)


def test_a_checkpoint_trained_with_declarations_converts_with_litert_lms_template(tmp_path):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(
        json.dumps({"model_type": "granite", "architectures": ["GraniteForCausalLM"]}),
        encoding="utf-8",
    )
    (ckpt / models.PROVENANCE_NAME).write_text(
        json.dumps(
            {
                "base_model": GRANITE42,
                "prompt_mode": "runtime_rendered",
                "declarations_sha256": "sha256:ab",
            }
        ),
        encoding="utf-8",
    )

    request = ExportRequest(model=str(ckpt), output_dir=tmp_path / "out", recipes=["none"])

    (flag,) = [f for f in request.extra_flags if f.startswith(models.TEMPLATE_FLAG + "=")]
    assert Path(flag.split("=", 1)[1]) == Path(
        models.packaged_template(models.GRANITE42_CANONICAL_TEMPLATE)
    )
    assert any("tool_call_config is written" in n for n in request.plan.notes)


def test_litert_lms_template_renders_every_single_turn_as_the_checkpoints(tmp_path):
    from test_template_checks import _compose

    from litetune import export
    from litetune.template_checks import single_turn_differences

    renders = _compose(
        tmp_path,
        OWN.read_text(encoding="utf-8"),
        _bundle_template(),
        special={"eos_token": "<|im_end|>", "bos_token": "<s>", "pad_token": "<|im_end|>"},
    )

    assert single_turn_differences(renders["reference"], renders["candidates"]["canonical"]) == []
    assert renders["unvouched"]["canonical"] == []
    choice = export._choose_template("m", renders, models.GRANITE42_CANONICAL_TEMPLATE)
    assert choice.source == "canonical"


# -- enable_thinking, on every side ---------------------------------------------------


class _Tokenizer:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def apply_chat_template(self, messages: list, **kwargs: Any) -> str:
        self.calls.append(kwargs)
        return "rendered"


@pytest.mark.parametrize(("thinking", "passed"), [(None, None), (False, False), (True, True)])
@pytest.mark.parametrize("tools", [None, [{"type": "function"}]])
def test_render_prompt_hands_the_template_enable_thinking_only_where_set(thinking, passed, tools):
    namespace: dict = {}
    exec(compile(RENDERING_SOURCE, "rendering", "exec"), namespace)  # noqa: S102
    tok = _Tokenizer()

    assert namespace["render_prompt"](tok, "p", True, tools, thinking) == ("rendered", False)
    (kwargs,) = tok.calls
    assert kwargs.get("enable_thinking", None) is passed
    assert ("enable_thinking" in kwargs) is (thinking is not None)
    assert namespace["render_prompt"](tok, "p", False, tools, thinking) == ("p", True)


@pytest.mark.parametrize(("value", "asked"), [(None, None), (False, False), (True, True)])
def test_a_conversation_asks_the_runtime_for_the_rules_thinking(value, asked, monkeypatch):
    fake: Any = types.ModuleType("litert_lm")
    fake.ThinkingConfig = lambda enable_thinking: {"enable_thinking": enable_thinking}
    monkeypatch.setitem(sys.modules, "litert_lm", fake)
    namespace: dict = {}
    exec(compile(RUNTIME_ENGINE_SOURCE, "engine", "exec"), namespace)  # noqa: S102

    got = namespace["thinking_kwargs"]({"enable_thinking": value})

    assert got == ({} if asked is None else {"thinking_config": {"enable_thinking": asked}})


def test_tune_trains_granite_with_thinking_off(tmp_path, trainer):  # noqa: F811
    data = tmp_path / "rows.jsonl"
    data.write_text(
        "".join(
            json.dumps(
                {
                    "prompt": f"timer {i}",
                    "completion": render_call(
                        ToolCall("set_timer", {"label": f"t{i}"}), "granite42"
                    ),
                    "target": {"name": "set_timer", "args": {"label": f"t{i}"}},
                }
            )
            + "\n"
            for i in range(8)
        ),
        encoding="utf-8",
    )
    declarations = tmp_path / "tools.json"
    declarations.write_text(json.dumps(TIMER), encoding="utf-8")

    run_tune(
        TuneRequest(
            model=GRANITE42,
            data=data,
            output_dir=tmp_path / "tuned",
            prompt_mode=PromptMode.RUNTIME_RENDERED,
            declarations=declarations,
        )
    )

    (spec,) = trainer.configs
    assert spec["enable_thinking"] is False
    assert spec["call_probe"]["text"] == render_call(ToolCall(CALL_PROBE_NAME, {}), "granite42")


def test_tune_hands_nothing_for_a_family_that_sets_no_thinking(tmp_path, trainer):  # noqa: F811
    from test_qwen35_tools import _split

    data, declarations = _split(
        tmp_path, lambda i: render_call(ToolCall("set_timer", {"label": f"t{i}"}), "qwen35")
    )

    run_tune(
        TuneRequest(
            model="Qwen/Qwen3.5-0.8B",
            data=data,
            output_dir=tmp_path / "tuned",
            prompt_mode=PromptMode.RUNTIME_RENDERED,
            declarations=declarations,
        )
    )

    (spec,) = trainer.configs
    assert spec["enable_thinking"] is None


def _request(tmp_path: Path, reference: str, mode: PromptMode) -> Any:
    from litetune.verify import VerifyRequest

    return VerifyRequest(
        model=tmp_path / "model.litertlm",
        reference=reference,
        data=tmp_path / "heldout.jsonl",
        prompt_mode=mode,
    )


def test_verify_asks_every_side_for_thinking_off(tmp_path):
    from litetune.verify import build_backends

    tools = [{"type": "function", "function": {"name": "f", "description": "d"}}]
    pair = build_backends(_request(tmp_path, GRANITE42, PromptMode.RUNTIME_RENDERED), tools)

    assert isinstance(pair.candidate, ToolPathBackend)
    assert pair.candidate.enable_thinking is False
    assert pair.candidate.call_config == "granite42"
    assert pair.candidate.describe()["enable_thinking"] is False
    assert isinstance(pair.reference, HuggingFaceBackend)
    assert pair.reference.enable_thinking is False
    assert pair.reference._spec_inputs(["p"])["enable_thinking"] is False
    assert pair.rendering.enable_thinking is False


def test_the_text_path_asks_for_thinking_off_too(tmp_path):
    from litetune.verify import build_backends

    pair = build_backends(_request(tmp_path, GRANITE42, PromptMode.RUNTIME_RENDERED))

    assert isinstance(pair.candidate, LiteRtLmBackend)
    assert pair.candidate.enable_thinking is False
    assert pair.candidate.describe()["enable_thinking"] is False


def test_a_prerendered_run_asks_for_no_thinking(tmp_path):
    from litetune.verify import build_backends

    pair = build_backends(_request(tmp_path, GRANITE42, PromptMode.PRERENDERED))

    assert pair.candidate.enable_thinking is None
    assert pair.reference.enable_thinking is None
    assert "enable_thinking" not in pair.reference._spec_inputs(["p"])
    assert pair.rendering.enable_thinking is None


def test_another_family_asks_for_nothing(tmp_path):
    from litetune.verify import build_backends

    pair = build_backends(_request(tmp_path, "Qwen/Qwen3.5-0.8B", PromptMode.RUNTIME_RENDERED))

    assert pair.candidate.enable_thinking is None
    assert "enable_thinking" not in pair.reference._spec_inputs(["p"])


@pytest.mark.parametrize("text", ["</parameter>", "</function>", "</tool_call>", "<|im_end|>"])
def test_a_string_granite_cannot_carry_is_refused(text):
    with pytest.raises(ValueError, match="does not survive inside a value"):
        render_call(ToolCall("set_timer", {"label": f"x{text}y"}), "granite42")


# -- the scripts that render or send a prompt ---------------------------------------


def test_the_training_script_renders_with_the_specs_thinking(monkeypatch):
    from test_tune import FakeTokenizer

    from litetune.tune import _TRAIN_SCRIPT

    namespace: dict = {"__name__": "train_script_under_test"}
    exec(compile(_TRAIN_SCRIPT, "train_script.py", "exec"), namespace)  # noqa: S102
    seen: list[dict] = []

    class Thinking(FakeTokenizer):
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kw):
            seen.append(kw)
            return "<start>user\n" + messages[-1]["content"] + "<end_of_turn>\n<start>model\n"

    rows = [{"prompt": "a", "completion": "x", "source_line": 1}]
    namespace["build_examples"](Thinking(), rows, 64, True, None, None, False)
    asked, seen[:] = list(seen), []
    namespace["build_examples"](Thinking(), rows, 64, True)

    assert {"enable_thinking": False} in asked
    assert seen and all("enable_thinking" not in kw for kw in seen)


def test_the_runtime_rendering_script_opens_its_conversations_with_thinking(tmp_path, monkeypatch):
    from test_rendering import FakeEngine, _fake_litert_lm, _run_script

    from litetune.rendering import _RUNTIME_SCRIPT

    for value in (False, None):
        engine = FakeEngine(bos=None)
        fake = _fake_litert_lm(engine)
        fake.ThinkingConfig = lambda enable_thinking: ("thinking", enable_thinking)
        spec = {"model": "m.litertlm", "prompts": ["a"], "prefill_sample": 1}
        if value is not None:
            spec["enable_thinking"] = value

        _run_script(_RUNTIME_SCRIPT, tmp_path, monkeypatch, {"litert_lm": fake}, spec)

        asked = [c.get("thinking_config") for c in engine.conversations]
        assert asked == ([("thinking", False)] * 2 if value is not None else [None, None])


def test_the_rendering_check_hands_both_scripts_the_thinking(tmp_path, monkeypatch):
    from litetune import rendering

    specs: list[dict] = []

    def run(self, env, source, spec, *args, **kwargs):
        specs.append(spec)
        return [], None

    monkeypatch.setattr(rendering.RenderingProbe, "_run", run)
    monkeypatch.setattr(
        rendering,
        "compare_renderings",
        lambda *a, **k: rendering.RenderingComparison(compared=0, prefill_sent=0),
    )

    rendering.RenderingProbe(model=tmp_path / "m", reference="r", enable_thinking=False).observe(
        ["p"]
    )
    rendering.RenderingProbe(model=tmp_path / "m", reference="r").observe(["p"])

    assert [s.get("enable_thinking", "absent") for s in specs] == [False, False, "absent", "absent"]


def test_the_text_path_hands_its_script_the_thinking(tmp_path, monkeypatch):
    import subprocess

    from litetune import envs

    seen: list[dict] = []

    def fake_run(self, args, timeout=3600, **kwargs):
        spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
        seen.append(spec)
        rows = [json.dumps({"index": i, "text": "a"}) for i in range(len(spec["prompts"]))]
        Path(spec["out"]).write_text("\n".join(rows) + "\n", encoding="utf-8")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(envs.StageEnv, "run", fake_run)
    for mode, value, asked in (
        (PromptMode.RUNTIME_RENDERED, False, False),
        (PromptMode.PRERENDERED, False, "absent"),
        (PromptMode.RUNTIME_RENDERED, None, "absent"),
    ):
        seen.clear()
        LiteRtLmBackend(
            model=tmp_path / "m.litertlm",
            auto_provision=False,
            declared_prompt_mode=mode,
            enable_thinking=value,
        ).generate(["one"])
        assert {s.get("enable_thinking", "absent") for s in seen} == {asked}


def test_decisions_are_refused_where_a_rule_sets_thinking():
    from litetune.prepare import decision_model_refusal

    said = decision_model_refusal(GRANITE42)

    assert said is not None and "enable_thinking" in said
    assert decision_model_refusal("Qwen/Qwen3.5-0.8B") is None


def test_gptq_renders_an_untrained_record_with_the_rules_thinking(tmp_path):
    """A checkpoint with a record but no train_config.json: the rule's thinking, as tune would."""
    from litetune.int4_gptq import rendering_of

    ckpt = tmp_path / "model"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(
        json.dumps({"model_type": "granite", "architectures": ["GraniteForCausalLM"]}),
        encoding="utf-8",
    )
    (ckpt / models.PROVENANCE_NAME).write_text(
        json.dumps({"base_model": GRANITE42}), encoding="utf-8"
    )

    assert rendering_of(str(ckpt), "runtime_rendered")["enable_thinking"] is False
    assert rendering_of(str(ckpt), "prerendered")["enable_thinking"] is None
