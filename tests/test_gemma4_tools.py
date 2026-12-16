"""Gemma 4 on the runtime's tool path: its call format, its declarations, its bundle template.

The facts these hold, and where they were read:

- LiteRT-LM v0.20.0's Gemma 4 data processor reads a reply's calls between
  `<|tool_call>` and `<tool_call|>`, with the `fc` syntax FunctionGemma's are
  read with, and writes a string between `<|"|>` (`gemma4_data_processor_config.h`).
- It hands the declarations to the bundle's chat template as given, so the
  template renders them. The checkpoint's own template
  (`fixtures/gemma-4-e2b-it-3e22461.chat_template.jinja`) and LiteRT-LM's
  (`models.GEMMA4_TOOL_TEMPLATE`) render a prompt with declarations, and a call
  turn, alike; the litert-community template every other Gemma 4 bundle carries
  (`fixtures/litert-community-gemma-4-e2b-it-b3ca0d2.chat_template.jinja`) does
  not.

Training renders with the first through Jinja2, as transformers does; the
runtime renders the bundle's with MiniJinja (`minijinja_runtime`).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from jinja2.ext import loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment
from minijinja_runtime import minijinja_render
from test_tune import train_data, trainer  # noqa: F401 - fixtures

from litetune import llm_images, models
from litetune.checks import Outcome
from litetune.declarations import DeclarationsError, read_declarations
from litetune.export import ExportRequest
from litetune.metrics import ToolCall, call_format, runtime_calls, text_after_the_calls
from litetune.prepare import control_text_held, read_rows, render_call
from litetune.prompt_mode import PromptMode
from litetune.tune import CALL_PROBE_NAME, CALLS_CHECK, DELIVERY_CHECK, TuneRequest, run_tune

FIXTURES = Path(__file__).parent / "fixtures"
GEMMA4 = "google/gemma-4-E2B-it"
OWN = FIXTURES / "gemma-4-e2b-it-3e22461.chat_template.jinja"
OWN_SHA256 = "0a2c8073c878ab1da004bee933a998606537bbb62016310352c7285c3f01c5b5"
COMMUNITY = FIXTURES / "litert-community-gemma-4-e2b-it-b3ca0d2.chat_template.jinja"

# google/mobile-actions' seven tools, as the 2026-09-17 FunctionGemma run and the
# Gemma 4 run declared them: types in capitals, the three that take no arguments
# without an empty `properties`.
MOBILE_ACTIONS = [
    {
        "type": "function",
        "function": {
            "name": "create_calendar_event",
            "description": "Creates a new calendar event.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "title": {"type": "STRING", "description": "The title of the event."},
                    "datetime": {
                        "type": "STRING",
                        "description": "The date and time of the event in the format "
                        "YYYY-MM-DDTHH:MM:SS.",
                    },
                },
                "required": ["title", "datetime"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_email",
            "description": "Sends an email.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "subject": {"type": "STRING", "description": "The subject of the email."},
                    "body": {"type": "STRING", "description": "The body of the email."},
                    "to": {"type": "STRING", "description": "The email address of the recipient."},
                },
                "required": ["to", "subject"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "turn_on_flashlight",
            "description": "Turns the flashlight on.",
            "parameters": {"type": "OBJECT"},
        },
    },
]


def _tool(properties: dict, required: list | None = None) -> list:
    parameters: dict = {"type": "object", "properties": properties}
    if required:
        parameters["required"] = required
    return [
        {
            "type": "function",
            "function": {"name": "f", "description": "d", "parameters": parameters},
        }
    ]


# Shapes the declarations reader accepts, one rule each: every one has to render
# alike through both templates, or a model would be served another prompt.
ACCEPTED_SHAPES = {
    "mobile-actions": MOBILE_ACTIONS,
    "lowercase types": _tool({"a": {"type": "string", "description": "x"}}),
    "integer, number, boolean": _tool(
        {
            "n": {"type": "integer", "description": "n"},
            "x": {"type": "number", "description": "x"},
            "b": {"type": "boolean", "description": "b"},
        }
    ),
    "enum": _tool({"a": {"type": "string", "description": "x", "enum": ["p", "q"]}}),
    "required out of order": _tool(
        {"a": {"type": "string", "description": "x"}, "b": {"type": "integer", "description": "y"}},
        ["b", "a"],
    ),
    "object": _tool(
        {
            "a": {
                "type": "object",
                "description": "x",
                "properties": {"k": {"type": "string", "description": "z"}},
                "required": ["k"],
            }
        }
    ),
    "array of strings": _tool(
        {"a": {"type": "array", "description": "x", "items": {"type": "string"}}}
    ),
    "array of objects": _tool(
        {
            "a": {
                "type": "array",
                "description": "x",
                "items": {
                    "type": "object",
                    "properties": {"k": {"type": "string", "description": "z"}},
                    "required": ["k"],
                },
            }
        }
    ),
    "no parameters": [{"type": "function", "function": {"name": "f", "description": "d"}}],
    "text a template could misread": _tool(
        {"a": {"type": "string", "description": 'say "hi" & <b>, привет\nline two  '}}
    ),
}


def _transformers(source: str, messages: list, **context) -> str:
    """Render as transformers 5 does (`_compile_jinja_template`): Jinja2, sandboxed."""
    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols]
    )
    return env.from_string(source).render(messages=messages, bos_token="", **context)


def _declared(tools: list, tmp_path: Path) -> list:
    """`tools` as the reader hands them to both renderers: checked and in declared order."""
    path = tmp_path / "tools.json"
    path.write_text(json.dumps(tools), encoding="utf-8")
    return read_declarations(path, "gemma4")[0]


def _bundle_template() -> str:
    return models.canonical_template_text(models.GEMMA4_TOOL_TEMPLATE)


def test_the_fixtures_are_the_files_they_name():
    assert hashlib.sha256(OWN.read_bytes()).hexdigest() == OWN_SHA256
    assert hashlib.sha256(COMMUNITY.read_bytes()).hexdigest() == llm_images.TEMPLATE_SHA256


@pytest.mark.parametrize("name", sorted(ACCEPTED_SHAPES))
def test_a_prompt_with_declarations_renders_as_training_rendered_it(name, tmp_path):
    """What the runtime renders from the bundle (MiniJinja, content as a list of
    parts, no BOS: the session prepends it) is what training rendered from the
    checkpoint's own template (Jinja2, content a string)."""
    tools = _declared(ACCEPTED_SHAPES[name], tmp_path)
    prompt = "Current date\n\nTurn the flashlight on."

    trained = _transformers(
        OWN.read_text(encoding="utf-8"),
        [{"role": "user", "content": prompt}],
        tools=tools,
        add_generation_prompt=True,
    )
    served = minijinja_render(
        _bundle_template(),
        [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
        tools=tools,
    )

    assert served == trained
    assert served.startswith("<|turn>system\n<|tool>declaration:")
    assert served.endswith(f"<|turn>user\n{prompt}<turn|>\n<|turn>model\n")


def test_the_litert_community_template_puts_two_newlines_ahead_of_the_declarations(tmp_path):
    """Why a checkpoint trained with declarations is not converted with the
    family's usual template: it serves a prompt the model was not trained on."""
    tools = _declared(MOBILE_ACTIONS, tmp_path)
    messages = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]

    usual = minijinja_render(COMMUNITY.read_text(encoding="utf-8"), messages, tools=tools)
    ours = minijinja_render(_bundle_template(), messages, tools=tools)

    assert usual.startswith("<|turn>system\n\n\n<|tool>")
    assert usual.replace("<|turn>system\n\n\n", "<|turn>system\n", 1) == ours


def test_a_call_turn_renders_as_prepare_writes_it_and_ends_where_the_runtime_stops(tmp_path):
    """The call `prepare` writes is the one the checkpoint's own template renders
    for the same arguments, and what follows it there -- the ending `tune` trains a
    call with -- is `<|tool_response>`, which the bundle's template renders too."""
    tools = _declared(MOBILE_ACTIONS, tmp_path)
    call = ToolCall("send_email", {"to": "a@b.c", "subject": "Hi", "body": "Text, {with} braces"})
    written = render_call(call, "gemma4")
    turn = {"type": "function", "function": {"name": call.name, "arguments": call.raw}}

    trained = _transformers(
        OWN.read_text(encoding="utf-8"),
        [{"role": "user", "content": "x"}, {"role": "assistant", "tool_calls": [turn]}],
        tools=tools,
        add_generation_prompt=False,
    )
    served = minijinja_render(
        _bundle_template(),
        [
            {"role": "user", "content": [{"type": "text", "text": "x"}]},
            {"role": "assistant", "content": [], "tool_calls": [turn]},
        ],
        add_generation_prompt=False,
        tools=tools,
    )

    assert written == (
        '<|tool_call>call:send_email{body:<|"|>Text, {with} braces<|"|>,'
        'subject:<|"|>Hi<|"|>,to:<|"|>a@b.c<|"|>}<tool_call|>'
    )
    assert trained.endswith(written + "<|tool_response>")
    assert served == trained


# Conversations with declarations, as training hands them to the checkpoint's
# template through transformers and as LiteRT-LM hands them to the bundle's
# (content as a list of parts, a tool's response a message of its own), and
# whether the prompt ends asking for the model's turn. Each is rendered with
# and without a system message ahead of it.
_CALL = {"type": "function", "function": {"name": "send_email", "arguments": {"to": "a@b.c"}}}
_RESPONSE = {"name": "send_email", "response": {"ok": True}}


def _text(text: str) -> list:
    return [{"type": "text", "text": text}]


CONVERSATIONS: dict[str, tuple[list, list, bool]] = {
    "one question": (
        [{"role": "user", "content": "Send it"}],
        [{"role": "user", "content": _text("Send it")}],
        True,
    ),
    "a call turn": (
        [{"role": "user", "content": "Send it"}, {"role": "assistant", "tool_calls": [_CALL]}],
        [
            {"role": "user", "content": _text("Send it")},
            {"role": "assistant", "content": [], "tool_calls": [_CALL]},
        ],
        False,
    ),
    "a call, its response, the answer, the next question": (
        [
            {"role": "user", "content": "Send it"},
            {"role": "assistant", "tool_calls": [_CALL], "tool_responses": [_RESPONSE]},
            {"role": "assistant", "content": "Sent."},
            {"role": "user", "content": "Thanks"},
        ],
        [
            {"role": "user", "content": _text("Send it")},
            {"role": "assistant", "content": [], "tool_calls": [_CALL]},
            {"role": "tool", "content": [_RESPONSE]},
            {"role": "assistant", "content": _text("Sent.")},
            {"role": "user", "content": _text("Thanks")},
        ],
        True,
    ),
    "two text turns": (
        [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello."},
            {"role": "user", "content": "Send it"},
        ],
        [
            {"role": "user", "content": _text("Hi")},
            {"role": "assistant", "content": _text("Hello.")},
            {"role": "user", "content": _text("Send it")},
        ],
        True,
    ),
}
SYSTEM = "Be brief."


def _conversation(name: str, system: bool) -> tuple[list, list, bool]:
    trained, served, prompt = CONVERSATIONS[name]
    if system:
        trained = [{"role": "system", "content": SYSTEM}, *trained]
        served = [{"role": "system", "content": _text(SYSTEM)}, *served]
    return trained, served, prompt


@pytest.mark.parametrize("system", [False, True], ids=["no system message", "system message"])
@pytest.mark.parametrize("name", sorted(CONVERSATIONS))
def test_a_conversation_with_declarations_renders_as_training_rendered_it(name, system, tmp_path):
    """With a system message or without, in one turn or several, the runtime
    renders from the bundle what the checkpoint's own template renders through
    transformers."""
    tools = _declared(MOBILE_ACTIONS, tmp_path)
    trained_messages, served_messages, prompt = _conversation(name, system)

    trained = _transformers(
        OWN.read_text(encoding="utf-8"),
        trained_messages,
        tools=tools,
        add_generation_prompt=prompt,
    )
    served = minijinja_render(
        _bundle_template(), served_messages, add_generation_prompt=prompt, tools=tools
    )

    assert served == trained
    assert served.startswith(
        f"<|turn>system\n{SYSTEM}<|tool>declaration:"
        if system
        else "<|turn>system\n<|tool>declaration:"
    )


@pytest.mark.parametrize("system", [False, True], ids=["no system message", "system message"])
def test_thinking_with_declarations_renders_as_training_rendered_it(system, tmp_path):
    tools = _declared(MOBILE_ACTIONS, tmp_path)
    trained_messages, served_messages, _ = _conversation("one question", system)

    trained = _transformers(
        OWN.read_text(encoding="utf-8"),
        trained_messages,
        tools=tools,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    served = minijinja_render(
        _bundle_template(), served_messages, tools=tools, enable_thinking=True
    )

    assert served == trained


def test_litert_lms_file_writes_a_newline_between_a_system_message_and_the_declarations(
    tmp_path,
):
    """Why the second edit: LiteRT-LM's file serves a system message followed by
    declarations with a `\\n` between them, where the checkpoint's own writes
    nothing; without a system message the two agree."""
    tools = _declared(MOBILE_ACTIONS, tmp_path)
    own = OWN.read_text(encoding="utf-8")
    for system in (False, True):
        trained_messages, served_messages, _ = _conversation("one question", system)
        trained = _transformers(own, trained_messages, tools=tools, add_generation_prompt=True)
        upstream = minijinja_render(_upstream_body(), served_messages, tools=tools)
        if system:
            assert upstream != trained
            assert upstream.replace(f"{SYSTEM}\n<|tool>", f"{SYSTEM}<|tool>", 1) == trained
        else:
            assert upstream == trained


def test_the_probe_call_tune_asks_the_template_for_is_gemma4s(tmp_path):
    """The training script finds `prepare`'s probe text in the template's call
    turn and trains what follows it; on Gemma 4's own template that is
    `<|tool_response>`."""
    probe = render_call(ToolCall(CALL_PROBE_NAME, {}), "gemma4")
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

    assert probe == f"<|tool_call>call:{CALL_PROBE_NAME}{{}}<tool_call|>"
    assert rendered.split(probe)[-1] == "<|tool_response>"


def _upstream_body() -> str:
    """LiteRT-LM's file: the packaged body with every listed edit undone."""
    body = _bundle_template().partition(models.CANONICAL_HEADER_END)[2]
    for before, after in reversed(models.CANONICAL_EDITS[models.GEMMA4_TOOL_TEMPLATE][1]):
        assert body.count(after) == 1
        body = body.replace(after, before, 1)
    return body


def test_the_packaged_template_is_litert_lms_file_with_its_two_edits():
    header = _bundle_template().partition(models.CANONICAL_HEADER_END)[0]
    upstream_sha, edits = models.CANONICAL_EDITS[models.GEMMA4_TOOL_TEMPLATE]

    assert hashlib.sha256(_upstream_body().encode("utf-8")).hexdigest() == upstream_sha
    assert len(edits) == 2
    assert (
        _bundle_template()
        .partition(models.CANONICAL_HEADER_END)[2]
        .startswith("{{- bos_token -}}\n")
    )
    assert "models/gemma4/chat_template_e2b_e4b.jinja" in header
    assert upstream_sha in header


def test_the_bundle_template_prints_the_bos_the_exporter_takes_for_a_start_token():
    """The exporter writes a start token only where its probe -- the template
    rendered through transformers for one user message -- begins with the BOS
    (litert-torch-nightly 0.10.0.dev20260926, `_tokenizer_prepends_bos`). Without
    one the runtime sent every prompt one BOS short of training's."""
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)

    def first(template: str) -> str:
        return env.from_string(template).render(
            messages=[{"role": "user", "content": "x"}],
            bos_token="<bos>",
            add_generation_prompt=False,
        )

    before, after = models.CANONICAL_EDITS[models.GEMMA4_TOOL_TEMPLATE][1][0]
    assert first(_bundle_template()).startswith("<bos>")
    assert not first(_bundle_template().replace(after, before, 1)).startswith("<bos>")


# -- the call format -----------------------------------------------------------


def test_gemma4_calls_are_read_at_gemma4s_markers_only():
    gemma4 = '<|tool_call>call:set{a:<|"|>x<|"|>,n:3}<tool_call|>'
    functiongemma = "<start_function_call>call:set{a:<escape>x<escape>}<end_function_call>"

    assert runtime_calls(gemma4, "gemma4") == [ToolCall("set", {"a": "x", "n": 3})]
    assert runtime_calls(functiongemma, "gemma4") == []
    assert runtime_calls(gemma4) == []
    assert runtime_calls(functiongemma) == [ToolCall("set", {"a": "x"})]
    # Two calls in one pair are no reply, as for FunctionGemma.
    assert runtime_calls("<|tool_call>call:a{}call:b{}<tool_call|>", "gemma4") is None
    assert text_after_the_calls(gemma4 + "done", "gemma4") == "done"
    assert call_format("gemma4").escape == '<|"|>'


def test_prepare_writes_gemma4s_calls_for_gemma4(tmp_path):
    data = tmp_path / "rows.jsonl"
    data.write_text(
        json.dumps(
            {"prompt": "p", "target": {"name": "set", "args": {"b": True, "a": "x", "n": 3}}}
        )
        + "\n",
        encoding="utf-8",
    )

    (row,) = read_rows(data, models.wire_format_for(GEMMA4))

    assert row.completion == '<|tool_call>call:set{a:<|"|>x<|"|>,b:true,n:3}<tool_call|>'
    assert runtime_calls(row.completion, "gemma4") == [row.target]


@pytest.mark.parametrize(
    "text",
    ["<tool_call|>", "<turn|>", "<|tool_response>", '<|"|>', "<escape>", "<ctrl46>", "<eos>"],
)
def test_a_string_argument_gemma4_cannot_carry_is_refused(text):
    with pytest.raises(ValueError, match="does not survive inside a string"):
        render_call(ToolCall("set", {"a": f"x{text}y"}), "gemma4")
    assert control_text_held({"a": [f"x{text}"]}, "gemma4") == text


def test_functiongemmas_markers_are_text_inside_a_gemma4_string():
    """Each format refuses its own control text, not the other's."""
    call = ToolCall("set", {"a": "<end_function_call>"})

    assert runtime_calls(render_call(call, "gemma4"), "gemma4") == [call]
    with pytest.raises(ValueError):
        render_call(call)


# -- the family rules -----------------------------------------------------------


@pytest.mark.parametrize("model", ["google/gemma-4-E2B-it", "google/gemma-4-E4B-it"])
def test_e2b_and_e4b_record_the_tool_path(model):
    rules = models.identify(model)

    assert rules.renders_declarations
    assert rules.wire_format == "gemma4"
    assert rules.tool_path_template == models.GEMMA4_TOOL_TEMPLATE
    assert models.wire_format_for(model).known


def test_a_gemma4_whose_variant_is_not_named_records_none():
    """Its template is not known, so neither is the prompt the runtime renders."""
    rules = models.identify("google/gemma-4-12b-it")

    assert rules is not None and rules.family == "gemma-4"
    assert not rules.renders_declarations
    assert rules.wire_format is None
    assert rules.tool_path_template is None


# -- declarations ---------------------------------------------------------------


@pytest.mark.parametrize("text", ['<|"|>', "<|tool>", "<tool|>", "<|turn>", "<turn|>"])
def test_declarations_gemma4s_template_cannot_render_are_refused_for_gemma4(text, tmp_path):
    path = tmp_path / "tools.json"
    path.write_text(
        json.dumps(_tool({"a": {"type": "string", "description": f"x{text}y"}})), encoding="utf-8"
    )

    with pytest.raises(DeclarationsError, match="Gemma 4's chat template"):
        read_declarations(path, "gemma4")
    # Text to FunctionGemma's renderers, which write neither marker.
    read_declarations(path)


# -- tune -----------------------------------------------------------------------


def _gemma4_split(tmp_path: Path, completion) -> tuple[Path, Path]:
    data = tmp_path / "calls.jsonl"
    data.write_text(
        "".join(
            json.dumps(
                {
                    "prompt": f"show swatch{i} on the map",
                    "completion": completion(i),
                    "target": {"name": "show_map", "args": {"query": f"s{i}"}},
                }
            )
            + "\n"
            for i in range(8)
        ),
        encoding="utf-8",
    )
    declarations = tmp_path / "tools.json"
    declarations.write_text(
        json.dumps(
            [
                {
                    "type": "function",
                    "function": {
                        "name": "show_map",
                        "description": "d",
                        "parameters": {
                            "type": "object",
                            "properties": {"query": {"type": "string", "description": "q"}},
                        },
                    },
                }
            ]
        ),
        encoding="utf-8",
    )
    return data, declarations


def _gemma4_request(tmp_path: Path, data: Path, declarations: Path, **kwargs) -> TuneRequest:
    return TuneRequest(
        model=GEMMA4,
        data=data,
        output_dir=tmp_path / "tuned",
        prompt_mode=PromptMode.RUNTIME_RENDERED,
        declarations=declarations,
        **kwargs,
    )


def test_gemma4_trains_its_calls_with_declarations(tmp_path, trainer):  # noqa: F811
    data, declarations = _gemma4_split(
        tmp_path, lambda i: render_call(ToolCall("show_map", {"query": f"s{i}"}), "gemma4")
    )

    run_tune(_gemma4_request(tmp_path, data, declarations))

    (spec,) = trainer.configs
    assert spec["call_probe"] == {
        "name": CALL_PROBE_NAME,
        "text": f"<|tool_call>call:{CALL_PROBE_NAME}{{}}<tool_call|>",
    }
    assert spec["tools"][0]["function"]["name"] == "show_map"


def test_gemma4_calls_in_functiongemmas_markers_are_refused(tmp_path, trainer):  # noqa: F811
    data, declarations = _gemma4_split(
        tmp_path, lambda i: render_call(ToolCall("show_map", {"query": f"s{i}"}))
    )

    result = run_tune(_gemma4_request(tmp_path, data, declarations))

    failed = [c for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert any(c.name == CALLS_CHECK and "reads no call in it" in c.detail for c in failed)
    assert any(
        '<|tool_call>call:show_map{query:<|"|>s0<|"|>}<tool_call|>' in c.detail for c in failed
    )
    assert trainer.configs == []


def test_gemma4_declarations_with_an_adapter_delivery_are_refused(tmp_path, trainer):  # noqa: F811
    """The base a LoRA file runs on carries the family's usual template."""
    data, declarations = _gemma4_split(
        tmp_path, lambda i: render_call(ToolCall("show_map", {"query": f"s{i}"}), "gemma4")
    )

    result = run_tune(
        _gemma4_request(tmp_path, data, declarations, method="lora", delivery="adapter")
    )

    failed = [c for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert any(c.name == DELIVERY_CHECK and models.GEMMA4_TOOL_TEMPLATE in c.detail for c in failed)
    assert trainer.configs == []


# -- convert --------------------------------------------------------------------


def _checkpoint(tmp_path: Path, record: dict | None) -> Path:
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(
        json.dumps({"model_type": "gemma4", "_name_or_path": GEMMA4}), encoding="utf-8"
    )
    if record is not None:
        (ckpt / models.PROVENANCE_NAME).write_text(
            json.dumps({"base_model": GEMMA4, **record}), encoding="utf-8"
        )
    return ckpt


def _template_flag(request: ExportRequest) -> str:
    (flag,) = [f for f in request.extra_flags if f.startswith(models.TEMPLATE_FLAG + "=")]
    return flag.split("=", 1)[1]


def test_a_checkpoint_trained_with_declarations_converts_with_the_tool_template(tmp_path):
    ckpt = _checkpoint(
        tmp_path, {"prompt_mode": "runtime_rendered", "declarations_sha256": "sha256:ab"}
    )

    request = ExportRequest(model=str(ckpt), output_dir=tmp_path / "out", recipes=["none"])

    assert Path(_template_flag(request)) == Path(
        models.packaged_template(models.GEMMA4_TOOL_TEMPLATE)
    )
    # Said as litetune's, with the reason, not as the caller's.
    assert any(
        "was set by litetune" in c.detail and models.GEMMA4_TOOL_TEMPLATE in c.detail
        for c in request.plan.checks
    )


@pytest.mark.parametrize(
    "record",
    [
        None,
        {"prompt_mode": "runtime_rendered"},
        {"prompt_mode": "prerendered", "declarations_sha256": "sha256:ab"},
    ],
)
def test_any_other_gemma4_checkpoint_converts_with_the_familys_template(record, tmp_path):
    ckpt = _checkpoint(tmp_path, record)

    request = ExportRequest(model=str(ckpt), output_dir=tmp_path / "out", recipes=["none"])

    assert _template_flag(request) == "litert-community/gemma-4-E2B-it-litert-lm"


def test_a_template_of_the_callers_own_is_refused_for_a_tool_path_checkpoint(tmp_path):
    ckpt = _checkpoint(
        tmp_path, {"prompt_mode": "runtime_rendered", "declarations_sha256": "sha256:ab"}
    )

    with pytest.raises(models.FlagRefused, match="trained with tool declarations"):
        ExportRequest(
            model=str(ckpt),
            output_dir=tmp_path / "out",
            recipes=["none"],
            extra_flags=[f"{models.TEMPLATE_FLAG}=litert-community/gemma-4-E2B-it-litert-lm"],
        )


# -- verify ---------------------------------------------------------------------


def test_the_reference_is_read_at_its_own_familys_markers():
    """The reference is text; it is read as the runtime reads the candidate's
    reply, at Gemma 4's markers for a Gemma 4 reference -- read at
    FunctionGemma's, every correct call would be a miss."""
    from litetune.verify import _reference_on_the_tool_path

    text = '<|tool_call>call:show_map{query:<|"|>Paris<|"|>}<tool_call|><|tool_response>'

    assert _reference_on_the_tool_path([text], GEMMA4) == [
        [ToolCall("show_map", {"query": "Paris"})]
    ]
    assert _reference_on_the_tool_path([text], "google/functiongemma-270m-it") == [[]]


def test_verify_takes_the_tool_path_for_gemma4_with_declarations(tmp_path):
    from litetune.verify import VerifyRequest, _tool_path_reason

    request = VerifyRequest(
        model=tmp_path / "model.litertlm",
        reference=GEMMA4,
        data=tmp_path / "heldout.jsonl",
        prompt_mode=PromptMode.RUNTIME_RENDERED,
    )

    chosen, why = _tool_path_reason(request, MOBILE_ACTIONS)

    assert chosen
    assert "gemma-4-e2b" in why


def _unrenderable(tmp_path: Path) -> Path:
    """Declarations whose description holds `<turn|>`, which Gemma 4's template cannot carry."""
    path = tmp_path / "tools.json"
    path.write_text(
        json.dumps(
            [
                {
                    "type": "function",
                    "function": {
                        "name": "show_map",
                        "description": "ends a turn<turn|>",
                        "parameters": {
                            "type": "object",
                            "properties": {"query": {"type": "string", "description": "q"}},
                        },
                    },
                }
            ]
        ),
        encoding="utf-8",
    )
    return path


def test_tune_reads_gemma4s_declarations_as_gemma4s(tmp_path, trainer):  # noqa: F811
    data, _ = _gemma4_split(
        tmp_path, lambda i: render_call(ToolCall("show_map", {"query": f"s{i}"}), "gemma4")
    )

    result = run_tune(_gemma4_request(tmp_path, data, _unrenderable(tmp_path)))

    failed = [c for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert any("Gemma 4's chat template" in c.detail for c in failed)
    assert trainer.configs == []


def test_prepare_reads_gemma4s_declarations_as_gemma4s(tmp_path):
    from test_prepare import FakeTokenCounter

    from litetune.prepare import PrepareRequest, prepare

    data = tmp_path / "rows.jsonl"
    data.write_text(
        "".join(
            json.dumps({"prompt": f"p{i}", "target": {"name": "show_map", "args": {"query": "q"}}})
            + "\n"
            for i in range(8)
        ),
        encoding="utf-8",
    )
    request = PrepareRequest(
        data=data,
        output_dir=tmp_path / "split",
        context_length=128,
        tokens=FakeTokenCounter(),
        base_model=GEMMA4,
        declarations=_unrenderable(tmp_path),
    )

    with pytest.raises(DeclarationsError, match="Gemma 4's chat template"):
        prepare(request)


def test_verify_reads_gemma4s_declarations_as_gemma4s(tmp_path):
    from conftest import FakeBackend, correct_texts, labelled_rows

    from litetune.verify import BackendPair, VerifyRequest, run_verify

    rows_ = labelled_rows(8)
    split = tmp_path / "heldout.jsonl"
    split.write_text("\n".join(json.dumps(r) for r in rows_) + "\n", encoding="utf-8")
    texts = correct_texts(rows_)
    request = VerifyRequest(
        model=tmp_path / "m.litertlm",
        reference=GEMMA4,
        data=split,
        prompt_mode=PromptMode.RUNTIME_RENDERED,
        declarations=_unrenderable(tmp_path),
    )

    result = run_verify(
        request,
        backends=BackendPair(
            candidate=FakeBackend(model="m", texts=texts),
            reference=FakeBackend(model=GEMMA4, texts=texts),
        ),
    )

    assert any(
        "Gemma 4's chat template" in str(check.get("detail")) for check in result.manifest["checks"]
    )


def test_bundle_reads_gemma4s_declarations_as_gemma4s(tmp_path):
    """With no training record to compare against, the bundle still refuses
    declarations its family's template cannot render."""
    from test_bundle import a_contract

    from litetune.bundle import BundleRequest, build_bundle

    model = tmp_path / "model.litertlm"
    model.write_bytes(b"\0" * 4096)
    result = build_bundle(
        BundleRequest(
            output_dir=tmp_path / "bundle",
            model=model,
            declarations=_unrenderable(tmp_path),
            contract=a_contract(prompt_mode=PromptMode.RUNTIME_RENDERED, base_model=GEMMA4),
        )
    )

    assert any(
        c.outcome is Outcome.FAILED and "Gemma 4's chat template" in c.detail
        for c in result.checks.checks
    )


def test_every_recorded_call_format_is_one_litetune_writes():
    """A rule naming a format `metrics.CALL_FORMATS` lacks would raise in
    `prepare` instead of being refused."""
    from litetune.metrics import CALL_FORMATS

    recorded = {rules.wire_format for rules in models.RULES if rules.wire_format is not None}

    assert recorded == set(CALL_FORMATS)


@pytest.mark.parametrize("text", ["<escape>", "<start_function_declaration>", "<end_of_turn>"])
def test_functiongemmas_declaration_markers_are_text_to_gemma4(text, tmp_path):
    """Each family refuses what its own template cannot carry, not the other's."""
    path = tmp_path / "tools.json"
    path.write_text(
        json.dumps(_tool({"a": {"type": "string", "description": f"x{text}y"}})), encoding="utf-8"
    )

    read_declarations(path, "gemma4")
    with pytest.raises(DeclarationsError):
        read_declarations(path)


def _with_functiongemma_marker(tmp_path: Path) -> Path:
    """`show_map` declared with FunctionGemma's turn marker in its description: text to Gemma 4."""
    path = _unrenderable(tmp_path)
    path.write_text(path.read_text(encoding="utf-8").replace("<turn|>", "<end_of_turn>"))
    return path


def test_tune_takes_functiongemmas_markers_in_gemma4s_declarations(tmp_path, trainer):  # noqa: F811
    data, _ = _gemma4_split(
        tmp_path, lambda i: render_call(ToolCall("show_map", {"query": f"s{i}"}), "gemma4")
    )

    run_tune(_gemma4_request(tmp_path, data, _with_functiongemma_marker(tmp_path)))

    assert len(trainer.configs) == 1


@pytest.mark.parametrize("trained", [False, True])
def test_bundle_takes_functiongemmas_markers_in_gemma4s_declarations(trained, tmp_path):
    """With and without the digest of a training record to compare the file with."""
    from test_bundle import a_contract

    from litetune.bundle import BundleRequest, build_bundle

    model = tmp_path / "model.litertlm"
    model.write_bytes(b"\0" * 4096)
    declarations = _with_functiongemma_marker(tmp_path)
    digest = read_declarations(declarations, "gemma4")[1] if trained else None
    result = build_bundle(
        BundleRequest(
            output_dir=tmp_path / "bundle",
            model=model,
            declarations=declarations,
            contract=a_contract(
                prompt_mode=PromptMode.RUNTIME_RENDERED,
                base_model=GEMMA4,
                declarations_sha256=digest,
            ),
        )
    )

    assert not any(
        c.outcome is Outcome.FAILED and "<end_of_turn>" in c.detail for c in result.checks.checks
    )
    assert (tmp_path / "bundle" / "declarations.json").is_file()


def test_a_call_format_of_another_syntax_is_not_read_or_written_as_fc(monkeypatch):
    """The block's language is the format's, not assumed: a family whose runtime
    reads its calls with another syntax needs its own reader and writer."""
    from litetune import metrics
    from litetune.metrics import CallFormat

    regex_calls = CallFormat(
        name="regexish", start="<tool_call>", end="</tool_call>", escape="", syntax="regex"
    )
    monkeypatch.setitem(metrics.CALL_FORMATS, "regexish", regex_calls)

    with pytest.raises(KeyError):
        runtime_calls("<tool_call><function=f></function></tool_call>", "regexish")
    with pytest.raises(ValueError, match="writes no 'regex' call"):
        render_call(ToolCall("f", {}), "regexish")


def test_an_unreadable_record_of_a_gemma4_checkpoint_is_refused_not_given_a_template(tmp_path):
    """The record says whether the checkpoint was trained with declarations, which
    decides its template; read as absent, a tool-trained one would get the usual."""
    ckpt = _checkpoint(tmp_path, None)
    (ckpt / models.PROVENANCE_NAME).write_text("{not json", encoding="utf-8")

    with pytest.raises(models.FlagRefused, match="cannot be read"):
        ExportRequest(model=str(ckpt), output_dir=tmp_path / "out", recipes=["none"])


@pytest.mark.parametrize("text", ["<turn|>", "<|tool_response>", "<eos>"])
def test_tune_refuses_a_gemma4_call_whose_string_holds_a_stop_token(text, tmp_path, trainer):  # noqa: F811
    """The runtime's lexer reads it back as the target, the stop token inside the
    string; trained, the model would learn to stop in the middle of a call."""
    data, declarations = _gemma4_split(
        tmp_path,
        lambda i: f'<|tool_call>call:show_map{{query:<|"|>a{text}b<|"|>}}<tool_call|>',
    )
    rows = [json.loads(line) for line in data.read_text(encoding="utf-8").splitlines()]
    data.write_text(
        "".join(
            json.dumps(r | {"target": {"name": "show_map", "args": {"query": f"a{text}b"}}}) + "\n"
            for r in rows
        ),
        encoding="utf-8",
    )

    result = run_tune(_gemma4_request(tmp_path, data, declarations))

    failed = [c for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert any(c.name == CALLS_CHECK and "generation stops at it" in c.detail for c in failed)
    assert trainer.configs == []


def test_a_gemma4_marker_in_a_nested_property_name_is_refused(tmp_path):
    """The template writes a property's name bare, at any depth."""
    path = tmp_path / "tools.json"
    path.write_text(
        json.dumps(
            _tool(
                {
                    "a": {
                        "type": "object",
                        "description": "x",
                        "properties": {'k<|"|>x': {"type": "string", "description": "z"}},
                    }
                }
            )
        ),
        encoding="utf-8",
    )

    with pytest.raises(DeclarationsError, match="Gemma 4's chat template"):
        read_declarations(path, "gemma4")
    read_declarations(path)


def test_a_packaged_tool_template_that_is_not_its_pinned_text_is_refused(tmp_path, monkeypatch):
    ckpt = _checkpoint(
        tmp_path, {"prompt_mode": "runtime_rendered", "declarations_sha256": "sha256:ab"}
    )
    monkeypatch.setitem(models.CANONICAL_TEMPLATES, models.GEMMA4_TOOL_TEMPLATE, "0" * 64)

    with pytest.raises(models.FlagRefused, match="pinned"):
        ExportRequest(model=str(ckpt), output_dir=tmp_path / "out", recipes=["none"])
