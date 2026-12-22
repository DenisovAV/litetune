"""Qwen 3 on the runtime's tool path: its call format, its declarations, its bundle template.

The facts these hold, and where they were read:

- LiteRT-LM v0.20.0 to v0.21.0 reads a `qwen3`-typed bundle's reply with
  `Qwen3DataProcessor`: the calls between `<tool_call>` and `</tool_call>`, each
  block parsed as JSON by `json_parser.rs` (an object or an array of them, `name`
  and `arguments` or `args`). It has no grammar.
- It hands the declarations to the bundle's chat template as given, so the
  template renders them. The checkpoint's own template
  (`fixtures/qwen3-0.6b-c1899de.chat_template.jinja`) and LiteRT-LM's
  (`models.QWEN3_CANONICAL_TEMPLATE`) render a prompt with declarations, and a
  call turn in a conversation, alike; the composed template (the checkpoint's
  own behind the text-parts block) renders a tool response empty.

Training renders with the first through Jinja2, as transformers does; the
runtime renders the bundle's with MiniJinja (`minijinja_runtime`).
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest
from jinja2.ext import loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment
from minijinja_runtime import minijinja_render
from test_gemma4_tools import MOBILE_ACTIONS
from test_tune import train_data, trainer  # noqa: F401 - fixtures

from litetune import models
from litetune.checks import Outcome
from litetune.declarations import DeclarationsError, read_declarations
from litetune.export import ExportRequest
from litetune.metrics import (
    ToolCall,
    call_format,
    runtime_calls,
    score_parsed,
    text_after_the_calls,
)
from litetune.prepare import control_text_held, read_rows, render_call
from litetune.prompt_mode import PromptMode
from litetune.toolpath import ToolPathBackend
from litetune.tune import CALL_PROBE_NAME, TuneRequest, run_tune

FIXTURES = Path(__file__).parent / "fixtures"
QWEN3 = "Qwen/Qwen3-0.6B"
OWN = FIXTURES / "qwen3-0.6b-c1899de.chat_template.jinja"


def _tool(properties: dict, name: str = "f") -> list:
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": "d",
                "parameters": {"type": "object", "properties": properties},
            },
        }
    ]


# Shapes Qwen's reader accepts: every one has to render alike through both templates.
# Some FunctionGemma's reader refuses, because its two renderers differ on them and
# these do not: a type in mixed case, a key FunctionGemma's formatter drops, the keys
# in an order no sort gives.
ACCEPTED_SHAPES = {
    "mobile-actions": MOBILE_ACTIONS,
    "mixed-case type": _tool({"a": {"type": "String", "description": "x"}}),
    "a key FunctionGemma drops": _tool({"a": {"type": "string", "minLength": 2}}),
    "keys out of sorted order": _tool(
        {"z": {"type": "integer", "description": "z"}, "a": {"type": "number", "maximum": 2.5}}
    ),
    "nested": _tool(
        {
            "a": {
                "type": "array",
                "items": {"type": "object", "properties": {"k": {"type": "boolean"}}},
            }
        }
    ),
    "no parameters": [{"type": "function", "function": {"name": "f", "description": "d"}}],
    "text a template could misread": _tool(
        {"a": {"type": "string", "description": 'say "hi" & <b>, привет\nline two  '}}
    ),
}


def _transformers(source: str, messages: list, **context) -> str:
    """Render as transformers 5 does (`_compile_jinja_template`): Jinja2, sandboxed, with
    its own `tojson` -- `json.dumps` with `ensure_ascii=False` and no `sort_keys`
    (transformers 5.16.1, `utils/chat_template_utils.py`) -- in place of Jinja2's, which
    sorts keys and escapes HTML."""
    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols]
    )
    env.filters["tojson"] = (
        lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: (
            json.dumps(
                x,
                ensure_ascii=ensure_ascii,
                indent=indent,
                separators=separators,
                sort_keys=sort_keys,
            )
        )
    )
    return env.from_string(source).render(messages=messages, bos_token="", **context)


def _declared(tools: list, tmp_path: Path) -> list:
    """`tools` as the reader hands them to both renderers."""
    path = tmp_path / "tools.json"
    path.write_text(json.dumps(tools), encoding="utf-8")
    return read_declarations(path, "qwen3")[0]


def _bundle_template() -> str:
    return models.canonical_template_text(models.QWEN3_CANONICAL_TEMPLATE)


def _parts(text: str) -> list:
    return [{"type": "text", "text": text}]


# -- the template -----------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(ACCEPTED_SHAPES))
def test_a_prompt_with_declarations_renders_as_training_rendered_it(name, tmp_path):
    """What the runtime renders from the bundle (MiniJinja, content as a list of
    parts) is what training rendered from the checkpoint's own template (Jinja2,
    content a string), with and without a system message."""
    tools = _declared(ACCEPTED_SHAPES[name], tmp_path)
    prompt = "Current date\n\nTurn the flashlight on."

    for system in (None, "Be brief."):
        head = [{"role": "system", "content": system}] if system else []
        trained = _transformers(
            OWN.read_text(encoding="utf-8"),
            [*head, {"role": "user", "content": prompt}],
            tools=tools,
            add_generation_prompt=True,
        )
        served = minijinja_render(
            _bundle_template(),
            [
                *([{"role": "system", "content": _parts(system)}] if system else []),
                {"role": "user", "content": _parts(prompt)},
            ],
            tools=tools,
        )

        assert served == trained
        assert served.endswith(f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n")


def test_declarations_reach_the_prompt_in_the_order_the_file_gives(tmp_path):
    """Not sorted: both renderers print the order they are handed, so the file an
    application sends is the prompt, and the one training read has to be it."""
    tools = _declared(ACCEPTED_SHAPES["keys out of sorted order"], tmp_path)
    served = minijinja_render(
        _bundle_template(), [{"role": "user", "content": _parts("x")}], tools=tools
    )

    assert list(tools[0]["function"]["parameters"]["properties"]) == ["z", "a"]
    assert '"properties": {"z": {"type": "integer", "description": "z"}, "a": ' in served


def _conversation(call: ToolCall, response: dict) -> tuple[list, list]:
    """A user message, the model's call, and the tool's response: as training's
    template takes it (content strings) and as the runtime hands it (parts)."""
    turn = {"type": "function", "function": {"name": call.name, "arguments": call.raw}}
    trained = [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "", "tool_calls": [turn]},
        {"role": "tool", "content": json.dumps(response, ensure_ascii=False)},
    ]
    served = [
        {"role": "user", "content": _parts("x")},
        {"role": "assistant", "content": [], "tool_calls": [turn]},
        {
            "role": "tool",
            "content": [{"type": "tool_response", "name": call.name, "response": response}],
        },
    ]
    return trained, served


def test_a_call_and_its_response_render_as_prepare_writes_the_call(tmp_path):
    """The call `prepare` writes is the one the checkpoint's own template renders
    for the same arguments in a conversation, and the bundle's template renders
    that conversation, the tool's response included, as the checkpoint's does."""
    tools = _declared(MOBILE_ACTIONS, tmp_path)
    call = ToolCall(
        "send_email", {"to": "a@b.c", "subject": "Hi", "body": 'Text, {with} "q", привет 💡'}
    )
    written = render_call(call, "qwen3")
    trained_messages, served_messages = _conversation(call, {"sent": True, "id": 7})

    trained = _transformers(
        OWN.read_text(encoding="utf-8"), trained_messages, tools=tools, add_generation_prompt=True
    )
    served = minijinja_render(_bundle_template(), served_messages, tools=tools)

    assert written == (
        '<tool_call>\n{"name": "send_email", "arguments": {"to": "a@b.c", "subject": "Hi", '
        '"body": "Text, {with} \\"q\\", привет 💡"}}\n</tool_call>'
    )
    assert f"<|im_start|>assistant\n{written}<|im_end|>\n" in trained
    assert '<tool_response>\n{"sent": true, "id": 7}\n</tool_response>' in trained
    assert served == trained


def test_the_composed_template_renders_a_tool_response_empty(tmp_path):
    """Why a checkpoint trained with declarations is not converted with the composed
    template, the one it would otherwise get (LiteRT-LM's being withheld from it): its
    own template keeps a message's content only when it is a string, and the runtime
    hands a tool response over as a part."""
    tools = _declared(MOBILE_ACTIONS, tmp_path)
    _, served_messages = _conversation(ToolCall("show_map", {"query": "Paris"}), {"ok": 1})
    composed = Path(models.packaged_template(models.TEXT_PARTS_BLOCK)).read_text(
        encoding="utf-8"
    ) + OWN.read_text(encoding="utf-8")

    served = minijinja_render(composed, served_messages, tools=tools)

    assert "<tool_response>\n\n</tool_response>" in served
    assert '{"ok": 1}' in minijinja_render(_bundle_template(), served_messages, tools=tools)


def test_the_probe_call_tune_asks_the_template_for_is_qwens():
    """The training script finds `prepare`'s probe text in the template's call turn
    and trains what follows it; on Qwen 3's own template that is `<|im_end|>\\n`."""
    probe = render_call(ToolCall(CALL_PROBE_NAME, {}), "qwen3")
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

    assert probe == f'<tool_call>\n{{"name": "{CALL_PROBE_NAME}", "arguments": {{}}}}\n</tool_call>'
    assert rendered.split(probe)[-1] == "<|im_end|>\n"


# -- the call format -----------------------------------------------------------


def test_qwen_calls_are_read_as_json_at_qwens_markers_only():
    qwen = '<tool_call>\n{"name": "set", "arguments": {"a": "x", "n": 3}}\n</tool_call>'
    functiongemma = "<start_function_call>call:set{a:<escape>x<escape>}<end_function_call>"

    assert runtime_calls(qwen, "qwen3") == [ToolCall("set", {"a": "x", "n": 3})]
    assert runtime_calls(functiongemma, "qwen3") == []
    assert runtime_calls(qwen) == []
    assert text_after_the_calls(qwen + "done", "qwen3") == "done"
    assert call_format("qwen3").syntax == "json"


@pytest.mark.parametrize(
    "block, calls",
    [
        # An array is its items; two blocks are two calls.
        ('[{"name": "a"}, {"name": "b", "arguments": {"k": 1}}]', [("a", {}), ("b", {"k": 1})]),
        # `args` where there is no `arguments`; `arguments` wins where both are.
        ('{"name": "a", "args": {"k": 1}}', [("a", {"k": 1})]),
        ('{"name": "a", "arguments": {"k": 2}, "args": {"k": 1}}', [("a", {"k": 2})]),
        # No arguments is `{}`.
        ('{"name": "a"}', [("a", {})]),
        # An item that is not an object is skipped, and so is a block of none.
        ('[{"name": "a"}, 3, "x"]', [("a", {})]),
        ('"just text"', []),
        ("[]", []),
        # A key given twice keeps its last value.
        ('{"name": "a", "arguments": {"k": 1, "k": 2}}', [("a", {"k": 2})]),
        # JSON whitespace around the value.
        ('\r\n\t {"name": "a"} \n', [("a", {})]),
    ],
)
def test_a_json_block_is_read_as_the_runtimes_parser_reads_it(block, calls):
    assert runtime_calls(f"<tool_call>{block}</tool_call>", "qwen3") == [
        ToolCall(name, args) for name, args in calls
    ]


@pytest.mark.parametrize(
    "block",
    [
        '{"name": ""}',
        '{"arguments": {}}',
        '{"name": 3}',
        '{"name": "a", "arguments": [1]}',
        '{"name": "a", "arguments": null}',
        '{"name": "a", "args": "k=1"}',
        '[{"name": "a"}, {"name": ""}]',
        '{"name": "a"} trailing',
        "\n\n",
        '{"name": "a", "arguments": {"x": NaN}}',
        '{"name": "a", "arguments": {"x": 1e400}}',
        '{"name": "a", "arguments": {"x": "\\ud800"}}',
        "{'name': 'a'}",
    ],
)
def test_a_json_block_the_runtime_refuses_refuses_the_reply(block):
    assert runtime_calls(f"x<tool_call>{block}</tool_call>", "qwen3") is None


def test_a_json_call_name_keeps_its_whitespace_and_scores_wrong():
    # The runtime hands an application the name as the block wrote it, and
    # " set " matches no declaration: scoring must not trim it into "set".
    calls = runtime_calls(
        '<tool_call>{"name": " set ", "arguments": {"a": " x "}}</tool_call>', "qwen3"
    )
    assert calls is not None and [c.name for c in calls] == [" set "]
    scored = score_parsed([ToolCall("set", {"a": "x"})], calls)
    assert scored.exact_match.value == 0.0
    # Argument values keep the documented trimming: the right name scores right.
    calls = runtime_calls(
        '<tool_call>{"name": "set", "arguments": {"a": " x "}}</tool_call>', "qwen3"
    )
    assert score_parsed([ToolCall("set", {"a": "x"})], calls or []).exact_match.value == 1.0


def test_an_empty_block_is_skipped_and_an_integer_past_an_i64_is_a_double():
    big = 2**63
    text = (
        f'<tool_call></tool_call><tool_call>{{"name": "a", "arguments": {{"n": {big}}}}}'
        "</tool_call>"
    )

    (call,) = runtime_calls(text, "qwen3")

    assert isinstance(call.raw["n"], float) and call.raw["n"] == float(big)


@pytest.mark.parametrize(
    "args",
    [
        {},
        {"to": "a@b.c", "subject": "Hi"},
        {"text": 'quotes " and \\ and\nnewline and \t tab, привет, 💡'},
        {"n": 3, "x": -0.5, "big": 1e20, "tiny": 1.5e-7, "b": False, "z": None},
        {"list": [1, "two", {"three": [True]}], "obj": {"k": {"j": []}}},
        {"text": "<tool_call> inside is text"},
        {"text": "<end_function_call> and <escape> are FunctionGemma's, text here"},
    ],
)
def test_prepare_writes_a_call_the_runtime_reads_back_as_written(args):
    call = ToolCall("set_thing", args)
    written = render_call(call, "qwen3")

    assert written.startswith('<tool_call>\n{"name": "set_thing", "arguments": ')
    assert written.endswith("}\n</tool_call>")
    assert runtime_calls(written, "qwen3") == [call]
    # In the order the row gives, as transformers' `tojson` writes it.
    assert list(
        json.loads(written[len("<tool_call>\n") : -len("\n</tool_call>")])["arguments"]
    ) == list(args)


def test_prepare_writes_qwens_calls_for_qwen(tmp_path):
    data = tmp_path / "rows.jsonl"
    data.write_text(
        json.dumps({"prompt": "p", "target": {"name": "set", "args": {"b": True, "a": "x"}}})
        + "\n",
        encoding="utf-8",
    )

    (row,) = read_rows(data, models.wire_format_for(QWEN3))

    assert (
        row.completion
        == '<tool_call>\n{"name": "set", "arguments": {"b": true, "a": "x"}}\n</tool_call>'
    )
    assert runtime_calls(row.completion, "qwen3") == [row.target]


@pytest.mark.parametrize("text", ["</tool_call>", "<|im_end|>", "<|endoftext|>", "<|im_start|>"])
def test_a_string_qwen_cannot_carry_is_refused_wherever_it_is(text):
    for args in ({"a": f"x{text}y"}, {"a": [{"k": f"x{text}"}]}, {f"k{text}": 1}):
        with pytest.raises(ValueError, match="does not survive inside a string"):
            render_call(ToolCall("set", args), "qwen3")
        assert control_text_held(args, "qwen3") == text


@pytest.mark.parametrize(
    "name, args, said",
    [
        ("say", {"x": math.nan}, "JSON has no number"),
        ("say", {"x": [math.inf]}, "JSON has no number"),
        ("say", {"x": 2**53 + 1}, "cannot hold exactly"),
        ("say", {"x": "\ud800"}, "lone surrogate"),
        ('sa"y', {}, "between quotes as it is"),
        ("sa\\y", {}, "between quotes as it is"),
        ("", {}, "empty name"),
    ],
)
def test_a_call_the_runtime_would_not_hand_back_as_written_is_refused(name, args, said):
    with pytest.raises(ValueError, match=said):
        render_call(ToolCall(name, args), "qwen3")


# -- the family rules -----------------------------------------------------------


@pytest.mark.parametrize("model", ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"])
def test_qwen3_records_the_tool_path(model):
    rules = models.identify(model)

    assert rules.family == "qwen-3"
    assert rules.renders_declarations
    assert rules.wire_format == "qwen3"
    assert rules.tool_path_template == models.QWEN3_CANONICAL_TEMPLATE
    assert models.wire_format_for(model).known


# -- declarations ---------------------------------------------------------------


@pytest.mark.parametrize("text", ["</tools>", "<|im_start|>", "<|im_end|>", "<|endoftext|>"])
def test_declarations_qwens_template_cannot_carry_are_refused_for_qwen(text, tmp_path):
    for tools in (
        _tool({"a": {"type": "string", "description": f"x{text}y"}}),
        _tool({f"a{text}": {"type": "string"}}),
        _tool({"a": {"type": "string", "enum": ["x", f"y{text}"]}}),
    ):
        path = tmp_path / "tools.json"
        path.write_text(json.dumps(tools), encoding="utf-8")

        with pytest.raises(DeclarationsError, match=re.escape(text)):
            read_declarations(path, "qwen3")


@pytest.mark.parametrize(
    "tools, said",
    [
        (_tool({"a": {"type": "number", "maximum": math.inf}}), "no number"),
        (_tool({}, name='f"g'), "between quotes as it is"),
        (_tool({}, name=""), "between quotes as it is"),
    ],
)
def test_declarations_the_runtime_could_not_carry_are_refused_for_qwen(tools, said, tmp_path):
    path = tmp_path / "tools.json"
    path.write_text(json.dumps(tools), encoding="utf-8")

    with pytest.raises(DeclarationsError, match=said):
        read_declarations(path, "qwen3")


@pytest.mark.parametrize("text", ["<escape>", "<start_function_declaration>", "<end_of_turn>"])
def test_functiongemmas_declaration_markers_are_text_to_qwen(text, tmp_path):
    path = tmp_path / "tools.json"
    path.write_text(
        json.dumps(_tool({"a": {"type": "string", "description": f"x{text}y"}})), encoding="utf-8"
    )

    read_declarations(path, "qwen3")
    with pytest.raises(DeclarationsError):
        read_declarations(path)


def test_qwens_declarations_are_kept_as_given_and_digested_so(tmp_path):
    """Two files with the same tools in another key order are two prompts for Qwen,
    and one for FunctionGemma, whose reader sorts both."""
    forward = tmp_path / "a.json"
    backward = tmp_path / "b.json"
    forward.write_text(
        json.dumps(
            _tool(
                {
                    "a": {"type": "string", "description": "a"},
                    "b": {"type": "string", "description": "b"},
                }
            )
        )
    )
    backward.write_text(
        json.dumps(
            _tool(
                {
                    "b": {"type": "string", "description": "b"},
                    "a": {"type": "string", "description": "a"},
                }
            )
        )
    )

    assert read_declarations(forward, "qwen3")[1] != read_declarations(backward, "qwen3")[1]
    assert read_declarations(forward)[1] == read_declarations(backward)[1]


# -- tune -----------------------------------------------------------------------


def _qwen_split(tmp_path: Path, completion) -> tuple[Path, Path]:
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
                            "properties": {
                                "query": {"type": "string", "description": "q"},
                                "a_later_key": {"type": "string"},
                            },
                        },
                    },
                }
            ]
        ),
        encoding="utf-8",
    )
    return data, declarations


def _qwen_request(tmp_path: Path, data: Path, declarations: Path, **kwargs) -> TuneRequest:
    return TuneRequest(
        model=QWEN3,
        data=data,
        output_dir=tmp_path / "tuned",
        prompt_mode=PromptMode.RUNTIME_RENDERED,
        declarations=declarations,
        **kwargs,
    )


def test_qwen_trains_its_calls_with_declarations_as_given(tmp_path, trainer):  # noqa: F811
    data, declarations = _qwen_split(
        tmp_path, lambda i: render_call(ToolCall("show_map", {"query": f"s{i}"}), "qwen3")
    )

    run_tune(_qwen_request(tmp_path, data, declarations))

    (spec,) = trainer.configs
    assert spec["call_probe"] == {
        "name": CALL_PROBE_NAME,
        "text": render_call(ToolCall(CALL_PROBE_NAME, {}), "qwen3"),
    }
    properties = spec["tools"][0]["function"]["parameters"]["properties"]
    assert list(properties) == ["query", "a_later_key"]


def test_qwen_calls_in_functiongemmas_markers_are_refused(tmp_path, trainer):  # noqa: F811
    from litetune.tune import CALLS_CHECK

    data, declarations = _qwen_split(
        tmp_path, lambda i: render_call(ToolCall("show_map", {"query": f"s{i}"}))
    )

    result = run_tune(_qwen_request(tmp_path, data, declarations))

    failed = [c for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert any(c.name == CALLS_CHECK and "reads no call in it" in c.detail for c in failed)
    assert trainer.configs == []


def test_qwen_declarations_with_an_adapter_delivery_are_refused(tmp_path, trainer):  # noqa: F811
    """The base a LoRA file runs on carries the family's usual template."""
    from litetune.tune import DELIVERY_CHECK

    data, declarations = _qwen_split(
        tmp_path, lambda i: render_call(ToolCall("show_map", {"query": f"s{i}"}), "qwen3")
    )

    result = run_tune(
        _qwen_request(tmp_path, data, declarations, method="lora", delivery="adapter")
    )

    failed = [c for c in result.checks.checks if c.outcome is Outcome.FAILED]
    # Qwen 3's tool template is the family's canonical one: the base carries it too, and
    # what refuses is that no such LoRA file has been measured.
    assert any(
        c.name == DELIVERY_CHECK and "No LoRA file of this family carrying tool calls" in c.detail
        for c in failed
    )
    assert trainer.configs == []


# -- convert --------------------------------------------------------------------


def _checkpoint(tmp_path: Path, record: dict | None) -> Path:
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(
        json.dumps({"model_type": "qwen3", "_name_or_path": QWEN3}), encoding="utf-8"
    )
    if record is not None:
        (ckpt / models.PROVENANCE_NAME).write_text(
            json.dumps({"base_model": QWEN3, **record}), encoding="utf-8"
        )
    return ckpt


def _template_flag(request: ExportRequest) -> str:
    (flag,) = [f for f in request.extra_flags if f.startswith(models.TEMPLATE_FLAG + "=")]
    return flag.split("=", 1)[1]


def test_a_checkpoint_trained_with_declarations_converts_with_litert_lms_template(tmp_path):
    ckpt = _checkpoint(
        tmp_path, {"prompt_mode": "runtime_rendered", "declarations_sha256": "sha256:ab"}
    )

    request = ExportRequest(model=str(ckpt), output_dir=tmp_path / "out", recipes=["none"])

    assert Path(_template_flag(request)) == Path(
        models.packaged_template(models.QWEN3_CANONICAL_TEMPLATE)
    )
    assert any(
        "was set by litetune" in c.detail and models.QWEN3_CANONICAL_TEMPLATE in c.detail
        for c in request.plan.checks
    )
    # Litetune's own, so not reported as a template the caller passed unchecked.
    assert not any("was passed by the caller" in text for text in request.plan.limitations)


@pytest.mark.parametrize(
    "record",
    [
        None,
        {"prompt_mode": "runtime_rendered"},
        {"prompt_mode": "prerendered", "declarations_sha256": "sha256:ab"},
    ],
)
def test_any_other_qwen3_checkpoint_converts_as_before(record, tmp_path):
    ckpt = _checkpoint(tmp_path, record)

    request = ExportRequest(model=str(ckpt), output_dir=tmp_path / "out", recipes=["none"])

    assert _template_flag(request) == models.CANONICAL_OR_COMPOSED_TEMPLATE


def test_a_template_the_caller_brings_is_still_said_to_be_theirs(tmp_path):
    ckpt = _checkpoint(tmp_path, {"prompt_mode": "runtime_rendered"})

    request = ExportRequest(
        model=str(ckpt),
        output_dir=tmp_path / "out",
        recipes=["none"],
        extra_flags=[f"{models.TEMPLATE_FLAG}={OWN}"],
    )

    assert any("was passed by the caller" in text for text in request.plan.limitations)


# -- verify ---------------------------------------------------------------------


def test_the_reference_is_read_as_json_at_qwens_markers():
    from litetune.verify import _reference_on_the_tool_path

    text = '<tool_call>\n{"name": "show_map", "arguments": {"query": "Paris"}}\n</tool_call>'

    assert _reference_on_the_tool_path([text], QWEN3) == [
        [ToolCall("show_map", {"query": "Paris"})]
    ]
    assert _reference_on_the_tool_path([text], "google/functiongemma-270m-it") == [[]]


# -- Qwen 2.5 -----------------------------------------------------------------------
#
# The same runtime (a `qwen2p5` bundle gets `Qwen3DataProcessor`) and so the same call
# format; its own template (`fixtures/qwen2.5-0.5b-instruct-7ae5576.chat_template.jinja`)
# and the bundle's (`models.QWEN25_TOOL_TEMPLATE`, LiteRT-LM's with one edit) differ from
# Qwen 3's.

QWEN25 = "Qwen/Qwen2.5-0.5B-Instruct"
OWN25 = FIXTURES / "qwen2.5-0.5b-instruct-7ae5576.chat_template.jinja"
LITERT25 = FIXTURES / "litert-lm-v0.18.0-qwen2_5.chat_template.jinja"


def _bundle_template25() -> str:
    return models.canonical_template_text(models.QWEN25_TOOL_TEMPLATE)


@pytest.mark.parametrize("name", sorted(ACCEPTED_SHAPES))
@pytest.mark.parametrize("system", [None, "Be brief."])
@pytest.mark.parametrize("with_tools", [True, False])
def test_a_qwen25_prompt_renders_as_training_rendered_it(name, system, with_tools, tmp_path):
    """With declarations and without, with a system message and without: the
    default system message the checkpoint's own template writes is there too."""
    tools = _declared(ACCEPTED_SHAPES[name], tmp_path) if with_tools else None
    prompt = "Current date\n\nTurn the flashlight on."
    head = [{"role": "system", "content": system}] if system else []
    parts_head = [{"role": "system", "content": _parts(system)}] if system else []

    trained = _transformers(
        OWN25.read_text(encoding="utf-8"),
        [*head, {"role": "user", "content": prompt}],
        tools=tools,
        add_generation_prompt=True,
    )
    served = minijinja_render(
        _bundle_template25(),
        [*parts_head, {"role": "user", "content": _parts(prompt)}],
        tools=tools,
    )

    assert served == trained
    assert served.startswith(
        "<|im_start|>system\n"
        + (system or "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.")
    )


def test_litert_lms_own_qwen25_template_drops_the_default_system_message(tmp_path):
    """Why the bundle's template carries an edit: unedited, a prompt with no system
    message is served without the one training rendered."""
    tools = _declared(MOBILE_ACTIONS, tmp_path)
    messages = [{"role": "user", "content": _parts("hi")}]

    upstream = minijinja_render(LITERT25.read_text(encoding="utf-8"), messages, tools=tools)
    ours = minijinja_render(_bundle_template25(), messages, tools=tools)

    assert upstream.startswith("<|im_start|>system\n# Tools")
    assert ours.startswith(
        "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful "
        "assistant.\n\n# Tools"
    )


def test_the_packaged_qwen25_template_is_litert_lms_file_with_its_one_edit():
    import hashlib

    header, _, body = _bundle_template25().partition(models.CANONICAL_HEADER_END)
    upstream_sha, ((before, after),) = models.CANONICAL_EDITS[models.QWEN25_TOOL_TEMPLATE]

    assert body.replace(after, before, 1) == LITERT25.read_text(encoding="utf-8")
    assert hashlib.sha256(LITERT25.read_bytes()).hexdigest() == upstream_sha
    assert "models/qwen2_5/chat_template.jinja" in header
    assert upstream_sha in header


def test_a_qwen25_call_and_its_response_render_as_prepare_writes_the_call(tmp_path):
    tools = _declared(MOBILE_ACTIONS, tmp_path)
    call = ToolCall("send_email", {"to": "a@b.c", "subject": "Hi", "body": "Text"})
    written = render_call(call, "qwen3")
    trained_messages, served_messages = _conversation(call, {"sent": True})

    trained = _transformers(
        OWN25.read_text(encoding="utf-8"), trained_messages, tools=tools, add_generation_prompt=True
    )
    served = minijinja_render(_bundle_template25(), served_messages, tools=tools)

    assert f"<|im_start|>assistant\n{written}<|im_end|>\n" in trained
    assert '<tool_response>\n{"sent": true}\n</tool_response>' in trained
    assert served == trained


def test_the_composed_qwen25_template_prints_a_tool_response_as_its_parts(tmp_path):
    tools = _declared(MOBILE_ACTIONS, tmp_path)
    _, served_messages = _conversation(ToolCall("show_map", {"query": "Paris"}), {"ok": 1})
    composed = Path(models.packaged_template(models.TEXT_PARTS_BLOCK)).read_text(
        encoding="utf-8"
    ) + OWN25.read_text(encoding="utf-8")

    served = minijinja_render(composed, served_messages, tools=tools)

    assert "<tool_response>\n[{" in served
    assert '{"ok": 1}\n</tool_response>' not in served
    assert '<tool_response>\n{"ok": 1}\n</tool_response>' in minijinja_render(
        _bundle_template25(), served_messages, tools=tools
    )


def test_the_probe_call_ends_where_qwen25s_template_ends_a_call_turn():
    probe = render_call(ToolCall(CALL_PROBE_NAME, {}), "qwen3")
    rendered = _transformers(
        OWN25.read_text(encoding="utf-8"),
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

    assert rendered.split(probe)[-1] == "<|im_end|>\n"


@pytest.mark.parametrize("model", [QWEN25, "Qwen/Qwen2.5-1.5B-Instruct"])
def test_qwen25_records_the_tool_path(model):
    rules = models.identify(model)

    assert rules.family == "qwen-2.5"
    assert rules.renders_declarations
    assert rules.wire_format == "qwen3"
    assert rules.tool_path_template == models.QWEN25_TOOL_TEMPLATE


def test_a_qwen25_checkpoint_trained_with_declarations_converts_with_the_tool_template(tmp_path):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(
        json.dumps({"model_type": "qwen2", "_name_or_path": QWEN25}), encoding="utf-8"
    )
    record = {"base_model": QWEN25, "prompt_mode": "runtime_rendered"}
    (ckpt / models.PROVENANCE_NAME).write_text(
        json.dumps(record | {"declarations_sha256": "sha256:ab"}), encoding="utf-8"
    )

    request = ExportRequest(model=str(ckpt), output_dir=tmp_path / "out", recipes=["none"])

    assert Path(_template_flag(request)) == Path(
        models.packaged_template(models.QWEN25_TOOL_TEMPLATE)
    )
    assert not any("was passed by the caller" in text for text in request.plan.limitations)

    (ckpt / models.PROVENANCE_NAME).write_text(json.dumps(record), encoding="utf-8")
    plain = ExportRequest(model=str(ckpt), output_dir=tmp_path / "out2", recipes=["none"])
    assert _template_flag(plain) == models.COMPOSED_TEMPLATE


# -- found in review ------------------------------------------------------------------


def test_two_blocks_are_their_calls_together():
    text = (
        '<tool_call>{"name": "a"}</tool_call>x<tool_call>[{"name": "b"}, {"name": "c"}]</tool_call>'
    )

    assert runtime_calls(text, "qwen3") == [ToolCall("a", {}), ToolCall("b", {}), ToolCall("c", {})]


def test_an_integer_no_double_holds_refuses_the_reply_rather_than_raising():
    """serde_json reads it as an f64 and refuses it as out of range."""
    block = '{"name": "f", "arguments": {"n": 1' + "0" * 400 + "}}"

    assert runtime_calls(f"<tool_call>{block}</tool_call>", "qwen3") is None


@pytest.mark.parametrize(
    "n, kind", [(2**63 - 1, int), (-(2**63), int), (2**63, float), (-(2**63) - 1, float)]
)
def test_an_integer_comes_back_an_integer_exactly_where_it_fits_an_i64(n, kind):
    (call,) = runtime_calls(
        f'<tool_call>{{"name": "f", "arguments": {{"n": {n}}}}}</tool_call>', "qwen3"
    )

    assert type(call.raw["n"]) is kind


@pytest.mark.parametrize("n", [2**53, -(2**53), 2**60])
def test_an_integer_a_double_holds_is_written(n):
    call = ToolCall("f", {"n": n})

    assert runtime_calls(render_call(call, "qwen3"), "qwen3") == [call]


def test_an_integer_past_a_double_is_refused_not_raised():
    with pytest.raises(ValueError, match="cannot hold exactly"):
        render_call(ToolCall("f", {"n": 10**400}), "qwen3")


@pytest.mark.parametrize("text", ["</tool_call>", "<|im_end|>", "<|im_start|>", "<|endoftext|>"])
def test_a_tool_name_holding_control_text_is_refused(text, tmp_path):
    name = f"a{text}b"
    with pytest.raises(ValueError, match="does not survive inside a string"):
        render_call(ToolCall(name, {}), "qwen3")
    path = tmp_path / "tools.json"
    path.write_text(json.dumps(_tool({}, name=name)), encoding="utf-8")
    with pytest.raises(DeclarationsError, match="Rename it"):
        read_declarations(path, "qwen3")


@pytest.mark.parametrize("name", ["get-weather", "a.b", "café", "1st_tool"])
def test_a_name_the_fc_syntax_refuses_is_a_qwen_name(name, tmp_path):
    """Qwen's calls are JSON: any name its templates can write between quotes."""
    path = tmp_path / "tools.json"
    path.write_text(json.dumps(_tool({}, name=name)), encoding="utf-8")

    read_declarations(path, "qwen3")
    call = ToolCall(name, {"k": 1})
    assert runtime_calls(render_call(call, "qwen3"), "qwen3") == [call]


def test_a_lone_surrogate_in_qwen_declarations_is_refused(tmp_path):
    path = tmp_path / "tools.json"
    path.write_text(
        json.dumps(_tool({"a": {"type": "string", "description": "x\ud800"}})), encoding="utf-8"
    )

    with pytest.raises(DeclarationsError, match="not valid Unicode"):
        read_declarations(path, "qwen3")


def test_nan_in_qwen_declarations_is_refused(tmp_path):
    path = tmp_path / "tools.json"
    path.write_text(
        '[{"type": "function", "function": {"name": "f", "description": "d", '
        '"parameters": {"type": "object", "properties": {"a": {"type": "number", '
        '"minimum": NaN}}}}}]',
        encoding="utf-8",
    )

    with pytest.raises(DeclarationsError, match="no number"):
        read_declarations(path, "qwen3")


def test_bundle_ships_qwens_declarations_as_written_and_refuses_another_order(tmp_path):
    """The training record names the file as written; the same tools in another key
    order are another prompt for Qwen."""
    from test_bundle import a_contract

    from litetune.bundle import BundleRequest, build_bundle

    model = tmp_path / "model.litertlm"
    model.write_bytes(b"\0" * 4096)
    written = tmp_path / "tools.json"
    written.write_text(
        json.dumps(_tool({"z": {"type": "string"}, "a": {"type": "string"}})), encoding="utf-8"
    )
    digest = read_declarations(written, "qwen3")[1]

    def build(declarations, out):
        return build_bundle(
            BundleRequest(
                output_dir=tmp_path / out,
                model=model,
                declarations=declarations,
                contract=a_contract(
                    prompt_mode=PromptMode.RUNTIME_RENDERED,
                    base_model=QWEN3,
                    declarations_sha256=digest,
                ),
            )
        )

    shipped = build(written, "ok")
    assert not any(c.outcome is Outcome.FAILED for c in shipped.checks.checks if "declar" in c.name)
    properties = json.loads((tmp_path / "ok" / "declarations.json").read_text(encoding="utf-8"))[0][
        "function"
    ]["parameters"]["properties"]
    assert list(properties) == ["z", "a"]

    reordered = tmp_path / "reordered.json"
    reordered.write_text(
        json.dumps(_tool({"a": {"type": "string"}, "z": {"type": "string"}})), encoding="utf-8"
    )
    refused = build(reordered, "no")
    assert any(c.outcome is Outcome.FAILED and "declar" in c.name for c in refused.checks.checks)


def test_a_qwen25_checkpoint_whose_record_cannot_be_read_is_refused(tmp_path):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(
        json.dumps({"model_type": "qwen2", "_name_or_path": QWEN25}), encoding="utf-8"
    )
    (ckpt / models.PROVENANCE_NAME).write_text("{not json", encoding="utf-8")

    with pytest.raises(models.FlagRefused, match=re.escape(models.QWEN25_TOOL_TEMPLATE)):
        ExportRequest(model=str(ckpt), output_dir=tmp_path / "out", recipes=["none"])


def test_qwen25_declarations_with_an_adapter_delivery_are_refused(tmp_path, trainer):  # noqa: F811
    from litetune.tune import DELIVERY_CHECK

    data, declarations = _qwen_split(
        tmp_path, lambda i: render_call(ToolCall("show_map", {"query": f"s{i}"}), "qwen3")
    )
    request = TuneRequest(
        model=QWEN25,
        data=data,
        output_dir=tmp_path / "tuned",
        prompt_mode=PromptMode.RUNTIME_RENDERED,
        declarations=declarations,
        method="lora",
        delivery="adapter",
    )

    result = run_tune(request)

    failed = [c for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert any(c.name == DELIVERY_CHECK and models.QWEN25_TOOL_TEMPLATE in c.detail for c in failed)
    assert trainer.configs == []


def _nested(depth: int) -> object:
    value: object = 0
    for _ in range(depth):
        value = [value]
    return value


def test_json_nested_past_serde_jsons_limit_is_refused_on_both_sides():
    """serde_json reads 127 levels of arrays and objects and refuses 128: the call's
    object, its arguments' object, then 125 or 126 arrays."""
    deepest = ToolCall("f", {"x": _nested(125)})
    assert runtime_calls(render_call(deepest, "qwen3"), "qwen3") == [deepest]
    too_deep = json.dumps({"name": "f", "arguments": {"x": _nested(126)}})
    assert runtime_calls(f"<tool_call>{too_deep}</tool_call>", "qwen3") is None
    with pytest.raises(ValueError, match="recursion limit"):
        render_call(ToolCall("f", {"x": _nested(126)}), "qwen3")


@pytest.mark.parametrize(
    "reference, typed", [("Qwen/Qwen3-0.6B", "qwen3"), ("Qwen/Qwen2.5-0.5B-Instruct", "qwen2p5")]
)
def test_verify_measures_qwen_on_the_tool_path_holding_the_bundle_to_its_type(
    reference, typed, tmp_path
):
    """The exporter writes the type; verify refuses to measure a bundle typed otherwise,
    whose reader would hand every call back as text -- and convert writes nothing."""
    from litetune.verify import VerifyRequest, build_backends

    request = VerifyRequest(
        model=tmp_path / "model.litertlm",
        reference=reference,
        data=tmp_path / "heldout.jsonl",
        prompt_mode=PromptMode.RUNTIME_RENDERED,
    )

    candidate = build_backends(request, declarations=MOBILE_ACTIONS).candidate
    assert isinstance(candidate, ToolPathBackend)
    assert candidate.model_type == typed
    rules = models.identify(reference)
    assert rules.tool_path_model_type == typed and rules.bundle_model_type is None


@pytest.mark.parametrize("typed", ["qwen3", "qwen2p5"])
def test_the_grammar_mode_is_refused_on_a_bundle_typed_for_qwen(
    typed, tmp_path, monkeypatch, capsys
):
    """LiteRT-LM's Qwen reader builds no grammar and decodes without one; the grammar-on
    mode is said as that, whatever the tokenizer, before any conversation."""
    from test_toolpath import SCRIPT, FakeRuntime, _reply
    from test_toolpath import _run as run_script

    runtime = FakeRuntime(replies=[_reply("show_map", {})])

    code, out = run_script(runtime, tmp_path, monkeypatch, model_type=typed, constrained=True)

    assert code == SCRIPT["CREATE_REFUSED"]
    assert not out.exists() and runtime.conversations == []
    assert f"the bundle is typed {typed}, and LiteRT-LM's Qwen reader" in capsys.readouterr().err


def test_the_grammar_off_mode_runs_on_a_bundle_typed_for_qwen(tmp_path, monkeypatch):
    from test_toolpath import FakeRuntime, _reply
    from test_toolpath import _run as run_script

    runtime = FakeRuntime(replies=[_reply("show_map", {})])

    code, out = run_script(runtime, tmp_path, monkeypatch, model_type="qwen3", constrained=False)

    assert code == 0 and out.exists()


@pytest.mark.parametrize(
    "replaced",
    ['"\\ud800"', "1" + "0" * 400, json.dumps(_nested(127)), "NaN"],
)
def test_a_value_a_later_key_replaces_still_refuses_the_block(replaced):
    """serde_json reads every value of an object, so one it refuses refuses the block even
    where a later value of the same key would have replaced it."""
    block = '{"name": "a", "arguments": {"x": ' + replaced + '}, "arguments": {}}'

    assert runtime_calls(f"<tool_call>{block}</tool_call>", "qwen3") is None
    assert runtime_calls(
        '<tool_call>{"name": "a", "arguments": {"x": 1}, "arguments": {}}</tool_call>', "qwen3"
    ) == [ToolCall("a", {})]
