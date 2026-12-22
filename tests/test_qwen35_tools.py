"""Qwen 3.5 on the runtime's tool path: its call format, declarations and bundle.

The facts these hold, and where they were read:

- A Qwen 3.5 bundle is typed `generic_model`. LiteRT-LM's `GenericDataProcessor`
  reads a reply's calls only where the bundle's LlmMetadata carries a
  `tool_call_config` (`generic_data_processor.cc`, v0.20.2): it cuts the reply at
  the config's fences and reads each block with its two regexes
  (`parser_utils.cc`, `ParseRegexExpression`), handing a value over as read where
  its property is declared `string` (`IsStringParameter`) and reading any other
  as JSON where it parses. The fences and regexes are LiteRT-LM's own
  `models/qwen3_5/LlmMetadataProto.pbtext`'s; `convert litertlm` writes them into
  the bundle (tests/test_export.py holds the repack).
- It hands the declarations to the bundle's chat template as given. The
  checkpoint's own template (`fixtures/qwen3.5-0.8b-2fc0636.chat_template.jinja`)
  and the packaged one the bundle carries (`models.QWEN35_CANONICAL_TEMPLATE`)
  render a prompt with declarations alike, and what the runtime appends for a
  tool response or a next message is what the checkpoint's own renders there.

Training renders with the first through Jinja2, as transformers does; the
runtime renders the bundle's with MiniJinja (`minijinja_runtime`).
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest
from minijinja_runtime import minijinja_render
from test_gemma4_tools import MOBILE_ACTIONS
from test_lfm_tools import _transformers
from test_toolpath import TOOLS, FakeRuntime, _exec, _fake_litert_lm, _reply
from test_tune import train_data, trainer  # noqa: F401 - fixtures

from litetune import models
from litetune.checks import Outcome
from litetune.declarations import DeclarationsError, read_declarations
from litetune.export import ExportRequest
from litetune.metrics import (
    QWEN35_CALLS,
    ToolCall,
    nlohmann_json_value,
    python_regex,
    runtime_calls,
    string_parameter,
    text_after_the_calls,
    tool_call_config_bytes,
    tool_call_config_fields,
)
from litetune.prepare import control_text_held, read_rows, render_call
from litetune.prompt_mode import PromptMode
from litetune.toolpath import _TOOL_PATH_SCRIPT, ToolPathBackend
from litetune.tune import CALL_PROBE_NAME, CALLS_CHECK, TuneRequest, run_tune

FIXTURES = Path(__file__).parent / "fixtures"
QWEN35 = "Qwen/Qwen3.5-0.8B"
OWN = FIXTURES / "qwen3.5-0.8b-2fc0636.chat_template.jinja"

# LiteRT-LM v0.20.2's `models/qwen3_5/LlmMetadataProto.pbtext`, field for field.
LITERT_LM_CONFIG = {
    "fence_start": "<tool_call>",
    "fence_end": "</tool_call>",
    "tool_call_regex": "(?s)<function=([^>]+)>(.*?)</function>",
    "argument_regex": "(?s)<parameter=([^>]+)>\\s*(.*?)\\s*</parameter>",
}
# The same config serialized by protobuf in the runtime environment's litert-lm-builder
# 0.20.0 (lora_project/measurements/2026-12-15-qwen35-tools/research/tcc_qwen35.hex).
LITERT_LM_CONFIG_HEX = (
    "0a0b3c746f6f6c5f63616c6c3e120c3c2f746f6f6c5f63616c6c3e1a580a26283f73293c66756e6374696f"
    "6e3d285b5e3e5d2b293e282e2a3f293c2f66756e6374696f6e3e122e283f73293c706172616d657465723d"
    "285b5e3e5d2b293e5c732a282e2a3f295c732a3c2f706172616d657465723e"
)


def _tool(properties: dict, required: list | None = None, name: str = "f") -> list:
    parameters: dict = {"type": "object", "properties": properties}
    if required:
        parameters["required"] = required
    return [
        {
            "type": "function",
            "function": {"name": name, "description": "d", "parameters": parameters},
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
    "no parameters": [{"type": "function", "function": {"name": "f", "description": "d"}}],
    "text a template could misread": _tool(
        {"a": {"type": "string", "description": 'say "hi" & <b>, привет\nline two  '}}
    ),
}

# Declarations for the call-turn tests: one property of each type a value is written in.
TIMER = _tool(
    {
        "label": {"type": "string", "description": "l"},
        "minutes": {"type": "integer", "description": "m"},
        "ratio": {"type": "number", "description": "r"},
        "on": {"type": "boolean", "description": "o"},
        "tags": {"type": "array", "description": "t", "items": {"type": "string"}},
        "meta": {
            "type": "object",
            "description": "m",
            "properties": {"k": {"type": "string", "description": "k"}},
        },
    },
    name="set_timer",
)


def _bundle_template() -> str:
    return models.canonical_template_text(models.QWEN35_CANONICAL_TEMPLATE)


def _declared(tools: list, tmp_path: Path) -> list:
    """`tools` as the reader hands them to both renderers: checked and in declared order."""
    path = tmp_path / "tools.json"
    path.write_text(json.dumps(tools), encoding="utf-8")
    return read_declarations(path, "qwen35")[0]


def _turn(call: ToolCall) -> dict:
    return {"type": "function", "function": {"name": call.name, "arguments": call.raw}}


def _served(messages: list, tools: list, add_generation_prompt: bool) -> str:
    """The bundle's template as the runtime renders it: content as a list of parts."""
    runtime = []
    for message in messages:
        if message["role"] == "tool":
            runtime.append(
                {
                    "role": "tool",
                    "content": [
                        {"type": "tool_response", "name": "set_timer", "response": message["json"]}
                    ],
                }
            )
            continue
        parts = [{"type": "text", "text": message["content"]}] if message.get("content") else []
        runtime.append({**{k: v for k, v in message.items() if k != "content"}, "content": parts})
    return minijinja_render(
        _bundle_template(), runtime, add_generation_prompt=add_generation_prompt, tools=tools
    )


# The checkpoints' own templates `tune` renders with, and the thinking it hands them
# (`ModelRules.enable_thinking`): the 0.8B's, which the 2B ships byte for byte, with none,
# and the 4B's, which the 9B, 27B and 35B-A3B ship byte for byte, with thinking off.
TRAINED_BY = {
    "0.8b": (OWN, {}),
    "4b": (FIXTURES / "qwen3.5-4b-851bf6e.chat_template.jinja", {"enable_thinking": False}),
}


@pytest.fixture(params=sorted(TRAINED_BY))
def trained_by(request):
    return TRAINED_BY[request.param]


def _trained(trained_by, messages: list, tools: list, add_generation_prompt: bool) -> str:
    """The checkpoint's own template as transformers renders it: content a string."""
    hf = []
    for message in messages:
        if message["role"] == "tool":
            hf.append({"role": "tool", "content": json.dumps(message["json"], ensure_ascii=False)})
        else:
            hf.append({k: v for k, v in message.items() if k != "json"})
    own, thinking = trained_by
    return _transformers(
        own.read_text(encoding="utf-8"),
        hf,
        tools=tools,
        add_generation_prompt=add_generation_prompt,
        **thinking,
    )


# -- the templates ------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(ACCEPTED_SHAPES))
def test_a_prompt_with_declarations_renders_as_training_rendered_it(trained_by, name, tmp_path):
    tools = _declared(ACCEPTED_SHAPES[name], tmp_path)
    prompt = "Current date\n\nTurn the flashlight on."
    messages = [{"role": "user", "content": prompt}]

    trained = _trained(trained_by, messages, tools, add_generation_prompt=True)
    served = _served(messages, tools, add_generation_prompt=True)

    assert served == trained
    assert served.startswith("<|im_start|>system\n# Tools\n\nYou have access to the following")
    assert served.endswith(
        f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


ARGUMENTS = [
    {"label": "tea"},
    {"label": "Text, {with} braces and <b>tags</b>\nover two lines", "minutes": 5},
    {"minutes": -3, "ratio": 1.5, "tags": ["a", "b c"], "meta": {"k": "v", "n": [1, 2]}},
    {"label": "привет", "meta": {}},
    {"meta": {"k": "привет «x»"}, "tags": ["日本"]},
    # What tojson implementations differ on: HTML characters, exponents, key order.
    {"meta": {"k": "<b>&'x\"y"}, "tags": ["1e-07", "<i>"]},
    {"meta": {"z": 1e-07, "a": 1e20}},
]


@pytest.mark.parametrize("args", ARGUMENTS)
def test_a_call_turn_renders_as_prepare_writes_it(trained_by, args, tmp_path):
    """The call `prepare` writes is the one both templates write for the same arguments,
    and what follows it in the checkpoint's own template -- the ending `tune` trains a
    call with -- is `<|im_end|>`, the bundle's stop token."""
    tools = _declared(TIMER, tmp_path)
    call = ToolCall("set_timer", args)
    written = render_call(call, "qwen35")
    ordered = ToolCall(call.name, {key: call.raw[key] for key in sorted(call.raw)})
    messages = [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "", "tool_calls": [_turn(ordered)]},
    ]

    trained = _trained(trained_by, messages, tools, add_generation_prompt=False)
    served = _served(messages, tools, add_generation_prompt=False)

    assert trained.endswith(
        "<|im_start|>assistant\n<think>\n\n</think>\n\n" + written + "<|im_end|>\n"
    )
    assert served.endswith("<|im_start|>assistant\n" + written + "<|im_end|>\n")
    assert runtime_calls(written, "qwen35", tools) == [call]


def test_the_templates_write_a_boolean_otherwise_and_prepare_writes_json(trained_by, tmp_path):
    """Why a trained boolean is not the checkpoint's spelling: Jinja2 writes `True`,
    which the runtime hands back as text; MiniJinja, the bundle's renderer, and
    `prepare` write `true`, which it reads as the boolean."""
    tools = _declared(TIMER, tmp_path)
    call = ToolCall("set_timer", {"on": True})
    messages = [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "", "tool_calls": [_turn(call)]},
    ]

    assert "<parameter=on>\nTrue\n</parameter>" in _trained(trained_by, messages, tools, False)
    assert "<parameter=on>\ntrue\n</parameter>" in _served(messages, tools, False)
    assert "<parameter=on>\ntrue\n</parameter>" in render_call(call, "qwen35")
    reply = _trained(trained_by, messages, tools, False).split("</think>\n\n")[-1]
    assert runtime_calls(reply, "qwen35", tools) == [ToolCall("set_timer", {"on": "True"})]


@pytest.mark.parametrize("value", [5.0, 1e20, 1e-07, 0.1, -2.5e-12])
def test_a_float_is_written_as_the_bundles_template_writes_it(value, tmp_path):
    """In plain decimal, as MiniJinja writes a float of the history, where Jinja2
    writes `1e-07`: both read back as the same double."""
    tools = _declared(TIMER, tmp_path)
    call = ToolCall("set_timer", {"ratio": value})
    messages = [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "", "tool_calls": [_turn(call)]},
    ]

    written = render_call(call, "qwen35")

    assert written in _served(messages, tools, False)
    assert runtime_calls(written, "qwen35", tools) == [call]


def test_what_the_runtime_appends_for_a_tool_response_is_what_training_renders(
    trained_by, tmp_path
):
    """The runtime renders the conversation again and sends what is new: after a
    call, the tool response turn and the next generation prompt, which the
    checkpoint's own template renders there too."""
    tools = _declared(TIMER, tmp_path)
    call = ToolCall("set_timer", {"label": "tea", "minutes": 5})
    history = [
        {"role": "user", "content": "Set a tea timer for 5 minutes."},
        {"role": "assistant", "content": "", "tool_calls": [_turn(call)]},
    ]
    response = {"role": "tool", "json": {"status": "started", "left": 300}}

    before = _served(history, tools, add_generation_prompt=False)
    after = _served([*history, response], tools, add_generation_prompt=True)
    trained = _trained(trained_by, [*history, response], tools, add_generation_prompt=True)

    assert after.startswith(before)
    sent = after[len(before) :]
    assert sent == (
        '<|im_start|>user\n<tool_response>\n{"status": "started", "left": 300}\n'
        "</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    assert trained.endswith(render_call(call, "qwen35") + "<|im_end|>\n" + sent)


def test_two_calls_and_two_responses_render_alike(trained_by, tmp_path):
    tools = _declared(TIMER, tmp_path)
    first = ToolCall("set_timer", {"label": "tea"})
    second = ToolCall("set_timer", {"label": "eggs"})
    history = [
        {"role": "user", "content": "Two timers."},
        {"role": "assistant", "content": "", "tool_calls": [_turn(first), _turn(second)]},
    ]
    responses = [{"role": "tool", "json": {"n": 1}}, {"role": "tool", "json": {"n": 2}}]

    before = _served(history, tools, add_generation_prompt=False)
    after = _served([*history, *responses], tools, add_generation_prompt=True)
    trained = _trained(trained_by, [*history, *responses], tools, add_generation_prompt=True)
    both = render_call(first, "qwen35") + "\n" + render_call(second, "qwen35")

    sent = after[len(before) :]
    assert after.startswith(before)
    assert sent.startswith(
        '<|im_start|>user\n<tool_response>\n{"n": 1}\n</tool_response>\n'
        '<tool_response>\n{"n": 2}\n</tool_response><|im_end|>\n'
    )
    assert trained.endswith(both + "<|im_end|>\n" + sent)
    assert before.endswith(both + "<|im_end|>\n")
    assert runtime_calls(both, "qwen35", tools) == [first, second]


def test_the_next_message_of_a_conversation_is_sent_as_training_renders_it(trained_by, tmp_path):
    tools = _declared(TIMER, tmp_path)
    call = ToolCall("set_timer", {"label": "tea"})
    history = [
        {"role": "user", "content": "Set a tea timer."},
        {"role": "assistant", "content": "", "tool_calls": [_turn(call)]},
        {"role": "tool", "json": {"status": "started"}},
        {"role": "assistant", "content": "It is set."},
    ]
    nxt = {"role": "user", "content": "And one for eggs?"}

    before = _served(history, tools, add_generation_prompt=False)
    after = _served([*history, nxt], tools, add_generation_prompt=True)
    trained = _trained(trained_by, [*history, nxt], tools, add_generation_prompt=True)

    sent = after[len(before) :]
    assert after.startswith(before)
    assert sent == (
        "<|im_start|>user\nAnd one for eggs?<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    assert trained.endswith("It is set.<|im_end|>\n" + sent)


def test_text_before_a_call_is_one_newline_in_the_bundles_history_and_two_in_trainings(
    trained_by, tmp_path
):
    """Where the two templates part: a call after text. Training writes no text
    before a call (`tune` holds every call row to the call alone), so this is the
    history's spelling only, and the runtime reads either."""
    tools = _declared(TIMER, tmp_path)
    call = ToolCall("set_timer", {"label": "tea"})
    messages = [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "Sure.", "tool_calls": [_turn(call)]},
    ]
    written = render_call(call, "qwen35")

    assert "Sure.\n\n" + written in _trained(trained_by, messages, tools, False)
    assert "Sure.\n" + written in _served(messages, tools, False)
    assert "Sure.\n\n" + written not in _served(messages, tools, False)
    assert runtime_calls("Sure.\n\n" + written, "qwen35", tools) == [call]


def test_the_probe_call_tune_asks_the_template_for_is_qwen35s():
    """The training script finds `prepare`'s probe text in the template's call turn
    and trains what follows it: `<|im_end|>`, the token generation stops at."""
    probe = render_call(ToolCall(CALL_PROBE_NAME, {}), "qwen35")
    rendered = _transformers(
        OWN.read_text(encoding="utf-8"),
        [
            {"role": "user", "content": "x"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"type": "function", "function": {"name": CALL_PROBE_NAME, "arguments": {}}}
                ],
            },
        ],
        add_generation_prompt=False,
    )

    assert probe == f"<tool_call>\n<function={CALL_PROBE_NAME}>\n</function>\n</tool_call>"
    assert rendered.split(probe)[-1] == "<|im_end|>\n"


# -- the call format -------------------------------------------------------------------


def test_the_call_format_is_litert_lms_own_config():
    assert tool_call_config_fields(QWEN35_CALLS) == LITERT_LM_CONFIG
    assert tool_call_config_bytes(QWEN35_CALLS).hex() == LITERT_LM_CONFIG_HEX


def test_a_format_read_by_its_data_processor_has_no_config():
    from litetune.metrics import GEMMA4_CALLS

    with pytest.raises(ValueError, match="read by its data processor"):
        tool_call_config_fields(GEMMA4_CALLS)


def test_re2_whitespace_is_not_pythons():
    """RE2's `\\s` is `[\\t\\n\\f\\r ]`: no `\\v`, no Unicode space."""
    pattern = python_regex(QWEN35_CALLS.argument_regex)

    assert pattern.fullmatch("<parameter=k>\v x \x0b</parameter>").group(2) == "\v x \x0b"
    assert pattern.fullmatch("<parameter=k>\t\n\f\r x \t\n\f\r</parameter>").group(2) == "x"
    assert pattern.fullmatch("<parameter=k> x </parameter>").group(2) == " x "


def _block(name: str, *params: tuple[str, str]) -> str:
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params)
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


@pytest.mark.parametrize(
    ("params", "read"),
    [
        # A string property: the text, whatever it reads as.
        ((("label", "5"),), {"label": "5"}),
        ((("label", '{"a": 1}'),), {"label": '{"a": 1}'}),
        # Any other: JSON where it parses, the text where it does not.
        ((("minutes", "5"),), {"minutes": 5}),
        ((("minutes", "five"),), {"minutes": "five"}),
        ((("on", "true"),), {"on": True}),
        ((("on", "True"),), {"on": "True"}),
        ((("meta", '{"k": [1, null]}'),), {"meta": {"k": [1, None]}}),
        ((("ratio", "NaN"),), {"ratio": "NaN"}),
        # A number past a double's range is nlohmann's parse error: the text.
        ((("ratio", "1e400"),), {"ratio": "1e400"}),
        ((("minutes", "1" * 400),), {"minutes": "1" * 400}),
        ((("minutes", str(2**64)),), {"minutes": float(2**64)}),
        ((("minutes", str(2**64 - 1)),), {"minutes": 2**64 - 1}),
        ((("minutes", str(-(2**63) - 1)),), {"minutes": float(-(2**63) - 1)}),
        ((("label", ""),), {"label": ""}),
        ((("minutes", ""),), {"minutes": ""}),
        ((("minutes", '"\\ud800"'),), {"minutes": '"\\ud800"'}),
        # A key given twice keeps its last value.
        ((("label", "a"), ("label", "b")), {"label": "b"}),
        # A key no declaration names is read as JSON.
        ((("extra", "7"),), {"extra": 7}),
    ],
)
def test_a_value_is_read_as_the_runtime_types_it(params, read):
    assert runtime_calls(_block("set_timer", *params), "qwen35", TIMER) == [
        ToolCall("set_timer", read)
    ]


def test_a_string_type_is_compared_without_case():
    """google/mobile-actions declares `STRING`, as the runtime's `EqualsIgnoreCase` reads."""
    assert runtime_calls(_block("send_email", ("to", "7")), "qwen35", MOBILE_ACTIONS) == [
        ToolCall("send_email", {"to": "7"})
    ]


def test_a_tool_no_declaration_names_has_every_value_read_as_json():
    assert runtime_calls(_block("other", ("label", "5")), "qwen35", TIMER) == [
        ToolCall("other", {"label": 5})
    ]


@pytest.mark.parametrize(
    ("tools", "string"),
    [
        (_tool({"a": {"type": "String"}}), True),
        (_tool({"a": {"type": ["string", "null"]}}), False),
        (_tool({"a": {"description": "no type"}}), False),
        (_tool({"a": "string"}), False),
        ([{"name": "f", "parameters": {"properties": {"a": {"type": "string"}}}}], True),
        (
            [{"type": "function", "function": {"name": "g"}}, *_tool({"a": {"type": "string"}})],
            True,
        ),
        ([*_tool({"b": {"type": "string"}}), *_tool({"a": {"type": "string"}})], True),
        ([*_tool({"a": {"type": "integer"}}), *_tool({"a": {"type": "string"}})], False),
        (["not a tool", *_tool({"a": {"type": "string"}})], True),
        (_tool({"a": {"type": "string"}}, name="g"), False),
    ],
)
def test_string_parameter_reads_the_declarations_as_is_string_parameter_does(tools, string):
    assert string_parameter(tools, "f", "a") is string


@pytest.mark.parametrize(
    ("text", "read"),
    [
        # Names and keys lose ASCII whitespace, \v included, which RE2's `\s` is not.
        (
            "<tool_call><function=\v set_timer\n><parameter= label\t>tea</parameter>"
            "</function></tool_call>",
            [ToolCall("set_timer", {"label": "tea"})],
        ),
        # A key loses a \v too, which a call's name would lose anyway.
        (
            "<tool_call><function=set_timer><parameter=\vlabel\v>tea</parameter>"
            "</function></tool_call>",
            [ToolCall("set_timer", {"label": "tea"})],
        ),
        # A value keeps a \v the argument regex does not trim.
        (
            "<tool_call><function=set_timer><parameter=label>\vtea\v</parameter></function></tool_call>",
            [ToolCall("set_timer", {"label": "\vtea\v"})],
        ),
        # Text around and between calls is not read; two calls in one block are two.
        (
            "I will.\n\n<tool_call>x<function=set_timer></function>y"
            "<function=set_timer><parameter=minutes>1</parameter>z</function></tool_call>",
            [ToolCall("set_timer", {}), ToolCall("set_timer", {"minutes": 1})],
        ),
        # A value ends at the first `</parameter>`, a call at the first `</function>`.
        (
            "<tool_call><function=set_timer><parameter=label>a</parameter>b</parameter>"
            "</function></tool_call>",
            [ToolCall("set_timer", {"label": "a"})],
        ),
        # A block of whitespace alone is no call; a block with no call fails the reply.
        ("<tool_call>\n \t</tool_call>", []),
        ("<tool_call>set_timer()</tool_call>", None),
        ("<tool_call><function=set_timer></tool_call>", None),
        # Two blocks are two calls; a block the regex cannot read fails the whole reply.
        (
            "<tool_call><function=a></function></tool_call>"
            "<tool_call><function=b></function></tool_call>",
            [ToolCall("a", {}), ToolCall("b", {})],
        ),
        (
            "<tool_call><function=a></function></tool_call><tool_call>no</tool_call>",
            None,
        ),
        # Outside the fences a call is text.
        ("<function=a></function>", []),
    ],
)
def test_a_reply_is_read_as_the_runtime_reads_it(text, read):
    assert runtime_calls(text, "qwen35", TIMER) == read


def test_the_reader_will_not_read_without_the_declarations():
    with pytest.raises(ValueError, match="none were given"):
        runtime_calls(_block("set_timer", ("label", "x")), "qwen35")


def test_text_after_the_call_is_the_replys():
    text = render_call(ToolCall("set_timer", {"label": "tea"}), "qwen35") + "Done."

    assert text_after_the_calls(text, "qwen35") == "Done."


def test_json_value_reads_as_nlohmann_reads():
    assert nlohmann_json_value(" [1, 2.5, true] ") == (True, [1, 2.5, True])
    assert nlohmann_json_value("Infinity") == (False, None)
    assert nlohmann_json_value("-Infinity") == (False, None)
    assert nlohmann_json_value('{"a": "\\udc00"}') == (False, None)
    assert nlohmann_json_value('{"\\udc00": 1}') == (False, None)
    assert nlohmann_json_value('[["\\ud800"]]') == (False, None)
    assert nlohmann_json_value('{"a": [1e999]}') == (False, None)
    assert nlohmann_json_value("1" * 400) == (False, None)
    assert nlohmann_json_value("1" * 300) == (True, float("1" * 300))
    # A repeated key's earlier value is read too, and refuses the text where it would.
    assert nlohmann_json_value('{"x": 1e999, "x": 0}') == (False, None)
    assert nlohmann_json_value('{"x": "\\ud800", "x": 0}') == (False, None)
    assert nlohmann_json_value('{"x": 1, "x": 2}') == (True, {"x": 2})
    assert nlohmann_json_value("[" * 5000 + "]" * 5000) == (False, None)
    assert nlohmann_json_value(str(2**63)) == (True, 2**63)
    assert nlohmann_json_value(str(-(2**63))) == (True, -(2**63))


# -- prepare's writer -------------------------------------------------------------------


def test_prepare_writes_the_templates_spelling():
    call = ToolCall("set_timer", {"minutes": 5, "label": "tea"})

    assert render_call(call, "qwen35") == (
        "<tool_call>\n<function=set_timer>\n"
        "<parameter=label>\ntea\n</parameter>\n"
        "<parameter=minutes>\n5\n</parameter>\n"
        "</function>\n</tool_call>"
    )


@pytest.mark.parametrize(
    "args",
    [
        {"label": "multi\nline value with </b> and <parameter=x> inside"},
        {"on": False, "minutes": 0, "ratio": -0.5},
        {"tags": [], "meta": {"nested": {"deep": ["x", 1, True, None]}}},
        {"label": "<tool_call> is text inside a block"},
    ],
)
def test_a_call_prepare_writes_comes_back_from_the_runtime_as_written(args):
    call = ToolCall("set_timer", args)

    assert runtime_calls(render_call(call, "qwen35"), "qwen35", TIMER) == [call]


@pytest.mark.parametrize("text", ["</parameter>", "</function>", "</tool_call>", "<|im_end|>"])
def test_a_string_argument_qwen35_cannot_carry_is_refused(text):
    with pytest.raises(ValueError, match="does not survive inside a value"):
        render_call(ToolCall("set_timer", {"label": f"x{text}y"}), "qwen35")
    with pytest.raises(ValueError, match="does not survive inside a value"):
        render_call(ToolCall("set_timer", {"meta": {f"k{text}": 1}}), "qwen35")
    with pytest.raises(ValueError, match="does not survive inside a value"):
        render_call(ToolCall("set_timer", {"tags": [f"x{text}"]}), "qwen35")
    assert control_text_held({"a": [f"x{text}"]}, "qwen35") == text


@pytest.mark.parametrize("value", [" x", "x ", "\nx", "x\t", "\rx", "x\f"])
def test_a_string_the_runtime_would_trim_is_refused(value):
    with pytest.raises(ValueError, match="begins or ends in whitespace"):
        render_call(ToolCall("set_timer", {"label": value}), "qwen35")


def test_a_string_with_a_vertical_tab_at_an_end_is_written():
    """RE2's `\\s` does not take `\\v`, so the runtime hands it back."""
    call = ToolCall("set_timer", {"label": "\vx"})

    assert runtime_calls(render_call(call, "qwen35"), "qwen35", TIMER) == [call]


@pytest.mark.parametrize(
    ("args", "said"),
    [
        ({"label": None}, "is null"),
        ({"ratio": float("inf")}, "no spelling for"),
        ({"ratio": float("nan")}, "no spelling for"),
        ({"meta": {"x": float("nan")}}, "no spelling for"),
        ({"minutes": 2**63}, "an i64"),
        ({"minutes": -(2**63) - 1}, "an i64"),
        ({"minutes": 2**53 + 1}, "a double"),
        ({"minutes": b"5"}, "no JSON spelling"),
        ({"a>b": 1}, "ends a key at `>`"),
        ({"a b": 1}, "ends a key at `>`"),
        ({"": 1}, "ends a key at `>`"),
    ],
)
def test_an_argument_qwen35_cannot_hand_back_is_refused(args, said):
    with pytest.raises(ValueError, match=said):
        render_call(ToolCall("set_timer", args), "qwen35")


@pytest.mark.parametrize("name", ["a>b", "a b", "a\tb"])
def test_a_tool_qwen35_cannot_name_is_refused(name):
    with pytest.raises(ValueError, match="ends a name at `>`"):
        render_call(ToolCall(name, {}), "qwen35")


def test_the_boundary_numbers_are_written():
    for value in (2**53, -(2**63) + 2**53, 0, -1):
        call = ToolCall("set_timer", {"minutes": value})
        assert runtime_calls(render_call(call, "qwen35"), "qwen35", TIMER) == [call]


def test_prepare_writes_qwen35s_calls_for_qwen35(tmp_path):
    data = tmp_path / "rows.jsonl"
    data.write_text(
        json.dumps({"prompt": "p", "target": {"name": "set", "args": {"b": True, "a": "x"}}})
        + "\n",
        encoding="utf-8",
    )

    (row,) = read_rows(data, models.wire_format_for(QWEN35))

    assert row.completion == (
        "<tool_call>\n<function=set>\n<parameter=a>\nx\n</parameter>\n"
        "<parameter=b>\ntrue\n</parameter>\n</function>\n</tool_call>"
    )


# -- the family rules ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "model",
    [
        QWEN35,
        "Qwen/Qwen3.5-2B",
        "/hub/models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17",
        "Qwen/Qwen3.5-4B",
        "Qwen/Qwen3.5-9B",
        "Qwen/Qwen3.5-27B",
        "Qwen/Qwen3.5-35B-A3B",
    ],
)
def test_the_sizes_whose_templates_render_alike_record_the_tool_path(model):
    rules = models.identify(model)

    assert rules.family == "qwen-3.5"
    assert rules.renders_declarations
    assert rules.tool_path_template == models.QWEN35_CANONICAL_TEMPLATE
    assert rules.bundle_call_config == "qwen35"
    assert rules.bundle_model_type is None
    assert models.wire_format_for(model).name == "qwen35"
    assert models.renders_declarations_for(model)[0]


def test_the_4bs_template_with_thinking_unset_is_not_what_the_bundle_serves(tmp_path):
    """What makes the 4B's tool path the 0.8B's is the thinking it is trained with: its
    template left unset opens a think block the bundle's does not."""
    tools = _declared(MOBILE_ACTIONS, tmp_path)
    messages = [{"role": "user", "content": "Turn the flashlight on."}]
    unset = (TRAINED_BY["4b"][0], {})

    trained = _trained(unset, messages, tools, add_generation_prompt=True)

    assert trained.endswith("<|im_start|>assistant\n<think>\n")
    assert trained != _served(messages, tools, add_generation_prompt=True)


@pytest.mark.parametrize(
    "model", ["Qwen/Qwen3.5-0.8B-Base", "Qwen/Qwen3.5-4B-Base", "Qwen/Qwen3.5-122B-A10B"]
)
def test_another_qwen35_records_no_tool_path(model):
    """Their chat templates are other bytes, or unread; the bundle still carries the config."""
    rules = models.identify(model)
    wire = models.wire_format_for(model)

    assert rules.family == "qwen-3.5"
    assert wire.name is None and "byte for byte" in wire.reason
    assert not models.renders_declarations_for(model)[0]


def test_a_checkpoint_tuned_from_the_08b_records_the_tool_path(tmp_path):
    ckpt = _checkpoint(tmp_path, None)

    assert models.wire_format_for(str(ckpt)).name == "qwen35"


def test_the_plan_says_the_config_is_written(tmp_path):
    request = ExportRequest(model=QWEN35, output_dir=tmp_path / "out", recipes=["none"])

    assert any(
        "tool_call_config is written after the export" in note for note in request.plan.notes
    )


# -- declarations ---------------------------------------------------------------------


@pytest.mark.parametrize("text", ["<|im_start|>", "<|im_end|>", "</tools>"])
def test_declarations_qwen35s_templates_cannot_render_are_refused(text, tmp_path):
    path = tmp_path / "tools.json"
    path.write_text(
        json.dumps(_tool({"a": {"type": "string", "description": f"x{text}y"}})), encoding="utf-8"
    )

    with pytest.raises(DeclarationsError, match="Qwen 3.5's chat templates"):
        read_declarations(path, "qwen35")
    read_declarations(path)


def test_text_qwen35s_templates_cannot_render_is_refused_outside_the_function_too(tmp_path):
    path = tmp_path / "tools.json"
    tools = _tool({"a": {"type": "string", "description": "x"}})
    tools[0]["note"] = "ends</tools>"
    path.write_text(json.dumps(tools), encoding="utf-8")

    with pytest.raises(DeclarationsError, match="Qwen 3.5's chat templates"):
        read_declarations(path, "qwen35")


def test_declarations_are_kept_in_the_order_written(tmp_path):
    wire = "qwen35"
    # Qwen 3.5's templates write a mapping in the order they are handed it, so the
    # order the file gives is the prompt; sorting it would train another one.
    forward = tmp_path / "forward.json"
    backward = tmp_path / "backward.json"
    a = {"type": "string", "description": "a"}
    b = {"type": "string", "description": "b"}
    forward.write_text(json.dumps(_tool({"a": a, "b": b})), encoding="utf-8")
    written = _tool({"b": b, "a": a})
    written[0]["function"] = {
        "parameters": written[0]["function"]["parameters"],
        "name": "f",
        "description": "d",
    }
    backward.write_text(json.dumps(written), encoding="utf-8")

    tools, digest = read_declarations(backward, wire)

    assert json.dumps(tools) == json.dumps(written)
    assert digest != read_declarations(forward, wire)[1]
    assert read_declarations(forward)[1] == read_declarations(backward)[1]


@pytest.mark.parametrize("text", ["<escape>", "<|tool_call>", "<|tool_list_start|>", "<tools>"])
def test_other_markers_are_text_to_qwen35(text, tmp_path):
    path = tmp_path / "tools.json"
    path.write_text(
        json.dumps(_tool({"a": {"type": "string", "description": f"x{text}y"}})), encoding="utf-8"
    )

    read_declarations(path, "qwen35")


# -- tune ------------------------------------------------------------------------------------


def _split(tmp_path: Path, completion, target=None) -> tuple[Path, Path]:
    data = tmp_path / "calls.jsonl"
    data.write_text(
        "".join(
            json.dumps(
                {
                    "prompt": f"a timer {i}",
                    "completion": completion(i),
                    "target": target(i)
                    if target
                    else {"name": "set_timer", "args": {"label": f"t{i}"}},
                }
            )
            + "\n"
            for i in range(8)
        ),
        encoding="utf-8",
    )
    declarations = tmp_path / "tools.json"
    declarations.write_text(json.dumps(TIMER), encoding="utf-8")
    return data, declarations


def _request(tmp_path: Path, data: Path, declarations: Path | None) -> TuneRequest:
    return TuneRequest(
        model=QWEN35,
        data=data,
        output_dir=tmp_path / "tuned",
        prompt_mode=PromptMode.RUNTIME_RENDERED,
        declarations=declarations,
    )


def test_qwen35_trains_its_calls_with_declarations(tmp_path, trainer):  # noqa: F811
    data, declarations = _split(
        tmp_path, lambda i: render_call(ToolCall("set_timer", {"label": f"t{i}"}), "qwen35")
    )

    run_tune(_request(tmp_path, data, declarations))

    (spec,) = trainer.configs
    assert spec["call_probe"] == {
        "name": CALL_PROBE_NAME,
        "text": f"<tool_call>\n<function={CALL_PROBE_NAME}>\n</function>\n</tool_call>",
    }
    assert spec["tools"][0]["function"]["name"] == "set_timer"


def test_qwen35_calls_in_another_familys_markers_are_refused(tmp_path, trainer):  # noqa: F811
    data, declarations = _split(
        tmp_path, lambda i: render_call(ToolCall("set_timer", {"label": f"t{i}"}), "gemma4")
    )

    result = run_tune(_request(tmp_path, data, declarations))

    failed = [c for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert any(c.name == CALLS_CHECK and "reads no call in it" in c.detail for c in failed)
    assert trainer.configs == []


def test_a_completion_is_read_back_with_the_declarations(tmp_path, trainer):  # noqa: F811
    """`"5"` for an integer property comes back as the number, which is not the target."""
    data, declarations = _split(
        tmp_path,
        lambda i: _block("set_timer", ("minutes", "5")),
        target=lambda i: {"name": "set_timer", "args": {"minutes": "5"}},
    )

    result = run_tune(_request(tmp_path, data, declarations))

    failed = [c for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert any(
        c.name == CALLS_CHECK
        and "the runtime reads it as" in c.detail
        and "'minutes': 5" in c.detail
        for c in failed
    ), [c.detail for c in failed]
    assert trainer.configs == []


def test_a_string_property_reads_a_number_back_as_text(tmp_path, trainer):  # noqa: F811
    data, declarations = _split(
        tmp_path,
        lambda i: _block("set_timer", ("label", "5")),
        target=lambda i: {"name": "set_timer", "args": {"label": "5"}},
    )

    run_tune(_request(tmp_path, data, declarations))

    assert len(trainer.configs) == 1


def test_unreadable_declarations_are_left_to_the_declarations_check(tmp_path, trainer):  # noqa: F811
    data, declarations = _split(
        tmp_path, lambda i: render_call(ToolCall("set_timer", {"label": f"t{i}"}), "qwen35")
    )
    declarations.write_text("[not json", encoding="utf-8")

    result = run_tune(_request(tmp_path, data, declarations))

    failed = [c for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert failed and all(c.name != CALLS_CHECK for c in failed)
    assert trainer.configs == []


# -- convert --------------------------------------------------------------------------------


def _checkpoint(tmp_path: Path, record: dict | None) -> Path:
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5", "architectures": ["Qwen3_5ForConditionalGeneration"]}),
        encoding="utf-8",
    )
    (ckpt / models.PROVENANCE_NAME).write_text(
        json.dumps({"base_model": QWEN35, **(record or {})}), encoding="utf-8"
    )
    return ckpt


def test_a_checkpoint_trained_with_declarations_converts_with_the_canonical_template(tmp_path):
    ckpt = _checkpoint(
        tmp_path, {"prompt_mode": "runtime_rendered", "declarations_sha256": "sha256:ab"}
    )

    request = ExportRequest(model=str(ckpt), output_dir=tmp_path / "out", recipes=["none"])

    (flag,) = [f for f in request.extra_flags if f.startswith(models.TEMPLATE_FLAG + "=")]
    assert Path(flag.split("=", 1)[1]) == Path(
        models.packaged_template(models.QWEN35_CANONICAL_TEMPLATE)
    )
    assert request.plan.rules.bundle_call_config == "qwen35"


# -- the runtime's side: toolpath -----------------------------------------------------


def _run(
    tmp_path: Path,
    monkeypatch,
    runtime: FakeRuntime,
    carried: Any = None,
    carried_type: str | None = "generic_model",
    **spec: Any,
) -> tuple[int, Path, dict]:
    """The tool-path script against a fake runtime; `carried` is the bundle's config, or
    what reading it raises. Returns the exit code, the rows file and what the engines saw."""
    fake = _fake_litert_lm(runtime)
    opened: dict = {"engines": 0, "closed": 0}
    base = fake.Engine

    class Engine(base):  # type: ignore[misc, valid-type]
        def __init__(self, *args: Any, **kwargs: Any):
            opened["engines"] += 1
            super().__init__(*args, **kwargs)

        def __exit__(self, *exc: object) -> None:
            opened["closed"] += 1

    fake.Engine = Engine
    monkeypatch.setitem(sys.modules, "litert_lm", fake)
    monkeypatch.setitem(sys.modules, "litert_lm.interfaces", fake.interfaces)
    out = tmp_path / "rows.json"
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "model": "bundle.litertlm",
                "prompts": ["a", "b", "c"][: len(runtime.replies)],
                "tools": TOOLS,
                "max_tokens": 64,
                "constrained": False,
                "cache_dir": None,
                "out": str(out),
                "log": str(tmp_path / "runtime.log"),
                "mark": "litetune-test",
                "log_read_from": None,
                "call_config": LITERT_LM_CONFIG,
                **spec,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["toolpath.py", str(spec_path)])
    script = _exec(_TOOL_PATH_SCRIPT, "toolpath_script_under_test")

    def read_config(path: str) -> Any:
        if isinstance(carried, Exception):
            raise carried
        return carried

    script["bundle_call_config"] = read_config
    script["bundle_model_type"] = lambda path: carried_type
    return script["main"](), out, opened


def test_a_bundle_carrying_the_config_is_measured(tmp_path, monkeypatch):
    runtime = FakeRuntime(replies=[_reply("set_colour", {})])

    code, out, _ = _run(tmp_path, monkeypatch, runtime, carried=dict(LITERT_LM_CONFIG))

    assert code == 0 and out.exists()


@pytest.mark.parametrize(
    "carried",
    [
        None,
        {**LITERT_LM_CONFIG, "fence_end": "</call>"},
        {k: v for k, v in LITERT_LM_CONFIG.items() if k != "argument_regex"},
        ValueError("no tool_call_config field"),
    ],
)
def test_a_bundle_without_the_config_is_not_measured(carried, tmp_path, monkeypatch, capsys):
    """Its runtime would hand every call back as text: rows of a model that never calls."""
    from litetune.toolpath import _script

    runtime = FakeRuntime(replies=[_reply("set_colour", {})])

    code, out, opened = _run(tmp_path, monkeypatch, runtime, carried=carried)

    assert code == _script()["WRONG_CALL_CONFIG"] == 7
    assert not out.exists() and opened["engines"] == 0
    said = capsys.readouterr().err
    assert "does not carry the tool_call_config" in said and "convert litertlm writes it" in said
    if isinstance(carried, Exception):
        assert "unread (ValueError: no tool_call_config field)" in said
    elif carried is None:
        assert "carries none;" in said


def test_a_family_needing_no_config_does_not_read_one(tmp_path, monkeypatch):
    runtime = FakeRuntime(replies=[_reply("set_colour", {})])

    code, out, _ = _run(
        tmp_path, monkeypatch, runtime, carried=ValueError("not read"), call_config=None
    )

    assert code == 0 and out.exists()


def test_the_grammar_on_mode_is_refused_on_a_generic_bundle(tmp_path, monkeypatch, capsys):
    """LiteRT-LM's generic reader has no constraint, and decodes without one."""
    from litetune.toolpath import _script

    runtime = FakeRuntime(replies=[_reply("set_colour", {})])

    code, out, _ = _run(
        tmp_path, monkeypatch, runtime, carried=dict(LITERT_LM_CONFIG), constrained=True
    )

    assert code == _script()["CREATE_REFUSED"]
    assert "typed generic_model" in capsys.readouterr().err
    assert runtime.conversations == []


@pytest.mark.parametrize(("per_prompt", "engines"), [(True, 3), (False, 1)])
def test_each_prompt_gets_an_engine_of_its_own_where_the_family_needs_one(
    per_prompt, engines, tmp_path, monkeypatch
):
    """Qwen 3.5's recurrent state is not reset between conversations on one engine
    (`ModelRules.engine_per_prompt_reason`)."""
    runtime = FakeRuntime(replies=[_reply("set_colour", {})] * 3)

    code, out, opened = _run(
        tmp_path,
        monkeypatch,
        runtime,
        carried=dict(LITERT_LM_CONFIG),
        engine_per_prompt=per_prompt,
    )

    assert code == 0
    assert opened["engines"] == engines and opened["closed"] == engines
    assert len(json.loads(out.read_text())["rows"]) == 3
    assert runtime.sent == ["a", "b", "c"]


def _fake_builder(monkeypatch, sections: list[tuple[str, bytes]], knows_config: bool = True):
    """`litert_lm_builder` as the script reads a bundle's LlmMetadata: a header listing
    sections by name and offset, and a proto that parses the section's bytes as JSON."""
    path = "bundle.litertlm"
    blob = b"".join(raw for _, raw in sections)
    offsets, at = [], 0
    for name, raw in sections:
        offsets.append((name, at, at + len(raw)))
        at += len(raw)

    class Section:
        def __init__(self, index: int):
            self.index = index

        def DataType(self) -> int:
            return self.index

        def BeginOffset(self) -> int:
            return offsets[self.index][1]

        def EndOffset(self) -> int:
            return offsets[self.index][2]

    header = types.SimpleNamespace(
        SectionMetadata=lambda: types.SimpleNamespace(
            ObjectsLength=lambda: len(offsets), Objects=Section
        )
    )

    def name_of(index: int) -> str:
        if offsets[index][0] == "?":
            raise ValueError(index)
        return offsets[index][0]

    class Message:
        DESCRIPTOR = types.SimpleNamespace(
            fields_by_name={"tool_call_config": 1} if knows_config else {}
        )

        def __init__(self, fields: dict | None = None):
            self.fields = fields or {}

        def ParseFromString(self, raw: bytes) -> None:
            self.fields = json.loads(raw)

        def HasField(self, name: str) -> bool:
            return name in self.fields

        def __getattr__(self, name: str) -> Any:
            value = self.fields[name]
            return Message(value) if isinstance(value, dict) else value

    package = types.ModuleType("litert_lm_builder")
    core = types.ModuleType("litert_lm_builder.litertlm_core")
    core.any_section_data_type_to_string = name_of  # type: ignore[attr-defined]
    peek = types.ModuleType("litert_lm_builder.litertlm_peek")
    peek.read_litertlm_header = lambda p, stream: header  # type: ignore[attr-defined]
    pb2 = types.ModuleType("litert_lm_builder.runtime.proto.llm_metadata_pb2")
    pb2.LlmMetadata = Message  # type: ignore[attr-defined]
    package.litertlm_core = core  # type: ignore[attr-defined]
    package.litertlm_peek = peek  # type: ignore[attr-defined]
    for name, module in (
        ("litert_lm_builder", package),
        ("litert_lm_builder.litertlm_core", core),
        ("litert_lm_builder.litertlm_peek", peek),
        ("litert_lm_builder.runtime", types.ModuleType("litert_lm_builder.runtime")),
        ("litert_lm_builder.runtime.proto", types.ModuleType("litert_lm_builder.runtime.proto")),
        ("litert_lm_builder.runtime.proto.llm_metadata_pb2", pb2),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    sys.modules["litert_lm_builder.runtime.proto"].llm_metadata_pb2 = pb2  # type: ignore[attr-defined]
    monkeypatch.setattr("os.path.getsize", lambda p: len(blob))
    real_open = open

    def opened(p: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if str(p) == path:
            import io

            return io.BytesIO(blob)
        return real_open(p, mode, *args, **kwargs)

    return path, opened


def _metadata(fields: dict) -> bytes:
    return json.dumps(fields).encode("utf-8")


@pytest.mark.parametrize(
    ("fields", "read"),
    [
        (
            {
                "llm_model_type": {"generic_model": {}},
                "tool_call_config": {
                    "fence_start": "<tool_call>",
                    "fence_end": "</tool_call>",
                    "regex_syntax": {
                        "tool_call_regex": LITERT_LM_CONFIG["tool_call_regex"],
                        "argument_regex": LITERT_LM_CONFIG["argument_regex"],
                    },
                },
            },
            LITERT_LM_CONFIG,
        ),
        (
            {"tool_call_config": {"fence_start": "<a>", "fence_end": "</a>"}},
            {"fence_start": "<a>", "fence_end": "</a>"},
        ),
        ({"llm_model_type": {"generic_model": {}}}, None),
    ],
)
def test_the_config_is_read_off_the_bundles_metadata_section(fields, read, monkeypatch):
    script = _exec(_TOOL_PATH_SCRIPT, "toolpath_script_under_test")
    path, opened = _fake_builder(
        monkeypatch,
        [("SP_Tokenizer", b"xx"), ("?", b"yy"), ("LlmMetadataProto", _metadata(fields))],
    )
    script["open"] = opened

    assert script["bundle_call_config"](path) == read


def test_a_builder_without_the_field_does_not_read_the_config_as_absent(monkeypatch):
    script = _exec(_TOOL_PATH_SCRIPT, "toolpath_script_under_test")
    path, opened = _fake_builder(
        monkeypatch, [("LlmMetadataProto", _metadata({}))], knows_config=False
    )
    script["open"] = opened

    with pytest.raises(ValueError, match="no tool_call_config field"):
        script["bundle_call_config"](path)


def test_a_bundle_without_a_metadata_section_carries_no_config(monkeypatch):
    script = _exec(_TOOL_PATH_SCRIPT, "toolpath_script_under_test")
    path, opened = _fake_builder(monkeypatch, [("SP_Tokenizer", b"xx")])
    script["open"] = opened

    assert script["bundle_call_config"](path) is None
    assert script["bundle_model_type"](path) is None


def test_the_probe_hands_the_script_the_familys_config(tmp_path, monkeypatch):
    """What `verify` asks the script to hold the bundle to: LiteRT-LM's own config."""
    from litetune import toolpath

    seen: dict = {}

    def run(self: Any, argv: list[str], timeout: int = 0, **kwargs: Any) -> Any:
        seen.update(json.loads(Path(argv[2]).read_text(encoding="utf-8")))
        raise toolpath.ToolPathError("stop here")

    monkeypatch.setattr(toolpath.envs.StageEnv, "run", run)
    probe = toolpath.ToolPathProbe(
        model=tmp_path / "m.litertlm",
        declarations=TOOLS,
        auto_provision=False,
        call_config="qwen35",
        engine_per_prompt_reason="why",
    )

    with pytest.raises(toolpath.ToolPathError, match="stop here"):
        probe.observe(["p"], constrained=False)

    assert seen["call_config"] == LITERT_LM_CONFIG
    assert seen["engine_per_prompt"] is True


# -- verify ----------------------------------------------------------------------------------


def test_the_reference_is_read_with_the_declarations():
    from litetune.verify import _reference_on_the_tool_path

    text = (
        "<think>\n\n</think>\n\n"
        + _block("set_timer", ("label", "5"), ("minutes", "5"))
        + "<|im_end|>"
    )

    assert _reference_on_the_tool_path([text], QWEN35, TIMER) == [
        [ToolCall("set_timer", {"label": "5", "minutes": 5})]
    ]


def test_verify_takes_the_tool_path_for_qwen35_with_declarations(tmp_path):
    from litetune.verify import VerifyRequest, _candidate_backend, _tool_path_reason

    request = VerifyRequest(
        model=tmp_path / "model.litertlm",
        reference=QWEN35,
        data=tmp_path / "heldout.jsonl",
        prompt_mode=PromptMode.RUNTIME_RENDERED,
    )

    chosen, why = _tool_path_reason(request, MOBILE_ACTIONS)
    backend = _candidate_backend(request, MOBILE_ACTIONS)

    assert chosen and "qwen-3.5" in why
    assert isinstance(backend, ToolPathBackend)
    assert backend.call_config == "qwen35"
    assert backend.model_type == "generic_model"
    assert backend.engine_per_prompt_reason == models.identify(QWEN35).engine_per_prompt_reason
    described = backend.describe()
    assert described["engine_per_prompt"] is True
    assert described["engine_per_prompt_reason"] == backend.engine_per_prompt_reason


def test_another_family_on_the_tool_path_reads_no_config(tmp_path):
    from litetune.verify import VerifyRequest, _candidate_backend

    request = VerifyRequest(
        model=tmp_path / "model.litertlm",
        reference="google/gemma-4-E2B-it",
        data=tmp_path / "heldout.jsonl",
        prompt_mode=PromptMode.RUNTIME_RENDERED,
    )

    backend = _candidate_backend(request, MOBILE_ACTIONS)

    assert isinstance(backend, ToolPathBackend)
    assert backend.call_config is None
    assert backend.engine_per_prompt_reason == ""
    assert backend.describe()["engine_per_prompt"] is False


def test_verify_reads_the_reference_with_the_declarations(tmp_path):
    """A string property's `"x"`, quotes and all, is the target on both sides: read
    without the declarations, the reference's would be the JSON string `x`, and a
    conversion cost."""
    from conftest import FakeBackend
    from test_toolpath import PINNED, CannedEnv, _row

    from litetune.verify import BackendPair, Status, VerifyRequest, run_verify

    rows = [
        {"prompt": f"timer {i}", "target": {"name": "set_timer", "args": {"label": '"x"'}}}
        for i in range(8)
    ]
    split = tmp_path / "heldout.jsonl"
    split.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    canned = [
        _row(i, calls=[{"name": "set_timer", "arguments": {"label": '"x"'}}]) for i in range(8)
    ]
    candidate = ToolPathBackend(
        model=tmp_path / "m.litertlm",
        declarations=TIMER,
        env=CannedEnv(
            by_mode={"constrained": canned, "unconstrained": canned}, requirements=PINNED
        ),
        call_config="qwen35",
    )
    reference = FakeBackend(
        model=QWEN35,
        texts=[_block("set_timer", ("label", '"x"')) + "<|im_end|>"] * 8,
        prompt_mode=PromptMode.RUNTIME_RENDERED,
    )
    request = VerifyRequest(
        model=tmp_path / "m.litertlm",
        reference=QWEN35,
        data=split,
        prompt_mode=PromptMode.RUNTIME_RENDERED,
    )

    result = run_verify(request, backends=BackendPair(candidate=candidate, reference=reference))

    assert result.status is not Status.FAILED_HARNESS, result.manifest.get("checks")
    assert result.manifest["quality"]["reference"]["exact_match"]["value"] == 1.0
    assert result.manifest["quality"]["candidate"]["exact_match"]["value"] == 1.0


def test_the_bundles_template_writes_a_null_of_the_history_as_none(tmp_path):
    """Why `prepare` refuses a null: MiniJinja's `| string`, which the bundle's template
    writes a value of the history with, spells it `none`, read back as text; with the
    values handed over as MiniJinja's own, as the runtime hands them."""
    from minijinja_runtime import minijinja_render_native

    tools = _declared(TIMER, tmp_path)
    turn = {"type": "function", "function": {"name": "set_timer", "arguments": {"label": None}}}
    served = minijinja_render_native(
        _bundle_template(),
        [
            {"role": "user", "content": [{"type": "text", "text": "x"}]},
            {"role": "assistant", "content": [], "tool_calls": [turn]},
        ],
        add_generation_prompt=False,
        tools=tools,
    )

    assert "<parameter=label>\nnone\n</parameter>" in served
    assert runtime_calls(served.split("<|im_start|>assistant\n")[-1], "qwen35", TIMER) == [
        ToolCall("set_timer", {"label": "none"})
    ]


@pytest.mark.parametrize("typed", ["qwen3", None])
def test_a_bundle_carrying_the_config_but_typed_otherwise_is_not_measured(
    typed, tmp_path, monkeypatch, capsys
):
    """The config is read only in a bundle typed generic_model, the type the rule names
    (`ModelRules.tool_path_model_type`), which the script holds the bundle to."""
    from litetune.toolpath import _script

    runtime = FakeRuntime(replies=[_reply("set_colour", {})])

    code, out, _ = _run(
        tmp_path,
        monkeypatch,
        runtime,
        carried=dict(LITERT_LM_CONFIG),
        carried_type=typed,
        model_type="generic_model",
    )

    assert code == _script()["WRONG_TYPE"] and not out.exists()
    assert "this family needs generic_model" in capsys.readouterr().err


@pytest.mark.parametrize("value", [[2**53 + 1], {"k": [2**64 + 1]}, {"k": -(2**63) - 1}])
def test_an_integer_inside_a_list_or_object_is_held_to_the_same_bounds(value):
    with pytest.raises(ValueError, match="an i64 cannot hold"):
        render_call(ToolCall("set_timer", {"tags": value}), "qwen35")


def test_a_call_cut_off_before_its_end_fence_is_text():
    """`ParseTextAndToolCalls` matches a block only up to an end fence (parser_utils.cc):
    a generation cut short leaves the call as the reply's text."""
    text = "<tool_call>\n<function=set_timer>\n<parameter=label>\ntea\n</parameter>\n</function>"

    assert runtime_calls(text, "qwen35", TIMER) == []
    assert text_after_the_calls(text, "qwen35") == text


def test_a_surrogate_pair_escape_reads_as_its_character():
    assert nlohmann_json_value('"\\ud83d\\ude00"') == (True, "\U0001f600")


def _repack_helpers(monkeypatch) -> dict:
    """`_REPACK_SCRIPT`'s byte helpers, its builder imports stubbed out."""
    from litetune.export import _REPACK_SCRIPT

    package = types.ModuleType("litert_lm_builder")
    for name in ("litertlm_builder", "litertlm_core", "litertlm_peek"):
        module = types.ModuleType(f"litert_lm_builder.{name}")
        setattr(package, name, module)
        monkeypatch.setitem(sys.modules, f"litert_lm_builder.{name}", module)
    monkeypatch.setitem(sys.modules, "litert_lm_builder", package)
    namespace: dict = {"__name__": "repack_under_test"}
    exec(compile(_REPACK_SCRIPT, "repack.py", "exec"), namespace)  # noqa: S102
    return namespace


def test_the_repack_walks_every_wire_type_to_find_field_15(monkeypatch):
    helpers = _repack_helpers(monkeypatch)
    payload = tool_call_config_bytes(QWEN35_CALLS)
    message = (
        b"\x08\x96\x01"  # 1: varint 150
        + b"\x11"
        + b"\x00" * 8  # 2: fixed64
        + b"\x1d"
        + b"\x01\x02\x03\x04"  # 3: fixed32
        + b"\x22\x03abc"  # 4: length-delimited
        + b"\x7a"
        + bytes([len(payload)])
        + payload  # 15
        + b"\x80\x01\x05"  # 16: varint, a two-byte tag
    )

    assert helpers["field_payloads"](message, 15) == [payload]
    assert helpers["field_payloads"](message, 4) == [b"abc"]
    assert helpers["length_delimited"](15, payload) == b"\x7a" + bytes([len(payload)]) + payload
    for cut in (b"\x22\x09abc", b"\x08", b"\x0b"):
        with pytest.raises(ValueError):
            helpers["field_payloads"](cut, 15)


def test_a_long_field_gets_a_two_byte_length(monkeypatch):
    helpers = _repack_helpers(monkeypatch)
    from litetune.metrics import _length_delimited

    long = b"x" * 300
    assert helpers["length_delimited"](15, long)[:3] == b"\x7a\xac\x02"
    assert _length_delimited(15, long) == helpers["length_delimited"](15, long)
    assert helpers["field_payloads"](helpers["length_delimited"](15, long), 15) == [long]


# -- the float reference stops where the bundle does -------------------------------


class _GenerationConfig:
    """As much of `transformers.GenerationConfig` as `greedy_generation_config` reads."""

    def __init__(self, **settings: Any) -> None:
        self.__dict__.update(settings)

    def to_json_string(self, use_diff: bool = True, ignore_metadata: bool = False) -> str:
        return json.dumps(self.__dict__)

    @classmethod
    def _get_default_generation_params(cls) -> dict:
        return {}


def _run_reference_script(
    tmp_path, monkeypatch, stop_tokens, vocabulary, extra=None, rendered=None
) -> list:
    """The reference's generation script on fakes of torch and transformers; returns the
    end-of-sequence ids `generate` was called under. `extra` joins the spec, and `rendered`
    collects the keywords each prompt's chat template was rendered with."""
    from litetune.evaluate import _HF_GENERATE_SCRIPT

    seen: list = []

    class Ids(list):
        shape = (1, 1)

    class Encoded(dict):
        def to(self, device):
            return self

    class Tokenizer:
        pad_token_id = 0
        eos_token_id = 248044

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **k):
            if rendered is not None:
                rendered.append(k)
            return messages[-1]["content"]

        def __call__(self, text, return_tensors=None, add_special_tokens=True):
            return Encoded({"input_ids": Ids([[5]])})

        def encode(self, text, add_special_tokens=True):
            return vocabulary[text]

        def decode(self, ids, skip_special_tokens=False):
            return "answer"

    class Model:
        def __init__(self):
            self.generation_config = _GenerationConfig(eos_token_id=248044)

        def eval(self):
            return self

        def to(self, device):
            return self

        def generate(self, **kwargs):
            seen.append(self.generation_config.eos_token_id)
            return [[5, 6]]

    class NoGrad:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setitem(
        sys.modules,
        "torch",
        types.SimpleNamespace(
            float32="float32",
            cuda=types.SimpleNamespace(is_available=lambda: False),
            no_grad=NoGrad,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(
            AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda model: Tokenizer()),
            AutoModelForCausalLM=types.SimpleNamespace(from_pretrained=lambda *a, **k: Model()),
        ),
    )
    spec = tmp_path / "spec.json"
    spec.write_text(
        json.dumps(
            {
                "model": "org/m",
                "prompts": ["hi"],
                "runtime_rendered": True,
                "tools": None,
                "attn_implementation": "eager",
                "max_tokens": 4,
                **({"stop_tokens": stop_tokens} if stop_tokens is not None else {}),
                **(extra or {}),
                "out": str(tmp_path / "out.jsonl"),
                "run_report": str(tmp_path / "report.json"),
            }
        )
    )
    monkeypatch.setattr(sys, "argv", ["generate.py", str(spec)])
    namespace: dict = {"__name__": "hf_script_under_test"}
    exec(compile(_HF_GENERATE_SCRIPT, "hf_script_under_test", "exec"), namespace)  # noqa: S102
    assert namespace["main"]() == 0
    return seen


def test_the_reference_adds_the_bundles_stop_token_to_its_end_ids(tmp_path, monkeypatch):
    # Qwen3.5-0.8B ends at <|endoftext|> (248044); every turn its template writes ends at
    # <|im_end|> (248046), where the bundle stops.
    seen = _run_reference_script(tmp_path, monkeypatch, ["<|im_end|>"], {"<|im_end|>": [248046]})

    assert seen == [[248044, 248046]]


def test_a_reference_with_no_stop_tokens_keeps_the_checkpoints_end(tmp_path, monkeypatch):
    assert _run_reference_script(tmp_path, monkeypatch, None, {}) == [248044]


def test_a_stop_token_the_tokenizer_splits_is_refused(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="2 tokens"):
        _run_reference_script(tmp_path, monkeypatch, ["<|im_end|>"], {"<|im_end|>": [1, 2]})


def test_verify_hands_the_reference_qwen35s_stop_token(tmp_path):
    from litetune.evaluate import HuggingFaceBackend
    from litetune.verify import VerifyRequest, build_backends

    def pair(reference: str):
        request = VerifyRequest(
            model=tmp_path / "model.litertlm",
            reference=reference,
            data=tmp_path / "heldout.jsonl",
            prompt_mode=PromptMode.RUNTIME_RENDERED,
        )
        return build_backends(request, TOOLS)

    qwen35 = pair("Qwen/Qwen3.5-0.8B").reference
    assert isinstance(qwen35, HuggingFaceBackend)
    assert qwen35._spec_inputs(["p"])["stop_tokens"] == ["<|im_end|>"]
    # A family whose rule names no stop token sends none, and its spec, the reference
    # cache's key, is what it was.
    assert "stop_tokens" not in pair("Qwen/Qwen3-0.6B").reference._spec_inputs(["p"])


def test_endoftext_in_a_value_is_refused_because_the_bundle_stops_at_it():
    """The exporter names <|endoftext|> as the bundle's stop token: a call carrying it would end
    on the device where training read on."""
    assert control_text_held({"label": "tea<|endoftext|>"}, "qwen35") == "<|endoftext|>"


@pytest.mark.parametrize("recipe", ["int4", "dynamic_wi4b32_afp32", "dynamic_wi4b32_emb8_afp32"])
def test_a_block_int4_qwen35_bundle_is_planned(recipe):
    """Once refused, as its bundle did not open on LiteRT-LM 0.20.0's CPU: the scales of 0 that
    XNNPACK refused are given positive ones after the export (`int4_scales`)."""
    plan = models.plan_export("Qwen/Qwen3.5-0.8B", recipes=[recipe])
    assert plan.rules is not None and plan.rules.unloadable_recipes == ()


def test_every_qwen35_recipe_is_planned():
    models.plan_export(
        "Qwen/Qwen3.5-4B",
        recipes=["dynamic_wi8_afp32", "dynamic_wi4_afp32", "dynamic_wi4b32_afp32"],
    )


def test_verify_asks_the_4bs_tool_path_conversation_for_thinking_off(tmp_path):
    """The tool path's candidate is asked what the rendering check asks, and what training
    rendered: a 4B with thinking off, a 0.8B with nothing."""
    from litetune.toolpath import ToolPathBackend
    from litetune.verify import VerifyRequest, build_backends

    def candidate(reference: str):
        request = VerifyRequest(
            model=tmp_path / "model.litertlm",
            reference=reference,
            data=tmp_path / "heldout.jsonl",
            prompt_mode=PromptMode.RUNTIME_RENDERED,
        )
        return build_backends(request, TOOLS).candidate

    four = candidate("Qwen/Qwen3.5-4B")
    assert isinstance(four, ToolPathBackend) and four.enable_thinking is False
    small = candidate("Qwen/Qwen3.5-0.8B")
    assert isinstance(small, ToolPathBackend) and small.enable_thinking is None


@pytest.mark.parametrize("thinking", [False, None])
def test_the_reference_script_renders_with_the_setting_it_is_handed(
    tmp_path, monkeypatch, thinking
):
    """`HuggingFaceBackend` hands the script the checkpoint's `enable_thinking`; the script
    hands it to the chat template, or nothing where it was handed none."""
    rendered: list = []
    extra = {} if thinking is None else {"enable_thinking": thinking}
    _run_reference_script(tmp_path, monkeypatch, None, {}, extra=extra, rendered=rendered)
    assert rendered
    for keywords in rendered:
        assert keywords.get("enable_thinking") is thinking


@pytest.mark.parametrize("thinking", [False, None])
def test_the_tool_path_backend_writes_the_setting_into_its_scripts_spec(tmp_path, thinking):
    """What verify hands the candidate reaches the script that opens the conversations."""
    from test_lora_generation import _CapturingEnv

    from litetune.toolpath import ToolPathBackend

    env = _CapturingEnv()
    backend = ToolPathBackend(
        model=tmp_path / "model.litertlm",
        declarations=TOOLS,
        env=env,
        auto_provision=False,
        enable_thinking=thinking,
    )
    backend.generate(["hi"])
    assert env.calls
    for spec, _ in env.calls:
        assert spec.get("enable_thinking") is thinking
