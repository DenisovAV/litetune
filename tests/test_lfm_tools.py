"""LFM2 and LFM2.5 on the runtime's tool path: their call format, declarations and bundle.

The facts these hold, and where they were read:

- LiteRT-LM v0.20.0's LFM2 data processor reads a reply's calls between
  `<|tool_call_start|>` and `<|tool_call_end|>` with the `python` syntax
  (`lfm2_data_processor.cc`, `AntlrPythonLexer.g4`, `AntlrPythonParser.g4`,
  `python_parser.rs`): a Python list of calls, a string handed over with its
  quotes stripped and its escapes as written.
- It runs only in a bundle typed `lfm2`, which `convert litertlm`
  writes where the exporter did not (tests/test_export.py holds the repack).
- It hands the declarations to the bundle's chat template as given. The
  checkpoints' own templates (`fixtures/lfm2.5-350m-9921cd4.chat_template.jinja`,
  `fixtures/lfm2-700m-86f49fc.chat_template.jinja`) and the packaged ones the
  bundles carry render a prompt with declarations alike.

Training renders with the first through Jinja2, as transformers does; the
runtime renders the bundle's with MiniJinja (`minijinja_runtime`).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from minijinja_runtime import minijinja_render
from test_gemma4_tools import MOBILE_ACTIONS
from test_tune import train_data, trainer  # noqa: F401 - fixtures

from litetune import models
from litetune.checks import Outcome
from litetune.declarations import DeclarationsError, read_declarations
from litetune.export import ExportRequest
from litetune.metrics import ToolCall, call_format, runtime_calls, text_after_the_calls
from litetune.prepare import control_text_held, read_rows, render_call
from litetune.prompt_mode import PromptMode
from litetune.tune import CALL_PROBE_NAME, CALLS_CHECK, TuneRequest, run_tune

FIXTURES = Path(__file__).parent / "fixtures"
LFM25 = "LiquidAI/LFM2.5-350M"
LFM2 = "LiquidAI/LFM2-700M"
# The checkpoint's own template, and the packaged one its bundle carries, by model.
TEMPLATES = {
    LFM25: (
        FIXTURES / "lfm2.5-350m-9921cd4.chat_template.jinja",
        models.LFM2_CANONICAL_TEMPLATE,
    ),
    LFM2: (
        FIXTURES / "lfm2-700m-86f49fc.chat_template.jinja",
        models.LFM2_TOOL_LIST_CANONICAL_TEMPLATE,
    ),
}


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
    "array of strings": _tool(
        {"a": {"type": "array", "description": "x", "items": {"type": "string"}}}
    ),
    "no parameters": [{"type": "function", "function": {"name": "f", "description": "d"}}],
    "text a template could misread": _tool(
        {"a": {"type": "string", "description": 'say "hi" & <b>, привет\nline two  '}}
    ),
}


def _transformers(source: str, messages: list, **context) -> str:
    """Render as transformers 5.16.1 does, through the conftest fake of it: its own
    `tojson`, which writes no HTML escapes, and its `{% generation %}`. The BOS is
    left to the runtime, as on the bundle's side."""
    from conftest import _FAKE_TRANSFORMERS

    namespace: dict = {
        "__name__": "fake_transformers",
        "_TEMPLATE": source,
        "_LOADS": "",
        "_RAISE": "",
        "_SPECIAL": {},
        "_ADD_BOS": False,
    }
    exec(compile(_FAKE_TRANSFORMERS, "fake_transformers.py", "exec"), namespace)
    return namespace["_compiled"](source).render(messages=messages, bos_token="", **context)


def _declared(tools: list, tmp_path: Path) -> list:
    """`tools` as the reader hands them to both renderers: checked and in declared order."""
    path = tmp_path / "tools.json"
    path.write_text(json.dumps(tools), encoding="utf-8")
    return read_declarations(path, "lfm2")[0]


@pytest.mark.parametrize("model", sorted(TEMPLATES))
@pytest.mark.parametrize("name", sorted(ACCEPTED_SHAPES))
def test_a_prompt_with_declarations_renders_as_training_rendered_it(model, name, tmp_path):
    """What the runtime renders from the bundle (MiniJinja, content as a list of
    parts) is what training rendered from the checkpoint's own template (Jinja2,
    content a string)."""
    own, packaged = TEMPLATES[model]
    tools = _declared(ACCEPTED_SHAPES[name], tmp_path)
    prompt = "Current date\n\nTurn the flashlight on."

    trained = _transformers(
        own.read_text(encoding="utf-8"),
        [{"role": "user", "content": prompt}],
        tools=tools,
        add_generation_prompt=True,
    )
    served = minijinja_render(
        models.canonical_template_text(packaged),
        [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
        tools=tools,
    )

    assert served == trained
    listed = "List of tools: <|tool_list_start|>[" if model == LFM2 else "List of tools: ["
    assert served.startswith(f"<|im_start|>system\n{listed}")
    assert served.endswith(f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n")


@pytest.mark.parametrize("model", sorted(TEMPLATES))
def test_the_probe_call_tune_asks_the_template_for_is_lfm2s(model):
    """The training script finds `prepare`'s probe text in the template's call turn
    and trains what follows it: `<|im_end|>`, the token generation stops at."""
    own, _ = TEMPLATES[model]
    probe = render_call(ToolCall(CALL_PROBE_NAME, {}), "lfm2")
    rendered = _transformers(
        own.read_text(encoding="utf-8"),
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

    assert probe == f"<|tool_call_start|>[{CALL_PROBE_NAME}()]<|tool_call_end|>"
    assert rendered.split(probe)[-1] == "<|im_end|>\n"


@pytest.mark.parametrize("model", sorted(TEMPLATES))
def test_the_templates_write_a_call_of_the_history_in_single_quotes(model):
    """Why a trained string is not the history's spelling: the templates write `'`,
    the models write `"` (their cards), and the runtime reads either alike."""
    own, _ = TEMPLATES[model]
    call = ToolCall("show_map", {"query": "Paris"})
    turn = {"type": "function", "function": {"name": call.name, "arguments": call.raw}}
    rendered = _transformers(
        own.read_text(encoding="utf-8"),
        [{"role": "user", "content": "x"}, {"role": "assistant", "tool_calls": [turn]}],
        add_generation_prompt=False,
    )
    history = "<|tool_call_start|>[show_map(query='Paris')]<|tool_call_end|>"

    assert history in rendered
    assert render_call(call, "lfm2") == history.replace("'", '"')
    assert runtime_calls(history, "lfm2") == runtime_calls(render_call(call, "lfm2"), "lfm2")


# -- the call format -----------------------------------------------------------


def test_lfm2_calls_are_read_at_lfm2s_markers_only():
    lfm2 = '<|tool_call_start|>[set(a="x", n=3)]<|tool_call_end|>'
    functiongemma = "<start_function_call>call:set{a:<escape>x<escape>}<end_function_call>"

    assert runtime_calls(lfm2, "lfm2") == [ToolCall("set", {"a": "x", "n": 3})]
    assert runtime_calls(functiongemma, "lfm2") == []
    assert runtime_calls(lfm2) == []
    assert text_after_the_calls(lfm2 + "Checking the map.", "lfm2") == "Checking the map."
    assert call_format("lfm2").escape == '"'
    assert call_format("lfm2").syntax == "python"


@pytest.mark.parametrize(
    ("block", "calls"),
    [
        # A list, and calls one after another, as `expr` takes both.
        ("[a(), b(x=1)]", [ToolCall("a", {}), ToolCall("b", {"x": 1})]),
        ("a() b()", [ToolCall("a", {}), ToolCall("b", {})]),
        ("[a(),]", [ToolCall("a", {})]),
        ("[]", []),
        # Values as `python_parser.rs` hands them over.
        (
            "f(s='it', t=\"x\", i=-3, x=1.5, y=.5, z=2., b=True, c=False, n=None)",
            [
                ToolCall(
                    "f",
                    {
                        "s": "it",
                        "t": "x",
                        "i": -3,
                        "x": 1.5,
                        "y": 0.5,
                        "z": 2.0,
                        "b": True,
                        "c": False,
                        "n": None,
                    },
                )
            ],
        ),
        # An escape is kept as written, backslash and all.
        (r"f(s='It\'s')", [ToolCall("f", {"s": "It\\'s"})]),
        ('f(s="a\nb")', [ToolCall("f", {"s": "a\nb"})]),
        # Lists and dicts; a dict keeps the first of two equal keys.
        ('f(l=[1, "a"], d={"k": 1, "k": 2})', [ToolCall("f", {"l": [1, "a"], "d": {"k": 1}})]),
        # A call as a value is an object named under `__type__`.
        ("f(o=g(x=1))", [ToolCall("f", {"o": {"__type__": "g", "x": 1}})]),
        # A character no lexer rule matches is skipped.
        ("f(a=1)?", [ToolCall("f", {"a": 1})]),
        # A token begun and not finished goes whole, with one character more (ANTLR4's
        # recover): `-)`, `.b`, and a quote never closed takes the rest.
        ("f(a=1,-)", None),
        ("[a(), .b()]", None),
        ("f(a=1,')", None),
        # An INT `parse::<i64>` cannot take, however long, is a failed reply.
        ("f(a=" + "9" * 5000 + ")", None),
        # Refused: an argument named twice, an exponent, an i64 overflow, a
        # name the lexer reads as a keyword, an unclosed list, nothing at all.
        ("f(a=1, a=2)", None),
        # `true` is a NAME, not a BOOL; an exponent after a FLOAT is a NAME too; a
        # name stops at `.`, which no rule matches.
        ("f(a=true)", None),
        ("f(a=1.5e3)", None),
        ("maps.show()", None),
        # A FLOAT past a double's range is null, as `json!` of an infinite `f64`.
        ("f(a=" + "9" * 400 + ".0)", [ToolCall("f", {"a": None})]),
        ("f(a=1e5)", None),
        ("f(a=9223372036854775808)", None),
        ("True()", None),
        ("[f()", None),
        (" ", None),
        ("f(a=1) [g()]", None),
    ],
)
def test_a_block_is_read_as_lfm2s_runtime_reads_it(block, calls):
    assert runtime_calls(f"<|tool_call_start|>{block}<|tool_call_end|>", "lfm2") == calls


@pytest.mark.parametrize(
    "unread", ["9223372036854775808", "9" * 5000, "g(x=1, x=2)", "1.5", "[g(y=1, y=2)]"]
)
def test_an_unread_value_in_a_dict_is_not_judged(unread):
    """`parse_dict` skips a repeated key before reading its value, so a value it
    would refuse there does not fail the reply; its syntax still has to hold."""
    text = f'<|tool_call_start|>[f(d={{"k": 1, "k": {unread}}})]<|tool_call_end|>'

    assert runtime_calls(text, "lfm2") == [ToolCall("f", {"d": {"k": 1}})]


def test_two_pairs_are_two_calls_and_a_bad_one_fails_the_reply():
    one = '<|tool_call_start|>[a(x="1")]<|tool_call_end|>'
    bad = "<|tool_call_start|>[a(x=1e5)]<|tool_call_end|>"

    assert runtime_calls(one + one, "lfm2") == [ToolCall("a", {"x": "1"})] * 2
    assert runtime_calls(one + bad, "lfm2") is None


@pytest.mark.parametrize(
    "args",
    [
        {},
        {"query": "Paris"},
        {"to": "a@b.c", "subject": "It's fine", "body": "Line one\nline two, {braces} [x]"},
        {"n": 3, "neg": -7, "big": 2**53},
        {"x": 1.5, "small": 1e-07, "whole": 3.0, "huge": 1e20},
        {"b": True, "c": False, "n": None},
        {"text": "<|tool_call_start|> and <end_function_call> are text here"},
    ],
)
def test_a_call_prepare_writes_comes_back_from_the_runtime_as_written(args):
    call = ToolCall("send_email", args)

    written = render_call(call, "lfm2")

    assert written.startswith("<|tool_call_start|>[send_email(")
    assert written.endswith(")]<|tool_call_end|>")
    assert runtime_calls(written, "lfm2") == [call]


def test_prepare_writes_lfm2s_calls_for_lfm(tmp_path):
    data = tmp_path / "rows.jsonl"
    data.write_text(
        json.dumps(
            {"prompt": "p", "target": {"name": "set", "args": {"b": True, "a": "x", "n": 3}}}
        )
        + "\n",
        encoding="utf-8",
    )

    for model in (LFM25, LFM2):
        (row,) = read_rows(data, models.wire_format_for(model))

        assert row.completion == '<|tool_call_start|>[set(a="x", b=True, n=3)]<|tool_call_end|>'
        assert runtime_calls(row.completion, "lfm2") == [row.target]


@pytest.mark.parametrize("text", ["\\", "<|tool_call_end|>", "<|im_end|>"])
def test_a_string_argument_lfm2_cannot_carry_is_refused(text):
    with pytest.raises(ValueError, match="does not survive inside a string"):
        render_call(ToolCall("set", {"a": f"x{text}y"}), "lfm2")
    assert control_text_held({"a": [f"x{text}"]}, "lfm2") == text


@pytest.mark.parametrize(
    ("value", "written"),
    [
        ('Mexican restaurant "El Fuego"', """a='Mexican restaurant "El Fuego"'"""),
        ("It's here", 'a="It\'s here"'),
    ],
)
def test_a_string_holding_one_quote_is_written_between_the_other(value, written):
    """Three of google/mobile-actions' 6,434 rows name a place in double quotes."""
    call = ToolCall("set", {"a": value})

    text = render_call(call, "lfm2")

    assert text == f"<|tool_call_start|>[set({written})]<|tool_call_end|>"
    assert runtime_calls(text, "lfm2") == [call]
    assert control_text_held({"a": value}, "lfm2") is None


def test_a_string_holding_both_quotes_is_refused():
    with pytest.raises(ValueError, match="both a double and a single quote"):
        render_call(ToolCall("set", {"a": """say "it's" here"""}), "lfm2")


@pytest.mark.parametrize(
    ("args", "said"),
    [
        ({"a": [1]}, "is a list"),
        ({"a": {"k": 1}}, "is a dict"),
        ({"a": float("inf")}, "no spelling"),
        ({"a": 2**63}, "an i64"),
        ({"a": 2**53 + 1}, "a double"),
        ({"a-b": 1}, "not a name"),
        ({"None": 1}, "not a name"),
    ],
)
def test_an_argument_lfm2_cannot_hand_back_is_refused(args, said):
    with pytest.raises(ValueError, match=said):
        render_call(ToolCall("set", args), "lfm2")


@pytest.mark.parametrize("name", ["show-map", "maps.show", "False"])
def test_a_tool_lfm2_cannot_name_is_refused(name):
    with pytest.raises(ValueError, match="not one LFM2's call parser reads as a name"):
        render_call(ToolCall(name, {}), "lfm2")


# -- the family rules -----------------------------------------------------------


@pytest.mark.parametrize(("model", "template"), [(m, t[1]) for m, t in TEMPLATES.items()])
def test_lfm25_and_lfm2_record_the_tool_path(model, template):
    rules = models.identify(model)

    assert rules.renders_declarations
    assert rules.wire_format == "lfm2"
    assert rules.tool_path_template == template
    assert rules.bundle_model_type == "lfm2"
    assert models.wire_format_for(model).known
    assert "LFM2.5-350M, LFM2-700M and LFM2.5-VL-450M" in rules.tool_path_reason


@pytest.mark.parametrize(
    "model",
    [
        "LiquidAI/LFM2.5-1.2B-Instruct",
        "LiquidAI/LFM2.5-1.2B-Thinking",
        "LiquidAI/LFM2-2.6B",
        "LiquidAI/LFM2-2.6B-Exp",
    ],
)
def test_a_checkpoint_whose_template_is_a_measured_ones_records_the_tool_path(model):
    """Their chat_template.jinja is LFM2.5-350M's or LFM2-700M's, byte for byte."""
    assert models.wire_format_for(model).name == "lfm2"
    assert models.renders_declarations_for(model)[0]


@pytest.mark.parametrize(
    "model",
    ["LiquidAI/LFM2.5-230M", "LiquidAI/LFM2.5-1.2B-JP", "LiquidAI/LFM2.5-1.2B-JP-202606"],
)
def test_a_checkpoint_with_a_template_of_its_own_records_no_tool_path(model):
    """Typed lfm2 like every LFM bundle; its call format and prompt are unmeasured."""
    rules = models.identify(model)
    wire = models.wire_format_for(model)
    renders, why = models.renders_declarations_for(model)

    assert rules.bundle_model_type == "lfm2"
    assert wire.family == rules.family and wire.name is None
    assert "byte for byte" in wire.reason
    assert not renders and "byte for byte" in why


@pytest.mark.parametrize("fixture", ["lfm2.5-1.2b-jp-58ef35c", "lfm2.5-1.2b-jp-202606-52b8b44"])
def test_the_jp_templates_write_no_tool_call(fixture):
    """Why neither JP checkpoint records the tool path: its own template has no
    tool-call branch, so `tune` would find no call ending to train."""
    source = (FIXTURES / f"{fixture}.chat_template.jinja").read_text(encoding="utf-8")
    probe = render_call(ToolCall(CALL_PROBE_NAME, {}), "lfm2")
    turn = {"type": "function", "function": {"name": CALL_PROBE_NAME, "arguments": {}}}
    try:
        rendered = _transformers(
            source,
            [
                {"role": "user", "content": "x"},
                {"role": "assistant", "content": "", "tool_calls": [turn]},
            ],
            add_generation_prompt=False,
        )
    except Exception:  # noqa: BLE001 - a template that cannot render a call writes none
        rendered = ""
    assert probe not in rendered


def test_prepare_reads_lfms_declarations_as_lfm2s(tmp_path):
    """A name FunctionGemma's `fc` parser takes and LFM2's does not."""
    from test_prepare import FakeTokenCounter

    from litetune.prepare import PrepareRequest, prepare

    data = tmp_path / "rows.jsonl"
    data.write_text(
        "".join(
            json.dumps({"prompt": f"p{i}", "target": {"name": "show_map", "args": {"q": "x"}}})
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
                            "properties": {"q": {"type": "string", "description": "q"}},
                        },
                    },
                },
                {"type": "function", "function": {"name": "show-map", "description": "d"}},
            ]
        ),
        encoding="utf-8",
    )
    request = PrepareRequest(
        data=data,
        output_dir=tmp_path / "split",
        context_length=128,
        tokens=FakeTokenCounter(),
        base_model=LFM25,
        declarations=declarations,
    )

    with pytest.raises(DeclarationsError, match="LFM2's call parser"):
        prepare(request)
    read_declarations(declarations)


def test_lfm25_26b_is_typed_but_records_no_tool_path():
    """Its prompt opens a think block, and a call trained after one is unmeasured."""
    rules = models.identify("LiquidAI/LFM2.5-2.6B")

    assert rules.family == "lfm2.5-2.6b"
    assert rules.bundle_model_type == "lfm2"
    assert not rules.renders_declarations
    assert rules.wire_format is None
    assert rules.tool_path_template is None


# -- declarations ---------------------------------------------------------------


@pytest.mark.parametrize(
    "text", ["<|im_start|>", "<|im_end|>", "<|tool_list_start|>", "<|tool_list_end|>"]
)
def test_declarations_lfm2s_templates_cannot_render_are_refused_for_lfm2(text, tmp_path):
    path = tmp_path / "tools.json"
    path.write_text(
        json.dumps(_tool({"a": {"type": "string", "description": f"x{text}y"}})), encoding="utf-8"
    )

    with pytest.raises(DeclarationsError, match="LFM2's chat templates"):
        read_declarations(path, "lfm2")
    # Text to FunctionGemma's renderers.
    read_declarations(path)


@pytest.mark.parametrize("text", ["<escape>", "<start_function_declaration>", "<turn|>"])
def test_other_families_markers_are_text_to_lfm2(text, tmp_path):
    path = tmp_path / "tools.json"
    path.write_text(
        json.dumps(_tool({"a": {"type": "string", "description": f"x{text}y"}})), encoding="utf-8"
    )

    read_declarations(path, "lfm2")


@pytest.mark.parametrize(
    "tools",
    [
        [{"type": "function", "function": {"name": "show-map", "description": "d"}}],
        [{"type": "function", "function": {"name": "maps.show", "description": "d"}}],
        _tool({"place-name": {"type": "string", "description": "x"}}),
        _tool({"None": {"type": "string", "description": "x"}}),
    ],
)
def test_names_lfm2s_call_parser_cannot_read_are_refused_for_lfm2(tools, tmp_path):
    path = tmp_path / "tools.json"
    path.write_text(json.dumps(tools), encoding="utf-8")

    with pytest.raises(DeclarationsError, match="LFM2's call parser"):
        read_declarations(path, "lfm2")
    # FunctionGemma's `fc` names take `-` and `.`.
    if "None" not in json.dumps(tools):
        read_declarations(path)


# -- tune -----------------------------------------------------------------------


def _split(tmp_path: Path, completion) -> tuple[Path, Path]:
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


def _request(tmp_path: Path, data: Path, declarations: Path, **kwargs) -> TuneRequest:
    return TuneRequest(
        model=LFM25,
        data=data,
        output_dir=tmp_path / "tuned",
        prompt_mode=PromptMode.RUNTIME_RENDERED,
        declarations=declarations,
        **kwargs,
    )


def test_lfm_trains_its_calls_with_declarations(tmp_path, trainer):  # noqa: F811
    data, declarations = _split(
        tmp_path, lambda i: render_call(ToolCall("show_map", {"query": f"s{i}"}), "lfm2")
    )

    run_tune(_request(tmp_path, data, declarations))

    (spec,) = trainer.configs
    assert spec["call_probe"] == {
        "name": CALL_PROBE_NAME,
        "text": f"<|tool_call_start|>[{CALL_PROBE_NAME}()]<|tool_call_end|>",
    }
    assert spec["tools"][0]["function"]["name"] == "show_map"


def test_lfm_calls_in_another_familys_markers_are_refused(tmp_path, trainer):  # noqa: F811
    data, declarations = _split(
        tmp_path, lambda i: render_call(ToolCall("show_map", {"query": f"s{i}"}), "gemma4")
    )

    result = run_tune(_request(tmp_path, data, declarations))

    failed = [c for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert any(c.name == CALLS_CHECK and "reads no call in it" in c.detail for c in failed)
    assert any(
        '<|tool_call_start|>[show_map(query="s0")]<|tool_call_end|>' in c.detail for c in failed
    )
    assert trainer.configs == []


def test_text_after_an_lfm_call_is_refused(tmp_path, trainer):  # noqa: F811
    """The cards show text after a call; the runtime hands it over as the reply's
    text, and the call ending `tune` trains is right only right after a call."""
    data, declarations = _split(
        tmp_path,
        lambda i: render_call(ToolCall("show_map", {"query": f"s{i}"}), "lfm2") + "On the map.",
    )

    result = run_tune(_request(tmp_path, data, declarations))

    failed = [c for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert any(c.name == CALLS_CHECK and "text follows the call" in c.detail for c in failed)


def test_tune_reads_lfms_declarations_as_lfm2s(tmp_path, trainer):  # noqa: F811
    data, declarations = _split(
        tmp_path, lambda i: render_call(ToolCall("show_map", {"query": f"s{i}"}), "lfm2")
    )
    declarations.write_text(
        declarations.read_text(encoding="utf-8").replace('"d"', '"ends<|im_end|>"'),
        encoding="utf-8",
    )

    result = run_tune(_request(tmp_path, data, declarations))

    failed = [c for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert any("LFM2's chat templates" in c.detail for c in failed)
    assert trainer.configs == []


# -- convert --------------------------------------------------------------------


def _checkpoint(tmp_path: Path, model: str, record: dict | None) -> Path:
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(
        json.dumps(
            {"model_type": "lfm2", "architectures": ["Lfm2ForCausalLM"], "_name_or_path": model}
        ),
        encoding="utf-8",
    )
    if record is not None:
        (ckpt / models.PROVENANCE_NAME).write_text(
            json.dumps({"base_model": model, **record}), encoding="utf-8"
        )
    return ckpt


def _template_flag(request: ExportRequest) -> str:
    (flag,) = [f for f in request.extra_flags if f.startswith(models.TEMPLATE_FLAG + "=")]
    return flag.split("=", 1)[1]


@pytest.mark.parametrize("model", sorted(TEMPLATES))
def test_a_checkpoint_trained_with_declarations_converts_with_its_familys_template(model, tmp_path):
    """Not the composed template a checkpoint trained with declarations otherwise
    gets, which reads each message with `.get()` and does not render in MiniJinja."""
    ckpt = _checkpoint(
        tmp_path, model, {"prompt_mode": "runtime_rendered", "declarations_sha256": "sha256:ab"}
    )

    request = ExportRequest(model=str(ckpt), output_dir=tmp_path / "out", recipes=["none"])

    assert Path(_template_flag(request)) == Path(models.packaged_template(TEMPLATES[model][1]))
    assert any(
        "was set by litetune" in c.detail and TEMPLATES[model][1] in c.detail
        for c in request.plan.checks
    )
    assert request.plan.rules.bundle_model_type == "lfm2"


def test_a_template_of_the_callers_own_is_refused_for_an_lfm_tool_checkpoint(tmp_path):
    ckpt = _checkpoint(
        tmp_path, LFM25, {"prompt_mode": "runtime_rendered", "declarations_sha256": "sha256:ab"}
    )

    with pytest.raises(models.FlagRefused, match="trained with tool declarations"):
        ExportRequest(
            model=str(ckpt),
            output_dir=tmp_path / "out",
            recipes=["none"],
            extra_flags=[f"{models.TEMPLATE_FLAG}=/some/template.jinja"],
        )


# -- verify ---------------------------------------------------------------------


def test_the_reference_is_read_at_lfm2s_markers():
    from litetune.verify import _reference_on_the_tool_path

    text = '<|tool_call_start|>[show_map(query="Paris")]<|tool_call_end|><|im_end|>'

    assert _reference_on_the_tool_path([text], LFM25) == [
        [ToolCall("show_map", {"query": "Paris"})]
    ]
    assert _reference_on_the_tool_path([text], "google/functiongemma-270m-it") == [[]]


def test_verify_takes_the_tool_path_for_lfm_with_declarations(tmp_path):
    from litetune.verify import VerifyRequest, _tool_path_reason

    request = VerifyRequest(
        model=tmp_path / "model.litertlm",
        reference=LFM2,
        data=tmp_path / "heldout.jsonl",
        prompt_mode=PromptMode.RUNTIME_RENDERED,
    )

    chosen, why = _tool_path_reason(request, MOBILE_ACTIONS)

    assert chosen
    assert "LiquidAI/LFM2-700M is lfm2, whose runtime renders tool declarations" in why


def test_verify_asks_the_tool_path_for_a_bundle_typed_lfm2(tmp_path):
    """So an LFM bundle typed otherwise is not measured as a model that never calls."""
    from litetune.toolpath import ToolPathBackend
    from litetune.verify import VerifyRequest, _candidate_backend

    request = VerifyRequest(
        model=tmp_path / "model.litertlm",
        reference=LFM25,
        data=tmp_path / "heldout.jsonl",
        prompt_mode=PromptMode.RUNTIME_RENDERED,
    )

    backend = _candidate_backend(request, MOBILE_ACTIONS)

    assert isinstance(backend, ToolPathBackend)
    assert backend.model_type == "lfm2"


def test_text_lfm2s_templates_cannot_render_is_refused_outside_the_function_too(tmp_path):
    """LFM2's templates write each entry whole through `tojson`."""
    path = tmp_path / "tools.json"
    tools = _tool({"a": {"type": "string", "description": "x"}})
    tools[0]["note"] = "ends<|im_end|>"
    path.write_text(json.dumps(tools), encoding="utf-8")

    with pytest.raises(DeclarationsError, match="LFM2's chat templates"):
        read_declarations(path, "lfm2")
