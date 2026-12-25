"""What `onnx_templates` writes into a folder's template: under Jinja2, which transformers renders
with, the written template renders what the checkpoint's does, and each macro gives what the
filter it stands in for gives."""

from __future__ import annotations

import json
import re

import jinja2.ext
import pytest
from jinja2.sandbox import ImmutableSandboxedEnvironment

from litetune import onnx_templates


def _env() -> ImmutableSandboxedEnvironment:
    # transformers' settings for a string template (utils/chat_template_utils.py).
    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols]
    )
    env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None: json.dumps(
        x, ensure_ascii=ensure_ascii, indent=indent
    )
    return env


def _render(text: str, **kw) -> str:
    return _env().from_string(text).render(**kw)


@pytest.mark.parametrize("value", ["string", "object", "array", "Mixed_Case 9", ""])
def test_the_upper_macro_gives_what_upper_gives_on_ascii(value):
    got = _render(onnx_templates.UPPER + "{{ upper(v) }}", v=value)
    assert got == value.upper()


def test_the_upper_macro_writes_nothing_for_an_undefined_value():
    assert _render(onnx_templates.UPPER + "[{{ upper(missing) }}]") == "[]"


@pytest.mark.parametrize("value", ["a-b-c", "none", "--", ""])
def test_the_replace_macro_gives_what_replace_gives_for_one_character(value):
    got = _render(onnx_templates.REPLACE + "{{ replace(v, '-', '_') }}", v=value)
    assert got == value.replace("-", "_")


@pytest.mark.parametrize("value", [2.5, 0.1, 1e-7, 3, True, "x", None])
def test_the_string_macro_gives_what_string_gives(value):
    got = _render(onnx_templates.STRING + "{{ string(v) }}", v=value)
    assert got == _render("{{ v | string }}", v=value)


@pytest.mark.parametrize(
    "name", ["prefix </think> suffix", "nothing here", ["</think>", "x"], ["y"], {"</think>": 1}]
)
def test_an_in_test_written_by_split_answers_as_in_does(name):
    test = "{{ '</think>' in content }}"
    written, n = onnx_templates.in_by_split(test)
    assert n == 1
    assert _render(written, content=name) == _render(test, content=name)


def test_in_by_split_reaches_attributes_and_both_quotes():
    text = """{% if "<tool_call>" in message.content and '</think>' in m['content'] %}"""
    written, n = onnx_templates.in_by_split(text)
    assert n == 2
    assert 'message.content.split("<tool_call>")' in written
    assert "m['content'].split('</think>')" in written


def test_in_by_split_leaves_a_template_without_one_alone():
    assert onnx_templates.in_by_split("{% for x in xs %}{{ x }}{% endfor %}") == (
        "{% for x in xs %}{{ x }}{% endfor %}",
        0,
    )


@pytest.mark.parametrize(
    "text",
    [
        "Say 'yes' in English",
        "{{ \"'x' in y\" }}",
        "{% set s = \"a 'b' in c\" %}{{ s }}",
        "{% if 'a' in ['a', 'b'] %}y{% endif %}",
    ],
)
def test_in_by_split_leaves_text_and_string_literals_alone(text):
    assert onnx_templates.in_by_split(text) == (text, 0)


@pytest.mark.parametrize("name", ['say "hi" there', "nothing", "\n", "a\nb"])
def test_an_escaped_literal_is_written_whole(name):
    for test in ['{{ "\\"hi\\"" in content }}', "{{ '\\n' in content }}"]:
        written, n = onnx_templates.in_by_split(test)
        assert n == 1
        assert _render(written, content=name) == _render(test, content=name)


@pytest.mark.parametrize(
    "text",
    [
        "{% if 'x' not in s %}{% endif %}",
        "{{ 'x' in content|trim }}",
        "{{ 'x' in s.strip() }}",
        "{% if 'a' in m['k'] ~ 'z' %}{% endif %}",
        "{% set a = b ~ 'x' in y %}",
        "{{ 1 + 'x' in y }}",
    ],
)
def test_a_test_the_rewrite_cannot_write_whole_is_refused(text):
    with pytest.raises(onnx_templates.UnwrittenTest):
        onnx_templates.in_by_split(text)


# One template per prelude, using the filter its macro shadows, as each family's does.
_TEMPLATES = {
    "functiongemma": "{% for t in tools %}{{ t['function']['name'] | upper }}{% endfor %}",
    "qwen-3.5": "{% for m in messages %}{{ m.n | string }}"
    "{% if '</think>' in m.content %}T{% endif %}{% endfor %}",
    "lfm2": "{% for m in messages %}{{ m.content | string | replace('-', '_') }}"
    "{{ m.n | string }}{% endfor %}",
}


@pytest.mark.parametrize("family", sorted(_TEMPLATES))
def test_the_written_template_renders_what_the_checkpoints_does_under_jinja2(family):
    text = _TEMPLATES[family]
    got = onnx_templates.folder_template(family, text)
    assert got is not None
    written, notes = got
    assert notes
    kw = {
        "messages": [
            {"role": "user", "content": "a-b </think> c", "n": 2.5},
            {"role": "user", "content": ["x"], "n": None},
        ],
        "tools": list(onnx_templates.TOOL_DECLARATIONS),
    }
    assert _render(written, **kw) == _render(text, **kw)


def test_functiongemma_gets_the_marker_that_keeps_tools_raw():
    got = onnx_templates.folder_template("functiongemma", "{{ tools }}")
    assert got is not None
    assert "tool.function" in got[0]


@pytest.mark.parametrize("family", ["qwen-2.5", "granite-4.1", "gemma-3-text", None])
def test_a_family_with_nothing_to_write_keeps_the_builders_template(family):
    assert onnx_templates.folder_template(family, "{{ '</think>' in x }}") is None


@pytest.mark.parametrize("family", ["qwen-3", "minicpm5"])
def test_qwen3_and_minicpm5_get_their_in_tests_written_and_no_macros(family):
    got = onnx_templates.folder_template(family, "{{ '</think>' in x }}")
    assert got is not None
    written, notes = got
    assert "macro" not in written
    assert notes == ["1 `'text' in name` tests written by split"]


def test_every_tool_case_declares_tools_and_ends_on_a_prompt():
    assert len(onnx_templates.TOOL_CASES) == 2 * len(onnx_templates.TOOL_CONVERSATIONS)
    for case in onnx_templates.TOOL_CASES:
        assert case["tools"]
        assert case["add_generation_prompt"] is True


def test_the_plain_cases_carry_no_declarations_and_no_tool_turns():
    assert onnx_templates.PLAIN_CASES
    for case in onnx_templates.PLAIN_CASES:
        assert case["tools"] is None
        assert all(t["role"] in ("system", "user", "assistant") for t in case["messages"])
        assert all("tool_calls" not in t for t in case["messages"])


def test_a_family_with_a_tool_path_is_probed_with_both():
    assert onnx_templates.probe_cases(False) == list(onnx_templates.PLAIN_CASES)
    assert onnx_templates.probe_cases(True) == [
        *onnx_templates.PLAIN_CASES,
        *onnx_templates.TOOL_CASES,
    ]


@pytest.mark.parametrize(
    "family, macros, raw, split",
    [
        ("functiongemma", ["upper"], True, False),
        ("qwen-3.5", ["string"], False, True),
        ("qwen-3", [], False, True),
        ("minicpm5", [], False, True),
        ("lfm2", ["replace", "string"], False, True),
        ("lfm2.5", ["replace", "string"], False, True),
        ("lfm2.5-2.6b", ["replace", "string"], False, True),
        ("lfm2.5-vl", ["replace", "string"], False, True),
    ],
)
def test_each_family_gets_exactly_its_macros_and_rewrites(family, macros, raw, split):
    got = onnx_templates.folder_template(family, "{{ '</think>' in x }}")
    assert got is not None
    written, _ = got
    assert sorted(re.findall(r"macro (\w+)\(", written)) == sorted(macros)
    assert ("tool.function" in written) is raw
    assert (".split('</think>')" in written) is split
