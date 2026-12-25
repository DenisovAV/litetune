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


@pytest.mark.parametrize(("value", "want"), [(2.5, "2.5"), (None, "None")])
def test_the_string_macro_writes_a_float_and_none_as_python_where_a_runtime_would_not(value, want):
    # minja writes a float with `string` as 2.500000 and None as an empty string; the macro does
    # not reach for either. An environment that writes values that way stands in for it.
    env = _env()
    env.finalize = lambda x: f"{x:f}" if isinstance(x, float) else ("" if x is None else x)
    got = env.from_string(onnx_templates.STRING + "{{ string(v) }}").render(v=value)
    assert got == want


def test_in_by_split_refuses_a_loop_filter_testing_against_a_literal():
    with pytest.raises(onnx_templates.UnwrittenTest):
        onnx_templates.in_by_split("{% for x in xs if x in 'ab' %}{{ x }}{% endfor %}")


def test_in_by_split_leaves_a_loop_over_a_literal():
    text = "{% for c in 'ab' %}{{ c }}{% endfor %}"
    assert onnx_templates.in_by_split(text) == (text, 0)


def test_in_by_split_refuses_a_test_of_a_joined_string():
    for text in ("{% if 'a' ~ b in c %}{% endif %}", "{% if 'a' + b in c %}{% endif %}"):
        with pytest.raises(onnx_templates.UnwrittenTest):
            onnx_templates.in_by_split(text)


def test_dictsort_by_sort_stays_inside_one_tag():
    text = (
        "{% for a, b in pairs %}{{ a }}{% endfor %}"
        "{% for k, v in d | dictsort %}{{ k }}={{ v }};{% endfor %}"
    )
    written, n = onnx_templates.dictsort_by_sort(text)
    assert n == 1
    assert "for a, b in pairs %}" in written
    kw = {"pairs": [(1, 2)], "d": {"b": 1, "A": 2}}
    assert _render(written, **kw) == _render(text, **kw)


def test_dictsort_by_sort_keeps_each_value_through_a_recursive_macro():
    text = (
        "{% macro f(m) %}{% for k, v in m | dictsort %}{{ k }}="
        "{% if v is mapping %}({{ f(v) }}){% else %}{{ v }}{% endif %};{% endfor %}{% endmacro %}"
        "{{ f(d) }}"
    )
    written, n = onnx_templates.dictsort_by_sort(text)
    assert n == 1
    d = {"b": "3", "a": {"y": "2", "X": "1"}}
    assert _render(written, d=d) == _render(text, d=d) == "a=(X=1;y=2;);b=3;"


def test_dictsort_by_sort_refuses_a_loop_filter():
    with pytest.raises(onnx_templates.UnwrittenTest):
        onnx_templates.dictsort_by_sort("{% for k, v in m | dictsort if k %}{% endfor %}")
    with pytest.raises(onnx_templates.UnwrittenTest):
        onnx_templates.dictsort_by_sort(
            "{% for k, v in m.items() if k in x | dictsort %}{% endfor %}"
        )


def test_in_by_split_rewrites_an_index_inside_a_rewritten_name_once():
    text = "{% if 'a' in m['b'] %}y{% endif %}"
    written, n = onnx_templates.in_by_split(text)
    assert n == 1
    for m in ({"b": "xa"}, {"b": "x"}):
        assert _render(written, m=m) == _render(text, m=m)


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


@pytest.mark.parametrize(
    "text",
    [
        "{% if a == 'x' in y %}{% endif %}",
        "{% if a != 'x' in y %}{% endif %}",
        "{% if '' in y %}{% endif %}",
        "{% if role in 'user,assistant' %}{% endif %}",
        "{{ '}}' }}{% if 'x' in y %}{% endif %}",
        "{% if 'x'in y %}{% endif %}",
        "{% if 'x' in (y) %}{% endif %}",
    ],
)
def test_a_test_minja_would_answer_otherwise_is_refused(text):
    with pytest.raises(onnx_templates.UnwrittenTest):
        onnx_templates.in_by_split(text)


@pytest.mark.parametrize(
    "text", ["{% for c in 'abc' %}{{ c }}{% endfor %}", "{% if 'a' in ['a', 'b'] %}y{% endif %}"]
)
def test_a_literal_minja_reads_as_jinja2_does_is_left_alone(text):
    assert onnx_templates.in_by_split(text) == (text, 0)


@pytest.mark.parametrize(
    "mapping",
    [
        {"label": 1, "Zone": 2, "time": 3},
        {"eventDate": 1, "event_name": 2, "ID": 3, "amount": 4},
        {"b": 1, "B": 2, "a": 3},
        {},
    ],
)
def test_a_dictsort_loop_written_over_sorted_keys_renders_as_dictsort(mapping):
    text = (
        "{%- for k, v in d | dictsort -%}{{ k }}={{ v }}{{ ',' if not loop.last }}"
        "{%- for k2, v2 in {'Q': 1, 'p': 2} | dictsort %}[{{ k2 }}]{% endfor -%}{%- endfor -%}"
    )
    written, n = onnx_templates.dictsort_by_sort(text)
    assert n == 2
    assert "| dictsort" not in written
    assert _render(written, d=mapping) == _render(text, d=mapping)


def test_a_dictsort_in_another_shape_is_refused():
    with pytest.raises(onnx_templates.UnwrittenTest):
        onnx_templates.dictsort_by_sort("{{ d | dictsort | first }}")


def test_only_functiongemma_gets_its_dictsort_loops_written():
    text = "{% for k, v in d | dictsort %}{{ k }}{% endfor %}"
    got = onnx_templates.folder_template("functiongemma", text)
    assert got is not None
    assert "| dictsort" not in got[0]
    assert "1 dictsort loops written over sorted keys" in got[1]
    assert onnx_templates.folder_template("granite-4.1", text) is None


@pytest.mark.parametrize(
    "value, want",
    [(["string", "null"], "['STRING', 'NULL']"), (7, "7"), ([], "[]")],
)
def test_the_upper_macro_writes_a_list_and_an_integer_as_upper_does(value, want):
    got = _render(onnx_templates.UPPER + "{{ upper(v) }}", v=value)
    assert got == want == str(value).upper()


@pytest.mark.parametrize(
    "value", [True, 2.5, {"a": 1}, ["it's"], [1], ["a\\b"], ["a\nb"], ["x\tz"], ["\u00e9"]]
)
def test_the_upper_macro_raises_on_a_value_it_would_write_otherwise(value):
    env = _env()
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(ValueError(m))
    with pytest.raises(ValueError, match="upper"):
        env.from_string(onnx_templates.UPPER + "{{ upper(v) }}").render(v=value)


def test_the_probe_declarations_hold_names_dictsort_orders_by_case():
    names = list(onnx_templates.TOOL_DECLARATIONS[0]["function"]["parameters"]["properties"])
    assert sorted(names) != sorted(names, key=str.lower)


def test_the_upper_macro_writes_a_space_and_a_tilde_in_a_list_element():
    v = ["a b~"]
    assert _render(onnx_templates.UPPER + "{{ upper(v) }}", v=v) == str(v).upper()


def test_in_by_split_leaves_a_loop_over_a_literal_with_whitespace_control():
    text = "{%- for c in 'ab' -%}{{ c }}{%- endfor %}"
    assert onnx_templates.in_by_split(text) == (text, 0)


@pytest.mark.parametrize(
    "text",
    [
        "{% if role in'user' %}{% endif %}",
        "{% if 'a' ~ m.b in c %}{% endif %}",
        "{% if 'a' ~ m['k'] in c %}{% endif %}",
        "{% if 'a' ~ (b) in c %}{% endif %}",
        "{% if 'a' + b | lower in c %}{% endif %}",
        "{% if a >= 'x' in y %}{% endif %}",
        "{% if a <= 'x' in y %}{% endif %}",
    ],
)
def test_in_by_split_refuses_more_shapes_minja_answers_otherwise(text):
    with pytest.raises(onnx_templates.UnwrittenTest):
        onnx_templates.in_by_split(text)


def test_in_by_split_leaves_a_test_against_a_mapping_literal():
    text = "{% if 'a' in {'a': 1} %}y{% endif %}"
    assert onnx_templates.in_by_split(text) == (text, 0)


def test_dictsort_by_sort_builds_its_pairs_before_the_loop():
    # Under minja a recursive macro call inside the loop resets the mapping's name, so the loop
    # iterates pairs built before it rather than looking each value up; Jinja2 cannot show that.
    written, _ = onnx_templates.dictsort_by_sort(
        "{% for k, v in d | dictsort %}{{ k }}{% endfor %}"
    )
    assert re.search(r"for k, v in lt_dictsort_0\.p\s*%\}", written)
    assert "[k]" not in written and "[lt_dictsort_key]]]" in written


def test_dictsort_by_sort_keeps_whitespace_control():
    text = "<\n  {%- for k, v in d | dictsort -%}\n  {{ k }}\n  {%- endfor -%}\n>"
    written, _ = onnx_templates.dictsort_by_sort(text)
    d = {"b": 1, "A": 2}
    assert _render(written, d=d) == _render(text, d=d) == "<Ab>"


def test_dictsort_by_sort_takes_a_bar_without_spaces():
    text = "{% for k, v in d|dictsort %}{{ k }}{% endfor %}"
    written, n = onnx_templates.dictsort_by_sort(text)
    assert n == 1 and _render(written, d={"b": 1, "A": 2}) == "Ab"
