"""The chat template an ONNX folder carries, written so that onnxruntime-genai renders it as
transformers renders the checkpoint's own.

onnxruntime-genai 0.20.0 renders a template with onnxruntime-extensions' minja (ff54fe1,
shared/api/minja.hpp), which is not Jinja2 in three ways the templates of litetune's families
meet. Each is answered here in the template text alone, with nothing an app has to do:

- **Tools are rewritten unless the template names them raw.** `NormalizeTools`
  (shared/api/chat_template.cc:284-329) unwraps `{"type": "function", "function": {...}}`, drops
  `required`, `enum` and nested schemas and writes `string` as `str`, unless
  `TemplateWantsRawTools` (chat_template.cc:345-360) finds `tool.function`, `tool|tojson` or
  `tools|tojson` in the template's text. FunctionGemma's template reads `tool['function']`, so a
  Jinja comment naming `tool.function` (`RAW_TOOLS`) hands it the tools as transformers does.
- **No `upper`, `replace` or float-faithful `string` filter.** minja's builtins
  (minja.hpp:3722-4060) have no `upper` and no `replace`, and its `string` writes a float with
  std::to_string, `2.5` as `2.500000` (minja.hpp:662-669). A macro is looked up by the same name a
  filter is (`map('upper')` included), so each is defined as a macro (`UPPER`, `REPLACE`,
  `STRING`). minja walks a string byte by byte: `UPPER` changes the ASCII letters and leaves every
  other byte as it is, which is Python's `str.upper` on the ASCII type names JSON Schema has
  (`string`, `object`, ...) but not on text with lower-case letters beyond ASCII; `REPLACE` takes a
  one-character `old`, the only kind these templates pass; `STRING` writes a float through
  `tojson`, which is Python's `str` for floats outside [1e15, 1e16).
- **`'text' in a_string` is always false** (minja.hpp:1985-1988, `Value::contains` 544-557), so
  Qwen3's, Qwen 3.5's, LFM2.5's and MiniCPM5's `'</think>' in content` never strips a think
  block. No macro reaches an operator: `in_by_split` writes each such test inside a tag as `split`
  does it, and refuses one it cannot write whole (`not in`, an empty literal, a literal on the
  right, a comparison or a filter, call or index beside it, a tag whose string holds its end).
- **`dictsort` is case-sensitive** (minja.hpp:3798-3808), Jinja2's is not, so FunctionGemma's
  declarations with `Zone` beside `label` came out in another order. `dictsort_by_sort` writes
  each such loop over the keys sorted by minja's `sort`, which lower-cases ASCII and is stable as
  Jinja2's is; keys with upper-case letters beyond ASCII may still sort otherwise.

Measured 2026-12-25 with onnxruntime-genai 0.20.0 and transformers 5.27.1 over `probe_cases`
(lora_project/measurements/2026-12-25-onnx-every-family/multiturn/): every case rendered through
the template written here the same text as transformers through the checkpoint's, and encoded to
the same ids, on gemma-3-270m-it, FunctionGemma-270m-it, Qwen2.5-0.5B- and -1.5B-Instruct,
Qwen3-0.6B and -1.7B, Qwen3.5-0.8B, -2B and -4B, LFM2-700M, -2.6B and -2.6B-Exp, LFM2.5-230M,
-350M, -1.2B-Instruct, -1.2B-Thinking, -1.2B-JP, -1.2B-JP-202606 and -2.6B, litetune's
LFM2.5-VL template, MiniCPM5-1B, granite-4.1-3b and InternVL3-1B-hf, with thinking left unset.
Without the `in` rewrite LFM2.5-350M, -1.2B-Instruct, -1.2B-Thinking and -1.2B-JP rendered 18
of 21 (the think block of an earlier turn kept), LFM2.5-2.6B 3 of 5, and LFM2.5-230M, Qwen3-0.6B
and -1.7B, Qwen3.5-0.8B, -2B and -4B 15 of 21; FunctionGemma without the dictsort rewrite 5 of
21. `convert onnx` renders the same cases against every folder it writes, so a template they do
not hold for is not published; they are a sample of conversations, not every one an app may send.
"""

from __future__ import annotations

import re
import string
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, Final

RAW_TOOLS: Final = (
    "{#- tool.function: onnxruntime-extensions hands tools to a template that names this "
    "unchanged -#}\n"
)
_ASCII_UPPER: Final = ",".join(f"'{c}':'{c.upper()}'" for c in string.ascii_lowercase)
# The characters a list element may hold for the macro to write what Jinja2's upper writes, which
# upper-cases the list's repr: printable ASCII but the quote and the backslash. repr escapes a
# control character and the backslash and changes its quotes for a quote, and upper here changes
# only ASCII letters, so an element holding any other character is refused.
_REPR_PLAIN: Final = ",".join(f"'{chr(c)}':1" for c in range(0x20, 0x7F) if chr(c) not in "'\\")
# minja sets a macro's arguments on the context the macro was defined in (minja.hpp:1532-1552),
# where the template's own variables and an app's `chat_template_kwargs` also live: the names are
# ones no template here uses.
UPPER: Final = (
    "{#- onnxruntime-extensions' minja has no upper filter: one for ASCII letters -#}\n"
    "{%- macro upper(lt_upper_text) -%}{%- if lt_upper_text is string -%}"
    "{%- set lt_upper_ns = namespace(out='') -%}{%- for c in lt_upper_text -%}"
    "{%- set lt_upper_ns.out = lt_upper_ns.out ~ {" + _ASCII_UPPER + "}.get(c, c) -%}"
    "{%- endfor -%}{{- lt_upper_ns.out -}}"
    "{%- elif lt_upper_text is not defined -%}"
    "{%- elif lt_upper_text is sequence and lt_upper_text is not mapping -%}["
    "{%- for lt_upper_x in lt_upper_text -%}"
    "{%- set lt_upper_ok = namespace(v=lt_upper_x is string) -%}"
    "{%- if lt_upper_ok.v -%}{%- for c in lt_upper_x -%}"
    "{%- if {" + _REPR_PLAIN + "}.get(c, 0) == 0 -%}{%- set lt_upper_ok.v = false -%}{%- endif -%}"
    "{%- endfor -%}{%- endif -%}"
    "{%- if not lt_upper_ok.v -%}"
    "{{- raise_exception('upper: a list holding something other than a plain string') -}}"
    "{%- endif -%}'{{- upper(lt_upper_x) -}}'{{- ', ' if not loop.last -}}{%- endfor -%}]"
    "{%- elif lt_upper_text is integer -%}{{- lt_upper_text -}}"
    "{%- else -%}"
    "{{- raise_exception('upper: not a string, a list of strings or an integer') -}}"
    "{%- endif -%}{%- endmacro -%}\n"
)
REPLACE: Final = (
    "{#- onnxruntime-extensions' minja has no replace filter: one for a one-character old -#}\n"
    "{%- macro replace(lt_replace_text, lt_replace_old, lt_replace_new) -%}"
    "{%- for c in lt_replace_text -%}{%- if c == lt_replace_old -%}{{- lt_replace_new -}}"
    "{%- else -%}{{- c -}}{%- endif -%}{%- endfor -%}{%- endmacro -%}\n"
)
STRING: Final = (
    "{#- onnxruntime-extensions' minja writes a float through string as std::to_string does "
    "(2.500000); tojson writes it as Python's str does -#}\n"
    "{%- macro string(lt_string_v) -%}{%- if lt_string_v is float -%}"
    "{{- lt_string_v | tojson -}}{%- elif lt_string_v is none -%}None"
    "{%- else -%}{{- lt_string_v -}}{%- endif -%}{%- endmacro -%}\n"
)

# A test `in_by_split` writes: a string literal (`_string_spans`), ` in `, then a name, an
# attribute or an index.
_IN_NAME: Final = re.compile(r"""\s+in\s+([A-Za-z_][A-Za-z_0-9.\[\]'"]*)""")
_NOT_IN: Final = re.compile(r"\s+not\s+in\b")
_TAG: Final = re.compile(r"\{%.*?%\}|\{\{.*?\}\}", re.S)
# What may come before a rewritten test and after it and still leave it whole: the tag's opening,
# a keyword or a bracket before it; the tag's end, a boolean operator, a closing bracket or a comma
# after it. Anything else (`~`, `+`, a filter, a call, an index) binds tighter than `in` in Jinja
# and would bind to the rewritten test here.
_BEFORE_TEST: Final = re.compile(r"(?:\{%-?|\{\{-?|\b(?:if|elif|and|or|not)|[(,]|(?<![=!<>])=)\s*$")
_AFTER_TEST: Final = re.compile(r"\s*(?:-?%\}|-?\}\}|\)|,|\b(?:or|and|else|if)\b)")


class UnwrittenTest(ValueError):
    """A `'literal' in name` test `in_by_split` does not know how to write."""


def _string_spans(body: str) -> list[tuple[int, int]]:
    """Where each string literal of a tag's text starts and ends, its quotes included; a
    backslash escapes the character after it, as in Jinja2 and minja (minja.hpp:2384-2430)."""
    spans, i = [], 0
    while i < len(body):
        quote = body[i]
        if quote not in "'\"":
            i += 1
            continue
        j = i + 1
        while j < len(body) and body[j] != quote:
            j += 2 if body[j] == "\\" else 1
        spans.append((i, j + 1))
        i = j + 1
    return spans


def in_by_split(text: str) -> tuple[str, int]:
    """`text` with each `'literal' in name` inside a tag written as a test minja answers as Jinja2
    does -- by `split` where `name` is a string, by `in` where it is not -- and how many were
    written. Text inside a string literal is left as it is. Raises `UnwrittenTest` for a `not in`
    test against a literal, and for a test whose neighbours would bind to its parts."""
    count = 0

    def tag(t: re.Match[str]) -> str:
        nonlocal count
        body, out, last = t.group(0), [], 0
        spans = _string_spans(body)
        if spans and spans[-1][1] > len(body):
            # The tag ends inside a string, so `_TAG` cut it at a `%}` or `}}` the string holds.
            raise UnwrittenTest(f"a tag whose string holds its own end: {body[:60]}")
        for start, end in spans:
            if start < last:
                continue
            literal = body[start:end]
            # A `for` header's own `in` iterates the literal, as in Jinja2; any later `in` of the
            # tag, such as a loop filter's, is a test.
            header = re.fullmatch(r"\{%-?\s*for\s+\w+(?:\s*,\s*\w+)*\s+in\s*", body[:start])
            if re.search(r"\bin\s*$", body[last:start]) and header is None:
                raise UnwrittenTest(
                    f"a test against a string literal, which minja answers false: "
                    f"{body[max(0, start - 12) : end]}"
                )
            if _NOT_IN.match(body, end):
                raise UnwrittenTest(
                    f"a `not in` test minja answers otherwise: {body[start:end + 12]}"
                )
            if re.match(r"\s*[~+]", body[end:]) and re.search(r"\bin\b", body[end:]):
                # `'a' ~ b in c` tests `'a' ~ b`, a string minja's `in` answers false; with any
                # operand (`(b)`, `b | f`) the test is refused, as is a join an `in` follows.
                raise UnwrittenTest(f"a test of a joined string: {body[start:end + 16]}")
            m = _IN_NAME.match(body, end)
            if m is None:
                # A list or mapping literal on the right is one minja's `in` answers as Jinja2.
                if re.match(r"\s*in\b", body[end:]) and not re.match(r"\s*in\s*[\[{]", body[end:]):
                    raise UnwrittenTest(f"a test in a shape not written: {body[start:end + 16]}")
                continue
            if end - start == 2:
                # minja's split never ends on an empty separator (minja.hpp:2065-2077).
                raise UnwrittenTest(f"a test of an empty string: {body[start:end + 12]}")
            if not _BEFORE_TEST.search(body, 0, start) or not _AFTER_TEST.match(body, m.end()):
                around = body[max(0, start - 8) : m.end() + 8]
                raise UnwrittenTest(f"a test whose neighbours bind to its parts: {around}")
            name = m.group(1)
            out += [
                body[last:start],
                f"({name} is string and {name}.split({literal})|length > 1 "
                f"or {name} is not string and {literal} in {name})",
            ]
            last, count = m.end(), count + 1
        return "".join([*out, body[last:]])

    return _TAG.sub(tag, text), count


# `{% for k, v in X | dictsort %}`, the whole tag. minja's dictsort orders the keys by
# `std::sort`, case-sensitively (minja.hpp:3798-3808); Jinja2's lower-cases them first. minja's
# `sort` filter does lower-case ASCII and is stable (minja.hpp:3809-3845), and a for over a
# mapping yields its keys (minja.hpp:417-423), so the keys are gathered and sorted by it.
_DICTSORT: Final = re.compile(
    r"\{%(-?)\s*for\s+(\w+)\s*,\s*(\w+)\s+in\s+((?:(?!%\}).)+?)\s*\|\s*dictsort\s*(-?)%\}",
    re.S,
)


def dictsort_by_sort(text: str) -> tuple[str, int]:
    """`text` with each `for k, v in X | dictsort` written as a loop over X's keys sorted by
    minja's `sort`, which orders them as Jinja2's dictsort does for ASCII keys, and how many were
    written. Raises `UnwrittenTest` for a dictsort in any other shape."""
    count = 0

    def loop(m: re.Match[str]) -> str:
        nonlocal count
        left, key, value, mapping, right = m.groups()
        if re.search(r"\bif\b", mapping):
            # A loop filter: `X if c | dictsort` sorts what the filter gives, not X.
            raise UnwrittenTest(f"a dictsort loop with a filter: {m.group(0)[:80]}")
        keys = f"lt_dictsort_{count}"
        count += 1
        return (
            # The pairs are built before the loop runs, as dictsort builds them: minja gives a
            # macro call no scope of its own (minja.hpp:1532-1539), so a recursive call inside
            # the loop, as FunctionGemma's format_parameters makes, resets the mapping's name
            # and this namespace's, but not the list the loop already iterates.
            f"{{%{left} set {keys} = namespace(k=[], p=[]) -%}}"
            f"{{%- for lt_dictsort_key in ({mapping}) -%}}"
            f"{{%- set {keys}.k = {keys}.k + [lt_dictsort_key] -%}}{{%- endfor -%}}"
            f"{{%- for lt_dictsort_key in {keys}.k | sort -%}}"
            f"{{%- set {keys}.p = {keys}.p + [[lt_dictsort_key, ({mapping})[lt_dictsort_key]]] -%}}"
            f"{{%- endfor -%}}"
            f"{{%- for {key}, {value} in {keys}.p {right}%}}"
        )

    out = _DICTSORT.sub(loop, text)
    for t in _TAG.finditer(out):
        if re.search(r"\bdictsort\b", t.group(0)):
            raise UnwrittenTest(f"a dictsort minja orders otherwise: {t.group(0)[:80]}")
    return out, count


# What each family's folder template is given: the macros before it, and whether its `in` tests
# are rewritten. Families not named here keep the template the builder copied.
PRELUDES: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "functiongemma": (RAW_TOOLS, UPPER),
        "qwen-3.5": (STRING,),
        "lfm2": (REPLACE, STRING),
        "lfm2.5": (REPLACE, STRING),
        "lfm2.5-2.6b": (REPLACE, STRING),
        "lfm2.5-vl": (REPLACE, STRING),
    }
)
REWRITES_DICTSORT: Final = frozenset({"functiongemma"})
REWRITES_IN: Final = frozenset(
    {"qwen-3", "qwen-3.5", "minicpm5", "lfm2", "lfm2.5", "lfm2.5-2.6b", "lfm2.5-vl"}
)


def folder_template(family: str | None, text: str) -> tuple[str, list[str]] | None:
    """The template the folder of a `family` checkpoint carries, and what was written into it;
    None when nothing is."""
    preludes = PRELUDES.get(family or "", ())
    out, notes = text, []
    if family in REWRITES_IN:
        out, n = in_by_split(out)
        if n:
            notes.append(f"{n} `'text' in name` tests written by split")
    if family in REWRITES_DICTSORT:
        out, n = dictsort_by_sort(out)
        if n:
            notes.append(f"{n} dictsort loops written over sorted keys")
    if preludes:
        out = "".join(preludes) + out
        names = [p.split("macro ", 1)[1].split("(", 1)[0] for p in preludes if "macro " in p]
        if RAW_TOOLS in preludes:
            notes.append("a comment naming tool.function, so tools reach it unchanged")
        if names:
            notes.append("macros for " + ", ".join(names))
    return (out, notes) if out != text else None


def _fn(name: str, description: str, parameters: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": parameters},
    }


# The cases the convert probe renders both ways for a family with a tool path: each of these
# declarations, in shapes every family's declarations reader takes (every property described, no
# empty object, lower-case types; property names in both cases), alone and all together, over
# conversations with a call, its response and a think block.
TOOL_DECLARATIONS: Final = (
    _fn(
        "set_alarm",
        "Set an alarm",
        {
            "type": "object",
            "properties": {
                "time": {"type": "string", "description": "HH:MM"},
                "label": {"type": "string", "description": "which", "enum": ["work", "home"]},
                # An object with another property after it: a template that formats it by calling
                # its own macro again must still render the properties that follow.
                "repeat": {
                    "type": "object",
                    "description": "when again",
                    "properties": {
                        "days": {"type": "string", "description": "which days"},
                        "every": {"type": "integer", "description": "weeks"},
                    },
                },
                # Names a case-sensitive sort orders otherwise than Jinja2's dictsort.
                "Zone": {"type": "string", "description": "time zone"},
                "eventDate": {"type": "string", "description": "day"},
                "event_name": {"type": "string", "description": "what"},
            },
            "required": ["time"],
        },
    ),
    _fn(
        "send_sms",
        'Send a text — ünïcode «ok» "quoted" / slash',
        {
            "type": "object",
            "properties": {
                "to": {"type": "string", "description": "number"},
                "n": {"type": "integer", "description": "count"},
                "ok": {"type": "boolean", "description": "flag"},
                "x": {"type": "number", "description": "amount"},
                "tags": {"type": "array", "description": "tags", "items": {"type": "string"}},
            },
            "required": ["to", "n"],
        },
    ),
)
_CALL: Final = {
    "type": "function",
    "function": {
        "name": "set_alarm",
        "arguments": {
            "time": "07:00",
            "repeat": {"days": "mon", "every": 1},
            "label": "work",
            "Zone": "UTC",
            "eventDate": "mon",
        },
    },
}
_CALL_ESCAPED: Final = {
    "type": "function",
    "function": {
        "name": "send_sms",
        "arguments": {
            "to": 'O\'Brien \\ "q"\nline2 ü',
            "n": 3,
            "ok": True,
            "x": 2.5,
            "tags": ["a"],
        },
    },
}
TOOL_CONVERSATIONS: Final[tuple[tuple[list[dict[str, Any]], bool], ...]] = (
    ([{"role": "user", "content": "Wake me at 7"}], True),
    (
        [
            {"role": "system", "content": "You are a phone."},
            {"role": "user", "content": "Text mom"},
        ],
        True,
    ),
    (
        [
            {"role": "user", "content": "set alarm"},
            {"role": "assistant", "content": "", "tool_calls": [_CALL]},
            {"role": "tool", "name": "set_alarm", "content": '{"ok": true}'},
        ],
        True,
    ),
    (
        [
            {"role": "user", "content": "text O'Brien"},
            {"role": "assistant", "content": "Sure.", "tool_calls": [_CALL_ESCAPED]},
            {"role": "tool", "name": "send_sms", "content": "sent"},
            {"role": "user", "content": "thanks"},
        ],
        True,
    ),
    (
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "<think>\nplan\n</think>\n\nHello."},
            {"role": "user", "content": "weather?"},
        ],
        True,
    ),
    (
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "<think>\nfirst\n</think>\n\nHello."},
            {"role": "user", "content": "and you?"},
            {"role": "assistant", "content": "<think>\nsecond\n</think>\n\nFine."},
            {"role": "user", "content": "good"},
        ],
        True,
    ),
    (
        [
            {
                "role": "user",
                "content": (
                    "Transfer 1234567 to account 9876543210 on 2026-12-25 at 07:30, ref 00042."
                ),
            }
        ],
        True,
    ),
    (
        [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "alarm and a text"},
            {"role": "assistant", "content": "", "tool_calls": [_CALL, _CALL_ESCAPED]},
            {"role": "tool", "name": "set_alarm", "content": '{"ok": true}'},
            {"role": "tool", "name": "send_sms", "content": "sent"},
            {"role": "assistant", "content": "Done."},
            {"role": "user", "content": "thanks"},
        ],
        True,
    ),
)
TOOL_CASES: Final = tuple(
    {"messages": messages, "tools": tools, "add_generation_prompt": gen}
    for tools in ([TOOL_DECLARATIONS[0]], list(TOOL_DECLARATIONS))
    for messages, gen in TOOL_CONVERSATIONS
)
# The conversations every family's folder is rendered both ways with, no declarations: the ones
# above without a call or a tool turn.
PLAIN_CASES: Final = tuple(
    {"messages": messages, "tools": None, "add_generation_prompt": gen}
    for messages, gen in TOOL_CONVERSATIONS
    if not any(turn["role"] == "tool" or "tool_calls" in turn for turn in messages)
)


def probe_cases(tool_path: bool) -> list[dict[str, Any]]:
    """What `convert onnx`'s probe renders both ways beside its one message: `PLAIN_CASES`,
    and `TOOL_CASES` for a family with a tool path."""
    return [*PLAIN_CASES, *(TOOL_CASES if tool_path else ())]
