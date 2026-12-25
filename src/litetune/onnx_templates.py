"""The chat template an ONNX folder carries, written so that onnxruntime-genai renders it as
transformers renders the checkpoint's own.

onnxruntime-genai 0.20.0 renders a template with onnxruntime-extensions' minja (ff54fe1,
shared/api/minja.hpp), which is not Jinja2 in four ways the templates of litetune's tool families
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
  Qwen's and MiniCPM5's `'</think>' in content` never strips a think block. No macro reaches an
  operator: `in_by_split` writes each such test as `split` does it.

Measured 2026-12-25 on the templates of Qwen2.5-0.5B-Instruct, Qwen3-0.6B, Qwen3.5-0.8B,
LFM2-700M, LFM2.5-350M, litetune's LFM2.5-VL template and FunctionGemma-270m-it, with 0, 1 and
every declaration of litetune's accepted shapes over seven conversations (a user turn, system and
user, a call and its response with and without a generation prompt, two calls with responses, a
call with escaped, float, boolean and list arguments, and a turn with a think block): every case
rendered by onnxruntime-genai 0.20.0 through the template written here the same text as
transformers through the checkpoint's, and encoded to the same ids; the same templates rendered by
transformers gave the checkpoint's text unchanged (lora_project/measurements/
2026-12-25-onnx-every-family/toolpath/). `convert onnx` checks the folder it writes the same way
(`TOOL_CASES`), so a template this does not hold for is not published.

Without declarations, measured the same day over the three conversations of `PLAIN_CASES` on
gemma-3-270m-it, granite-4.1-3b, MiniCPM5-1B, Qwen2.5-0.5B-Instruct, Qwen3.5-0.8B and
FunctionGemma folders: every one rendered as transformers renders it, text and ids, MiniCPM5's
only once its `in` tests were written by `split` (2 of 3 before: the think block of an earlier
turn was kept); `convert onnx` renders them for every family.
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
UPPER: Final = (
    "{#- onnxruntime-extensions' minja has no upper filter: one for ASCII letters -#}\n"
    "{%- macro upper(text) -%}{%- if text is string -%}"
    "{%- set ns_upper = namespace(out='') -%}{%- for c in text -%}"
    "{%- set ns_upper.out = ns_upper.out ~ {" + _ASCII_UPPER + "}.get(c, c) -%}{%- endfor -%}"
    "{{- ns_upper.out -}}{%- elif text is defined -%}{{- text | string -}}{%- endif -%}"
    "{%- endmacro -%}\n"
)
REPLACE: Final = (
    "{#- onnxruntime-extensions' minja has no replace filter: one for a one-character old -#}\n"
    "{%- macro replace(text, old, new) -%}{%- for c in text -%}{%- if c == old -%}{{- new -}}"
    "{%- else -%}{{- c -}}{%- endif -%}{%- endfor -%}{%- endmacro -%}\n"
)
STRING: Final = (
    "{#- onnxruntime-extensions' minja writes a float through string as std::to_string does "
    "(2.500000); tojson writes it as Python's str does -#}\n"
    "{%- macro string(v) -%}{%- if v is float -%}{{- v | tojson -}}{%- elif v is none -%}None"
    "{%- else -%}{{- v -}}{%- endif -%}{%- endmacro -%}\n"
)

# `'literal' in name`: a quoted literal tested against a name, an attribute or an index.
_IN_TEST: Final = re.compile(r"""(['"])((?:(?!\1).)+)\1 in ([A-Za-z_][A-Za-z_0-9.\[\]'"]*)""")


def in_by_split(text: str) -> tuple[str, int]:
    """`text` with each `'literal' in name` written as a test minja answers as Jinja2 does --
    by `split` where `name` is a string, by `in` where it is not -- and how many were written."""

    def written(m: re.Match[str]) -> str:
        literal, name = f"{m.group(1)}{m.group(2)}{m.group(1)}", m.group(3)
        return (
            f"({name} is string and {name}.split({literal})|length > 1 "
            f"or {name} is not string and {literal} in {name})"
        )

    return _IN_TEST.subn(written, text)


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
REWRITES_IN: Final = frozenset({"qwen-3", "qwen-3.5", "minicpm5"})


def folder_template(family: str | None, text: str) -> tuple[str, list[str]] | None:
    """The template the folder of a `family` checkpoint carries, and what was written into it;
    None when nothing is."""
    preludes = PRELUDES.get(family or "", ())
    out, notes = text, []
    if family in REWRITES_IN:
        out, n = in_by_split(out)
        if n:
            notes.append(f"{n} `'text' in name` tests written by split")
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
# empty object, lower-case types), alone and all together, over conversations with a call, its
# response and a think block.
TOOL_DECLARATIONS: Final = (
    _fn(
        "set_alarm",
        "Set an alarm",
        {
            "type": "object",
            "properties": {
                "time": {"type": "string", "description": "HH:MM"},
                "label": {"type": "string", "description": "which", "enum": ["work", "home"]},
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
    "function": {"name": "set_alarm", "arguments": {"time": "07:00", "label": "work"}},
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
)
TOOL_CASES: Final = tuple(
    {"messages": messages, "tools": tools, "add_generation_prompt": gen}
    for tools in ([TOOL_DECLARATIONS[0]], list(TOOL_DECLARATIONS))
    for messages, gen in TOOL_CONVERSATIONS
)
# The conversations every family's folder is rendered both ways with, no declarations: the ones
# above without a call or a tool turn, which every family's template takes.
PLAIN_CASES: Final = tuple(
    {"messages": messages, "tools": None, "add_generation_prompt": gen}
    for messages, gen in TOOL_CONVERSATIONS
    if not any(turn["role"] == "tool" or "tool_calls" in turn for turn in messages)
)


def probe_cases(tool_path: bool) -> list[dict[str, Any]]:
    """What `convert onnx`'s probe renders both ways beside its one message: `PLAIN_CASES`,
    and `TOOL_CASES` for a family with a tool path."""
    return [*PLAIN_CASES, *(TOOL_CASES if tool_path else ())]
