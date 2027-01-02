"""Metrics over parsed structured outputs, with their uncertainty attached.

Two rules here were measured rather than chosen.

**Operation name and arguments are reported separately**, because they degrade
separately. Across the runs behind this tool the selected operation stayed at
0.995 while argument accuracy absorbed essentially all of the conversion loss.
A single exact-match number hides which of the two moved, and therefore hides
whether the fix is a different quantization recipe or more training data.

**Every proportion carries `n` and an interval**, because point estimates from
small held-out sets were repeatedly wrong: at n=64 a recipe comparison read as
0.172; at n=640 the same comparison was 0.024, and three conclusions drawn at
the smaller size were overturned. `difference()` therefore refuses to call a gap
real when the interval covers it, and says so in words the report can print.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Protocol

from litetune import structured
from litetune.structured import StructuredTarget

# 95% two-sided normal quantile.
Z95 = 1.959963985


def tango_interval(a_only: int, b_only: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Tango's score interval for `(a_only - b_only) / n`, the difference of two paired
    proportions over `n` pairs of which `a_only` only the first side got right and `b_only`
    only the second (Tango, "Equivalence test and confidence interval for the difference in
    proportions for the paired-sample design", Stat Med 1998;17:891-908).

    Every difference `d` whose score statistic is within `z` of zero: the statistic is
    `(a_only - b_only - n*d) / sqrt(n * (2*q + d*(1 - d)))`, with `q` the maximum-likelihood
    share of `b_only` pairs under `d`, and it falls as `d` rises, so each end is found by
    bisection. At `d = 0` the statistic is McNemar's, `(a_only - b_only) / sqrt(discordant)`,
    so the interval holds zero exactly when McNemar's test at `z` does. With no pair
    discordant the ends are `±z²/(n + z²)`. Checked against R's PropCIs `scoreci.mp` and
    ratesci's published example (`tests/test_metrics.py`).
    """
    if n <= 0 or a_only < 0 or b_only < 0 or a_only + b_only > n:
        raise ValueError(f"no paired sample has {a_only} and {b_only} discordant of {n}")

    def score(d: float) -> float:
        big_a = 2 * n
        big_b = -a_only - b_only + (2 * n - a_only + b_only) * d
        big_c = -b_only * d * (1 - d)
        q = (math.sqrt(max(big_b * big_b - 4 * big_a * big_c, 0.0)) - big_b) / (2 * big_a)
        spread = n * (2 * q + d * (1 - d))
        shift = a_only - b_only - n * d
        if spread <= 0:
            return 0.0 if shift == 0 else math.copysign(math.inf, shift)
        return shift / math.sqrt(spread)

    def end(bound: float) -> float:
        # The largest d whose score is above `bound`; the score falls as d rises.
        low, high = -1.0, 1.0
        for _ in range(100):
            mid = (low + high) / 2
            if score(mid) > bound:
                low = mid
            else:
                high = mid
        return (low + high) / 2

    return end(z), end(-z)


def rows_to_resolve(threshold: float) -> int | None:
    """The fewest paired rows on which a cost gate at `threshold` can pass a candidate that
    costs nothing.

    With no pair discordant, `paired_difference`'s interval ends at `z²/(n + z²)`
    (`tango_interval`), so a gate that passes an upper end at or under `threshold`
    needs `n >= z²(1 - threshold)/threshold`: 381 rows for 0.01. A candidate
    measurably better than its reference can pass on fewer. `None` for a threshold
    no interval can be at or under.
    """
    if not threshold > 0:
        return None
    if threshold >= 1:
        return 1
    rows = Z95 * Z95 * (1 - threshold) / threshold
    # A threshold below about 1e-308 makes this infinite, which ceil cannot take.
    if not math.isfinite(rows):
        return None
    need = max(1, math.ceil(rows))
    if need > 2**53:
        # Past a float's integers a row no longer moves the end, and the interval cannot
        # take a row count that large: the closed form is the answer.
        return need
    # On a threshold that is itself an end, the closed form and the bisected end the gate
    # reads can round apart by a row: step to the row count the gate agrees with. A row or
    # two at most, so the steps are bounded: past about 1e15 rows a row no longer moves the end.
    for _ in range(3):
        if tango_interval(0, 0, need)[1] <= threshold:
            break
        need += 1
    for _ in range(3):
        if need == 1 or tango_interval(0, 0, need - 1)[1] > threshold:
            break
        need -= 1
    return need


def rows_short_of(threshold: float, rows: int, unit: str = "rows") -> str:
    """What a straddling gate's message adds when the sample is too small for any agreeing
    file to pass (`rows_to_resolve`), or "". Its ends can round to the threshold itself."""
    need = rows_to_resolve(threshold)
    if need is None or rows >= need:
        return ""
    return (
        f"; with no {unit[:-1]} on which the two sides disagree, a gate of {threshold:.4f} "
        f"needs at least {need} {unit} to pass, and this split has {rows}"
    )


# ---------------------------------------------------------------------------
# The wire format
# ---------------------------------------------------------------------------
#
# FunctionGemma emits `call:NAME{key:value,...}`, and a value comes in two
# shapes. A string is delimited by a literal `<escape>` marker rather than
# quoted, so it may contain commas and braces; the parser below therefore scans
# argument pairs instead of splitting the body on punctuation. `<escape>` is
# part of the format, not a leaked special token -- see liveness.py, where
# flagging it would fail every correct output. A number, a boolean and a null
# are written bare, as the runtime's goldens write them (`call:tool_name{x:1}`
# beside `location:<escape>Paris<escape>`).
#
# Both are accepted, because the comparison has to span the change: every
# checkpoint this project trained before the format was read emits the escaped
# form for everything, and the untuned base emits the bare one. A parser that
# took only the new shape would fail to read both ends of the very comparison it
# exists to make.
#
# The tokens follow the runtime's. LiteRT-LM reads a call with the ANTLR lexer
# `AntlrFcLexer.g4` (v0.17.1 to v0.21.0): an identifier is `[a-zA-Z_][a-zA-Z0-9_.-]*` but never
# one of the words its earlier rules take (`call`, `true`, `false`, `null`, or an
# exponent like `e5` or `e-3`, which lexes as a number); an escape is any of three
# spellings (two in v0.21.0's source; `ESCAPE_SPELLINGS` says why three are read); and a
# number is `'-'? INT (FRAC | EXP)? | '-'? FRAC | '-'? EXP` with
# `INT : '0' | [1-9][0-9]*` -- no leading zero, ASCII digits only where Python's
# `\d` takes any script's, and a fraction and an exponent never together. After
# a value comes a comma and another pair, or the closing brace; a key given twice
# keeps its first value; `fc_parser.rs` strips `<escape>` and `<|"|>` from a
# string's ends and leaves `<ctrl46>` in it. (`-'? EXP` alone lexes but
# `fc_parser.rs` then fails to read it as a number, so it is left out.)
#
# Two readers are built on these tokens. `parse_call` is the scorer's on the
# text path: it reads the first call anywhere in a generation and ignores what
# follows, reads no array or object as a value, and refuses a character no rule
# of the lexer matches -- which is what every published text-path number was
# scored with. `runtime_calls` is the runtime's reading of a reply, for
# everything held to the tool path: only between the call markers, each block
# one whole call, by the lexer's own rules -- arrays and objects included, a
# character no rule matches skipped as antlr4rust's lexer skips it, and a
# number an integer where it fits an i64 and a double otherwise. A third
# comparison, `comparable_form`, is the text path's for two decoders' outputs;
# see there.

IDENTIFIER = r"[A-Za-z_][A-Za-z0-9_.\-]*"
# Words matching IDENTIFIER that the lexer reads as something else, because the
# rule that matches them is declared before `ID` and wins a tie of equal length:
# the keywords, and `'-'? EXP` with `EXP : [eE] [+-]? [0-9]+`.
_NOT_AN_IDENTIFIER = re.compile(r"call|true|false|null|[eE][+-]?[0-9]+")
NAME_RULE = (
    "[a-zA-Z_][a-zA-Z0-9_.-]*, and not `call`, `true`, `false`, `null` or an exponent like "
    "`e5` or `e-3`, which its lexer reads as other tokens"
)
# FunctionGemma's call markers, single tokens in its vocabulary (48 and 49). The
# runtime cuts a reply into calls at them before its lexer runs (`parser_utils.cc`).
START_CALL = "<start_function_call>"
END_CALL = "<end_function_call>"
# `<ctrl46>` stays one of them. LiteRT-LM v0.21.0's source drops it from the lexer (commit
# 7ee9bdb7; `git grep ctrl46 v0.21.0` finds nothing, v0.20.0's `AntlrFcLexer.g4` has it), but
# the 0.21.0 wheel's `liblitert-lm.dylib` still carries the literal, beside `<|"|>` among the
# strings of its function-call grammar, so the shipped library may not be the tag's source.
# litetune keeps the stricter reading -- `<ctrl46>` ends a string, and `prepare` refuses it in
# a training string -- until a reply shows which the runtime does.
ESCAPE_SPELLINGS = ("<escape>", "<ctrl46>", '<|"|>')


@dataclass(frozen=True)
class CallFormat:
    """How one family's runtime spells a call: its markers, the syntax inside them, and the
    escape a string is written in.

    `start` and `end` are the fences a family's data processor cuts a reply at
    (`parser_utils.cc`, `ParseTextAndToolCalls`). `syntax` names the language of
    the block between them, as LiteRT-LM's `SyntaxType` does: `fc` is
    `ParseFcExpression`'s, read by `_whole_call`; `python` is
    `ParsePythonExpression`'s, read by `_python_calls`; `json` is
    `ParseJsonExpression`'s, read by `_json_calls`; `regex` is
    `ParseRegexExpression`'s, read by `_regex_calls`; `prepare.render_call` writes
    all four. A family whose runtime reads another syntax needs a reader of its own
    in `BLOCK_READERS`, and `prepare.render_call` a writer for it, before a format
    naming it can be read or trained: `render_call` refuses one it has none for.
    `escape` is what a string is trained between: for `fc` one of
    `ESCAPE_SPELLINGS`, which its lexer reads alike; for `python` the quote; a
    `json` string is quoted and escaped as JSON, so it has none; for `regex`
    nothing, a string is written bare.

    `regex` is the syntax of a bundle's own `tool_call_config`
    (`llm_metadata.proto`, `ToolCallConfig.RegexSyntax`) rather than of a data
    processor: `call_regex` finds each call in a block and captures its name and
    its arguments, and `argument_regex` each argument in those, its key and its
    value. Both are RE2 patterns, as the runtime compiles them, and are what
    `convert litertlm` writes into the bundle.
    """

    name: str
    start: str
    end: str
    escape: str
    syntax: str = "fc"
    call_regex: str = ""
    argument_regex: str = ""


# FunctionGemma: `FunctionGemmaDataProcessorConfig` and the goldens in
# `function_gemma_data_processor_test.cc` (LiteRT-LM v0.20.0).
FUNCTIONGEMMA_CALLS = CallFormat(
    name="functiongemma", start=START_CALL, end=END_CALL, escape="<escape>"
)
# Gemma 4: `Gemma4DataProcessorConfig` (LiteRT-LM v0.20.0,
# `gemma4_data_processor_config.h`) cuts a reply at `<|tool_call>` and
# `<tool_call|>`, quotes a string with `<|"|>` on both sides, and parses the
# block with the `fc` syntax (`gemma4_data_processor.cc`, `ToMessageImpl`). The
# exporter writes the same tokens into a bundle's Gemma 4 metadata, from the
# tokenizer's `stc_token`, `etc_token` and `escape_token`
# (litert-torch 0.11.1, `model_ext/gemma4/metadata_builder.py`),
# and the checkpoint's own chat template writes a call in them.
GEMMA4_CALLS = CallFormat(name="gemma4", start="<|tool_call>", end="<tool_call|>", escape='<|"|>')
# Qwen 3 and Qwen 2.5: a bundle typed `qwen3` or `qwen2p5` gets `Qwen3DataProcessor`
# (`model_data_processor_factory.cc`, LiteRT-LM v0.20.0 to v0.21.0), which cuts a reply at
# `<tool_call>` and `</tool_call>` (`qwen3_data_processor_config.h`) and parses the block
# with the `json` syntax (`qwen3_data_processor.cc`, `ToMessageImpl`; `json_parser.rs`). It
# has no grammar (`toolpath.QWEN_NO_GRAMMAR`).
QWEN3_CALLS = CallFormat(
    name="qwen3", start="<tool_call>", end="</tool_call>", escape="", syntax="json"
)

# LFM2 and LFM2.5: `Lfm2DataProcessorConfig` (LiteRT-LM v0.20.0,
# `lfm2_data_processor_config.h`) cuts a reply at `<|tool_call_start|>` and
# `<|tool_call_end|>`, and `Lfm2DataProcessor::ToMessageImpl` parses the block
# with the `python` syntax (`lfm2_data_processor.cc`): a Python list of calls,
# `[name(k="v", n=3)]`. A string is trained between double quotes, as the model
# cards (LiquidAI/LFM2.5-1.2B-Instruct at b9d816a, LiquidAI/LFM2-700M at 86f49fc)
# show the models writing one, or between single quotes where it holds a double
# one; the checkpoints' own templates write a call of the history between single
# quotes, and the runtime's lexer reads either (`AntlrPythonLexer.g4`).
LFM2_CALLS = CallFormat(
    name="lfm2", start="<|tool_call_start|>", end="<|tool_call_end|>", escape='"', syntax="python"
)

# Qwen 3.5: no data processor of its own. Its bundle is typed `generic_model`, whose
# `GenericDataProcessor` reads calls only where the bundle's LlmMetadata carries a
# `tool_call_config` (`generic_data_processor.cc`, LiteRT-LM v0.19.0 on): these fences
# and regexes are LiteRT-LM v0.20.2's own `models/qwen3_5/LlmMetadataProto.pbtext`'s,
# and the checkpoint's own chat template writes a call in them
# (`<tool_call>\n<function=name>\n<parameter=key>\nvalue\n</parameter>\n</function>\n</tool_call>`).
QWEN35_CALLS = CallFormat(
    name="qwen35",
    start="<tool_call>",
    end="</tool_call>",
    escape="",
    syntax="regex",
    call_regex=r"(?s)<function=([^>]+)>(.*?)</function>",
    argument_regex=r"(?s)<parameter=([^>]+)>\s*(.*?)\s*</parameter>",
)

CALL_FORMATS = {
    fmt.name: fmt
    for fmt in (
        FUNCTIONGEMMA_CALLS,
        GEMMA4_CALLS,
        LFM2_CALLS,
        QWEN3_CALLS,
        QWEN35_CALLS,
    )
}


def call_format(name: str | None) -> CallFormat:
    """The call format a family records, by name; FunctionGemma's where none is named.

    `None` is a caller that names no model, as every caller before Gemma 4's
    tool path did: those read and wrote FunctionGemma's markers, and still do.
    """
    return CALL_FORMATS[name or FUNCTIONGEMMA_CALLS.name]


def tool_call_config_fields(fmt: CallFormat) -> dict[str, str]:
    """The `ToolCallConfig` a bundle carries for `fmt`, field by field (`llm_metadata.proto`).

    Only a `regex` format has one: the other syntaxes are their data processor's.
    """
    if fmt.syntax != "regex":
        raise ValueError(f"the {fmt.name} call format is read by its data processor, not a config")
    return {
        "fence_start": fmt.start,
        "fence_end": fmt.end,
        "tool_call_regex": fmt.call_regex,
        "argument_regex": fmt.argument_regex,
    }


def tool_call_config_bytes(fmt: CallFormat) -> bytes:
    """`tool_call_config_fields` serialized as the `ToolCallConfig` message, in field order.

    `fence_start` = 1 and `fence_end` = 2, strings, and `regex_syntax` = 3, a
    message whose `tool_call_regex` = 1 and `argument_regex` = 2 are strings
    (`llm_metadata.proto`, LiteRT-LM v0.20.2 and v0.21.0): each a tag, a varint length and the
    UTF-8 bytes, as protobuf's own serializer writes set fields in number order.
    Written here, where litetune runs without the builder's protos.
    """
    fields = tool_call_config_fields(fmt)
    regex = _length_delimited(1, fields["tool_call_regex"].encode("utf-8")) + _length_delimited(
        2, fields["argument_regex"].encode("utf-8")
    )
    return (
        _length_delimited(1, fields["fence_start"].encode("utf-8"))
        + _length_delimited(2, fields["fence_end"].encode("utf-8"))
        + _length_delimited(3, regex)
    )


def _length_delimited(number: int, payload: bytes) -> bytes:
    """One protobuf field of wire type 2: its tag, the payload's length, the payload."""
    return _varint((number << 3) | 2) + _varint(len(payload)) + payload


def _varint(value: int) -> bytes:
    out = bytearray()
    while True:
        low = value & 0x7F
        value >>= 7
        out.append(low | (0x80 if value else 0))
        if not value:
            return bytes(out)


_ESCAPE = "(?:" + "|".join(re.escape(s) for s in ESCAPE_SPELLINGS) + ")"
_INTEGER = r"-?(?:0|[1-9][0-9]*)"
_NUMBER = rf"(?:{_INTEGER}(?:\.[0-9]+|[eE][+-]?[0-9]+)?|-?\.[0-9]+)"

_HEAD_RE = re.compile(rf"call:\s*(?P<name>{IDENTIFIER})\s*\{{")
_KEY = rf"(?P<key>{IDENTIFIER})\s*:\s*"
_ESCAPED_RE = re.compile(rf"\s*{_KEY}(?P<value>{_ESCAPE}.*?{_ESCAPE})\s*", re.DOTALL)
_BARE_RE = re.compile(rf"\s*{_KEY}(?P<value>true|false|null|{_NUMBER})\s*")
_CLOSE_RE = re.compile(r"\s*\}")
_COMMA_RE = re.compile(r"\s*,")


def readable_name(name: str) -> bool:
    """Whether the runtime's lexer reads `name` as an identifier."""
    return bool(re.fullmatch(IDENTIFIER, name)) and not _NOT_AN_IDENTIFIER.fullmatch(name)


def _strip_escape_tokens(text: str) -> str:
    """`fc_parser.rs`'s `strip_escape_tokens`: `<escape>`, then `<|"|>`, off each end."""
    for token in ("<escape>", '<|"|>'):
        if text.startswith(token):
            text = text[len(token) :]
        if text.endswith(token):
            text = text[: -len(token)]
    return text


def _bare_value(text: str) -> Any:
    """The value of a token `_BARE_RE` matched, for `parse_call`. Cannot raise.

    An integer stays exact, as the text path always read it; `runtime_calls`
    reads a number as the runtime hands it over.
    """
    if text in ("true", "false", "null"):
        return json.loads(text)
    if re.fullmatch(_INTEGER, text):
        try:
            return int(text)
        except ValueError:
            # Past Python's limit on the digits `int` reads from text.
            return float(text)
    return float(text)


def _stringify(value: Any) -> str:
    """Render a target value the way the wire format would carry it.

    Booleans and null go to their JSON spellings because that is the shape the
    training data used; `str(True)` would compare `"True"` against an emitted
    `"true"` and score a correct answer wrong. This is what a call reports and
    what a split's identity is computed from; whether two values are the same
    answer is `_same_value`'s question.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    return str(value).strip()


def _as_number(value: Any) -> int | float | None:
    """A value as a number, if it is one or is written as one; else `None`."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int | float):
        return value
    if isinstance(value, str) and re.fullmatch(_NUMBER, value.strip()):
        return _bare_value(value.strip())
    return None


def _same_value(x: Any, y: Any, *, lists_as_text: bool = False) -> bool:
    """Whether two argument values are the same answer, for scoring.

    Untyped, as scoring has always been (`_stringify` compared everything as
    text): a target of `3` and an emitted `3` are the same answer, whichever of
    them was escaped -- every checkpoint trained before the format was read
    escaped everything, and a re-scored one must not lose a right answer to its
    spelling. The same holds for `true` and `null` against the strings
    `"true"` and `"null"`, which `_stringify` makes equal as it always did. A
    number is compared by its value with a number or with a string written as
    one: the runtime has handed numbers back as doubles (`fc_parser.rs` read
    every `NUMBER` with `text.parse::<f64>()` up to v0.16.1; v0.17.1 and v0.18.0 keep an
    integer that fits an i64), and `hour:7` returning as `7.0` is the answer
    `7` either way. Two strings are compared as strings, so `"1.0"`
    and `"1"` stay two answers; a list or an object item by item, and never equal to a string
    or a number, whatever text `str()` or `json.dumps` would give it -- except with
    `lists_as_text`, the text path's rule: `parse_call` reads no array or object, so there a
    list or an object can only come back as the string `_stringify` gives it, and is compared so.

    Not an equivalence -- `"3"` and `"3.0"` both match `3` and not each other --
    so it is a question asked of two values, never `ToolCall`'s equality.
    """
    if isinstance(x, str) and isinstance(y, str):
        return x.strip() == y.strip()
    if isinstance(x, list) and isinstance(y, list):
        return len(x) == len(y) and all(
            _same_value(a, b, lists_as_text=lists_as_text) for a, b in zip(x, y, strict=True)
        )
    if isinstance(x, dict) and isinstance(y, dict):
        return same_arguments(x, y, lists_as_text=lists_as_text)
    if isinstance(x, list | dict) or isinstance(y, list | dict):
        # A list or an object against a scalar: `_stringify` would make `[1, 2]` equal the
        # string "[1, 2]", which is what json.dumps writes. The tool path reads arrays and
        # objects, so there that string is another answer; the text path reads none.
        return lists_as_text and _stringify(x) == _stringify(y)
    nx, ny = _as_number(x), _as_number(y)
    if nx is not None and ny is not None:
        return nx == ny
    return _stringify(x) == _stringify(y)


def same_arguments(a: dict[str, Any], b: dict[str, Any], *, lists_as_text: bool = False) -> bool:
    """Whether two calls' typed arguments are the same answer, key by key."""
    return set(a) == set(b) and all(
        _same_value(a[key], b[key], lists_as_text=lists_as_text) for key in a
    )


def same_answer(a: ToolCall, b: ToolCall, *, lists_as_text: bool = False) -> bool:
    """Whether two calls are the same answer: scoring's question, see `_same_value`."""
    return a.name == b.name and same_arguments(a.raw, b.raw, lists_as_text=lists_as_text)


def _same_json(x: Any, y: Any) -> bool:
    """The same JSON value: the same type, with numbers compared by value.

    What an application is handed. A number the runtime returns as a double is
    the integer it equals, because a runtime up to v0.16.1 returned every
    number as a double and v0.17.1 and v0.18.0 still do past an i64; a string
    is never a number, a boolean never a number, and whitespace is part of a
    string.
    """
    if isinstance(x, bool) or isinstance(y, bool) or x is None or y is None:
        return type(x) is type(y) and x == y
    if isinstance(x, int | float) or isinstance(y, int | float):
        return isinstance(x, int | float) and isinstance(y, int | float) and x == y
    if isinstance(x, list) and isinstance(y, list):
        return len(x) == len(y) and all(_same_json(a, b) for a, b in zip(x, y, strict=True))
    if isinstance(x, dict) and isinstance(y, dict):
        return set(x) == set(y) and all(_same_json(x[k], y[k]) for k in x)
    return type(x) is type(y) and x == y


@dataclass(frozen=True, eq=False)
class ToolCall:
    """One parsed call. `args` values are always strings; see `_stringify`.

    `raw` carries the same arguments before `_stringify` flattened them, because
    the wire format is typed: the runtime's goldens write a number bare and a
    string escaped, so rendering a target back has to know which it was, and
    an application is handed the type it was written in.

    Two calls are equal when an application would be handed the same thing: the
    same name and the same JSON arguments, a number by its value (`_same_json`).
    Scoring asks a looser question, `same_answer`, which is not an equivalence
    and so is not this.

    `raw` is derived, never passed: one supplied beside `args` could disagree
    with it, and then the call would compare as one answer and render as
    another.
    """

    name: str
    args: dict[str, str]
    raw: dict[str, Any] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        # The name as given: a parser that trims one (the `regex` reader, as
        # `ParseRegexExpression` does) trims it itself, and a name the runtime
        # hands back with whitespace matches no declaration, so it must not
        # score as the declared name.
        original = {str(k): v for k, v in self.args.items()}
        object.__setattr__(self, "args", {k: _stringify(v) for k, v in original.items()})
        object.__setattr__(self, "raw", original)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ToolCall):
            return NotImplemented
        return self.name == other.name and _same_json(self.raw, other.raw)

    def __hash__(self) -> int:
        # The keys only: equal calls have equal keys, and a value may be a list.
        return hash((self.name, tuple(sorted(self.raw))))

    def __repr__(self) -> str:
        # The typed arguments, because they are what equality compares: two
        # calls printed with the same flattened `args` could be unequal.
        return f"ToolCall({self.name!r}, {self.raw!r})"

    @classmethod
    def from_target(cls, obj: Any) -> ToolCall | None:
        """Build from a held-out label. Returns None for an unlabelled example."""
        if obj is None:
            return None
        if not isinstance(obj, dict) or "name" not in obj:
            raise ValueError(
                "target must be an object with a 'name' field (a tool call) or a string "
                f"(the answer itself), got {obj!r}"
            )
        args = obj.get("args")
        if args is None:
            # A missing or null `args` is a call with none; `[]`, `0` or `""` is refused below.
            args = {}
        if not isinstance(args, dict):
            raise ValueError(f"target 'args' must be an object, got {args!r}")
        name = obj["name"]
        if not isinstance(name, str):
            # `str()` made `null` the tool "None" and `5` the tool "5".
            raise ValueError(
                "the target's 'name' must be a string, the tool's name; got "
                f"{json.dumps(name, default=repr)}"
            )
        # A label is read as it always was, trimmed; only an emitted name keeps its spaces.
        return cls(name=name.strip(), args=args)

    def as_dict(self) -> dict:
        """The call as a split records it: arguments with their types.

        Typed rather than flattened, because a split's `target` is read back
        and rendered again: flattened, `{"hour": 7}` came back as `"7"`, which
        renders escaped, and the split's target contradicted its completion.
        Reading it back flattens it for scoring as before.
        """
        return {"name": self.name, "args": dict(self.raw)}


def read_target(obj: Any) -> ToolCall | str | None:
    """A held-out label, in either shape the shipped scorers understand.

    An object with a `name` is a tool call and is scored by `tool-call`; a bare
    string is the answer itself and is scored by `exact-text`. `None` is an
    unlabelled example, which is a documented state and not an error.

    Two shapes rather than a schema, because the shape *is* the declaration of
    what the task is, and asking for both a target and a `--target-kind` would
    let them disagree. A row that gives a `schema` is read by `read_row_target`
    before it gets here.
    """
    if obj is None:
        return None
    if isinstance(obj, str):
        return obj
    return ToolCall.from_target(obj)


def read_row_target(row: Any) -> ToolCall | str | StructuredTarget | None:
    """A held-out row's label, reading the row rather than its `target` alone.

    A row that gives a `schema` is structured output (`structured`): its target
    is a JSON value the schema accepts, scored by `json-schema`, whatever keys
    it has -- an extracted record may well have a `name`, which `read_target`
    would read as a tool call. Every other row is `read_target`'s.
    """
    if isinstance(row, dict) and "schema" in row:
        try:
            structured.check_schema(row["schema"])
        except structured.SchemaError as exc:
            # Only here: a schema that is not one may be a column of another
            # name's meaning; a target the schema rejects is not that.
            raise ValueError(f"{exc}. {structured.RESERVED}") from exc
        if "target" not in row:
            return None
        try:
            # `"target": null` is a value a schema may accept, not a missing label.
            return structured.read_structured(row["schema"], row["target"])
        except structured.SchemaError as exc:
            raise ValueError(str(exc)) from exc
    return read_target(row.get("target") if isinstance(row, dict) else None)


def parse_call(text: str) -> ToolCall | None:
    """Parse the first call in `text`.

    Returns None when the text contains no well-formed call. That is a
    documented result -- "the model did not emit the format" -- and is counted
    by `parse_rate`, not raised: a malformed generation is data.
    """
    head = _HEAD_RE.search(text)
    if head is None or not readable_name(head.group("name")):
        return None
    body = _read_arguments(text, head.end())
    return None if body is None else ToolCall(name=head.group("name"), args=body[0])


def _read_arguments(text: str, pos: int) -> tuple[dict[str, Any], int] | None:
    """The pairs from `pos`, just past an opening brace, to the closing one.

    Returns the typed values and the position after the brace, or `None` for a
    body that starts but never closes cleanly, which is not half a call.
    """
    values: dict[str, Any] = {}
    close = _CLOSE_RE.match(text, pos)
    if close is not None:
        return values, close.end()
    while True:
        escaped = _ESCAPED_RE.match(text, pos)
        bare = None if escaped is not None else _BARE_RE.match(text, pos)
        pair = escaped or bare
        if pair is None or not readable_name(pair.group("key")):
            return None
        value = (
            _strip_escape_tokens(pair.group("value"))
            if escaped is not None
            else _bare_value(pair.group("value"))
        )
        # A key given twice keeps its first value, as `fc_parser.rs` does.
        values.setdefault(pair.group("key"), value)
        pos = pair.end()
        close = _CLOSE_RE.match(text, pos)
        if close is not None:
            # `values` is typed; the constructor flattens it into `args`, and
            # keeps it as `raw`, which is what a renderer reads and a
            # comparison compares. So a rendered target and a parsed
            # generation are the same round trip.
            return values, close.end()
        comma = _COMMA_RE.match(text, pos)
        if comma is None:
            return None
        pos = comma.end()


# The runtime's lexer (`AntlrFcLexer.g4`), rule by rule in the order it declares
# them. At each position the longest match wins and a tie goes to the rule
# declared first; `WS` is skipped; and a character no rule matches is skipped
# too, because antlr4rust's lexer reports it and recovers by consuming it. The
# fragments: `INT : '0' | [1-9][0-9]*`, `FRAC : '.' [0-9]+`,
# `EXP : [eE] [+-]? [0-9]+`, and `ESCAPED_STRING` ends at the first escape of
# any spelling.
_LEXER_RULES = (
    ("{", re.compile(r"\{")),
    ("}", re.compile(r"\}")),
    ("[", re.compile(r"\[")),
    ("]", re.compile(r"\]")),
    (",", re.compile(",")),
    (":", re.compile(":")),
    ("ESCAPE", re.compile(_ESCAPE)),
    ("BOOLEAN", re.compile("true|false")),
    ("NULL", re.compile("null")),
    (
        "NUMBER",
        re.compile(
            r"-?(?:(?:0|[1-9][0-9]*)(?:\.[0-9]+|[eE][+-]?[0-9]+)?|\.[0-9]+|[eE][+-]?[0-9]+)"
        ),
    ),
    ("STRING", re.compile(rf"{_ESCAPE}.*?{_ESCAPE}", re.DOTALL)),
    ("CALL", re.compile("call")),
    ("ID", re.compile(IDENTIFIER)),
    ("WS", re.compile(r"[ \t\n\r]+")),
)


def _runtime_tokens(block: str) -> list[tuple[str, str]]:
    """`block` as the runtime's lexer reads it: (rule, text), `WS` and unmatched characters gone."""
    tokens: list[tuple[str, str]] = []
    pos = 0
    while pos < len(block):
        best: tuple[str, str] | None = None
        for rule, pattern in _LEXER_RULES:
            match = pattern.match(block, pos)
            if match is not None and match.end() > pos:
                if best is None or len(match.group()) > len(best[1]):
                    best = (rule, match.group())
        if best is None:
            pos += 1
            continue
        pos += len(best[1])
        if best[0] != "WS":
            tokens.append(best)
    return tokens


class _NotACall(Exception):
    """The block is not `start : functionCall EOF`, or a value the runtime cannot read."""


class _CallReader:
    """`AntlrFcParser.g4` over `_runtime_tokens`, with `fc_parser.rs`'s values.

    Bails on the first error, as the runtime's `BailErrorStrategy` does. A
    string loses `<escape>` and `<|"|>` at its ends and keeps `<ctrl46>`; a
    number is an integer where `text.parse::<i64>()` takes it and otherwise a
    double (`fc_parser.rs`, v0.17.1 and v0.18.0 -- v0.16.1 read every number as a double),
    `null` where the double is not finite (`json!` of an infinite `f64`), and a
    failure where Rust cannot parse it (`e5`); an object keeps the first of two
    equal keys.
    """

    def __init__(self, tokens: list[tuple[str, str]]):
        self.tokens = tokens
        self.pos = 0

    def take(self, rule: str) -> str:
        if self.pos >= len(self.tokens) or self.tokens[self.pos][0] != rule:
            raise _NotACall
        self.pos += 1
        return self.tokens[self.pos - 1][1]

    def peek(self) -> str | None:
        return self.tokens[self.pos][0] if self.pos < len(self.tokens) else None

    def call(self) -> ToolCall:
        self.take("CALL")
        self.take(":")
        name = self.take("ID")
        arguments = self.object() if self.peek() == "{" else {}
        if self.peek() is not None:
            raise _NotACall
        return ToolCall(name=name, args=arguments)

    def object(self, read: bool = True) -> dict[str, Any]:
        self.take("{")
        values: dict[str, Any] = {}
        if self.peek() != "}":
            while True:
                key = self.take("ID")
                self.take(":")
                # A key the object already has: `parse_object` logs it and
                # `continue`s without reading its value, so a value that one
                # could not be read from does not fail the reply. The parse
                # tree is still built for it, so its syntax must hold.
                fresh = key not in values
                value = self.value(read and fresh)
                if fresh:
                    values[key] = value
                if self.peek() != ",":
                    break
                self.take(",")
        self.take("}")
        return values

    def array(self, read: bool = True) -> list[Any]:
        self.take("[")
        items: list[Any] = []
        if self.peek() != "]":
            while True:
                items.append(self.value(read))
                if self.peek() != ",":
                    break
                self.take(",")
        self.take("]")
        return items

    def value(self, read: bool = True) -> Any:
        """One value. `read` is false where the runtime parses but never reads it."""
        rule = self.peek()
        if rule == "{":
            return self.object(read)
        if rule == "[":
            return self.array(read)
        if rule == "STRING":
            return _strip_escape_tokens(self.take("STRING"))
        if rule == "BOOLEAN":
            return self.take("BOOLEAN") == "true"
        if rule == "NULL":
            self.take("NULL")
            return None
        if rule == "NUMBER":
            text = self.take("NUMBER")
            if not read:
                return None
            if not re.search(r"[0-9]", re.split("[eE]", text)[0]):
                # `'-'? EXP` lexes, and `text.parse::<f64>()` refuses it.
                raise _NotACall
            if re.fullmatch(r"-?[0-9]+", text) and len(text) <= 20:
                # What `parse::<i64>` takes; past its range it falls through.
                whole = int(text)
                if -(2**63) <= whole < 2**63:
                    return whole
            number = float(text)
            return number if math.isfinite(number) else None
        raise _NotACall


def _whole_call(block: str) -> ToolCall | None:
    """`block` as exactly one call and nothing else, as the runtime reads it, or `None`."""
    try:
        return _CallReader(_runtime_tokens(block)).call()
    except _NotACall:
        return None


def _fc_calls(block: str) -> list[ToolCall] | None:
    """An `fc` block: one whole call (`_whole_call`), or `None`."""
    call = _whole_call(block)
    return None if call is None else [call]


# The `python` syntax's lexer (`AntlrPythonLexer.g4`, LiteRT-LM v0.20.0), rule by rule in
# the order it declares them, read as `_runtime_tokens` reads the `fc` one: the longest
# match wins, a tie goes to the rule declared first (`True` is a BOOL, `None` a NONE, not
# a NAME), `WS` is skipped, and so is a character no rule matches. A string is anything
# but its own quote and a backslash, or a backslash and any one character, between
# double or single quotes; a number has no exponent.
_PYTHON_LEXER_RULES = (
    ("=", re.compile("=")),
    (":", re.compile(":")),
    (",", re.compile(",")),
    ("(", re.compile(r"\(")),
    (")", re.compile(r"\)")),
    ("{", re.compile(r"\{")),
    ("}", re.compile(r"\}")),
    ("[", re.compile(r"\[")),
    ("]", re.compile(r"\]")),
    ("BOOL", re.compile("True|False")),
    ("INT", re.compile("-?[0-9]+")),
    ("FLOAT", re.compile(r"-?[0-9]+\.[0-9]*|-?[0-9]*\.[0-9]+")),
    ("STRING", re.compile(r"\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'", re.DOTALL)),
    ("NONE", re.compile("None")),
    ("NAME", re.compile("[a-zA-Z_][a-zA-Z0-9_]*")),
    ("WS", re.compile("[ \t\n\r]+")),
)

PYTHON_NAME_RULE = "[a-zA-Z_][a-zA-Z0-9_]*, and not `True`, `False` or `None`"


def python_name(name: str) -> bool:
    """Whether the `python` syntax's lexer reads `name` as a NAME (`AntlrPythonLexer.g4`)."""
    return bool(re.fullmatch("[a-zA-Z_][a-zA-Z0-9_]*", name)) and name not in (
        "True",
        "False",
        "None",
    )


def _python_tokens(block: str) -> list[tuple[str, str]]:
    """`block` as the `python` lexer reads it: (rule, text), `WS` and unmatched characters gone."""
    tokens: list[tuple[str, str]] = []
    pos = 0
    while pos < len(block):
        best: tuple[str, str] | None = None
        for rule, pattern in _PYTHON_LEXER_RULES:
            match = pattern.match(block, pos)
            if match is not None and match.end() > pos:
                if best is None or len(match.group()) > len(best[1]):
                    best = (rule, match.group())
        if best is None:
            pos += _unlexed(block, pos)
            continue
        pos += len(best[1])
        if best[0] != "WS":
            tokens.append(best)
    return tokens


def _unlexed(block: str, pos: int) -> int:
    """How much of `block` the `python` lexer drops where no rule matches at `pos`.

    ANTLR4's lexer reports a token recognition error over what it scanned toward
    a token that then failed -- a `-` or `.` with no digit after it, a string
    never closed -- and its `recover` consumes one character more (ANTLR4
    `Lexer.nextToken`, `Lexer.recover`, `LexerATNSimulator.failOrAccept`;
    antlr4rust follows them). So `-)` goes whole, a quote with no closing one takes
    the rest of the block, and any other character goes alone.
    """
    char = block[pos]
    if char in "\"'":
        return len(block) - pos
    scanned = 0
    if char == "-":
        scanned = 2 if block[pos + 1 : pos + 2] == "." else 1
    elif char == ".":
        scanned = 1
    return min(len(block) - pos, scanned + 1)


class _PythonReader:
    """`AntlrPythonParser.g4` over `_python_tokens`, with `python_parser.rs`'s values.

    `main : expr EOF`, `expr : functionCall+ | functionCallList`; bails on the
    first error, as the runtime's `BailErrorStrategy` does. A string loses its
    two quotes and nothing else: an escape in it is handed over as written
    (`strip_quotes`). An INT is what `parse::<i64>` takes, or a failure; a FLOAT
    a double, `null` where it is not finite. A call's argument named twice is a
    failure; a dict's key given twice keeps its first value, and the later one
    is parsed but never read. A call written as a value is an object with its
    name under `__type__`.
    """

    def __init__(self, tokens: list[tuple[str, str]]):
        self.tokens = tokens
        self.pos = 0

    def take(self, rule: str) -> str:
        if self.pos >= len(self.tokens) or self.tokens[self.pos][0] != rule:
            raise _NotACall
        self.pos += 1
        return self.tokens[self.pos - 1][1]

    def peek(self, ahead: int = 0) -> str | None:
        at = self.pos + ahead
        return self.tokens[at][0] if at < len(self.tokens) else None

    def calls(self) -> list[ToolCall]:
        calls: list[ToolCall] = []
        if self.peek() == "[":
            self.take("[")
            if self.peek() != "]":
                while True:
                    calls.append(self.call())
                    if self.peek() != ",":
                        break
                    self.take(",")
                    if self.peek() == "]":
                        break
            self.take("]")
        else:
            calls.append(self.call())
            while self.peek() == "NAME":
                calls.append(self.call())
        if self.peek() is not None:
            raise _NotACall
        return calls

    def call(self) -> ToolCall:
        name = self.take("NAME")
        return ToolCall(name=name, args=self.arguments(read=True, duplicate_fails=True))

    def arguments(self, read: bool, duplicate_fails: bool) -> dict[str, Any]:
        self.take("(")
        values: dict[str, Any] = {}
        if self.peek() != ")":
            while True:
                key = self.take("NAME")
                self.take("=")
                if key in values and duplicate_fails:
                    raise _NotACall
                values[key] = self.value(read)
                if self.peek() != ",":
                    break
                self.take(",")
                if self.peek() == ")":
                    break
        self.take(")")
        return values

    def value(self, read: bool) -> Any:
        rule = self.peek()
        if rule == "[":
            self.take("[")
            items: list[Any] = []
            if self.peek() != "]":
                while True:
                    items.append(self.value(read))
                    if self.peek() != ",":
                        break
                    self.take(",")
                    if self.peek() == "]":
                        break
            self.take("]")
            return items
        if rule == "{":
            self.take("{")
            mapping: dict[str, Any] = {}
            if self.peek() != "}":
                while True:
                    key = _strip_quotes(self.take("STRING"))
                    self.take(":")
                    fresh = key not in mapping
                    value = self.value(read and fresh)
                    if fresh:
                        mapping[key] = value
                    if self.peek() != ",":
                        break
                    self.take(",")
                    if self.peek() == "}":
                        break
            self.take("}")
            return mapping
        if rule == "NAME":
            # `object : NAME '(' argValExpr? ')'`; `parse_object` fails on a name
            # given twice, as a call does.
            name = self.take("NAME")
            # `parse_dict` skips a repeated key's value unparsed, so a duplicate
            # inside it fails nothing.
            return {"__type__": name, **self.arguments(read, duplicate_fails=read)}
        if rule == "STRING":
            return _strip_quotes(self.take("STRING"))
        if rule == "BOOL":
            return self.take("BOOL") == "True"
        if rule == "NONE":
            self.take("NONE")
            return None
        if rule == "INT":
            text = self.take("INT")
            if not read:
                return None
            # What `parse::<i64>` takes: at most 19 digits and a sign, in range.
            if len(text.lstrip("-")) > 19:
                raise _NotACall
            whole = int(text)
            if not -(2**63) <= whole < 2**63:
                raise _NotACall
            return whole
        if rule == "FLOAT":
            text = self.take("FLOAT")
            if not read:
                return None
            number = float(text)
            return number if math.isfinite(number) else None
        raise _NotACall


def _strip_quotes(text: str) -> str:
    """`python_parser.rs`'s `strip_quotes`: one matching quote off each end, escapes kept."""
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1]
    return text


def _python_calls(block: str) -> list[ToolCall] | None:
    """A `python` block as the runtime reads it: every call in it, or `None`.

    A list of calls or calls one after another (`AntlrPythonParser.g4`); `[]` is
    no call. Anything else fails the reply, as a block `fc` cannot read does.
    """
    try:
        return _PythonReader(_python_tokens(block)).calls()
    except _NotACall:
        return None


# The deepest nesting of arrays and objects `serde_json::from_str` reads: it starts with a
# depth of 128, takes one per array or object it enters and refuses the text when that reaches
# 0 ("recursion limit exceeded", `de.rs`, serde_json 1.0.142 to 1.0.151); LiteRT-LM builds it
# without `unbounded_depth` (`Cargo.toml`, v0.20.2 and v0.21.0).
JSON_DEPTH = 127


def json_depth(value: Any) -> int:
    """How deep `value`'s arrays and objects nest; 0 for a scalar."""
    if isinstance(value, dict):
        return 1 + max((json_depth(item) for item in value.values()), default=0)
    if isinstance(value, list):
        return 1 + max((json_depth(item) for item in value), default=0)
    return 0


# The integers `serde_json` hands over as integers: `parsers.rs` (`is_integer`, LiteRT-LM
# v0.20.2 and v0.21.0) passes an i64 on as one and every other number as an f64.
_I64 = (-(2**63), 2**63 - 1)


class _NotJson(ValueError):
    pass


def _json_number(text: str) -> float:
    """A JSON number with a fraction or an exponent, as `serde_json` reads it: an f64, and an
    error where it does not fit one ("number out of range")."""
    value = float(text)
    if math.isinf(value):
        raise _NotJson(text)
    return value


def _refuse_constant(text: str) -> Any:
    """`NaN`, `Infinity` and `-Infinity`, which Python's reader takes and `serde_json` does
    not."""
    raise _NotJson(text)


def _json_value(value: Any) -> Any:
    """A parsed value as the runtime hands it over: an integer past an i64 as the f64
    `serde_json` reads it as, one past an f64 refused ("number out of range"), and a string
    holding a lone surrogate refused, as `serde_json` refuses one."""
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        if _I64[0] <= value <= _I64[1]:
            return value
        try:
            return float(value)
        except OverflowError as exc:
            raise _NotJson(str(value)[:40]) from exc
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise _NotJson(value) from exc
        return value
    if isinstance(value, list):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {_json_value(key): _json_value(item) for key, item in value.items()}
    return value


def _json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """An object as `serde_json` reads one: every value read and checked, a key given twice
    keeping its last; a value a later key replaces still refuses the block where it would,
    and still counts toward the nesting limit (`_json_value`, `JSON_DEPTH`)."""
    deepest = 0
    for key, value in pairs:
        _json_value(key)
        _json_value(value)
        deepest = max(deepest, json_depth(value))
    if 1 + deepest > JSON_DEPTH:
        raise _NotJson("nested too deep")
    return dict(pairs)


def _json_calls(block: str) -> list[ToolCall] | None:
    """A `json` block as the runtime reads it (`json_parser.rs`, LiteRT-LM v0.20.0 to v0.21.0).

    `serde_json::from_str` over the whole block -- JSON whitespace around the value, nothing
    else -- then an array is its items and anything else one item. An item that is not an
    object is skipped, so `[]` or a bare string is no call and no error. An object is a call:
    its `name` a string that is not empty, its arguments `arguments`, or `args` where there is
    no `arguments`, an object or absent (`{}`); otherwise the block fails, and with it the
    reply (`return_error_on_parse_failure`). A key given twice keeps its last value, as
    `serde_json`'s map and Python's `dict` both do.
    """
    try:
        root = _json_value(
            json.loads(
                block,
                parse_float=_json_number,
                parse_constant=_refuse_constant,
                object_pairs_hook=_json_object,
            )
        )
    except (ValueError, RecursionError):
        return None
    if json_depth(root) > JSON_DEPTH:
        return None
    calls: list[ToolCall] = []
    for item in root if isinstance(root, list) else [root]:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if not isinstance(name, str) or not name:
            return None
        arguments = item["arguments"] if "arguments" in item else item.get("args", {})
        if not isinstance(arguments, dict):
            return None
        calls.append(ToolCall(name=name, args=arguments))
    return calls


# What RE2 and absl call whitespace, which Python's `re` and `str.strip` do not: RE2's
# `\s` is `[\t\n\f\r ]` (RE2 syntax), where Python's takes `\v` and every Unicode space
# too; `absl::StripAsciiWhitespace` strips `absl::ascii_isspace`, which is ` \t\n\v\f\r`.
RE2_SPACE = "\t\n\f\r "
ASCII_SPACE = " \t\n\v\f\r"


def python_regex(pattern: str) -> re.Pattern[str]:
    """An RE2 pattern of a `CallFormat` as Python's `re` reads it alike.

    Only what the patterns here use differs between the two: `\\s`. RE2 finds a
    match leftmost-first, as `re` does, and `FindAndConsume` resumes where the
    last match ended, as `re.finditer` does; neither pattern can match empty.
    """
    return re.compile(pattern.replace(r"\s", f"[{RE2_SPACE}]"))


def string_parameter(tools: Sequence[Any], function: str, key: str) -> bool:
    """`IsStringParameter` (`parser_utils.cc` at LiteRT-LM v0.20.2, `regex_parser_utils.cc:33`
    at v0.21.0): whether the regex
    reader hands `key`'s value over as the text it read.

    The first declaration named `function` whose `parameters.properties` holds
    `key` as an object, with a `type` that is a string, decides: that type,
    compared without case, is `"string"`. A type that is a list
    (`["string", "null"]`) or no type is not one, and neither is a key no
    declaration names.
    """
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        declared = tool["function"] if isinstance(tool.get("function"), dict) else tool
        if not isinstance(declared.get("name"), str) or declared["name"] != function:
            continue
        parameters = declared.get("parameters")
        if not isinstance(parameters, dict) or not isinstance(parameters.get("properties"), dict):
            continue
        prop = parameters["properties"].get(key)
        if not isinstance(prop, dict):
            continue
        if isinstance(prop.get("type"), str):
            return prop["type"].lower() == "string"
    return False


# The integers nlohmann's parser keeps as integers: an i64, or an unsigned one up to 2**64.
_NLOHMANN_INT = (-(2**63), 2**64)


def nlohmann_json_value(text: str) -> tuple[bool, Any]:
    """(read, value): `text` as nlohmann's `json::parse` reads it, without exceptions.

    `parse_constant` refuses `NaN` and `Infinity`, which nlohmann does not read.
    An integer past an i64 is an unsigned one up to 2**64 and a double past that
    (`number_unsigned`, `number_float`), and a number past a double's range is a
    parse error ("number overflow parsing", nlohmann/json's `parser.hpp`, which
    refuses a non-finite double), so not read either. A lone surrogate escape,
    which nlohmann refuses, is not read.
    """
    try:
        value = json.loads(
            text, parse_constant=_refuse_constant, object_pairs_hook=_nlohmann_object
        )
        if _lone_surrogate(value):
            return False, None
        return True, _as_nlohmann(value)
    except (ValueError, _Overflow):
        return False, None
    except RecursionError:
        # Deeper than Python's reader goes; nlohmann's parser has no such limit, so
        # this is where the emulation stops: such a value is counted as text.
        return False, None


def _nlohmann_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """An object as nlohmann reads one: every value read, a key given twice keeping its
    last, and a value a later key replaces still refusing the whole text where it would."""
    for key, value in pairs:
        if _lone_surrogate(key) or _lone_surrogate(value):
            raise ValueError("a lone surrogate")
        _as_nlohmann(value)
    return dict(pairs)


class _Overflow(Exception):
    """A number past a double's range, which nlohmann's parser refuses."""


def _lone_surrogate(value: Any) -> bool:
    if isinstance(value, str):
        return any(0xD800 <= ord(char) <= 0xDFFF for char in value)
    if isinstance(value, dict):
        return any(_lone_surrogate(k) or _lone_surrogate(v) for k, v in value.items())
    if isinstance(value, list):
        return any(_lone_surrogate(item) for item in value)
    return False


def _as_nlohmann(value: Any) -> Any:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        if _NLOHMANN_INT[0] <= value < _NLOHMANN_INT[1]:
            return value
        try:
            return _finite(float(value))
        except OverflowError:
            raise _Overflow from None
    if isinstance(value, float):
        return _finite(value)
    if isinstance(value, list):
        return [_as_nlohmann(item) for item in value]
    return {key: _as_nlohmann(item) for key, item in value.items()}


def _finite(number: float) -> float:
    if not math.isfinite(number):
        raise _Overflow
    return number


def _regex_calls(block: str, fmt: CallFormat, tools: Sequence[Any] | None) -> list[ToolCall] | None:
    """A `regex` block as `ParseRegexExpression` reads it.

    `parser_utils.cc` at LiteRT-LM v0.20.2, `regex_parser_utils.cc:74` at v0.21.0.

    A block of whitespace alone is no call. Otherwise every match of
    `fmt.call_regex`, one after another, is a call: its name with ASCII
    whitespace stripped, and in its arguments every match of
    `fmt.argument_regex`, the key stripped the same way. A value is the text the
    pattern captured where `string_parameter` says so, else what nlohmann reads
    of it as JSON (`nlohmann_json_value`), else that text again. A key given twice keeps
    its last value. A block with no match at all fails the reply. Text around
    and between the matches is not read.
    """
    if tools is None:
        raise ValueError(
            f"the {fmt.name} reader types a value by the declarations the conversation was "
            "opened with, and none were given"
        )
    if not block.strip(ASCII_SPACE):
        return []
    arguments_re = python_regex(fmt.argument_regex)
    calls: list[ToolCall] = []
    for match in python_regex(fmt.call_regex).finditer(block):
        name = match.group(1).strip(ASCII_SPACE)
        values: dict[str, Any] = {}
        for argument in arguments_re.finditer(match.group(2)):
            key = argument.group(1).strip(ASCII_SPACE)
            text = argument.group(2)
            if string_parameter(tools, name, key):
                values[key] = text
                continue
            read, value = nlohmann_json_value(text)
            values[key] = value if read else text
        calls.append(ToolCall(name=name, args=values))
    return calls or None


# How the runtime reads one block between a format's markers, by `CallFormat.syntax`: the
# calls in it -- one for `fc`, any number for `python`, `json` and `regex` -- or `None`
# where the runtime refuses the reply. Each is handed the format and the declarations the
# conversation was opened with, which only the `regex` reader reads.
BLOCK_READERS: dict[
    str, Callable[[str, CallFormat, Sequence[Any] | None], list[ToolCall] | None]
] = {
    "fc": lambda block, fmt, tools: _fc_calls(block),
    "python": lambda block, fmt, tools: _python_calls(block),
    "json": lambda block, fmt, tools: _json_calls(block),
    "regex": _regex_calls,
}


def runtime_calls(
    text: str, wire: str | None = None, tools: Sequence[Any] | None = None
) -> list[ToolCall] | None:
    """The calls LiteRT-LM returns for a reply, or `None` where it returns no reply.

    `parser_utils.cc` (v0.18.0, unchanged since v0.16.1) consumes `(.*?)<start_function_call>(.*?)
    <end_function_call>` from the reply until it no longer matches: what comes
    before each pair is text, an empty pair is skipped, and a start marker with
    no end after it is text like the rest. Each block between a pair has to be
    one whole call (`_whole_call`); one that is not fails the whole reply,
    because `return_error_on_parse_failure` is on unless the caller turns it
    off. So a call outside the markers is text, two calls in one pair are no
    reply, and two pairs are two calls.

    `wire` names the family's `CallFormat`, whose markers are the pair; a block
    is read by its syntax's reader (`BLOCK_READERS`). In the `python` syntax one
    pair may hold several calls, `[a(), b()]`, and in the `json` syntax an array
    of them; each is a call. In the `regex` syntax one pair may hold several too,
    and `tools`, the declarations the conversation was opened with, say which
    values it hands over as text (`_regex_calls`, which refuses to read without
    them).
    """
    calls: list[ToolCall] = []
    fmt = call_format(wire)
    for block in _marked_blocks(text, fmt)[0]:
        if not block:
            continue
        read = BLOCK_READERS[fmt.syntax](block, fmt, tools)
        if read is None:
            return None
        calls.extend(read)
    return calls


def _marked_blocks(text: str, fmt: CallFormat) -> tuple[list[str], int]:
    """Every block the runtime cuts out of `text` at `fmt`'s markers, and where the last ended."""
    blocks: list[str] = []
    pos = ended = 0
    while (start := text.find(fmt.start, pos)) >= 0:
        end = text.find(fmt.end, start + len(fmt.start))
        if end < 0:
            break
        blocks.append(text[start + len(fmt.start) : end])
        pos = ended = end + len(fmt.end)
    return blocks, ended


def text_after_the_calls(text: str, wire: str | None = None) -> str:
    """What the runtime keeps as the reply's text after the last call it read.

    Not what follows the last end marker in the text: one with no start marker
    before it is text like any other, and `RE2::Consume` stops at the last pair
    it matched.
    """
    return text[_marked_blocks(text, call_format(wire))[1] :]


# ---------------------------------------------------------------------------
# Estimates and their uncertainty
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Unavailable:
    """A quantity that was not measured, and why.

    Distinct from a zero and from a failure: the caller asked for a number and
    is being told it does not exist, which is the only honest answer when a
    measurement point is missing.
    """

    reason: str

    @property
    def available(self) -> bool:
        return False

    def as_dict(self) -> dict:
        return {"available": False, "reason": self.reason}


@dataclass(frozen=True)
class Proportion:
    """A proportion with its sample size and 95% Wald half-width."""

    value: float
    n: int
    ci95: float

    @property
    def available(self) -> bool:
        return True

    @classmethod
    def of(cls, successes: int, n: int) -> Proportion:
        if n <= 0:
            # No denominator means no estimate. Returning 0.0 here would print
            # as a score, which is exactly the confident-answer-without-a-
            # measurement failure this tool exists to prevent.
            raise ValueError("cannot form a proportion from an empty sample")
        if not 0 <= successes <= n:
            raise ValueError(f"successes={successes} outside 0..{n}")
        p = successes / n
        # Wald. At p exactly 0 or 1 the half-width collapses to zero, which
        # overstates certainty; Wilson would not. Kept because the reports and
        # thresholds behind this tool were all computed as Wald, and a metric
        # whose definition changes silently is worse than a known-conservative
        # one. Interpret a zero-width interval as "degenerate", not "certain".
        half = Z95 * math.sqrt(p * (1.0 - p) / n)
        return cls(value=p, n=n, ci95=half)

    @property
    def low(self) -> float:
        return max(0.0, self.value - self.ci95)

    @property
    def high(self) -> float:
        return min(1.0, self.value + self.ci95)

    def as_dict(self) -> dict:
        return {
            "available": True,
            "value": round(self.value, 6),
            "n": self.n,
            "ci95": round(self.ci95, 6),
            "low": round(self.low, 6),
            "high": round(self.high, 6),
        }


@dataclass(frozen=True)
class Difference:
    """A difference between two measurements, and whether the sample resolves it."""

    value: float
    ci95: float
    n_a: int
    n_b: int
    detail: str
    method: str = "unpaired"
    # Examples on which the two sides disagreed. Only the paired form knows it,
    # and it is what makes that form the sharper instrument.
    discordant: int | None = None
    # Which rule gave `ci95`, for the paired form (`paired_difference`); None for the unpaired.
    ci95_rule: str | None = None
    # The interval's ends where it is not `value ± ci95` (the paired form's score interval,
    # `tango_interval`); None for a symmetric one.
    low_end: float | None = None
    high_end: float | None = None

    @property
    def available(self) -> bool:
        return True

    @property
    def lower(self) -> float:
        """The interval's lower end, which a gate reads."""
        return self.low_end if self.low_end is not None else self.value - self.ci95

    @property
    def upper(self) -> float:
        """The interval's upper end, which a gate reads."""
        return self.high_end if self.high_end is not None else self.value + self.ci95

    @property
    def resolved(self) -> bool:
        return self.lower > 0 or self.upper < 0

    def as_dict(self) -> dict:
        shown = {
            "available": True,
            "value": round(self.value, 6),
            "ci95": round(self.ci95, 6),
            "n": [self.n_a, self.n_b],
            "resolved": self.resolved,
            "method": self.method,
            "discordant": self.discordant,
            "detail": self.detail,
        }
        if self.ci95_rule is not None:
            shown["ci95_rule"] = self.ci95_rule
        if self.low_end is not None or self.high_end is not None:
            shown["low"] = round(self.lower, 6)
            shown["high"] = round(self.upper, 6)
        return shown


def exact_mcnemar_p(lost: int, gained: int) -> float:
    """The two-sided exact McNemar p-value for `lost` pairs one way and `gained` the other.

    Binomial(lost + gained, 1/2). `Difference.resolved` uses the normal width, which calls
    4 against 0 resolved where this gives 0.125; the first below 0.05 is 6 against 0.
    """
    n = lost + gained
    tail = sum(math.comb(n, k) for k in range(min(lost, gained) + 1))
    return min(1.0, 2 * tail / 2**n)


def _difference_detail(value: float, half: float, n: int) -> str:
    if abs(value) > half:
        return f"difference {value:+.4f} exceeds the interval ±{half:.4f} at n={n}"
    return (
        f"the sample does not resolve this difference: {value:+.4f} lies inside "
        f"±{half:.4f} at n={n}"
    )


def difference(a: Proportion, b: Proportion) -> Difference:
    """`a - b` from two proportions alone, treating the samples as independent.

    Use `paired_difference` when the per-example outcomes are in hand, which for
    this tool is always: both sides run the same prompts. This form is kept for
    comparing measurements that were not paired, and it is deliberately the
    conservative one -- on the measured recipe numbers (0.9094 against 0.8906 at
    n=640) it reports ±0.0329 and calls a real 0.019 effect unresolved.
    """
    value = a.value - b.value
    half = math.sqrt(a.ci95**2 + b.ci95**2)
    return Difference(
        value=value,
        ci95=half,
        n_a=a.n,
        n_b=b.n,
        detail=_difference_detail(value, half, min(a.n, b.n)),
    )


def paired_difference(a: Sequence[bool], b: Sequence[bool]) -> Difference:
    """`a - b` over per-example outcomes on the *same* prompts.

    Both sides answer the same held-out examples, so the samples are paired and
    only the examples where they disagree carry information. This is not a
    refinement for its own sake: on the measured 0.9094-against-0.8906 comparison
    at n=640 the unpaired interval is ±0.0329 and the paired one is ±0.0162, so the
    unpaired form reports the effect this tool exists to measure as unresolved and
    the paired one resolves it.

    The interval is Tango's score interval (`tango_interval`), and it is not
    symmetric: a gate reads its ends, `lower` and `upper`. It replaced McNemar's
    `1.96*sqrt(discordant)/n` around the difference, with the rule of three, `3/n`,
    as its floor. That width comes from the observed discordant count, which is
    small exactly when a positive gate's verdict turns on it, and its floor was a
    one-sided 95 % bound in a two-sided 95 % interval: with the true cost at the
    threshold and the candidate winning no row, it passed up to 12.3 % of gates at
    0.01 and 11.6 % at 0.02 on 300 to 1000 rows, where the score interval passed at
    most 2.6 %, about its nominal 2.5 % (computed exactly in `tests/test_metrics.py`).
    Whether the interval holds zero is McNemar's test either way, so a gate at 0, and
    whether a difference is resolved, are as before -- except on one to three rows
    that all favour the candidate, where the old width was capped at 1 and its upper
    end sat exactly on 0, passing a gate at 0 that this interval does not. `ci95` is
    the larger of the interval's two sides, so `value ± ci95` never reads narrower
    than the interval.
    """
    if len(a) != len(b):
        raise ValueError(f"{len(a)} outcomes against {len(b)}: not the same examples")
    n = len(a)
    if n == 0:
        raise ValueError("cannot difference an empty sample")
    a_only = sum(1 for x, y in zip(a, b, strict=True) if x and not y)
    b_only = sum(1 for x, y in zip(a, b, strict=True) if y and not x)
    discordant = a_only + b_only
    value = (a_only - b_only) / n
    low, high = tango_interval(a_only, b_only, n)
    # The ends are found by bisection; the value is exact, and the interval holds it.
    low, high = min(low, value), max(high, value)
    half = max(high - value, value - low)
    rule = (
        "Tango's score interval for a paired difference (Stat Med 1998;17:891-908): its ends, "
        "not value ± ci95, are what a gate reads; ci95 is the larger side"
    )
    shown = f"[{low:+.4f}, {high:+.4f}]"
    if discordant == 0:
        detail = (
            f"the two sides agreed on all {n} examples: the observed difference is zero, and "
            f"at n={n} that bounds it only to {shown}"
        )
    else:
        verdict = (
            f"difference {value:+.4f} lies outside zero"
            if low > 0 or high < 0
            else f"the sample does not resolve this difference: {value:+.4f}"
        )
        detail = f"{verdict}, 95 % interval {shown} ({discordant} of {n} examples discordant)"
    return Difference(
        value=value,
        ci95=half,
        n_a=n,
        n_b=n,
        detail=detail,
        method="paired (Tango score)",
        discordant=discordant,
        ci95_rule=rule,
        low_end=low,
        high_end=high,
    )


# How a resolved conversion cost begins in a manifest's limitations; the summaries print these
# first, marked, instead of among the notes.
COST_RESOLVED = "conversion cost resolved"


def interval_text(entry: Mapping[str, Any], *, negated: bool = False) -> str | None:
    """`[low, high]` from an entry that carries an interval's ends (`Difference.as_dict` of a
    paired difference), or None. A paired interval is not symmetric, so `value ± ci95` is not
    the interval its verdict was read from. `negated` gives the interval of minus the value,
    for a line that states the value's magnitude the other way round."""
    low, high = entry.get("low"), entry.get("high")
    if isinstance(low, int | float) and isinstance(high, int | float):
        if isinstance(low, bool) or isinstance(high, bool):
            return None
        if negated:
            low, high = -high, -low
        return f"[{low:+.4f}, {high:+.4f}]"
    return None


def resolved_cost_limitation(
    cost: Difference, *, candidate: str, metric: str, where: str = ""
) -> str | None:
    """The limitation a resolved conversion cost earns, or None.

    `cost` is reference minus candidate, so positive is the candidate scoring worse. Only a
    cost whose 95 % interval excludes zero on that side earns one: an unresolved difference
    or a resolved improvement does not. Informational: it changes no status, the
    --max-conversion-cost gate stays the only one on this cost.
    """
    if not cost.resolved or cost.value <= 0:
        return None
    discordant = f", {cost.discordant} discordant" if cost.discordant is not None else ""
    return (
        f"{COST_RESOLVED}: {candidate} loses {cost.value:.4f} of {metric} "
        f"(95 % interval [{cost.lower:+.4f}, {cost.upper:+.4f}], n={cost.n_a}{discordant}){where}"
        " — not a drop-in "
        "replacement"
    )


def cost_warnings(limitations: Any) -> tuple[list[str], list[str]]:
    """A manifest's limitations split into the resolved conversion costs and the rest."""
    texts = [t for t in limitations or () if isinstance(t, str)]
    warned = [t for t in texts if t.startswith(COST_RESOLVED)]
    return warned, [t for t in texts if not t.startswith(COST_RESOLVED)]


def warning_lines(limitations: Any) -> list[str]:
    """The summary's lines for the resolved conversion costs, printed under the status."""
    return [f"  ⚠ {text}" for text in cost_warnings(limitations)[0]]


# ---------------------------------------------------------------------------
# Task metrics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QualityMetrics:
    """Scores for one measurement point.

    `exact_match` is the one field every scorer produces: the proportion of
    examples answered correctly, and the only one the statistics downstream
    consume. Everything else here is a *decomposition*, and a scorer that has
    none says so rather than inventing one.

    For tool calls the decomposition is `name_accuracy * argument_accuracy`,
    because argument accuracy is conditioned on the operation having been
    selected correctly. Reporting it that way is what makes "the recipe cost
    0.024" attributable -- 0.995 of the operations survived conversion and the
    loss lived entirely in the arguments. A task with no such split -- one right
    string, and you either produced it or did not -- leaves both `Unavailable`.
    """

    n: int
    parse_rate: Proportion
    name_accuracy: Proportion | Unavailable
    argument_accuracy: Proportion | Unavailable
    exact_match: Proportion
    # Per-example exact-match outcome, in split order. Kept because the two
    # sides of a comparison answer the same prompts, and `paired_difference`
    # needs the pairing to produce an interval sharp enough to resolve the
    # effects this tool reports.
    correct: tuple[bool, ...] = ()
    # Per example, for a scorer that reads calls: the call each output was read
    # as and whether its operation name was the target's. `None` is, on the
    # text path, an output with no well-formed call (`parse_call`), and on the
    # tool path a reply that was not exactly one call, or no reply.
    # `verify --dump-rows` writes these beside `correct`; a scorer with no call
    # to read leaves them empty.
    parsed: tuple[ToolCall | None, ...] = ()
    name_correct: tuple[bool, ...] = ()
    # For the `json-schema` scorer only: the share of outputs the schema
    # accepts, the share of the targets' fields reproduced, and per example
    # whether the output conformed. `None` and empty for every other scorer, so
    # their manifests keep the shape they always had.
    schema_valid: Proportion | None = None
    field_accuracy: Proportion | Unavailable | None = None
    # The same, field by field: each top-level field's share over the targets
    # that give it, in the order the fields are first met.
    fields: tuple[tuple[str, Proportion], ...] = ()
    conforms: tuple[bool, ...] = ()

    def as_dict(self) -> dict:
        out = {
            "n": self.n,
            "parse_rate": self.parse_rate.as_dict(),
            "name_accuracy": self.name_accuracy.as_dict(),
            "argument_accuracy": self.argument_accuracy.as_dict(),
            "argument_accuracy_denominator": "examples whose operation name was correct",
            "exact_match": self.exact_match.as_dict(),
        }
        if self.schema_valid is not None:
            out["schema_valid"] = self.schema_valid.as_dict()
        if self.field_accuracy is not None:
            out["field_accuracy"] = self.field_accuracy.as_dict()
            out["field_accuracy_denominator"] = FIELD_DENOMINATOR
        if self.fields:
            out["fields"] = {name: p.as_dict() for name, p in self.fields}
        return out


class Scorer(Protocol):
    """Turns generated text and held-out labels into `QualityMetrics`.

    The seam that makes the rest of this package task-agnostic. Everything
    downstream -- the paired comparison, the intervals, whether a difference
    resolves, the exit code -- consumes `QualityMetrics.correct`, a tuple of
    booleans. Only the way a boolean is arrived at is specific to a task, so
    that is the only thing worth replacing.

    Implementations raise rather than returning a degenerate score when the
    inputs cannot be scored at all: callers run them inside `checks.guard`, so
    the result is `could not check` rather than a fabricated number.
    """

    @property
    def name(self) -> str:
        """How this scorer is named in the manifest and on the command line."""
        ...

    @property
    def describes(self) -> str:
        """What "correct" means here, in one line, for the report to carry."""
        ...

    def __call__(self, targets: Sequence[Any], outputs: Sequence[str]) -> QualityMetrics: ...


def _require_alignment(targets: Sequence[Any], outputs: Sequence[Any]) -> int:
    if len(targets) != len(outputs):
        raise ValueError(f"{len(targets)} targets against {len(outputs)} outputs")
    if not targets:
        raise ValueError("cannot score an empty split")
    return len(targets)


def score(targets: Sequence[ToolCall], outputs: Sequence[str]) -> QualityMetrics:
    """Score generated text against held-out labels.

    Raises rather than returning a degenerate score when the inputs cannot be
    scored at all; callers run this inside `checks.guard`, so the result is
    `could not check` rather than a fabricated number.
    """
    _require_alignment(targets, outputs)
    return score_parsed(targets, [parse_call(text) for text in outputs], lists_as_text=True)


def score_parsed(
    targets: Sequence[ToolCall],
    parsed: Sequence[ToolCall | None],
    *,
    lists_as_text: bool = False,
) -> QualityMetrics:
    """The same scoring rule, over calls somebody else parsed.

    `score` reaches here after parsing text with `parse_call`; the tool path
    reaches here with what the runtime's own parser returned. One rule, two
    sources -- because a number produced by a second, subtly different notion of
    "correct" cannot be compared with the numbers already published here, and
    two copies of this arithmetic would drift the moment one of them is fixed.

    A `None` is a generation that produced no single call: on the text path
    litetune's parser found none; on the tool path the model answered without
    calling anything, called more than once, or the runtime gave no reply. It
    is a wrong answer rather than a missing one; the tool path counts the
    reasons apart. `lists_as_text` is the text path's: see `_same_value`.
    """
    n = _require_alignment(targets, parsed)
    parsed = list(parsed)
    n_parsed = sum(p is not None for p in parsed)
    name_hits = [p is not None and p.name == t.name for p, t in zip(parsed, targets, strict=True)]
    n_name = sum(name_hits)
    correct = [
        p is not None and same_answer(p, t, lists_as_text=lists_as_text)
        for p, t in zip(parsed, targets, strict=True)
    ]
    n_exact = sum(correct)

    if n_name:
        argument_accuracy: Proportion | Unavailable = Proportion.of(n_exact, n_name)
    else:
        argument_accuracy = Unavailable(
            "no generation selected the correct operation, so argument accuracy "
            "has no denominator on this split"
        )

    return QualityMetrics(
        n=n,
        parse_rate=Proportion.of(n_parsed, n),
        name_accuracy=Proportion.of(n_name, n),
        argument_accuracy=argument_accuracy,
        exact_match=Proportion.of(n_exact, n),
        correct=tuple(correct),
        parsed=tuple(parsed),
        name_correct=tuple(name_hits),
    )


def collapse_whitespace(text: str) -> str:
    """Whitespace collapsed to single spaces and the ends stripped.

    How `score_exact_text` compares an answer with its target, once trailing
    terminators are off; `prepare` keys duplicate rows with it, so that two rows
    this scorer cannot tell apart are kept on one side of a split.
    """
    return " ".join(text.split())


def reproduces_target(target: str, output: str) -> bool:
    """One row of `score_exact_text`: did this generation reproduce this target?

    The two conditions that function describes, named: the answers agree once
    whitespace is collapsed, and every marker the target ends with also
    appears among the generation's markers, as a subsequence -- counting
    multiplicity, and in the same order. `<eos></s>` and `</s><eos>` are
    different endings under this rule; a set or a `Counter` would call them
    the same. A target with no markers of its own satisfies the second
    vacuously -- which is how a plain label forgives a decoder's `<eos>`. A
    target ending `<eos>` is satisfied by a generation ending
    `<end_of_turn>\n<eos>`: the chat template's close sits in front of
    the target's own marker, not in place of it. That shape is constructed --
    both supported families stop at their close and emit one marker -- but a
    family whose eos set excludes its close produces it, and the rule has to
    hold there too.
    """
    target_core, target_markers = _strip_terminators(target)
    output_core, output_markers = _strip_terminators(output)
    same_answer = collapse_whitespace(target_core) == collapse_whitespace(output_core)
    # A subsequence, not a bag: order carries meaning here. `<eos></s>` and
    # `</s><eos>` are different endings, and a set or a `Counter` would call
    # them the same. A subsequence still forgives what the decoder inserts
    # around the target's own markers, which is the whole point -- a target
    # ending `<eos>` is satisfied by `<end_of_turn>\n<eos>`, where the chat
    # template's close sits in front of the target's marker rather than in
    # place of it.
    remaining = iter(output_markers)
    emitted_target_markers = all(
        any(emitted == wanted for emitted in remaining) for wanted in target_markers
    )
    return same_answer and emitted_target_markers


def score_exact_text(targets: Sequence[Any], outputs: Sequence[str]) -> QualityMetrics:
    """Correct means the generation reproduces the target text, once normalised.

    For every task where there is one right answer and no structure inside it:
    a label, an extracted field, a rewritten sentence. Whitespace is collapsed
    and the ends stripped on both sides -- the first thing this scorer
    forgives. Trailing turn terminators come off the generation too: the
    target was never decoded, so every marker it ends with must still appear
    among the generation's own, in the same order and the same number of
    times -- as a subsequence, not a bag, so `<eos></s>` and `</s><eos>` are
    different endings even though both are "one of each" -- but any
    terminator beyond that is the decoder's convention, not part of the
    answer, and is ignored. That is the second thing this scorer forgives;
    deciding that "almost" counts any other way is a judgement about your
    task that this package has no way to make.

    Scored raw -- neither side trimmed at all -- a reference that scores 0.6933
    measured 0.0000 because every generation ended in `<eos>`.

    `name_accuracy` and `argument_accuracy` are unavailable rather than zero.
    There is nothing here to decompose, and a zero would read as a measurement.
    """
    n = _require_alignment(targets, outputs)
    correct = [
        reproduces_target(str(target), text) for target, text in zip(targets, outputs, strict=True)
    ]
    no_split = Unavailable(
        "exact-text scoring has no operation/argument split: the answer is one "
        "string, and it either matches or does not"
    )
    return QualityMetrics(
        n=n,
        # Every generation is "parsed": the text is the answer.
        parse_rate=Proportion.of(n, n),
        name_accuracy=no_split,
        argument_accuracy=no_split,
        exact_match=Proportion.of(sum(correct), n),
        correct=tuple(correct),
    )


FIELD_DENOMINATOR = (
    "every field of every target: a top-level property of a target object, or the whole "
    "target when it is not an object; a field counts when the output is an object giving the "
    "same value under that key"
)


def read_json_output(text: str) -> tuple[bool, Any]:
    """What an application reads out of a generation: `(True, value)` or `(False, None)`.

    The generation with its trailing turn markers off (`_strip_terminators`, as
    `exact-text` forgives them) must be exactly one JSON value: no code fence,
    no prose before or after it. flutter_edge_ai 2.9.6 reads a reply the same
    way (lib/src/structured/reply_validation.dart): the whole text decoded, no
    fence or prose unwrapped, `NonConformingStructuredOutputException` otherwise.
    """
    core, _ = _strip_terminators(text)
    return structured.parse_json(core)


def _fields(target: Any) -> list[tuple[str | None, Any]]:
    if isinstance(target, dict):
        return list(target.items())
    return [(None, target)]


def score_structured(targets: Sequence[Any], outputs: Sequence[str]) -> QualityMetrics:
    """Correct means the output is one JSON value equal to the target, once canonicalised.

    Equal as `structured.canonical` reads them: key order and `1.0` against `1`
    are spelling; a string's whitespace is content. A target conforms to its
    schema (`prepare` and the reader refuse one that does not), so an output
    equal to it conforms too; `schema_valid` is reported beside it because a
    wrong answer that conforms and one that does not are different failures --
    the first an application accepts. `field_accuracy` is how much of each
    target came back right: `FIELD_DENOMINATOR`.
    """
    n = _require_alignment(targets, outputs)
    for target in targets:
        if not isinstance(target, StructuredTarget):
            raise ValueError(
                "the json-schema scorer reads rows that give a 'schema'; a target here is "
                f"{type(target).__name__}"
            )
    parsed_ok: list[bool] = []
    conforms: list[bool] = []
    correct: list[bool] = []
    fields_hit = fields_total = 0
    per_field: dict[str, list[int]] = {}
    for target, text in zip(targets, outputs, strict=True):
        ok, value = read_json_output(text)
        parsed_ok.append(ok)
        conforms.append(ok and not structured.validate(value, target.schema))
        correct.append(ok and structured.same_json(value, target.value))
        for key, expected in _fields(target.value):
            hit = ok and (
                structured.same_json(value, expected)
                if key is None
                else isinstance(value, dict)
                and key in value
                and structured.same_json(value[key], expected)
            )
            fields_total += 1
            fields_hit += hit
            if key is not None:
                tally = per_field.setdefault(key, [0, 0])
                tally[0] += hit
                tally[1] += 1
    no_split = Unavailable(
        "json-schema scoring has no operation/argument split; field_accuracy is its "
        "decomposition"
    )
    return QualityMetrics(
        n=n,
        parse_rate=Proportion.of(sum(parsed_ok), n),
        name_accuracy=no_split,
        argument_accuracy=no_split,
        exact_match=Proportion.of(sum(correct), n),
        correct=tuple(correct),
        schema_valid=Proportion.of(sum(conforms), n),
        field_accuracy=(
            Proportion.of(fields_hit, fields_total)
            if fields_total
            else Unavailable("every target is an empty object, so there are no fields to count")
        ),
        fields=tuple((name, Proportion.of(*tally)) for name, tally in per_field.items()),
        conforms=tuple(conforms),
    )


@dataclass(frozen=True)
class NamedScorer:
    """A scoring function with the two things a report needs to say about it."""

    name: str
    describes: str
    fn: Callable[[Sequence[Any], Sequence[str]], QualityMetrics]

    def __call__(self, targets: Sequence[Any], outputs: Sequence[str]) -> QualityMetrics:
        return self.fn(targets, outputs)


SCORERS: dict[str, NamedScorer] = {
    "tool-call": NamedScorer(
        name="tool-call",
        describes=(
            "correct means the parsed call's operation name and every argument value match "
            "the target"
        ),
        fn=score,
    ),
    "exact-text": NamedScorer(
        name="exact-text",
        describes=(
            "correct means the generation matches the target text once whitespace is collapsed; "
            "the generation must still contain every terminator the target ends with, counting "
            "repeats, and any terminator beyond that is ignored"
        ),
        fn=score_exact_text,
    ),
    structured.SCORER: NamedScorer(
        name=structured.SCORER,
        describes=(
            "correct means the generation, its trailing turn markers off, is one JSON value "
            "equal to the target once keys are sorted and integral numbers read as integers; "
            "schema_valid and field_accuracy are reported beside it"
        ),
        fn=score_structured,
    ),
}
"""The scorers that ship. `verify` names the one it used in the manifest.

`json-schema` is chosen by the data -- rows that give a `schema` -- and not by
`--scorer`; see `verify`. Two text scorers, not one, because `tune` and
`convert` were never specific to tool calls -- only the measurement was. Two,
not a plugin system, because which metrics people actually want is not yet
known, and inventing an extension point for it would be guessing in public.
"""


# Every marker a supported family closes a turn with, plus markers for families
# this tool has no rules for at all: `models.identify` returns None for those,
# which is a note and exit 0, so they reach `verify` regardless.
# `<start_function_response>` is here because `models.RULES` declares it
# FunctionGemma's stop token -- and `test_metrics.py` asserts that
# correspondence, so a family added there cannot silently omit its marker here.
#
# This lives in `metrics` rather than in `liveness` because it decides what two
# generations must look like to count as the same answer, and that is what this
# module is for. While it lived in `liveness`, the scoring path could not see
# it, and a reference that scores 0.6933 measured 0.0000 because every
# generation ended in `<eos>`.
TERMINATORS = (
    "<eos>",
    "<end_of_turn>",
    "</s>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|eot_id|>",
    "<|end_of_text|>",
    "<|end|>",
    "<start_function_response>",
    "<turn|>",
    "<|tool_response>",
)

# Markers one family's generations end with besides `TERMINATORS`, read only while that
# family's run is scored (`terminators_of`), so that every other family's generations are
# scored as they always were: SmolVLM2's template closes a turn with `<end_of_utterance>`, and
# its generation config's EOS is it.
FAMILY_TERMINATORS: Mapping[str, tuple[str, ...]] = {"smolvlm2": ("<end_of_utterance>",)}
_FAMILY: ContextVar[str | None] = ContextVar("litetune_scored_family", default=None)


@contextmanager
def terminators_of(family: str | None) -> Iterator[tuple[str, ...]]:
    """Score generations of `family` (a `models.ModelRules.family`) while inside: its own
    markers (`FAMILY_TERMINATORS`) end an answer as `TERMINATORS` do. `verify` holds a run's
    scoring to its reference's family."""
    token = _FAMILY.set(family)
    try:
        yield active_terminators()
    finally:
        _FAMILY.reset(token)


def active_terminators() -> tuple[str, ...]:
    """`TERMINATORS`, and the markers of the family being scored (`terminators_of`)."""
    return TERMINATORS + FAMILY_TERMINATORS.get(_FAMILY.get() or "", ())


# The markers reasoning is enclosed in, in the two shapes observed on 2026-09-14:
# a conversation's thought channel arrives between `[thought]` and `[/thought]`
# ahead of the answer -- `litert-lm run` printed it that way, and the driver
# script in `evaluate.py` composes it the same way on purpose so that this
# vocabulary keeps matching -- and the transformers reference, decoded
# with special tokens kept, leaves Qwen3's `<think>`...`</think>` inline.
# `verify` removes reasoning from both sides before scoring, so answers are
# compared with answers, and reports how many generations carried it.
REASONING_BLOCKS = (
    ("[thought]", "[/thought]"),
    ("<think>", "</think>"),
)


def _split_reasoning(text: str, prompt_opened: bool = False) -> tuple[str, str]:
    """The answer, and whether the generation's reasoning was `closed`, `unclosed` or `none`.

    Everything through the *last* closing marker is reasoning, whether or not the
    opening marker is in the generation. That is how Qwen3's model card parses
    its output (`rindex` of `</think>`) and what lm-evaluation-harness applies
    (`split(think_end_token)[-1]`), and it is the only rule that works when the
    chat template put the opening marker in the prompt: Qwen3-4B-Thinking-2507's
    card says its output normally contains only `</think>`. With no closing
    marker the text comes back unchanged, whitespace included, so a model that
    does not reason scores exactly as it did before this existed. A generation
    that opened reasoning and never closed it -- greedy decoding in thinking mode
    is what Qwen3's card warns ends in repetition -- is scored unchanged too, and
    reported as `unclosed`. `prompt_opened`: the prompt itself ended by opening the
    block (`models.ModelRules.prompt_opens_reasoning`), so a generation with no closing
    marker never closed it, wherever it starts; still scored unchanged.
    """
    end, width = -1, 0
    for _, closing in REASONING_BLOCKS:
        at = text.rfind(closing)
        if at > end:
            end, width = at, len(closing)
    if end >= 0:
        return text[end + width :].lstrip(), "closed"
    body = text.lstrip()
    if prompt_opened or any(body.startswith(opening) for opening, _ in REASONING_BLOCKS):
        return text, "unclosed"
    return text, "none"


def strip_reasoning(text: str) -> str:
    """The generation without its reasoning."""
    return _split_reasoning(text)[0]


def carries_reasoning(text: str) -> bool:
    """Whether `strip_reasoning` removes anything from this generation."""
    return _split_reasoning(text)[1] == "closed"


def reasoning_unclosed(text: str, prompt_opened: bool = False) -> bool:
    """Whether this generation opened reasoning, or followed a prompt that did
    (`prompt_opened`), and ended before closing it."""
    return _split_reasoning(text, prompt_opened)[1] == "unclosed"


def _strip_terminators(text: str) -> tuple[str, tuple[str, ...]]:
    """The text with its trailing markers gone, and which markers came off.

    `core` is `text` with every trailing marker from `TERMINATORS` removed,
    repeatedly, with whitespace stripped between removals. Measured, every
    family run here stops *at* its template's close -- gemma-3-270m-it and
    functiongemma-270m-it carry `<end_of_turn>` in `eos_token_id`,
    gemma-4-E2B-it carries `<turn|>` and Qwen3-0.6B `<|im_end|>` -- so a real
    generation ends there and carries one marker, not a stack. The
    whitespace between removals is for the family whose eos set does not
    include its own close: generation runs past it into `<end_of_turn>\\n<eos>`,
    and without the strip the newline hides the second marker. `markers` is
    the sequence of
    removed markers in text order, innermost first: `"a</s><eos>"` strips
    `<eos>` off the end before `</s>`, but `</s>` sat closer to the answer, so
    it is reported first -- `("a", ("</s>", "<eos>"))`.

    One loop rather than two copies of it, because `trim_terminator` and
    `terminators_trimmed` have to agree about where the answer ends, and two
    hand-written copies of this loop agree only until someone edits one of
    them.
    """
    out = text.strip()
    removed: list[str] = []
    changed = True
    terminators = active_terminators()
    while changed:
        changed = False
        for token in terminators:
            if out.endswith(token):
                out = out[: -len(token)].strip()
                removed.append(token)
                changed = True
    return out, tuple(reversed(removed))


def trim_terminator(text: str) -> str:
    """Drop trailing end-of-sequence markers, however many were emitted.

    Trailing only: a marker in the middle of a generation is content, and a
    model that put one there did something worth scoring as wrong.
    """
    return _strip_terminators(text)[0]


def terminators_trimmed(text: str) -> int:
    """How many markers came off the end of one generation.

    Reported, never gated. On the transformers reference the count reflects
    how the chat template and the tokenizer relate: one marker when the
    template's close is itself a stop token, two when it is not and generation
    runs past it into the eos -- `<end_of_turn>` then `<eos>`. Measured, no
    family run here produces that shape: each carries its template's close in
    `eos_token_id`, so generation halts there and a healthy run reports 1 --
    on Qwen3-0.6B's reference, 600 of 600. The count is not a
    threshold and no single number means "defect". On a litert-lm candidate it
    is zero whenever the runtime strips its own stop token before this tool
    ever sees the text.
    """
    return len(_strip_terminators(text)[1])


def comparable_form(text: str) -> tuple:
    """Normalise one output for equality against another model's output.

    Used for decoder-vs-decoder comparisons -- `agreement`, `divergence` --
    where both sides were decoded and every terminator comes off before the
    comparison. `score_exact_text` is a different, honest operation:
    decoder-vs-target, where the target was never decoded, so it trims the
    generation only down to what the target itself ends with. The two share
    one vocabulary, `TERMINATORS`, not one rule for how much of it to remove.

    The terminator comes off here, once, so every decoder-vs-decoder
    comparison in the package inherits one definition of "the same output"
    instead of each call site remembering separately. The float reference
    decodes with `skip_special_tokens=False` so the liveness tier can see
    leakage, which means its generations carry a marker the runtime's do not;
    comparing the two raw makes every pair differ for a reason about decoders,
    not models.
    """
    call = parse_call(text)
    if call is None:
        return ("raw", " ".join(trim_terminator(text).split()))
    return ("call", call.name, tuple(sorted(call.args.items())))


def agreement(a: Sequence[str], b: Sequence[str], as_json: bool = False) -> Proportion:
    """Share of prompts on which two models produced the same call.

    Label-free, and therefore never a quality claim on its own: three identical
    empty outputs agree perfectly. Callers must establish liveness on both sides
    first -- see liveness.py. `as_json`, for structured output: the same JSON
    value (`read_json_output`, `structured.same_json`), whatever its spacing or
    key order, and never two outputs that are not JSON.
    """
    if len(a) != len(b):
        raise ValueError(f"{len(a)} outputs against {len(b)}: not the same prompts")
    same = sum(1 for x, y in zip(a, b, strict=True) if _agree(x, y, as_json))
    return Proportion.of(same, len(a))


def _agree(x: str, y: str, as_json: bool) -> bool:
    if not as_json:
        return comparable_form(x) == comparable_form(y)
    ok_x, value_x = read_json_output(x)
    ok_y, value_y = read_json_output(y)
    return ok_x and ok_y and structured.same_json(value_x, value_y)
