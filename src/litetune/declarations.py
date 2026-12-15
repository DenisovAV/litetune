"""The tool declarations a run is made against, read once and identified by digest.

Declarations decide what a tool-calling model is asked and what it may answer
with, so they belong to the stages that build and measure a model, not only to
the one that packages it. `bundle` has taken them since it existed; `prepare`,
`tune` and `verify` take the same file.

**One reader, because the digest has to match.** `tune` records a digest beside
the checkpoint, `verify` refuses a set that disagrees with it, and a bundle's
contract carries it. Where the runtime renders the declarations it identifies
the tool list, not the file: the digest of `canonical_text` over the
declarations as read here, so the file a user wrote, the one a
`runtime_rendered` bundle ships and the same list reformatted all hash alike. A
digest over the file's bytes made a bundle refuse the declarations file it had
itself shipped, because the bundle writes them in the order the model learned
and the user's file was in another. Where the application renders them the
file's bytes are the record, because there the order in the file is the prompt
(`recorded_digest`, `digest_matches`).

**The shape is the runtime's, and the rules here are its rules.** One entry is
the OpenAI function-tool object: `{"type": "function", "function": {"name",
"description", "parameters"}}`. That is not a preference. The runtime's Python
API raises `interfaces.Tool description must contain ['function']['name']`
before it forwards anything, and the Hub chat template a checkpoint carries
reads `tool_data['function']['name']` to render its declaration -- so both of
the renderers the measurement compares require it, and a file without it is
refused by the runtime rather than rendered differently.

**Two renderers see this file, and they disagree.** The runtime formats the
declaration in C++ (`fc_tool_format_utils.cc`) by walking an insertion-ordered
JSON, so it prints the key order it is handed; the chat template a FunctionGemma
checkpoint carries pipes every mapping through `dictsort`, so it prints them
in `dictsort`'s order. Measured on 2026-09-17: sorting every mapping here the way
`dictsort` does makes the two agree on ordering, and what survives the sort are
shapes the template drops or invents a field for. Those are refused below, each
against a measured difference rather than against a schema this project
preferred, and the refusal names the property so a caller learns it here instead
of as a token position in the rendering check. `_RENDERABLE` records the
template's own emission rules.

So this enforces the three rules the runtime enforces -- a list, each entry an
object, `function.name` a string -- and then the subset both renderers render
identically. `parameters` is no longer opaque, and the reason it stopped being
opaque is written down: not that a stricter schema is nicer, but that outside
this subset the model would be trained on a prompt the runtime does not send.

A leaf module on purpose: `prompt_mode.py` is the precedent, and the three
stages that need declarations share almost no imports with each other. Anything
here may be imported by any stage without a cycle.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from litetune import jsonfile
from litetune.metrics import (
    NAME_RULE,
    PYTHON_NAME_RULE,
    QWEN3_CALLS,
    python_name,
    readable_name,
)
from litetune.storage import HASH_ALGORITHM, hash_file


class DeclarationsError(Exception):
    """A declarations file that cannot be used. Names the file and what was wrong."""


def read_declarations(path: Path, wire: str | None = None) -> tuple[list[Any], str]:
    """The parsed declarations and their digest, in the shape `bundle` accepts.

    Raises `DeclarationsError` when the file cannot be read, is not JSON, or
    does not carry what the runtime requires: see the module docstring. `wire`
    is the call format of the family the declarations are rendered for
    (`metrics.CALL_FORMATS`); Gemma 4's template writes them in markers of its
    own, which a string in them then cannot carry (`GEMMA4_DECLARATION_TEXT`), in
    place of FunctionGemma's (`DECLARATION_TEXT`), whose markers Gemma 4's
    template does not write; LFM2's the same (`LFM2_DECLARATION_TEXT`), and its
    call parser reads a narrower name than FunctionGemma's (`_refuse_python_names`);
    Qwen 3.5's and Granite 4.2's the same (`QWEN35_DECLARATION_TEXT`,
    `GRANITE42_DECLARATION_TEXT`), kept as given rather than sorted. Qwen's
    (`qwen3`) are read as `_read_as_json` says: as given, not sorted.
    """
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise DeclarationsError(
            f"the declarations at {path} could not be read: {type(exc).__name__}: {exc}"
        ) from exc
    try:
        # Bytes, decoded by `jsonfile`: a file saved by Windows PowerShell 5.1
        # is UTF-16 with a byte-order mark, and `read_text` raised on it here,
        # outside the `except` that names the file.
        text = jsonfile.decode(raw)
    except UnicodeDecodeError as exc:
        raise DeclarationsError(
            f"the declarations at {path} {jsonfile.UNREADABLE} ({exc}); a runtime cannot "
            "render a tool list it cannot read"
        ) from exc
    try:
        parsed = json.loads(text, object_pairs_hook=_refuse_repeated_keys)
    except json.JSONDecodeError as exc:
        raise DeclarationsError(
            f"the declarations at {path} are not valid JSON ({exc}); a runtime cannot render a "
            "tool list it cannot parse"
        ) from exc
    except _RepeatedKey as exc:
        raise DeclarationsError(
            f"the declarations at {path} give the key {exc.args[0]!r} twice in one object. JSON "
            "leaves which one counts to the reader (RFC 8259, section 4: implementations keep "
            "the last, refuse the object, or keep both), so the application and the model could "
            "be reading different lists"
        ) from exc
    if wire == QWEN3_CALLS.name:
        return _read_as_json(parsed, Path(path))
    _check(parsed, Path(path))
    # Qwen 3.5's and Granite 4.2's are kept as given, as Qwen's are (`_read_as_json` says
    # why): their templates write a mapping in the order they are handed it, the
    # checkpoints' own through transformers' `tojson` or `items()`, the bundles' through
    # MiniJinja's order-preserving `tojson`.
    ordered = parsed if wire in _AS_GIVEN else _ordered(parsed)
    _check_renderable(
        ordered, Path(path), _DECLARATION_TEXT_BY_FORMAT.get(wire or "", DECLARATION_TEXT)
    )
    if wire == "lfm2":
        _refuse_python_names(ordered, Path(path))
    if wire in ("lfm2", "qwen35"):
        # These templates write each whole entry through `tojson`, not only its
        # `function`, so the rest of it is held to the same text.
        for entry in ordered:
            rest = {key: value for key, value in entry.items() if key != "function"}
            _refuse_control_text(
                rest,
                f"{path}: tool {entry['function']['name']!r}",
                _DECLARATION_TEXT_BY_FORMAT[wire],
            )
    try:
        return ordered, content_digest(ordered)
    except UnicodeEncodeError as exc:
        raise DeclarationsError(
            f"the declarations at {path} carry text that is not valid Unicode ({exc.reason} at "
            f"position {exc.start}), a lone surrogate from a \\u escape; no renderer can write it"
        ) from exc


class _RepeatedKey(Exception):
    pass


# Text a Qwen declaration cannot carry, and why. Qwen 3's and Qwen 2.5's own chat
# templates and LiteRT-LM's Qwen 3 template write every declaration `| tojson` on a
# line of its own between `<tools>` and `</tools>`, in a system turn between
# `<|im_start|>` and `<|im_end|>` (tests/fixtures/qwen3-0.6b-c1899de.chat_template.jinja,
# qwen2.5-0.5b-instruct-7ae5576; the packaged templates/litert-lm-v0.18.0-qwen3.jinja);
# JSON escapes none of them, and the tokenizer reads the three special ones as their tokens.
QWEN3_DECLARATION_TEXT = {
    "</tools>": (
        "Qwen's chat templates write the declarations between `<tools>` and `</tools>`, so the "
        "list would end there"
    ),
    "<|im_start|>": (
        "Qwen's chat templates write the declarations' turn between `<|im_start|>` and "
        "`<|im_end|>`, and the tokenizer reads the text as that token, so the model would read a "
        "turn boundary there"
    ),
    "<|im_end|>": (
        "Qwen's chat templates write the declarations' turn between `<|im_start|>` and "
        "`<|im_end|>`, and the tokenizer reads the text as that token, so the model would read a "
        "turn boundary there"
    ),
    "<|endoftext|>": (
        "the tokenizer reads the text as Qwen's end-of-text token, which Qwen/Qwen3-0.6B's "
        "generation_config.json at c1899de declares an end of sequence"
    ),
}


def _read_as_json(parsed: Any, path: Path) -> tuple[list[Any], str]:
    """Declarations for a family whose chat template writes each one `| tojson`: Qwen's.

    As given, not sorted. Both renderers print a mapping in the order they are handed it:
    transformers' `tojson` is `json.dumps` without `sort_keys`, and LiteRT-LM's MiniJinja
    `tojson` is `serde_json` built with `preserve_order` (`minijinja_template.rs`,
    `Cargo.toml`, v0.20.2), with the same `", "` and `": "` separators. So the file a caller
    writes is the prompt in the order it gives, and the one their application sends has to be
    that file; sorting it here would train the model on an order the application does not
    send. Both print every key, so the refusals `_check_renderable` makes where FunctionGemma's
    two renderers disagree do not apply.

    What is refused: the runtime's own three rules (`_check`) with the name as Qwen's templates
    write it in a call, between quotes unescaped; `QWEN3_DECLARATION_TEXT`; and a number JSON
    has none for. Any other difference between the two renderings is the rendering check's to
    find (`verify`), as it is for every family.
    """
    _check(parsed, path, json_names=True)
    for entry in parsed:
        _refuse_json_text(entry, f"{path}: tool {entry['function']['name']!r}")
    try:
        return parsed, content_digest(parsed)
    except UnicodeEncodeError as exc:
        raise DeclarationsError(
            f"the declarations at {path} carry text that is not valid Unicode ({exc.reason} at "
            f"position {exc.start}), a lone surrogate from a \\u escape; no renderer can write it"
        ) from exc


def _refuse_json_text(value: Any, where: str) -> None:
    """Every string and key in a Qwen declaration, at any depth, against
    `QWEN3_DECLARATION_TEXT`; and every number, which JSON has to have one for."""
    if isinstance(value, float) and not math.isfinite(value):
        raise DeclarationsError(
            f"{where} is {value}, which JSON has no number for: transformers' `tojson` would "
            "write it as `NaN` or `Infinity`, which is not JSON"
        )
    if isinstance(value, str):
        held = [text for text in QWEN3_DECLARATION_TEXT if text in value]
        if held:
            raise DeclarationsError(
                f"{where} contains {held[0]!r}: {QWEN3_DECLARATION_TEXT[held[0]]}, and the model "
                "would be shown the rest as something other than this declaration's text"
            )
    elif isinstance(value, dict):
        for key, item in value.items():
            _refuse_json_text(key, f"{where} (a key)")
            _refuse_json_text(item, f"{where}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _refuse_json_text(item, f"{where}[{index}]")


def _refuse_repeated_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    seen: dict[str, Any] = {}
    for key, value in pairs:
        if key in seen:
            raise _RepeatedKey(key)
        seen[key] = value
    return seen


def recorded_digest(digest: str, path: Path, prerendered: bool) -> str:
    """The digest a stage records for declarations read from `path`.

    The tool list's (`digest`) where the runtime renders them, because there
    litetune hands them over in its own order and the file's order is not the
    model's. The file's bytes where the application renders them, because there
    the order in the file is the convention it renders, and a file with the same
    tools in another order is another prompt.
    """
    return hash_file(Path(path)) if prerendered else digest


def canonical_text(entries: list[Any]) -> str:
    """The one way these declarations are written out: what a bundle ships.

    Two-space JSON, UTF-8 left as UTF-8, a trailing newline, in the order
    `read_declarations` returns them. `content_digest` is the digest of exactly
    this text, so a shipped file's bytes hash to its contract's digest.
    """
    return json.dumps(entries, ensure_ascii=False, indent=2) + "\n"


def content_digest(entries: list[Any]) -> str:
    """The digest of a tool list, in the format `storage.hash_file` writes."""
    body = hashlib.sha256(canonical_text(entries).encode("utf-8")).hexdigest()
    return f"{HASH_ALGORITHM}:{body}"


def digest_matches(recorded: str, digest: str | None, path: Path, prerendered: bool) -> bool:
    """Whether a recorded digest names the declarations read from `path`.

    What `recorded_digest` records, for the same mode. In `prerendered` only
    the file's bytes: the order in the file is the convention the application
    renders, so the same tools with their keys in another order are another
    prompt, and a list digest would accept them. Otherwise the tool list's
    (`digest`, which is `read_declarations`'s, or `None` where that refused the
    file) -- or the file's bytes, which is what a `Contract` built in code
    before digests identified the tool list could only have carried. A record may carry the
    algorithm prefix or not, in either case; one naming another algorithm is
    not this digest.
    """
    algorithm, _, wanted = recorded.rpartition(":")
    if algorithm and algorithm.lower() != HASH_ALGORITHM:
        return False
    known = [hash_file(Path(path))]
    if digest is not None and not prerendered:
        known.append(digest)
    return wanted.lower() in (d.split(":", 1)[-1] for d in known)


def declared_order(keys: Iterable[str]) -> list[str]:
    """`keys` in the order the reference template's `dictsort` prints them.

    One key for every place that has to agree with that template: the
    declarations handed to both renderers, and the argument order
    `prepare.render_call` trains, which the runtime's grammar holds to the
    declared order. `dictsort` is case-insensitive by default, so a plain
    `sorted` disagrees with it on `URL` beside `body`: rendered with jinja2
    3.1.6, `dictsort` puts `body` first, `sorted` puts `URL` first, and the
    runtime -- which prints the order it is handed -- would have been handed the
    other one. Names equal but for case are refused in `_check_properties`,
    because no sort orders them.
    """
    return sorted(keys, key=str.lower)


def _ordered(value: Any) -> Any:
    """The same declarations with every mapping in one key order.

    The runtime's formatter prints the order it is given and the reference
    template sorts; handing both a sorted file removes the difference. Done here
    rather than at each renderer because three stages and three subprocess
    scripts read this file, and a path that skipped the sort would surface as a
    differing token id rather than as a missing call.
    """
    if isinstance(value, dict):
        return {key: _ordered(value[key]) for key in declared_order(value)}
    if isinstance(value, list):
        return [_ordered(item) for item in value]
    return value


def _check(parsed: Any, path: Path, json_names: bool = False) -> None:
    """The runtime's own three rules, refused here instead of at conversation time.

    And each name one a call can come back under: for the `fc` syntax one its lexer reads as
    a name, and with `json_names` one Qwen's templates can write in a call (`_refuse_json_name`).
    """
    if not isinstance(parsed, list):
        raise DeclarationsError(
            f"the declarations at {path} are a {type(parsed).__name__}, and the runtime takes a "
            "list of tools"
        )
    for index, entry in enumerate(parsed):
        where = f"{path}: tool {index}"
        if not isinstance(entry, dict):
            raise DeclarationsError(f"{where} is a {type(entry).__name__}, not an object")
        function = entry.get("function")
        if not isinstance(function, dict) or not isinstance(function.get("name"), str):
            raise DeclarationsError(
                f"{where} has no ['function']['name'] string. A tool is the OpenAI function "
                'object: {"type": "function", "function": {"name": ..., "parameters": ...}}. '
                "The runtime refuses anything else before it renders a declaration, and the "
                "reference chat template reads the same two keys"
            )
        if json_names:
            _refuse_json_name(function["name"], f"{where} is named {function['name']!r}")
        else:
            _refuse_unreadable_name(function["name"], f"{where} is named {function['name']!r}")
    names = [entry["function"]["name"] for entry in parsed]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise DeclarationsError(
            f"{path} declares {repeated} more than once, so a call to that name cannot say which "
            "declaration it answers. Where the runtime renders the list, one that keys tools by "
            "name keeps one of them -- LiteRT-LM's Kotlin API does -- and renders a different "
            "list from the one the model was trained on"
        )


# The seven names the runtime's formatter uppercases. It leaves anything else
# alone while the reference template uppercases whatever it is given. So a
# lowercase name agrees -- the formatter uppercases it -- and so does the same
# name already in capitals, which neither side changes; any other spelling,
# `String` among them, renders two ways. Measured 2026-09-17, the capitals on
# google/mobile-actions' own declarations, which write `OBJECT` and `STRING`. The
# first version of this refused capitals too, and with them every tool in that
# dataset that takes an argument.
_TYPES = ("array", "boolean", "integer", "null", "number", "object", "string")

# Said wherever a refusal tells the caller to remove something. This file is the
# declarations the application sends, and a key dropped here and left in the
# application reaches the runtime as it was.
_ALSO_IN_THE_APP = (
    "drop the key here and in the declarations your application sends, which should be this file"
)


def _type_name(kind: Any) -> str | None:
    """The lowercase type name, or `None` for a spelling the two render differently."""
    if not isinstance(kind, str):
        return None
    if kind in _TYPES or (kind.isupper() and kind.lower() in _TYPES):
        return kind.lower()
    return None


# The five words the reference template treats as structural. A property named
# one of them is skipped by its `standard_keys` guard and vanishes from the
# prompt, while the runtime prints it like any other.
_RESERVED = ("description", "nullable", "properties", "required", "type")

# What the reference template emits for a property, by that property's type. It
# emits `description`, then these, then `type`, and nothing else in any branch.
_RENDERABLE = {"string": ("enum",), "object": ("properties", "required"), "array": ("items",)}

_WHY_TYPE = (
    f"The runtime's formatter uppercases only the lowercase names {', '.join(_TYPES)} and "
    "leaves anything else as written, while the reference template uppercases whatever it is "
    "given -- so a lowercase name, or the same name in capitals, renders one way and any other "
    "spelling renders two"
)

_WHY_ORDER = (
    "the runtime's formatter prints every key it is given and the reference chat template "
    "prints only the keys it knows, so the two prompts would differ"
)


def _check_renderable(parsed: Any, path: Path, control: dict[str, str]) -> None:
    """Refuse what the runtime and the reference template render differently.

    Every rule is one measured difference, not a preference: see the module
    docstring. Runs after `_ordered` where the family sorts, so a mapping here is
    already in the order both renderers will be given.
    """
    for entry in parsed:
        function = entry["function"]
        where = f"{path}: tool {function['name']!r}"
        _refuse_control_text(function, where, control)
        _refuse_extra_keys(set(function), {"name", "description", "parameters"}, where)
        if not isinstance(function.get("description"), str):
            raise DeclarationsError(
                f"{where} has no description string. The reference template renders a "
                "description for every tool whether or not there is one, so it would write an "
                "empty <escape><escape> where the runtime writes nothing"
            )
        if "parameters" in function:
            _check_parameters(function["parameters"], f"{where}: parameters")


_IN_A_STRING = (
    "the runtime's formatter (`fc_tool_format_utils.cc`) and the checkpoint's own chat template "
    "both write a declaration's strings between `<escape>` markers, so the string would end "
    "there"
)
_AROUND_A_DECLARATION = (
    "the template litetune ships writes each declaration between the declaration markers, so "
    "the declaration would end there"
)
_AROUND_THE_TURN = (
    "the template litetune ships writes the turn the declarations are in between the turn "
    "markers, so the model would read a turn boundary there"
)
# Text a declaration's strings and keys cannot carry: the model is shown what
# follows it as something other than this declaration's text -- another
# declaration, or no declaration at all -- and `tool_names` does not list it.
# Only `<escape>` of the three escape spellings: the renderers write no other,
# and FunctionGemma's tokenizer has no token for `<ctrl46>` or `<|"|>`, so in a
# prompt they are text.
DECLARATION_TEXT = {
    "<escape>": _IN_A_STRING,
    "<start_function_declaration>": _AROUND_A_DECLARATION,
    "<end_function_declaration>": _AROUND_A_DECLARATION,
    "<start_of_turn>": _AROUND_THE_TURN,
    "<end_of_turn>": _AROUND_THE_TURN,
}

# The same for Gemma 4, whose chat template -- the checkpoint's own and the one
# its tool-path bundle carries (`models.GEMMA4_TOOL_TEMPLATE`) -- writes a
# declaration's string values between `<|"|>` markers (its keys bare), each
# declaration between
# `<|tool>` and `<tool|>`, and the system turn they are in between `<|turn>` and
# `<turn|>`.
GEMMA4_DECLARATION_TEXT = {
    '<|"|>': (
        "Gemma 4's chat template writes a declaration's strings between `<|\"|>` markers, so the "
        "string would end there"
    ),
    "<|tool>": (
        "Gemma 4's chat template writes each declaration between `<|tool>` and `<tool|>`, so the "
        "declaration would end there"
    ),
    "<tool|>": (
        "Gemma 4's chat template writes each declaration between `<|tool>` and `<tool|>`, so the "
        "declaration would end there"
    ),
    "<|turn>": (
        "Gemma 4's chat template writes the declarations' turn between `<|turn>` and `<turn|>`, "
        "so the model would read a turn boundary there"
    ),
    "<turn|>": (
        "Gemma 4's chat template writes the declarations' turn between `<|turn>` and `<turn|>`, "
        "so the model would read a turn boundary there"
    ),
}

# The same for LFM2 and LFM2.5, whose chat templates -- the checkpoints' own and the
# ones their bundles carry (`models.LFM2_CANONICAL_TEMPLATE` and its two siblings) --
# write the declarations, each through `tojson`, into the system turn between
# `<|im_start|>` and `<|im_end|>`; LFM2's write the list between `<|tool_list_start|>`
# and `<|tool_list_end|>`. Refused for every LFM checkpoint, since the one call format
# serves both. All four are special tokens in LFM2.5-350M's tokenizer.json (ids 6
# to 9), so the tokenizer reads each as the marker, not as text.
_AROUND_THE_LFM_TURN = (
    "LFM2's chat templates write the declarations' system turn between `<|im_start|>` and "
    "`<|im_end|>`, so the model would read a turn boundary there"
)
_AROUND_THE_LFM_LIST = (
    "LFM2's chat templates write the list of tools between `<|tool_list_start|>` and "
    "`<|tool_list_end|>`, so the list would end there"
)
LFM2_DECLARATION_TEXT = {
    "<|im_start|>": _AROUND_THE_LFM_TURN,
    "<|im_end|>": _AROUND_THE_LFM_TURN,
    "<|tool_list_start|>": _AROUND_THE_LFM_LIST,
    "<|tool_list_end|>": _AROUND_THE_LFM_LIST,
}

# The same for Qwen 3.5, whose chat templates -- the checkpoint's own and the one its
# bundle carries (`models.QWEN35_CANONICAL_TEMPLATE`) -- write each declaration whole
# through `tojson` on a line of its own between `<tools>` and `</tools>`, in the system
# turn between `<|im_start|>` and `<|im_end|>`. Both of those are special tokens in
# Qwen/Qwen3.5-0.8B's tokenizer_config.json at 2fc0636 (ids 248045 and 248046), so the
# tokenizer reads each as the marker, not as text.
_AROUND_THE_QWEN_TURN = (
    "Qwen 3.5's chat templates write the declarations' system turn between `<|im_start|>` and "
    "`<|im_end|>`, so the model would read a turn boundary there"
)
QWEN35_DECLARATION_TEXT = {
    "<|im_start|>": _AROUND_THE_QWEN_TURN,
    "<|im_end|>": _AROUND_THE_QWEN_TURN,
    "</tools>": (
        "Qwen 3.5's chat templates write the list of tools between `<tools>` and `</tools>`, so "
        "the list would end there"
    ),
}

# The same for Granite 4.2, whose chat templates -- the checkpoint's own and the one its
# bundle carries (`models.GRANITE42_CANONICAL_TEMPLATE`) -- write each declaration's
# `function` on a line of its own between `<tools>` and `</tools>` (LiteRT-LM's through
# `tojson`, the checkpoint's own key by key, each value through `tojson`), in the system
# turn between `<|im_start|>` and `<|im_end|>`, special tokens 100256 and
# 100257 in ibm-granite/granite-4.2-3b's tokenizer_config.json at 4e9c275.
_AROUND_THE_GRANITE_TURN = (
    "Granite 4.2's chat templates write the declarations' system turn between `<|im_start|>` "
    "and `<|im_end|>`, so the model would read a turn boundary there"
)
GRANITE42_DECLARATION_TEXT = {
    "<|im_start|>": _AROUND_THE_GRANITE_TURN,
    "<|im_end|>": _AROUND_THE_GRANITE_TURN,
    "</tools>": (
        "Granite 4.2's chat templates write the list of tools between `<tools>` and `</tools>`, "
        "so the list would end there"
    ),
}

# The call formats whose declarations reach both renderers in the order the file gives
# them, not in `declared_order` (`read_declarations`).
_AS_GIVEN = ("qwen35", "granite42")

_DECLARATION_TEXT_BY_FORMAT = {
    "gemma4": GEMMA4_DECLARATION_TEXT,
    "lfm2": LFM2_DECLARATION_TEXT,
    "qwen35": QWEN35_DECLARATION_TEXT,
    "granite42": GRANITE42_DECLARATION_TEXT,
}


def _refuse_python_names(parsed: list[Any], path: Path) -> None:
    """A tool or a top-level argument LFM2's call parser cannot name, refused.

    LFM2's runtime reads a call with the `python` syntax, whose NAME is
    `[a-zA-Z_][a-zA-Z0-9_]*` and not `True`, `False` or `None`
    (`AntlrPythonLexer.g4`, LiteRT-LM v0.20.0): narrower than the `fc` name
    `_check` holds every family to, which takes `.` and `-`. A call to a tool
    named outside it, or carrying such an argument, fails the reply.
    """
    for entry in parsed:
        function = entry["function"]
        names = [(function["name"], f"{path}: tool {function['name']!r}")]
        parameters = function.get("parameters")
        properties = parameters.get("properties") if isinstance(parameters, dict) else None
        if isinstance(properties, dict):
            names += [
                (key, f"{path}: tool {function['name']!r}, argument {key!r}") for key in properties
            ]
        for name, where in names:
            if not python_name(name):
                raise DeclarationsError(
                    f"{where} is not a name LFM2's call parser reads as one ({PYTHON_NAME_RULE}, "
                    "AntlrPythonLexer.g4), so the runtime could not hand back a call naming it"
                )


def _refuse_control_text(
    value: Any, where: str, control: dict[str, str] = DECLARATION_TEXT
) -> None:
    """Every string in a declaration and every key, at any depth.

    Keys too: the formatter writes a property's name as it is, unescaped, and
    only the top-level properties are held to the call parser's name rule.
    """
    if isinstance(value, str):
        held = [text for text in control if text in value]
        if held:
            raise DeclarationsError(
                f"{where} contains {held[0]!r}: {control[held[0]]}, and the model would "
                "be shown the rest as something other than this declaration's text"
            )
    elif isinstance(value, dict):
        for key, item in value.items():
            _refuse_control_text(key, f"{where} (a key)", control)
            _refuse_control_text(item, f"{where}.{key}", control)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _refuse_control_text(item, f"{where}[{index}]", control)


def _check_parameters(parameters: Any, where: str) -> None:
    if not isinstance(parameters, dict) or not parameters:
        raise DeclarationsError(
            f"{where} is empty. The reference template omits an empty parameters object and the "
            f"runtime prints `parameters:{{}}`; {_ALSO_IN_THE_APP}"
        )
    _refuse_extra_keys(set(parameters), {"type", "properties", "required"}, where)
    for key in ("type", "properties", "required"):
        if key in parameters and not parameters[key]:
            raise DeclarationsError(
                f"{where} has an empty {key}. The reference template omits it and the runtime "
                f"prints it empty; {_ALSO_IN_THE_APP}"
            )
    if "type" in parameters and _type_name(parameters["type"]) is None:
        raise DeclarationsError(f"{where} has type {parameters['type']!r}. {_WHY_TYPE}")
    if "properties" in parameters:
        if not isinstance(parameters["properties"], dict):
            raise DeclarationsError(f"{where}: properties is not an object")
        # These names are the call's argument keys, so they have to be names
        # the runtime's call parser reads. Nested properties never reach a
        # call: `prepare` refuses an object argument.
        for name in parameters["properties"]:
            _refuse_unreadable_name(name, f"{where}.{name}")
        _check_properties(parameters["properties"], where)


def _refuse_unreadable_name(name: str, where: str) -> None:
    """A name a call must carry has to be one the runtime's call parser reads."""
    if not readable_name(name):
        raise DeclarationsError(
            f"{where}, which the runtime's call parser does not read as a name: its lexer "
            f"takes {NAME_RULE} (AntlrFcLexer.g4, LiteRT-LM v0.18.0, unchanged since v0.17.1), "
            "so no call can come back "
            "under that name. Rename it here and in the declarations your application sends"
        )


def _refuse_json_name(name: str, where: str) -> None:
    """A name Qwen's templates write in a call as it is, between quotes (`prepare.render_call`).

    So one JSON would escape is written as text the JSON parser does not read back, and the
    parser refuses an empty one (`json_parser.rs`, "Tool call missing name.").
    """
    if not name or json.dumps(name, ensure_ascii=False) != f'"{name}"':
        raise DeclarationsError(
            f"{where}, which Qwen's chat templates cannot write in a call: they write the name "
            "between quotes as it is, unescaped, and the runtime's JSON parser refuses an empty "
            "name, so no call can come back under that name. Rename it here and in the "
            "declarations your application sends"
        )
    held = [text for text in (*QWEN3_DECLARATION_TEXT, QWEN3_CALLS.end) if text in name]
    if held:
        raise DeclarationsError(
            f"{where}, which holds {held[0]!r}: a call to it would carry that text in its name, "
            "where the runtime ends the call at `</tool_call>` and the tokenizer reads the "
            "others as special tokens. Rename it here and in the declarations your "
            "application sends"
        )


def _check_properties(properties: dict[str, Any], where: str) -> None:
    folded: dict[str, str] = {}
    for name in properties:
        if name.lower() in folded:
            raise DeclarationsError(
                f"{where} has properties {folded[name.lower()]!r} and {name!r}, equal but for "
                "case. The reference template's `dictsort` ignores case, so no sort puts them in "
                "the same order for both renderers, and the runtime's grammar holds a call to "
                "that order. Rename one here and in the declarations your application sends"
            )
        folded[name.lower()] = name
    for name, prop in properties.items():
        here = f"{where}.{name}"
        if name in _RESERVED:
            raise DeclarationsError(
                f"{here} is named after one of the words the reference template reserves "
                f"({', '.join(_RESERVED)}). That template skips such a property entirely, so the "
                "declaration it renders would not offer it while the runtime's does"
            )
        if not isinstance(prop, dict):
            raise DeclarationsError(f"{here} is a {type(prop).__name__}, not an object")
        if not isinstance(prop.get("description"), str):
            raise DeclarationsError(
                f"{here} has no description string. The reference template renders one for every "
                "property whether or not there is one, so it would write an empty "
                "<escape><escape> where the runtime writes nothing"
            )
        written = prop.get("type")
        kind = _type_name(written)
        if kind is None:
            raise DeclarationsError(f"{here} has type {written!r}. {_WHY_TYPE}")
        _refuse_extra_keys(
            set(prop), {"description", "type", *_RENDERABLE.get(kind, ())}, here, kind=written
        )
        if kind == "object":
            # Not optional the way the others are: the template renders
            # `properties:{...}` for every object property, and with none to
            # render it writes an empty one where the runtime writes nothing.
            if not isinstance(prop.get("properties"), dict) or not prop["properties"]:
                raise DeclarationsError(
                    f"{here} is an object with no properties. The reference template renders "
                    "`properties:{}` for it and the runtime renders nothing"
                )
            _check_properties(prop["properties"], here)
        for key in ("enum", "required", "items"):
            if key in prop and not prop[key]:
                raise DeclarationsError(
                    f"{here} has an empty {key}. The reference template omits it and the runtime "
                    f"prints it empty; {_ALSO_IN_THE_APP}"
                )
        if kind == "array" and "items" in prop:
            _check_items(prop["items"], f"{here}.items")


def _check_items(items: Any, where: str) -> None:
    if not isinstance(items, dict) or not items:
        raise DeclarationsError(
            f"{where} is not a non-empty object. The reference template renders an array's items "
            "only when they are one, and the runtime renders whatever is there"
        )
    _refuse_extra_keys(set(items), {"type", "description", "properties", "required"}, where)
    if "type" in items and _type_name(items["type"]) is None:
        raise DeclarationsError(
            f"{where} has type {items['type']!r}. Only a lowercase type name or the same name in "
            "capitals renders one way: the reference template uppercases whatever it is given, "
            "including a list of types, and the runtime's formatter uppercases only the lowercase "
            "names"
        )
    if "required" in items and not items["required"]:
        raise DeclarationsError(f"{where} has an empty required; {_ALSO_IN_THE_APP}")
    if "properties" in items:
        if not isinstance(items["properties"], dict) or not items["properties"]:
            raise DeclarationsError(f"{where}: properties is not a non-empty object")
        _check_properties(items["properties"], where)


def _refuse_extra_keys(
    present: set[str], allowed: set[str], where: str, kind: str | None = None
) -> None:
    extra = sorted(present - allowed)
    if not extra:
        return
    of_type = f" of type {kind!r}" if kind else ""
    raise DeclarationsError(
        f"{where}{of_type} carries {extra} beside {sorted(allowed)}. Here {_WHY_ORDER}"
    )


# Which Python values a JSON-typed argument may hold. A bool is an int in
# Python and never a number in JSON Schema, so it is excluded by name.
# An integral float is an integer here: `prepare.render_call` writes it as the
# integer it equals, and the runtime hands that back as the same value -- from
# v0.17.1 an i64 where it fits one and a double past it, up to v0.16.1 always a
# double (`fc_parser.rs`).
_HOLDS = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: (
        (isinstance(v, int) and not isinstance(v, bool))
        or (isinstance(v, float) and v.is_integer())
    ),
    "number": lambda v: isinstance(v, int | float) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
}


def argument_problem(parsed: list[Any], name: str, args: dict[str, Any]) -> str | None:
    """Why a call's arguments contradict the declaration of `name`, or `None`.

    The declaration is what the prompt tells the model it may send; a target
    that sends something else trains the model to break the contract it was
    just shown. Checked: every argument declared, every required one present,
    each value of its declared type, and within its enum. An array or object
    value's own contents are not checked: `prepare` refuses a list or an object
    when it renders a target, and a row with its own completion is its author's.
    """
    function = next(
        (entry["function"] for entry in parsed if entry["function"]["name"] == name), None
    )
    if function is None:
        return f"calls {name!r}, which is not declared"
    parameters = function.get("parameters") or {}
    properties = parameters.get("properties") or {}
    undeclared = sorted(set(args) - set(properties))
    if undeclared:
        return f"sends {undeclared}, which the declaration of {name!r} does not have"
    missing = [key for key in parameters.get("required") or [] if key not in args]
    if missing:
        return f"leaves out {missing}, which the declaration of {name!r} requires"
    for key, value in args.items():
        prop = properties[key]
        kind = _type_name(prop["type"])
        holds = _HOLDS.get(kind or "")
        if holds is not None and not holds(value):
            return (
                f"sends {key}={value!r}, a {type(value).__name__}, where the declaration of "
                f"{name!r} says {prop['type']}"
            )
        if "enum" in prop and value not in prop["enum"]:
            return f"sends {key}={value!r}, which is not in the declared enum {prop['enum']}"
    return None


def tool_names(parsed: Any) -> frozenset[str]:
    """Every tool the declarations offer, by the name a call must use.

    Read after `read_declarations` has accepted the file, so the shape is the
    one checked above; anything it would have refused never reaches here.
    """
    return frozenset(entry["function"]["name"] for entry in parsed)


def entry_count(parsed: Any) -> int | None:
    """How many declarations were read, or `None` when the shape has no answer.

    The same question `bundle` asks when it reports what it packaged, kept here
    so a stage reporting on declarations does not invent a second convention.
    """
    return len(parsed) if isinstance(parsed, list | dict) else None
