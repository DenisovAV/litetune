"""The text of a JSON file a user hands litetune, in the encodings it arrives in.

`litetune verify --json > manifest.json` is how a manifest reaches `bundle`, and
in Windows PowerShell 5.1 "Out-File and the redirection operators > and >>
create UTF-16LE", with a byte-order mark: "any Unicode encoding, except UTF7,
always creates a BOM" (about_Character_Encoding, PowerShell 5.1,
learn.microsoft.com). Read as UTF-8 that file raised `UnicodeDecodeError` -- a
`ValueError`, not the `JSONDecodeError` or `OSError` the readers caught -- so it
escaped them and ended the run without naming the file.

A byte-order mark decides the encoding where there is one, and UTF-8 is read
everywhere else. Nothing is guessed from bytes without a mark: a file that is
neither is refused, by the caller, with its name.

A leaf module, like `declarations`, so any stage can import it. It also holds
`dumps`, how a report is written: JSON with no `NaN` or `Infinity` in it.
"""

from __future__ import annotations

import codecs
import json
import math
from collections.abc import Mapping
from typing import Any

# Longest first: UTF-32's little-endian mark begins with UTF-16's. The `utf-16`
# and `utf-32` codecs read the mark to choose the byte order and drop it, as
# `utf-8-sig` drops UTF-8's.
_MARKS = (
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)

# What each codec above is called where a refusal names it.
_NAMED = {"utf-32": "UTF-32", "utf-8-sig": "UTF-8 with a byte-order mark", "utf-16": "UTF-16"}

UNREADABLE = "is not text in UTF-8, or in UTF-16 or UTF-32 with a byte-order mark"


def marked_encoding(raw: bytes) -> str | None:
    """The encoding a byte-order mark at the start of `raw` names, or `None` where there is none.

    For the readers that take UTF-8 alone and refuse anything else by name.
    """
    for mark, codec in _MARKS:
        if raw.startswith(mark):
            return _NAMED[codec]
    return None


def decode(raw: bytes) -> str:
    """The text in `raw`. Raises `UnicodeDecodeError` for bytes that are not text in those."""
    for mark, codec in _MARKS:
        if raw.startswith(mark):
            return raw.decode(codec)
    return raw.decode("utf-8")


def jsonl_text(path: Any) -> str:
    """A JSONL file's text as UTF-8, its line endings as they are.

    `Path.read_text` translates `\r` and `\r\n` to `\n` (universal newlines),
    which ends a row at a bare carriage return; this does not.
    """
    with open(path, "rb") as handle:
        return handle.read().decode("utf-8")


def jsonl_lines(text: str) -> list[tuple[int, str]]:
    """Each line of a JSONL text with its number, the blank ones left out.

    A row ends at `\n` alone. `str.splitlines()` also ends one at U+2028,
    U+2029, U+0085 and five more, which JSON allows raw inside a string, so it
    cut a valid row in two. A `\r` before the `\n` is whitespace to the JSON
    reader; one anywhere else makes the line invalid JSON (`bare_return_hint`).
    """
    return [(n, line) for n, line in enumerate(text.split("\n"), start=1) if line.strip()]


def bare_return_hint(line: str) -> str:
    """What to add to a line's JSON error when a carriage return, not a line feed, ends a row."""
    if "\r" in line.rstrip("\r"):
        return (
            "; the line holds a carriage return, and rows end at a line feed: save the file "
            "with LF or CRLF line endings"
        )
    return ""


def finite(value: Any) -> Any:
    """`value` with every NaN or infinite float written as the string "nan", "inf" or "-inf".

    `json.dumps` writes those as `NaN` and `Infinity`, which are not JSON (RFC
    8259, section 6), and a strict reader -- `jq`, `JSON.parse` -- stops at
    them. A string keeps what the number was.
    """
    if isinstance(value, float) and not math.isfinite(value):
        return "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")
    if isinstance(value, Mapping):
        return {key: finite(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [finite(item) for item in value]
    return value


def dumps(value: Any, **kwargs: Any) -> str:
    """`json.dumps` of `finite(value)`, refusing anything else that is not JSON."""
    return json.dumps(finite(value), allow_nan=False, **kwargs)
