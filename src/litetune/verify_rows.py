"""`verify --dump-rows`: every scored held-out row, in a local JSONL file.

The manifest carries the scores; it never carries a prompt, an answer or a
target, because it goes to stdout with `--json` and into bundles, and the
held-out rows may be somebody's data. A reader who wants to know *which* rows a
model got wrong had to score them again by hand (litetune#135). This writes
them, one JSON object per line, to a path the caller names, and the manifest
records only that path, its sha256 and the counts.

On the text and tool paths a line holds what the scorer already decided: the
verdicts are read off `metrics.QualityMetrics` (`correct`, `parsed`,
`name_correct`), not judged a second time here, so the file and the scores
cannot disagree. A decision row is different; see below.

Each line:

- `index`: the row's 0-based position among the split's rows, blank lines not
  counted (`evaluate.load_split`). The split format has no row id.
- `prompt` and `target`, as the split gives them; a target call is written as
  `{"name", "args"}` with its arguments typed. A row with a picture adds
  `image` and `image_sha256`; one with an audio clip `audio` and `audio_sha256`;
  one with a video `video` and `video_sha256`, its manifest's.
- `candidate` and `reference`: each side's `text` (the generation before
  anything is removed), `scored_text` where reasoning was removed before
  scoring, and `correct`. A call-reading scorer adds `call` (the one call the
  output was read as, or null) and `name_correct`. On the tool path both sides
  add `calls`: for the candidate every call the runtime returned (null for no
  reply), for the reference every call litetune read from its text the way the
  runtime reads a reply (null for none read). Only the candidate adds
  `no_reply` (why the runtime gave none, or null), and `candidate_grammar_on`
  holds the grammar-on run's answer in the candidate's shape when it was
  measured.
- `same_answer`: the two sides gave the same answer -- on the text path the
  comparison `agreement_with_reference` makes (`metrics.comparable_form`), on
  the tool path both sides read as one call and the calls the same answer.
- `same_verdict`: the scorer judged both sides alike.
- `candidate_wrong`: the scorer judged the candidate wrong. `null` on a
  decision row the runtime did not score.

A decision checkpoint's rows (`decision_verify.decision_rows`) have the same
top-level keys and `in_scope`; `target` is the expected option's id, and each
side carries `top_option`, `top_probability`, `answer` (the option an
application is given, `null` where it abstains), `top_correct` (the top option
is the target, what `accuracy` counts) and `correct`, the application's outcome,
which is not the counter accuracy is: on an in-scope row the answer is the
target, so an abstention is not correct; on an out-of-scope row the answer is
an abstention or the none option, the rows `outcome_metrics` counts as
rejected (or, with no fitted rule, as sent to the none option). The reference
scores every held-out row and the runtime `--engine-rows` of them, so
`candidate`, `same_answer` and `same_verdict` are `null` on the rest.

An embedding checkpoint is refused (`EMBEDDING_REFUSAL`).

A text-path run that ends at the liveness tier (`failed_smoke`) scored nothing and never ran
the reference; it writes the candidate's generations alone (`unscored_rows`): `candidate`
holds `text`, `empty` (empty after decoding, as the non-empty check reads it) and
`returncode`, and `reference`, `same_answer`, `same_verdict` and `candidate_wrong` are null.

The file is published as `towers` publishes a bundle: written whole under a
temporary name beside the target, then hard-linked to its name, which fails if
that name exists -- so nothing is ever written over a file, and a reader never
sees half of one.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import secrets
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from litetune import structured
from litetune.evaluate import Example, Generation
from litetune.metrics import (
    QualityMetrics,
    ToolCall,
    comparable_form,
    read_json_output,
    same_answer,
    trim_terminator,
)
from litetune.structured import StructuredTarget
from litetune.toolpath import ToolPathRow

logger = logging.getLogger(__name__)

ROWS_SCHEMA = "litetune.verify-rows/1"
FLAG = "--dump-rows"
# The temporary name's prefix: hidden on POSIX, and named for what wrote it.
_PARTIAL_PREFIX = ".litetune-rows-"

EMBEDDING_REFUSAL = (
    f"{FLAG} is not written for an embedding checkpoint: its deciders are fitted once per "
    "draw and return whether each row was answered correctly, not the option it was answered "
    "with, so there is no one answer per row to write. Run without "
    f"{FLAG}; refused rather than ignored"
)


class RowsError(OSError):
    """The rows file could not be published at the path asked for."""


def destination_refusal(path: Path) -> str | None:
    """Why `path` cannot take the rows file, or `None` when it can.

    Asked before anything runs, so a run that could not write its rows is
    refused in a second rather than after an hour of generation.
    """
    if path.exists() or path.is_symlink():
        return f"{FLAG} {path} already exists; name a new file -- nothing is written over one"
    if not path.parent.is_dir():
        return f"{FLAG} {path}: {path.parent} is not a directory; nothing creates it"
    return None


def _target(target: ToolCall | str | StructuredTarget | None) -> Any:
    if isinstance(target, StructuredTarget):
        return target.value
    return target.as_dict() if isinstance(target, ToolCall) else target


def _call(call: ToolCall | None) -> dict[str, Any] | None:
    return call.as_dict() if call is not None else None


def _base(example: Example) -> dict[str, Any]:
    row: dict[str, Any] = {"index": example.index, "prompt": example.prompt}
    if example.image is not None:
        row.update(example.image.as_dict())
    if example.audio is not None:
        row.update(example.audio.as_dict())
    if example.video is not None:
        row.update(example.video.as_dict())
    row["target"] = _target(example.target)
    return row


def _text_side(text: str, scored: str, metrics: QualityMetrics, j: int) -> dict[str, Any]:
    side: dict[str, Any] = {"text": text}
    if scored != text:
        side["scored_text"] = scored
    if metrics.parsed:
        side["call"] = _call(metrics.parsed[j])
        side["name_correct"] = metrics.name_correct[j]
    if metrics.conforms:
        side["conforms"] = metrics.conforms[j]
    side["correct"] = metrics.correct[j]
    return side


def unscored_rows(
    examples: Sequence[Example], generations: Sequence[Generation]
) -> list[dict[str, Any]]:
    """One line per row the candidate ran on, for a run that ended at the liveness tier
    (`failed_smoke`): nothing was scored and the reference never ran, so each line holds the
    candidate's generation alone -- its text, whether it is empty after decoding as the
    non-empty check reads it (`liveness.non_empty_check`) and its exit status -- and
    `reference`, `same_answer`, `same_verdict` and `candidate_wrong` are null.

    `generations` are aligned with `examples`, every row of the split, as `evaluate` ran them.
    """
    if len(examples) != len(generations):
        raise ValueError(
            f"rows of different lengths cannot be paired: {len(examples)} rows, "
            f"{len(generations)} generations"
        )
    out = []
    for example, generation in zip(examples, generations, strict=True):
        row = _base(example)
        row["candidate"] = {
            "text": generation.text,
            "empty": not trim_terminator(generation.text),
            "returncode": generation.returncode,
        }
        row["reference"] = None
        row["same_answer"] = None
        row["same_verdict"] = None
        row["candidate_wrong"] = None
        out.append(row)
    return out


def text_rows(
    examples: Sequence[Example],
    candidate_texts: Sequence[str],
    candidate_scored: Sequence[str],
    reference_texts: Sequence[str],
    reference_scored: Sequence[str],
    candidate: QualityMetrics,
    reference: QualityMetrics,
) -> list[dict[str, Any]]:
    """One line per scored row of the text path, in the order the scorer saw them.

    Every sequence is aligned with `examples`, the labelled rows; `*_texts` are
    the generations and `*_scored` what the scorer was given.
    """
    lengths = {
        len(examples),
        len(candidate_texts),
        len(candidate_scored),
        len(reference_texts),
        len(reference_scored),
        len(candidate.correct),
        len(reference.correct),
    }
    if len(lengths) != 1:
        raise ValueError(f"rows of different lengths cannot be paired: {sorted(lengths)}")
    out = []
    for j, example in enumerate(examples):
        row = _base(example)
        row["candidate"] = _text_side(candidate_texts[j], candidate_scored[j], candidate, j)
        row["reference"] = _text_side(reference_texts[j], reference_scored[j], reference, j)
        row["same_answer"] = _same_text_answer(example, candidate_scored[j], reference_scored[j])
        row["same_verdict"] = candidate.correct[j] == reference.correct[j]
        row["candidate_wrong"] = not candidate.correct[j]
        out.append(row)
    return out


def _same_text_answer(example: Example, candidate: str, reference: str) -> bool:
    """Whether the two sides gave one answer: as JSON values for a structured-output row."""
    if isinstance(example.target, StructuredTarget):
        ok_c, value_c = read_json_output(candidate)
        ok_r, value_r = read_json_output(reference)
        return ok_c and ok_r and structured.same_json(value_c, value_r)
    return comparable_form(candidate) == comparable_form(reference)


def with_constrained(
    rows: list[dict[str, Any]],
    texts: Sequence[str],
    scored: Sequence[str],
    metrics: QualityMetrics,
) -> list[dict[str, Any]]:
    """`rows` with each one's constrained reply (`verify`'s second structured-output run)."""
    if not len(rows) == len(texts) == len(scored) == len(metrics.correct):
        raise ValueError("the constrained replies are not one per scored row")
    for j, row in enumerate(rows):
        row["constrained"] = _text_side(texts[j], scored[j], metrics, j)
    return rows


def _tool_path_side(row: ToolPathRow, metrics: QualityMetrics, j: int) -> dict[str, Any]:
    handed = row.handed
    return {
        "text": row.text,
        "calls": [call.as_dict() for call in handed] if handed is not None else None,
        "no_reply": row.kind,
        "call": _call(metrics.parsed[j]),
        "name_correct": metrics.name_correct[j],
        "correct": metrics.correct[j],
    }


def tool_path_rows(
    examples: Sequence[Example],
    by_mode: Mapping[str, Sequence[ToolPathRow]],
    scored: Mapping[str, QualityMetrics],
    reference_texts: Sequence[str],
    reference_scored: Sequence[str],
    reference_calls: Sequence[Sequence[ToolCall] | None],
    reference: QualityMetrics,
) -> list[dict[str, Any]]:
    """One line per scored row of the tool path.

    `candidate` is the grammar-off run, the one compared with the reference;
    `candidate_grammar_on` the grammar-on run where it was measured. `by_mode`
    is indexed by the row's position in the split, the rest by position among
    `examples`.
    """
    off = scored["unconstrained"]
    if len({len(examples), len(off.correct), len(reference.correct)}) != 1:
        raise ValueError("the tool path's rows and the reference's cannot be paired")
    out = []
    for j, example in enumerate(examples):
        row = _base(example)
        row["candidate"] = _tool_path_side(by_mode["unconstrained"][example.index], off, j)
        if "constrained" in scored:
            row["candidate_grammar_on"] = _tool_path_side(
                by_mode["constrained"][example.index], scored["constrained"], j
            )
        calls = reference_calls[j]
        side: dict[str, Any] = {"text": reference_texts[j]}
        if reference_scored[j] != reference_texts[j]:
            side["scored_text"] = reference_scored[j]
        side.update(
            {
                "calls": [call.as_dict() for call in calls] if calls is not None else None,
                "call": _call(reference.parsed[j]),
                "name_correct": reference.name_correct[j],
                "correct": reference.correct[j],
            }
        )
        row["reference"] = side
        mine, theirs = off.parsed[j], reference.parsed[j]
        row["same_answer"] = mine is not None and theirs is not None and same_answer(mine, theirs)
        row["same_verdict"] = off.correct[j] == reference.correct[j]
        row["candidate_wrong"] = not off.correct[j]
        out.append(row)
    return out


def _finite(value: Any) -> Any:
    """`value` with every infinite or NaN float written as a string.

    A call's arguments carry numbers read off model output
    (`metrics._bare_value` reads `1e999` as `inf`) and off the split
    (`json.loads` accepts `NaN`). `json.dumps` would write those as
    `Infinity` and `NaN`, which are not JSON, and `jq` stops at that line.
    """
    if isinstance(value, float) and not math.isfinite(value):
        return "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")
    if isinstance(value, Mapping):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_finite(item) for item in value]
    return value


def encode(rows: Sequence[Mapping[str, Any]]) -> bytes:
    """The file's bytes: one JSON object per line.

    ASCII-escaped, so a generation carrying an undecodable byte (a lone
    surrogate) is written as its escape rather than failing the encode. An
    infinite or NaN number is written as the string `"inf"`, `"-inf"` or
    `"nan"` (`_finite`), so every line is JSON.
    """
    return "".join(json.dumps(_finite(row), allow_nan=False) + "\n" for row in rows).encode("ascii")


def write_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Publish `rows` at `path` and return what the manifest records about it.

    Raises `RowsError` when the file cannot be published there, `path`
    included when it appeared after `destination_refusal` was asked.
    """
    path = Path(path).absolute()
    data = encode(rows)
    partial = path.parent / f"{_PARTIAL_PREFIX}{secrets.token_hex(8)}"
    try:
        with partial.open("xb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(partial, path)
        except FileExistsError:
            raise RowsError(
                f"{path} appeared while verify ran; nothing was written over it"
            ) from None
        except OSError as exc:
            raise RowsError(
                f"could not hard-link the finished file to {path} ({type(exc).__name__}: {exc}). "
                "The rows file is published only by a hard link, which cannot write over "
                "another file and never shows half of one; a filesystem without hard links "
                "refuses it, and the file is not copied there instead. Name a path on another "
                "filesystem"
            ) from exc
    except RowsError:
        raise
    except OSError as exc:
        raise RowsError(f"could not write {path}: {type(exc).__name__}: {exc}") from exc
    finally:
        try:
            partial.unlink(missing_ok=True)
        except OSError:
            # The rows are published, or the reason they are not is already on
            # its way out; a temporary left behind is named, not raised over it.
            logger.warning("could not remove the temporary file %s", partial, exc_info=True)
    wrong = sum(1 for row in rows if row.get("candidate_wrong") is True)
    scored = sum(1 for row in rows if row.get("candidate_wrong") is not None)
    return {
        "written": True,
        "path": str(path),
        "schema": ROWS_SCHEMA,
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
        "rows": len(rows),
        "candidate_scored": scored,
        "candidate_wrong": wrong,
        "reference_wrong": sum(
            1
            for row in rows
            if isinstance(row.get("reference"), Mapping)
            and row["reference"].get("correct") is False
        ),
    }


def not_written(path: Path, reason: str) -> dict[str, Any]:
    """The manifest's record of a rows file that was asked for and not written."""
    return {"written": False, "path": str(Path(path).absolute()), "reason": reason}


def pointer(block: Any) -> str | None:
    """The one console line about the rows file; `None` when none was asked for."""
    if not isinstance(block, Mapping):
        return None
    if block.get("written") is True and block.get("unscored") is True:
        return (
            f"  rows: {block.get('rows')} candidate generations, none scored (verification "
            f"ended before the reference ran); rows in {block.get('path')}"
        )
    if block.get("written") is True:
        return (
            f"  rows: {block.get('candidate_wrong', '?')} of {block.get('candidate_scored', '?')} "
            f"candidate answers wrong; rows in {block.get('path')}"
        )
    return f"  rows: not written -- {block.get('reason')}"
