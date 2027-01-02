"""What a `.litertlm` was converted from, and whether a verify reference is that checkpoint.

`convert litertlm` writes `source.json` beside each `.litertlm` it exports: the file's own
sha256, and the checkpoint it was converted from -- a local folder by the digest of every file
in it (`llm_reference_cache.checkpoint_digests`, the digest the reference cache keys on), a
Hub id by its name. `verify` reads it before it calls the difference between a candidate and a
default-role (`float_twin`) reference a conversion cost (`twin_check`): a reference that is not
the checkpoint the file was converted from measures training and conversion together (audit
2026-12-17 #4), so that difference is left unattributed.

A `.litertlm` with no `source.json` beside it -- converted before this file was written, by
another tool, or by a `convert` path that does not write one (`--npu`, a Gemma 3 base with
`--lora-slots`, an embedding graft) -- is not refused: the reference's role is then taken as
given, and the manifest says that the relation was not established and why. One with a
`source.json` that cannot be read or describes another file shows nothing, and the cost is
left unattributed.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from litetune import llm_reference_cache
from litetune.owned import NotOurs as NotOurs  # re-exported for convert's report
from litetune.owned import sha256_of, write_owned_file
from litetune.storage import hash_file

logger = logging.getLogger(__name__)

NAME = "source.json"
# The `source` block's key for how the checkpoint's structured-output completions were spelled
# (`models.trained_spelling`), null where it records none; absent up to 0.13.3.
SPELLING = "structured_output_spelling"
SCHEMA = "litetune.litertlm.source/1"
ABSENT = "{name} has no " + NAME + " beside it"


TOKENIZER_CONFIG = "tokenizer_config.json"


def vocab_file_read(model: Path, declared: str) -> Path:
    """The file the exporter reads for a checkpoint whose tokenizer_config.json names
    `declared`: `export.vocab_file_repair` keeps the path when it exists and otherwise points it
    at the `tokenizer.model` beside the config, and `export_tokenizer` opens what is named
    verbatim. Raises `FileNotFoundError` when neither is there."""
    named = Path(declared)
    if named.is_file():
        return named
    beside = model / "tokenizer.model"
    if beside.is_file():
        return beside
    raise FileNotFoundError(
        f"{TOKENIZER_CONFIG} names vocab_file {declared!r}, which is not here, and there is no "
        "tokenizer.model beside it, so the vocabulary the exporter reads cannot be identified"
    )


def checkpoint_files(model: str) -> dict[str, str]:
    """The digest of every file of a local checkpoint folder, by relative path
    (`llm_reference_cache.checkpoint_digests`), with one exception.

    `tokenizer_config.json` is digested without its `vocab_file`, and with the bytes of the
    file that path makes the exporter read (`vocab_file_read`) in its place. `tune` writes an
    absolute path there and `convert` hands the exporter a copy pointing at this machine's
    when the recorded one does not exist (`export.vocab_file_repair`), so the same checkpoint
    on two machines differs in that string; and two checkpoints naming different files outside
    themselves must not hash alike because the names end the same. A file that is not a JSON
    object is digested as it is.

    Raises `llm_reference_cache.NotCacheable` for a folder those digests cannot be taken of
    (an adapter folder, one too deep or too large to walk) and `OSError` for one that cannot
    be read, a vocabulary the exporter would read included."""
    digests = llm_reference_cache.checkpoint_digests(model)
    if TOKENIZER_CONFIG in digests:
        try:
            data = json.loads((Path(model) / TOKENIZER_CONFIG).read_text(encoding="utf-8"))
        except (UnicodeDecodeError, ValueError):
            data = None
        if isinstance(data, dict) and isinstance(data.get("vocab_file"), str):
            vocab = vocab_file_read(Path(model), data.pop("vocab_file"))
            text = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
            digests[TOKENIZER_CONFIG] = (
                "without vocab_file, sha256:"
                + hashlib.sha256(text.encode("utf-8")).hexdigest()
                + "; the vocabulary it names, "
                + hash_file(vocab)
            )
    return digests


def _combined(files: dict[str, str]) -> str:
    text = json.dumps(files, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def checkpoint_sha256(model: str) -> str:
    """One digest over `checkpoint_files`. Raises as it does."""
    return _combined(checkpoint_files(model))


def describe(model: str) -> dict[str, Any]:
    """The `source` block for a checkpoint `convert` was given: a local folder by its digest,
    anything else by name as a Hub id. A folder whose digest could not be taken is recorded
    with why, and `twin_check` then establishes nothing from it."""
    if not Path(model).is_dir():
        return {"model": model, "kind": "hub", "checkpoint_sha256": None, "problem": None}
    try:
        files = checkpoint_files(model)
    except (OSError, llm_reference_cache.NotCacheable) as exc:
        logger.warning("could not digest the checkpoint %s", model, exc_info=True)
        return {
            "model": model,
            "kind": "local",
            "checkpoint_sha256": None,
            "problem": f"its files could not be digested: {type(exc).__name__}: {exc}",
        }
    return {
        "model": model,
        "kind": "local",
        "checkpoint_sha256": _combined(files),
        "checkpoint_files": files,
        "problem": None,
    }


def write(artifact: Path, artifact_sha256: str, source: dict[str, Any]) -> Path:
    """`source.json` beside `artifact`, naming its sha256 and the checkpoint it came from.

    Through `write_owned_file`: a record cut short is one `twin_check` reads as showing
    nothing, and the rename leaves either the whole record or none. A `source.json` already
    there is replaced only when it is this schema's record of the artifact of this name: a
    re-convert into the same folder writes a file with a new sha256 (every build stamps its
    own), and the record of the file it replaced is ours to replace. A link there, or a file
    without this schema or naming another artifact, raises `NotOurs` and is kept.
    """
    path = artifact.parent / NAME
    record = {"schema": SCHEMA, "artifact": artifact.name, "sha256": artifact_sha256}

    def ours(existing: Path) -> bool:
        try:
            found = json.loads(existing.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError):
            return False
        return (
            isinstance(found, dict)
            and found.get("schema") == SCHEMA
            and found.get("artifact") == artifact.name
        )

    write_owned_file(path, json.dumps(record | {"source": source}, indent=2) + "\n", ours)
    return path


def read(candidate: Path, candidate_sha256: str | None) -> tuple[dict[str, Any] | None, str]:
    """The `source` block of the `source.json` beside `candidate` when it describes this very
    file; else None and why there is none to read. Only an absent record says nothing
    (`twin_check`); the reasons here for one that is present begin otherwise."""
    path = candidate.parent / NAME
    if not os.path.lexists(path):
        return None, ABSENT.format(name=candidate.name)
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        return None, f"the {NAME} beside {candidate.name} cannot be read: {exc}"
    if not isinstance(record, dict) or record.get("schema") != SCHEMA:
        return None, f"the {NAME} beside {candidate.name} is not one `convert litertlm` wrote"
    source = record.get("source")
    if not isinstance(source, dict) or source.get("kind") not in ("local", "hub"):
        return None, f"the {NAME} beside {candidate.name} names no source this version reads"
    if not candidate_sha256:
        return None, (
            f"{candidate.name} could not be hashed, so the {NAME} beside it cannot be matched "
            "to it"
        )
    if record.get("sha256") != candidate_sha256:
        return None, (
            f"the {NAME} beside {candidate.name} describes another file (sha256 "
            f"{str(record.get('sha256'))[:16]}, and this one's is "
            f"{candidate_sha256[:16]})"
        )
    return source, ""


def recorded_base_model(candidate: Path, reference: str) -> tuple[str | None, str]:
    """The `--base-model` `convert litertlm` was given for `candidate`, as the `source.json`
    beside it records it, when that record describes this very file and names `reference`
    as the checkpoint it was converted from (`twin_check`); else None, and why. A local
    checkpoint whose config.json cannot say which family it is (`gemma3_text`) was
    identified by it."""
    try:
        sha = sha256_of(candidate)
    except OSError as exc:
        return None, f"{candidate.name} could not be read to match its {NAME} ({exc})"
    check = twin_check(candidate, sha, reference)
    if check.relation is not Relation.SAME or check.source is None:
        return None, check.detail
    base = check.source.get("base_model")
    if not isinstance(base, str) or not base:
        return None, (
            f"the {NAME} beside {candidate.name} records no --base-model (convert was given "
            "none, or an earlier litetune wrote it)"
        )
    return base, ""


class Relation(str, Enum):
    """Whether the reference is the checkpoint the candidate was converted from."""

    # The record names the reference: its folder's digest, or the same Hub id.
    SAME = "same"
    # The record names another checkpoint, or one litetune cannot show the reference to be.
    NOT_SHOWN = "not_shown"
    # The candidate carries no record of its source this version reads.
    UNRECORDED = "unrecorded"


@dataclass(frozen=True)
class TwinCheck:
    relation: Relation
    detail: str
    source: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {"relation": self.relation.value, "detail": self.detail, "source": self.source}


def twin_check(candidate: Path, candidate_sha256: str | None, reference: str) -> TwinCheck:
    """Whether `reference` is the checkpoint `candidate` was converted from, by the record
    `convert litertlm` left beside it: beside the file itself, a link resolved first, since
    a link elsewhere has no record beside it and would read as one with none."""
    try:
        candidate = candidate.resolve()
    except (OSError, RuntimeError):
        logger.warning("could not resolve %s", candidate, exc_info=True)
    if candidate.is_dir():
        return TwinCheck(
            Relation.UNRECORDED,
            f"{candidate.name} is a folder, and `convert onnx` records its source only by name "
            "in convert.json, with no digest; the reference is taken to be its float twin "
            "because its role says so, and that was not checked",
        )
    source, why = read(candidate, candidate_sha256)
    if source is None and why == ABSENT.format(name=candidate.name):
        return TwinCheck(
            Relation.UNRECORDED,
            f"{why}, so it does not record what it was converted from; the reference is taken "
            "to be its float twin because its role says so, and that was not checked",
        )
    if source is None:
        # A record that is there and cannot be used is not "no record": the file
        # was replaced after convert wrote it, or the record was damaged, and
        # what this file was converted from is then unknown.
        return TwinCheck(
            Relation.NOT_SHOWN,
            f"{why}, so the reference cannot be shown to be the checkpoint this file was "
            "converted from",
        )
    named = str(source.get("model"))
    if source.get("kind") == "hub":
        if Path(reference).is_dir():
            return TwinCheck(
                Relation.NOT_SHOWN,
                f"{candidate.name} was converted from the Hub checkpoint {named}, and the "
                f"reference is the local folder {reference}; litetune cannot show they are one "
                f"checkpoint. Pass --reference {named}, or convert from the folder",
                source,
            )
        if reference != named:
            return TwinCheck(
                Relation.NOT_SHOWN,
                f"{candidate.name} was converted from {named}, and the reference is {reference}",
                source,
            )
        return TwinCheck(
            Relation.SAME,
            f"{candidate.name} was converted from {named}, the reference, by name: a Hub id "
            "names whatever the Hub serves, and neither side recorded a revision",
            source,
        )
    recorded = source.get("checkpoint_sha256")
    if not isinstance(recorded, str) or not recorded:
        return TwinCheck(
            Relation.NOT_SHOWN,
            f"{candidate.name} was converted from the folder {named}, whose files `convert` "
            f"could not digest ({source.get('problem') or 'no digest recorded'}), so the "
            "reference cannot be shown to be that checkpoint",
            source,
        )
    if not Path(reference).is_dir():
        return TwinCheck(
            Relation.NOT_SHOWN,
            f"{candidate.name} was converted from the local folder {named}, and the reference "
            f"is {reference}, which is not a local folder; litetune cannot show they are one "
            f"checkpoint. Pass --reference {named}",
            source,
        )
    try:
        files = checkpoint_files(reference)
        digest = _combined(files)
    except (OSError, llm_reference_cache.NotCacheable) as exc:
        logger.warning("could not digest the reference %s", reference, exc_info=True)
        return TwinCheck(
            Relation.NOT_SHOWN,
            f"the reference folder's files could not be digested ({type(exc).__name__}: {exc}), "
            f"so it cannot be shown to be {named}, which {candidate.name} was converted from",
            source,
        )
    if digest != recorded:
        converted = source.get("checkpoint_files")
        differ = (
            sorted(
                name
                for name in set(converted) | set(files)
                if converted.get(name) != files.get(name)
            )
            if isinstance(converted, dict)
            else []
        )
        which = (
            f"; {', '.join(differ[:5])}{' and others' if len(differ) > 5 else ''} differ(s) "
            "in name or content"
            if differ
            else ""
        )
        return TwinCheck(
            Relation.NOT_SHOWN,
            f"{candidate.name} was converted from the folder {named} (files sha256 "
            f"{recorded[:16]}), and the reference's files hash to {digest[:16]}{which}: they "
            "are not shown to be one checkpoint",
            source,
        )
    return TwinCheck(
        Relation.SAME,
        f"the reference's files are the ones {candidate.name} was converted from (sha256 "
        f"{digest[:16]})",
        source,
    )
