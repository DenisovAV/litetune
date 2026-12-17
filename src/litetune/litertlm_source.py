"""What a `.litertlm` was converted from, and whether a verify reference is that checkpoint.

`convert litertlm` writes `source.json` beside each `.litertlm` it exports: the file's own
sha256, and the checkpoint it was converted from -- a local folder by the digest of every file
in it (`llm_reference_cache.checkpoint_digests`, the digest the reference cache keys on), a
Hub id by its name. `verify` reads it before it calls the difference between a candidate and a
default-role (`float_twin`) reference a conversion cost (`twin_check`): a reference that is not
the checkpoint the file was converted from measures training and conversion together (audit
2026-12-17 #4), so that difference is left unattributed.

A `.litertlm` with no `source.json` beside it -- converted before this file was written, by
another tool, or by a `convert` path that does not write one (`--npu`, `--lora-slots`,
`--for-base`, an embedding graft) -- or with one that describes another file is not refused:
the reference's role is then taken as given, and the manifest says that the relation was not
established and why.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from litetune import llm_reference_cache

logger = logging.getLogger(__name__)

NAME = "source.json"
SCHEMA = "litetune.litertlm.source/1"


def checkpoint_sha256(model: str) -> str:
    """One digest over every file of a local checkpoint folder, by relative path.

    Raises `llm_reference_cache.NotCacheable` for a folder those digests cannot be taken of
    (an adapter folder, one too deep or too large to walk) and `OSError` for one that cannot
    be read."""
    digests = llm_reference_cache.checkpoint_digests(model)
    text = json.dumps(digests, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def describe(model: str) -> dict[str, Any]:
    """The `source` block for a checkpoint `convert` was given: a local folder by its digest,
    anything else by name as a Hub id. A folder whose digest could not be taken is recorded
    with why, and `twin_check` then establishes nothing from it."""
    if not Path(model).is_dir():
        return {"model": model, "kind": "hub", "checkpoint_sha256": None, "problem": None}
    try:
        digest = checkpoint_sha256(model)
    except (OSError, llm_reference_cache.NotCacheable) as exc:
        logger.warning("could not digest the checkpoint %s", model, exc_info=True)
        return {
            "model": model,
            "kind": "local",
            "checkpoint_sha256": None,
            "problem": f"its files could not be digested: {type(exc).__name__}: {exc}",
        }
    return {"model": model, "kind": "local", "checkpoint_sha256": digest, "problem": None}


def write(artifact: Path, artifact_sha256: str, source: dict[str, Any]) -> Path:
    """`source.json` beside `artifact`, naming its sha256 and the checkpoint it came from."""
    path = artifact.parent / NAME
    record = {"schema": SCHEMA, "artifact": artifact.name, "sha256": artifact_sha256}
    path.write_text(json.dumps(record | {"source": source}, indent=2) + "\n", encoding="utf-8")
    return path


def read(candidate: Path, candidate_sha256: str | None) -> tuple[dict[str, Any] | None, str]:
    """The `source` block of the `source.json` beside `candidate` when it describes this very
    file; else None and why there is none to read."""
    path = candidate.parent / NAME
    if not path.is_file():
        return None, f"{candidate.name} has no {NAME} beside it"
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        return None, f"the {NAME} beside {candidate.name} cannot be read: {exc}"
    if not isinstance(record, dict) or record.get("schema") != SCHEMA:
        return None, f"the {NAME} beside {candidate.name} is not one `convert litertlm` wrote"
    source = record.get("source")
    if not isinstance(source, dict) or source.get("kind") not in ("local", "hub"):
        return None, f"the {NAME} beside {candidate.name} names no source this version reads"
    if not candidate_sha256 or record.get("sha256") != candidate_sha256:
        return None, (
            f"the {NAME} beside {candidate.name} describes another file (sha256 "
            f"{str(record.get('sha256'))[:16]}, and this one's is "
            f"{(candidate_sha256 or 'unknown')[:16]})"
        )
    return source, ""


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
    `convert litertlm` left beside it."""
    if candidate.is_dir():
        return TwinCheck(
            Relation.UNRECORDED,
            f"{candidate.name} is a folder, and `convert onnx` records its source only by name "
            "in convert.json, with no digest; the reference is taken to be its float twin "
            "because its role says so, and that was not checked",
        )
    source, why = read(candidate, candidate_sha256)
    if source is None:
        return TwinCheck(
            Relation.UNRECORDED,
            f"{why}, so it does not record what it was converted from; the reference is taken "
            "to be its float twin because its role says so, and that was not checked",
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
        digest = checkpoint_sha256(reference)
    except (OSError, llm_reference_cache.NotCacheable) as exc:
        logger.warning("could not digest the reference %s", reference, exc_info=True)
        return TwinCheck(
            Relation.NOT_SHOWN,
            f"the reference folder's files could not be digested ({type(exc).__name__}: {exc}), "
            f"so it cannot be shown to be {named}, which {candidate.name} was converted from",
            source,
        )
    if digest != recorded:
        return TwinCheck(
            Relation.NOT_SHOWN,
            f"{candidate.name} was converted from the folder {named} (files sha256 "
            f"{recorded[:16]}), and the reference's files hash to {digest[:16]}: they are not "
            "one checkpoint",
            source,
        )
    return TwinCheck(
        Relation.SAME,
        f"the reference's files are the ones {candidate.name} was converted from (sha256 "
        f"{digest[:16]})",
        source,
    )
