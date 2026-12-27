"""What a `convert` with GPTQ (`--recipe int4`, `int4-tuned`) keeps so that a run killed part way
-- a preempted machine -- and run again with the same command and `--output-dir` does not redo
the expensive parts: GPTQ's result, and the tuning's state at its last check.

Each is an entry of the store, `<output>/<int4_gptq.WORK_DIR_NAME>/resume/<key>/`, made only by
`owned.make_owned_dir` (no link on the way, the entry itself no link), where the step runs. The
key is a sha256 (`gptq_key`) over: the step's spec as written, with the paths of its own folder
and of the model left out; litetune's version; the script and `gptq_core.py`; the content of the
rows file, of every picture and clip its rows name, and of every file at the top of the model's
folder but hidden ones (weights, config, tokenizer, chat template, its `litetune.json`); the
path of the checkpoint whose records were read; and the stage environment's name and pinned
requirements. Not in it: files in subfolders of the model's folder; the records `tune` keeps
beside that folder (`int4_gptq._tune_records`), which reach the key only through the spec
fields they set; and what the environment has installed beyond its pins. A model named by its
Hub id is not resumed at all (`local_model`). The tuning's key (`tune_key`) is GPTQ's completion
record, the tuning's spec, litetune's version, the script and `gptq_core.py`.

A GPTQ entry is reused only when its completion record (`COMPLETE_NAME`) is there, repeats the
key, and every file it lists is a regular file, reached through real folders, with the sha256 it
records (`completed`). The record is written last, once the checkpoint and the report are
complete and flushed to disk (`publish`), by a new file renamed over its name
(`owned.write_owned`); an entry without one is a run that did not finish, and is cleared before
the step runs there again (`open_entry`). The entry is not written into a temporary sibling and
renamed: the report and the rows a model wrote itself name their own paths in it, which the
tuning reads, so the step runs where the entry stays.

The tuning saves its state at each check into its own entry, keyed by GPTQ's completion record
and the tuning's spec (`tune_key`); the script saves it (`TUNE_SOURCE`'s `save_state`, a new file
renamed over the old) and resumes from it.

GPTQ is not resumed in the middle of its layer loop: each layer is solved on the hidden states
the layers before it give every calibration row, so a resume there would need all of them saved
after each layer.

What a convert used is cleared when it ends (`settle`) only when it succeeded at what GPTQ
serves (`keeps`): every recipe GPTQ serves passed, or the tuning ran and gained too little. Any
other ending, a convert that ran no such recipe included, leaves the store for a rerun to resume
from. Cleared, the checkpoints, the tuning state and the completion records go; `convert
litertlm` leaves the reports and specs, which are small, where its record names them, until a
run with the same key clears the entry, and `convert onnx`, which keeps no work folder, removes
the entries whole. A convert that clears the store also clears the entries an earlier run left
that it did not use (an input changed since).

One output folder serves one convert at a time: two converts run at once into the same
`--output-dir` share the store, and one that ends clears what the other is using.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from litetune import owned

logger = logging.getLogger(__name__)

SCHEMA = "litetune.int4-resume/1"
RESUME_DIR_NAME = "resume"
COMPLETE_NAME = "complete.json"
# The tuning's state at its last check (`TUNE_SOURCE`'s `save_state`), in the tuning's entry.
STATE_NAME = "tune_state.pt"
# What `settle` removes from an entry, beside its completion record: the large files.
BULKY = ("checkpoint", STATE_NAME)


@dataclass(frozen=True)
class Store:
    """The store under the output folder `root` (as `owned.output_root` resolved it)."""

    root: Path

    @property
    def folder(self) -> Path:
        from litetune import int4_gptq

        return self.root / int4_gptq.WORK_DIR_NAME / RESUME_DIR_NAME

    def entry(self, key: str) -> Path:
        return self.folder / key


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def local_model(model: str) -> Path | None:
    """The folder `model` is, where it is one; None for a Hub id, whose content is not read
    here and so cannot be held to an earlier attempt's."""
    path = Path(model)
    return path if path.is_dir() else None


def model_digests(model: Path) -> dict[str, str]:
    """The sha256 of every file at the top of the model folder but hidden ones, by name: the
    weights and config, the tokenizer, the chat template and its `litetune.json`. A file
    there may be a link (a repaired copy is links to the checkpoint's files); it is read through,
    never written."""
    return {
        entry.name: owned.sha256_of(entry)
        for entry in sorted(model.iterdir())
        if not entry.name.startswith(".") and entry.is_file()
    }


def gptq_key(
    spec: Mapping[str, Any],
    *,
    model: Path,
    rows: Path | None,
    script: str,
    core: Path,
    trained: str,
    media: Mapping[str, str] | None = None,
    environment: Mapping[str, Any] | None = None,
) -> str:
    """The key of a GPTQ step whose spec, without its folder's paths and its model's path, is
    `spec`: what decides its result. `trained` is the checkpoint whose records were read;
    `media` the sha256 of each picture and clip the rows name, by the path they name it by;
    `environment` the stage environment's name, requirements and system requirements."""
    from litetune import __version__

    return hashlib.sha256(
        _canonical(
            {
                "schema": SCHEMA,
                "step": "gptq",
                "litetune": __version__,
                "spec": spec,
                "script": text_sha256(script),
                "core": owned.sha256_of(core),
                "rows": owned.sha256_of(rows) if rows is not None else None,
                "model": model_digests(model),
                "trained": trained,
                "media": dict(media or {}),
                "environment": dict(environment) if environment is not None else None,
            }
        )
    ).hexdigest()


def tune_key(gptq_record: str, spec: Mapping[str, Any], *, script: str, core: Path) -> str:
    """The key of a tuning of the GPTQ result whose completion record hashes to `gptq_record`
    (so the very checkpoint it starts from), with `spec` its spec without its folder's paths."""
    from litetune import __version__

    return hashlib.sha256(
        _canonical(
            {
                "schema": SCHEMA,
                "step": "tune",
                "litetune": __version__,
                "gptq": gptq_record,
                "spec": spec,
                "script": text_sha256(script),
                "core": owned.sha256_of(core),
            }
        )
    ).hexdigest()


def open_entry(store: Store, key: str) -> Path:
    """The entry for `key`, ready for a step to run in: made where absent, never through a link
    (`owned.OwnedPathError`, an `OSError`, for a link on the way or at the entry itself). One
    without its completion record is cleared first: it is a step that did not finish."""
    entry = store.entry(key)
    owned.make_owned_dir(store.root, store.folder)
    owned.check_owned(store.root, entry)
    if os.path.lexists(entry) and completed(store, key) is None:
        clear(store, entry)
    owned.make_owned_dir(store.root, entry)
    return entry


def tune_entry(store: Store, key: str) -> Path:
    """The tuning's entry for `key`, where its saved state is kept across attempts: made where
    absent, never through a link. Everything an earlier attempt left in it but the state, a
    regular file, is removed first (a link removed, not followed), so the tuning writes its
    script, spec and outputs as new files; the script replaces its state by a new file renamed
    over it (`save_state`)."""
    entry = store.entry(key)
    owned.make_owned_dir(store.root, store.folder)
    owned.make_owned_dir(store.root, entry)
    for item in sorted(entry.iterdir()):
        if item.name == STATE_NAME and owned.regular_file(item):
            continue
        if owned.real_folder(item):
            shutil.rmtree(item)
        else:
            item.unlink()
    return entry


def saved_state(store: Store, entry: Path) -> Path | None:
    """The tuning's saved state in `entry`, where a regular file holds it; else None."""
    state = entry / STATE_NAME
    owned.check_owned(store.root, state)
    return state if owned.regular_file(state) else None


def clear(store: Store, entry: Path) -> None:
    """Remove the entry, a real folder of the store (`shutil.rmtree` removes a link inside it,
    and follows none)."""
    owned.check_owned(store.root, entry)
    if not os.path.lexists(entry):
        return
    if not owned.real_folder(entry):
        raise owned.OwnedPathError(f"{entry} is not a folder, and the store holds only folders")
    shutil.rmtree(entry)


def _files_under(entry: Path, names: Iterable[str]) -> list[str]:
    """The relative paths of the regular files at `names` in `entry`, a folder's walked; a link
    or anything else is refused."""
    found: list[str] = []
    for name in names:
        path = entry / name
        owned.check_owned(entry, path)
        if owned.regular_file(path):
            found.append(name)
            continue
        if not owned.real_folder(path):
            raise owned.OwnedPathError(f"{path} is not a regular file or a folder")
        for inner in sorted(path.rglob("*")):
            relative = inner.relative_to(entry).as_posix()
            owned.check_owned(entry, inner)
            if owned.regular_file(inner):
                found.append(relative)
            elif not owned.real_folder(inner):
                raise owned.OwnedPathError(f"{inner} is not a regular file or a folder")
    return found


def _fsync_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as reader:
        for chunk in iter(lambda: reader.read(1 << 20), b""):
            digest.update(chunk)
        # Windows flushes no file opened only for reading (`FlushFileBuffers` needs write
        # access, `os.fsync` there raises `PermissionError`); as for folders, it is skipped.
        if os.name != "nt":
            os.fsync(reader.fileno())
    return digest.hexdigest()


def _fsync_dir(path: Path) -> None:
    # Windows opens no folder to flush; its renames are durable as they are.
    if os.name == "nt":
        return
    handle = os.open(path, os.O_RDONLY)
    try:
        os.fsync(handle)
    finally:
        os.close(handle)


def publish(store: Store, key: str, entry: Path, names: Sequence[str]) -> str:
    """Write the entry's completion record, last: the sha256 of every file at `names` (a folder
    walked), each flushed to disk first. Returns the record's own sha256."""
    files = {rel: _fsync_digest(entry / rel) for rel in _files_under(entry, names)}
    for folder in sorted({(entry / rel).parent for rel in files}, reverse=True):
        _fsync_dir(folder)
    data = _canonical({"schema": SCHEMA, "key": key, "files": files})
    owned.write_owned(store.root, entry / COMPLETE_NAME, data)
    _fsync_dir(entry)
    return hashlib.sha256(data).hexdigest()


def completed(store: Store, key: str) -> str | None:
    """The sha256 of the entry's completion record where the entry is one to reuse: reached
    through no link from the output folder down, the record a regular file, of this schema,
    repeating `key`, and every file it lists a regular file reached through real folders with
    the sha256 it records. Else None, and why is logged."""
    entry = store.entry(key)
    record = entry / COMPLETE_NAME
    # Nothing reached through a link is reused: not the store's folder, not the entry.
    if owned.link_below(store.root, record) is not None:
        return None
    if not owned.real_folder(entry) or not owned.regular_file(record):
        return None
    try:
        data = record.read_bytes()
        said = json.loads(data)
    except (OSError, ValueError):
        logger.warning("the completion record %s cannot be read; not reused", record)
        return None
    files = said.get("files") if isinstance(said, dict) else None
    if not isinstance(said, dict) or said.get("schema") != SCHEMA or said.get("key") != key:
        logger.warning("the completion record %s is not one for key %s; not reused", record, key)
        return None
    if not isinstance(files, dict) or not files:
        logger.warning("the completion record %s lists no files; not reused", record)
        return None
    for relative, digest in files.items():
        if (
            not owned.plain_key(relative)
            or not owned.parents_real(entry, relative)
            or not owned.regular_file(entry / relative)
            or owned.sha256_of(entry / relative) != digest
        ):
            logger.warning("%s in %s is not the file its record lists; not reused", relative, entry)
            return None
    return hashlib.sha256(data).hexdigest()


def keeps(*, succeeded: bool) -> bool:
    """Whether a convert leaves the store as it is for a rerun: whenever it did not succeed, every
    recipe GPTQ serves passed or, for `int4-tuned`, ran and gained too little (`declined`). A
    recipe that failed, was killed (the machine's out-of-memory killer or a shutdown, which on
    Windows exits with a positive code as a failure does), ran out of `--timeout-s` or raised, a
    GPTQ or tuning step that gave no answer, and an interrupted convert all leave GPTQ's finished
    result and the tuning's state for the rerun: what is in the store is reused only when its
    inputs and its files' sha256 still match (`completed`), and the next convert that succeeds
    clears it."""
    return not succeeded


def declined(step: Any) -> bool:
    """Whether a tuning step (`int4_gptq.Int4Weights`, or None) ran and gained too little, so that
    its recipe is not exported by design: its report records a tuning that went as far as the KL
    it chose its step by (`kl_after`) and was not kept. A tuning that never started (no GPU, or
    too little free memory on it) records no KL, and one that stopped on a fault (`stopped`, a
    gradient that was not finite) did not run its course: neither is such an answer."""
    if step is None or not step.unfinished:
        return False
    tuning = (step.report or {}).get("tuning")
    return (
        isinstance(tuning, dict)
        and tuning.get("tuned") is False
        and "kl_after" in tuning
        and not tuning.get("stopped")
    )


def settle(store: Store, entries: Iterable[Path], *, keep: bool, whole: bool = False) -> None:
    """What a convert does with the store when it ends: with `keep` (it did not succeed,
    `keeps`), nothing, so a rerun resumes from what is there. Else every
    entry of the store is cleared -- the ones this run used (`entries`) and the ones an earlier
    run left that this one did not use, an input having changed since: their completion records
    go first, then their checkpoints and tuning state; with `whole`, the entries themselves, and
    the store's folder where nothing else is left in it. A removal that fails is logged and
    left: the convert's own outcome is decided already."""
    if keep:
        return
    used = list(dict.fromkeys(entries))
    others: list[Path] = []
    try:
        if owned.link_below(store.root, store.folder) is None and owned.real_folder(store.folder):
            others = [e for e in sorted(store.folder.iterdir()) if e not in used]
    except OSError:
        logger.exception("the store %s was not read for entries left by earlier runs", store.folder)
    for entry in [*used, *others]:
        try:
            owned.check_owned(store.root, entry)
            if not owned.real_folder(entry):
                continue
            owned.unlink_owned(store.root, entry / COMPLETE_NAME)
            if whole:
                shutil.rmtree(entry)
                continue
            for name in BULKY:
                path = entry / name
                owned.check_owned(store.root, path)
                if owned.real_folder(path):
                    shutil.rmtree(path)
                elif owned.regular_file(path):
                    path.unlink()
        except OSError:
            logger.exception("the resume entry %s was not cleared", entry)
    if whole and owned.real_folder(store.folder):
        try:
            store.folder.rmdir()
        except OSError:  # another run's entry is in it
            logger.info("the store %s is left: it holds other entries", store.folder)
