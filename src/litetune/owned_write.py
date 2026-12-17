"""Writes and renames that never go through a link and never replace what is not ours.

A path litetune writes or renames onto may already hold something: a user's file, a folder, a
link a write would follow out of the output folder. These helpers refuse a link at the
destination outright, replace an existing file only when the caller's `owned` test says it is
litetune's own (by litetune's record of it, never by its name alone), and put new bytes in place
by renaming a file created new beside it, so a reader sees the old file or the new one and
nothing planted at a temporary name is opened. `NotOurs` names what was left alone.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path


class NotOurs(Exception):
    """Something is at the destination, and it cannot be shown to be litetune's own, so it
    is left as it is."""


def check_destination(path: Path, owned: Callable[[Path], bool]) -> None:
    """Raise `NotOurs` when `path` is a link, or exists and `owned(path)` is False."""
    if path.is_symlink():
        raise NotOurs(f"{path} is a link, and litetune never writes through one")
    if os.path.lexists(path) and not (path.is_file() and owned(path)):
        raise NotOurs(f"{path} is already there and is not one litetune wrote")


def write_owned_file(path: Path, text: str, owned: Callable[[Path], bool]) -> None:
    """Write `text` to `path` through a new temporary file in the same folder and a rename.

    Never through a link: a link at `path` is refused, and the temporary file is created new
    (`tempfile.mkstemp`: O_CREAT | O_EXCL, so nothing planted at its name is opened), and
    `os.replace` renames it over `path` rather than writing into what `path` points at. A
    file already at `path` is replaced only when `owned(path)` says it is ours; otherwise
    `NotOurs` is raised and the file is kept. Raises `OSError` for a write that fails, which
    leaves no temporary file behind."""
    check_destination(path, owned)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def rename_owned(source: Path, destination: Path, owned: Callable[[Path], bool]) -> None:
    """Rename `source` onto `destination` with `os.replace`, after `check_destination`."""
    check_destination(destination, owned)
    os.replace(source, destination)


OWNED_SCHEMA = "litetune.owned-folder/1"


class RecordRefused(Exception):
    """A folder's ownership record is there and cannot be trusted; the message says why."""


def plain_relative(name: str) -> bool:
    """A relative posix path with no `.`, `..` or empty part: one that stays in the folder."""
    parts = name.split("/")
    return bool(name) and not name.startswith("/") and all(p not in ("", ".", "..") for p in parts)


def _lstat_mode(path: Path) -> int | None:
    try:
        return path.lstat().st_mode
    except FileNotFoundError:
        return None


def sha256_hex(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class OwnedRecord:
    """The files a stage wrote in `root`, by relative path and sha256, in `root / marker`.

    The `litetune.owned-folder/1` manifest `prepare` and `tune` keep, with one addition,
    `pending`: before a file is put in place its new digest is recorded there, and only
    once every file is in place does `settle` make the new set the recorded one. A run
    stopped between the two leaves each file with either its recorded or its pending
    bytes, and the next run owns it either way (`owns`), so it can run again in place.

    A path is owned only when it is a regular file, not a link, reached through real folders,
    whose bytes are the recorded or the pending ones."""

    def __init__(self, root: Path, marker: str) -> None:
        self.root = root
        self.marker = marker
        self.files: dict[str, str] = {}
        self.pending: dict[str, str] = {}
        path = root / marker
        mode = _lstat_mode(path)
        if mode is None:
            return
        if not stat.S_ISREG(mode):
            raise RecordRefused(f"{path} is not a regular file; move it away")
        try:
            recorded = json.loads(path.read_text(encoding="utf-8"))
            files = recorded["files"]
            pending = recorded.get("pending", {})
            if (
                recorded.get("schema") != OWNED_SCHEMA
                or not isinstance(files, dict)
                or not isinstance(pending, dict)
            ):
                raise ValueError("not a manifest of this schema")
            self.files = {str(k): str(v) for k, v in files.items()}
            self.pending = {str(k): str(v) for k, v in pending.items()}
        except (
            OSError,
            UnicodeDecodeError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
        ) as exc:
            raise RecordRefused(
                f"{path} cannot be read as a record of this stage's files ({exc}); move it away"
            ) from exc
        odd = [name for name in {*self.files, *self.pending} if not plain_relative(name)]
        if odd:
            raise RecordRefused(
                f"{path} records {', '.join(sorted(odd)[:5])}, which is not a plain path inside "
                "the folder; move it away"
            )

    @property
    def names(self) -> set[str]:
        return {*self.files, *self.pending}

    def owns(self, name: str) -> bool:
        path = self.root / name
        parts = name.split("/")
        for depth in range(1, len(parts)):
            mode = _lstat_mode(self.root / "/".join(parts[:depth]))
            if mode is None or not stat.S_ISDIR(mode):
                return False
        mode = _lstat_mode(path)
        if mode is None or not stat.S_ISREG(mode) or name not in self.names:
            return False
        digest = sha256_hex(path)
        return digest in (self.files.get(name), self.pending.get(name))

    def expect(self, entries: Mapping[str, str]) -> None:
        """Record `entries`, relative path to sha256, as about to be put in place."""
        self.pending.update(entries)
        self._write()

    def settle(self, files: Mapping[str, str], *, replace_all: bool) -> None:
        """Make `files` recorded: the whole set (`replace_all`), or added to what is there.
        Clears `pending`."""
        self.files = dict(files) if replace_all else {**self.files, **files}
        self.pending = {}
        self._write()

    def _write(self) -> None:
        body = {"schema": OWNED_SCHEMA, "files": dict(sorted(self.files.items()))}
        if self.pending:
            body["pending"] = dict(sorted(self.pending.items()))
        write_owned_file(self.root / self.marker, json.dumps(body, indent=1), lambda _p: True)
