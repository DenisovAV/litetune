"""Writes and renames that never go through a link and never replace what is not ours.

A path litetune writes or renames onto may already hold something: a user's file, a folder, a
link a write would follow out of the output folder. These helpers refuse a link at the
destination outright, replace an existing file only when the caller's `owned` test says it is
litetune's own (by litetune's record of it, never by its name alone), and put new bytes in place
by renaming a file created new beside it, so a reader sees the old file or the new one and
nothing planted at a temporary name is opened. `NotOurs` names what was left alone.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable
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
