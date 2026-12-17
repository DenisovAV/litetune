"""Foreign entries planted under the names a `tune` path writes (`litetune.owned`).

Shared by the planting tests of the LLM, embedding and VLA paths: each plants
a file, a directory, a link to a file or a link to a directory under one name,
in an output directory that holds a marker or none, and asserts nothing
outside it changed and nothing planted was removed.
"""

from __future__ import annotations

import os
from pathlib import Path

KINDS = ("file", "dir", "link to a file", "link to a directory")


def outside(tmp_path: Path) -> Path:
    """A directory outside the output directory, for the links to point into."""
    root = tmp_path / "outside"
    (root / "dir").mkdir(parents=True)
    (root / "file.txt").write_text("outside", encoding="utf-8")
    (root / "dir" / "inside.txt").write_text("outside", encoding="utf-8")
    return root


def plant(path: Path, kind: str, target: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if kind == "file":
        path.write_text("theirs", encoding="utf-8")
    elif kind == "dir":
        path.mkdir()
        (path / "theirs.txt").write_text("theirs", encoding="utf-8")
    elif kind == "link to a file":
        path.symlink_to(target / "file.txt")
    else:
        path.symlink_to(target / "dir", target_is_directory=True)


def tree(root: Path) -> dict:
    return {
        str(p.relative_to(root)): (p.read_bytes() if p.is_file() else None)
        for p in sorted(root.rglob("*"))
    }


def left_alone(planted: Path, kind: str) -> bool:
    """Whether what was planted is still there, as it was planted."""
    if not os.path.lexists(planted):
        return False
    if kind.startswith("link"):
        return planted.is_symlink()
    if kind == "dir":
        return (planted / "theirs.txt").read_text(encoding="utf-8") == "theirs"
    return planted.read_text(encoding="utf-8") == "theirs"


MARKER = ".litetune-tune-run"


def mark(out: Path) -> None:
    """The record an earlier tune leaves, recording nothing (`litetune.owned.MARKER`)."""
    out.mkdir(parents=True, exist_ok=True)
    (out / MARKER).write_text(
        '{"schema": "litetune.owned-folder/1", "run_id": "earlier-run", "files": {}}',
        encoding="utf-8",
    )
