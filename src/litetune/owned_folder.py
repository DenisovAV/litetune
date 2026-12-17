"""An output folder a stage owns file by file, by the digests it recorded.

A stage may overwrite or delete a path in its output folder only when that path
is a regular file whose bytes are the ones the stage's previous run recorded in
the folder's manifest. Anything else at a path it would touch -- a file the
manifest does not name, one whose bytes changed since, a symbolic link, a
folder -- is someone else's, and the run is refused before the folder is
written, naming the paths. A name alone proves nothing: a stage that deleted
its own file names deleted `--data DIR/train.jsonl`, and one that replaced its
`images` folder whole deleted a user's `images/notes.txt` beside the pictures.

A run writes its outputs into a staging folder of its own inside the output
folder, then moves each into place with `os.replace`, so a reader sees an old
file or a new one, never half of one, and a symbolic link in the way is
replaced rather than followed. When a move fails part way, `InstallError` names
which files were moved and which were not. Only the staging folder this run
created is removed afterwards.

`prepare` uses it with `.litetune-prepare-run`; `tune` keeps a manifest of the
same kind.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

MANIFEST_SCHEMA = "litetune.owned-folder/1"
_CHUNK = 1 << 20


class FolderRefused(ValueError):
    """The output folder holds something this stage did not write where it would write."""


class InstallError(OSError):
    """A move into place failed part way: `installed` were moved, `missing` were not."""

    def __init__(self, message: str, installed: list[str], missing: list[str]) -> None:
        super().__init__(message)
        self.installed = installed
        self.missing = missing


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as reader:
        for chunk in iter(lambda: reader.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _regular(path: Path) -> bool:
    """A regular file, not reached through a symbolic link."""
    try:
        return stat.S_ISREG(path.lstat().st_mode)
    except FileNotFoundError:
        return False


@dataclass
class OwnedFolder:
    """`root`, whose files listed in `manifest` with their sha256 a previous run wrote."""

    root: Path
    marker: str
    previous: dict[str, str] = field(default_factory=dict)
    staging: Path | None = None

    @classmethod
    def claim(cls, root: Path, marker: str) -> OwnedFolder:
        """The folder, with its previous run's manifest; refuses a folder that is someone else's.

        A folder that does not exist, or is empty, is claimed with no previous
        run. One that holds anything and no readable manifest is refused.
        """
        if root.is_symlink() or (root.exists() and not root.is_dir()):
            raise FolderRefused(f"{root} exists and is not a folder; name a new or empty folder")
        folder = cls(root=root, marker=marker)
        if not root.is_dir():
            return folder
        held = sorted(entry.name for entry in root.iterdir())
        if not held:
            return folder
        manifest = root / marker
        if not _regular(manifest):
            more = f" and {len(held) - 5} more" if len(held) > 5 else ""
            raise FolderRefused(
                f"{root} holds {', '.join(held[:5])}{more}, and no manifest of an earlier run "
                f"({marker}). Name a new or empty folder, or move these away"
            )
        try:
            recorded = json.loads(manifest.read_text(encoding="utf-8"))
            files = recorded["files"]
            if recorded.get("schema") != MANIFEST_SCHEMA or not isinstance(files, dict):
                raise ValueError("not a manifest")
            folder.previous = {str(k): str(v) for k, v in files.items()}
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise FolderRefused(
                f"{manifest} is not a manifest this stage can read ({exc}); move the folder away"
            ) from exc
        return folder

    def owned(self, relative: str) -> bool:
        """Whether `relative` is a regular file with the bytes the previous run recorded."""
        path = self.root / relative
        return (
            relative in self.previous
            and _regular(path)
            and sha256_of(path) == self.previous[relative]
        )

    def refuse_foreign(self, targets: Iterable[str]) -> None:
        """Refuse when any existing path among `targets` is not this stage's own file."""
        foreign = []
        for relative in sorted(set(targets)):
            path = self.root / relative
            if not (path.exists() or path.is_symlink()):
                continue
            if not self.owned(relative):
                kind = (
                    "a symbolic link"
                    if path.is_symlink()
                    else "a folder"
                    if path.is_dir()
                    else "not a regular file"
                    if not _regular(path)
                    else "not one this stage recorded"
                    if relative not in self.previous
                    else "changed since this stage wrote it"
                )
                foreign.append(f"{relative} ({kind})")
        if foreign:
            more = f" and {len(foreign) - 5} more" if len(foreign) > 5 else ""
            raise FolderRefused(
                f"{self.root} holds {', '.join(foreign[:5])}{more}, where this run would write or "
                f"remove a file of its own; {self.marker} does not record them as this stage's. "
                "Move them away, or name another folder"
            )

    def stage(self) -> Path:
        """A staging folder of this run's own inside `root`."""
        self.root.mkdir(parents=True, exist_ok=True)
        if self.staging is None:
            self.staging = Path(tempfile.mkdtemp(prefix=f"{self.marker}-staging-", dir=self.root))
        return self.staging

    def install(self, relatives: Iterable[str]) -> list[str]:
        """Move each staged file to its place under `root`, in order; returns them.

        Each target is checked first (`refuse_foreign`), so nothing is moved
        when one of them is someone else's.
        """
        order = list(relatives)
        self.refuse_foreign(order)
        if self.staging is None:
            raise RuntimeError("install() before stage(): there is nothing staged to move")
        installed: list[str] = []
        for relative in order:
            target = self.root / relative
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(self.staging / relative, target)
            except OSError as exc:
                missing = order[len(installed) :]
                raise InstallError(
                    f"moving {relative} into {self.root} failed ({exc}); installed "
                    f"{', '.join(installed) or 'nothing'}, not {', '.join(missing)}",
                    installed,
                    missing,
                ) from exc
            installed.append(relative)
        return installed

    def remove_owned(self, relatives: Iterable[str]) -> tuple[list[str], list[str]]:
        """Remove each path that is still this stage's own; returns (removed, left)."""
        removed, left = [], []
        for relative in sorted(set(relatives)):
            if self.owned(relative):
                (self.root / relative).unlink()
                removed.append(relative)
            elif (self.root / relative).exists() or (self.root / relative).is_symlink():
                left.append(relative)
        return removed, left

    def record(self, files: Mapping[str, str]) -> None:
        """Write the manifest: `files`, relative path to sha256, are this stage's now."""
        self.root.mkdir(parents=True, exist_ok=True)
        text = json.dumps(
            {"schema": MANIFEST_SCHEMA, "files": dict(sorted(files.items()))}, indent=1
        )
        handle, temporary = tempfile.mkstemp(prefix=f"{self.marker}.", dir=self.root)
        try:
            with os.fdopen(handle, "w", encoding="utf-8", newline="") as out:
                out.write(text)
            os.replace(temporary, self.root / self.marker)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise

    def current(self) -> dict[str, str]:
        """The previous run's files that are still its own, with their digests."""
        return {rel: sha for rel, sha in self.previous.items() if self.owned(rel)}

    def discard_staging(self) -> None:
        """Remove the staging folder this run created, and nothing else."""
        if self.staging is not None and self.staging.is_dir() and not self.staging.is_symlink():
            shutil.rmtree(self.staging)
        self.staging = None
