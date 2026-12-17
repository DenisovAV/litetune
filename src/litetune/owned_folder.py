"""An output folder a stage owns file by file, by the digests it recorded.

A stage may overwrite or delete a path in its output folder only when that path
is a regular file whose bytes are the ones the stage's previous run recorded in
the folder's manifest, reached through real folders only. Anything else at a
path it would touch -- a file the manifest does not name, one whose bytes
changed since, a symbolic link, a folder, a file below a link -- is someone
else's, and the run is refused before the folder is written, naming the paths.
A name alone proves nothing: a stage that deleted its own file names deleted
`--data DIR/train.jsonl`, and one that replaced its `images` folder whole
deleted a user's `images/notes.txt` beside the pictures.

The manifest itself is checked on reading: every path it records is relative,
written plainly (no `.` or `..`, no absolute path), and one of the names the
stage writes -- `files` at the top, or a file directly inside one of `folders`.
A manifest with any other path is unreadable, and the run is refused, so a
manifest cannot point a removal outside the folder.

A run writes its outputs into a staging folder of its own inside the output
folder, then moves each into place with `os.replace`, so a reader sees an old
file or a new one, never half of one, and a symbolic link in the way is
replaced rather than followed. The folders between the output folder and each
file are checked to be real folders (`lstat`) immediately before each move and
each removal. When a move fails part way, `InstallError` names which files were
moved and which were not, and `actual()` is what is on disk from this run. Only
the staging folder this run created is removed afterwards.

What this guards against: a user's mistakes and unrelated files in the output
folder. What it does not: a process that writes into the folder while the stage
runs, or a manifest forged by someone who can write the folder. Between a check
and the move that follows it such a process can still swap a folder for a link;
litetune runs on the user's own folders, and does not defend them against
another writer with the same access.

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
from pathlib import Path, PurePosixPath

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
    """A regular file, not a symbolic link."""
    try:
        return stat.S_ISREG(path.lstat().st_mode)
    except FileNotFoundError:
        return False


def _real_folder(path: Path) -> bool:
    """A folder, not a symbolic link to one."""
    try:
        return stat.S_ISDIR(path.lstat().st_mode)
    except FileNotFoundError:
        return False


@dataclass
class OwnedFolder:
    """`root`, whose files listed in `previous` with their sha256 a previous run wrote.

    `files` are the names the stage writes at the top of `root`, `folders` the
    folders it writes files directly into; a manifest naming anything else is
    refused (`claim`).
    """

    root: Path
    marker: str
    files: tuple[str, ...] = ()
    folders: tuple[str, ...] = ()
    previous: dict[str, str] = field(default_factory=dict)
    staging: Path | None = None
    # What this run moved into place, with its digest, and removed.
    moved: dict[str, str] = field(default_factory=dict)
    removed: set[str] = field(default_factory=set)

    @classmethod
    def claim(
        cls, root: Path, marker: str, files: Iterable[str] = (), folders: Iterable[str] = ()
    ) -> OwnedFolder:
        """The folder, with its previous run's manifest; refuses a folder that is someone else's.

        A folder that does not exist, or is empty, is claimed with no previous
        run. One that holds anything and no readable manifest is refused.
        """
        if root.is_symlink() or (root.exists() and not root.is_dir()):
            raise FolderRefused(f"{root} exists and is not a folder; name a new or empty folder")
        folder = cls(root=root, marker=marker, files=tuple(files), folders=tuple(folders))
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
            files_recorded = recorded["files"]
            if recorded.get("schema") != MANIFEST_SCHEMA or not isinstance(files_recorded, dict):
                raise ValueError("not a manifest")
            for key, value in files_recorded.items():
                if not folder.writes(key) or not isinstance(value, str):
                    raise ValueError(f"it records {key!r}, which is not a file this stage writes")
            folder.previous = dict(files_recorded)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise FolderRefused(
                f"{manifest} is not a manifest this stage can read ({exc}); move the folder away"
            ) from exc
        return folder

    def writes(self, relative: str) -> bool:
        """Whether `relative` is a plain relative path to a file this stage writes."""
        if not isinstance(relative, str) or "\\" in relative or not relative:
            return False
        path = PurePosixPath(relative)
        if path.is_absolute() or str(path) != relative:
            return False
        parts = path.parts
        if any(part in (".", "..") for part in parts):
            return False
        if len(parts) == 1:
            return parts[0] in self.files
        return len(parts) == 2 and parts[0] in self.folders

    def parents_real(self, relative: str) -> bool:
        """Whether every folder between `root` and `relative` is a real folder, not a link."""
        current = self.root
        for part in PurePosixPath(relative).parts[:-1]:
            current = current / part
            if not _real_folder(current):
                return False
        return True

    def owned(self, relative: str) -> bool:
        """Whether `relative` is a regular file, reached through real folders, with the bytes
        this run moved there, or else the ones the previous run recorded.

        This run's own moves count, so a failure handler can replace the report
        this run installed before the failure."""
        path = self.root / relative
        expected = self.moved.get(relative, self.previous.get(relative))
        return (
            expected is not None
            and self.parents_real(relative)
            and _regular(path)
            and sha256_of(path) == expected
        )

    def refuse_foreign(self, targets: Iterable[str]) -> None:
        """Refuse when any path among `targets` is below a link, or exists and is not this
        stage's own file."""
        foreign = []
        for relative in sorted(set(targets)):
            path = self.root / relative
            parent = path.parent
            if parent != self.root and (parent.exists() or parent.is_symlink()):
                if not self.parents_real(relative):
                    foreign.append(f"{relative} (below a link or a file, not a folder)")
                    continue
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
                    if relative not in self.previous and relative not in self.moved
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
        when one of them is someone else's; each staged file's digest is taken
        before the first move; and the folders above each target are checked
        again right before it is moved.
        """
        order = list(relatives)
        self.refuse_foreign(order)
        if self.staging is None:
            raise RuntimeError("install() before stage(): there is nothing staged to move")
        staging = self.staging
        digests = {relative: sha256_of(staging / relative) for relative in order}
        installed: list[str] = []
        for relative in order:
            target = self.root / relative
            try:
                if target.parent != self.root and not target.parent.exists():
                    target.parent.mkdir()
                if not self.parents_real(relative):
                    raise OSError(f"{target.parent} is not a real folder any more")
                os.replace(staging / relative, target)
            except OSError as exc:
                missing = order[len(installed) :]
                raise InstallError(
                    f"moving {relative} into {self.root} failed ({exc}); installed "
                    f"{', '.join(installed) or 'nothing'}, not {', '.join(missing)}",
                    installed,
                    missing,
                ) from exc
            installed.append(relative)
            self.moved[relative] = digests[relative]
            self.removed.discard(relative)
        return installed

    def remove_owned(self, relatives: Iterable[str]) -> tuple[list[str], list[str]]:
        """Remove each path that is still this stage's own; returns (removed, left)."""
        removed, left = [], []
        for relative in sorted(set(relatives)):
            if self.owned(relative):
                (self.root / relative).unlink()
                removed.append(relative)
                self.removed.add(relative)
            elif (self.root / relative).exists() or (self.root / relative).is_symlink():
                left.append(relative)
        return removed, left

    def actual(self) -> dict[str, str]:
        """What is this stage's on disk now: the previous run's files still unchanged and
        not removed, and what this run moved into place."""
        files = {
            rel: sha
            for rel, sha in self.previous.items()
            if rel not in self.moved and self.owned(rel)
        }
        files.update(self.moved)
        return files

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

    def discard_staging(self) -> None:
        """Remove the staging folder this run created, and nothing else."""
        if self.staging is not None and _real_folder(self.staging):
            shutil.rmtree(self.staging)
        self.staging = None
