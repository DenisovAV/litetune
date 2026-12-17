"""`owned_folder.OwnedFolder`: a path is a stage's own by its recorded digest, not its name."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from litetune.owned_folder import MANIFEST_SCHEMA, FolderRefused, OwnedFolder, sha256_of

MARKER = ".test-run"


def _owned(root: Path, files: dict[str, bytes]) -> OwnedFolder:
    root.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)
    (root / MARKER).write_text(
        json.dumps({"schema": MANIFEST_SCHEMA, "files": {n: sha256_of(root / n) for n in files}}),
        encoding="utf-8",
    )
    return OwnedFolder.claim(root, MARKER)


def test_a_symlinked_folder_is_refused(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "link").symlink_to(real)

    with pytest.raises(FolderRefused, match="is not a folder"):
        OwnedFolder.claim(tmp_path / "link", MARKER)


def test_a_symlink_to_the_recorded_bytes_is_not_owned(tmp_path):
    folder = _owned(tmp_path / "out", {"a.txt": b"x"})
    (tmp_path / "elsewhere.txt").write_bytes(b"x")
    (folder.root / "a.txt").unlink()
    (folder.root / "a.txt").symlink_to(tmp_path / "elsewhere.txt")

    assert not folder.owned("a.txt")


def test_only_unchanged_files_are_removed_or_kept_as_owned(tmp_path):
    folder = _owned(tmp_path / "out", {"same.txt": b"s", "changed.txt": b"c", "linked.txt": b"l"})
    (folder.root / "changed.txt").write_bytes(b"edited")
    (folder.root / "linked.txt").unlink()
    (folder.root / "linked.txt").symlink_to(folder.root / "same.txt")

    assert set(folder.current()) == {"same.txt"}
    removed, left = folder.remove_owned(["same.txt", "changed.txt", "linked.txt", "absent.txt"])

    assert removed == ["same.txt"]
    assert left == ["changed.txt", "linked.txt"]
    assert (folder.root / "changed.txt").read_bytes() == b"edited"


def test_an_unreadable_manifest_is_refused(tmp_path):
    root = tmp_path / "out"
    root.mkdir()
    (root / MARKER).write_text("not json", encoding="utf-8")

    with pytest.raises(FolderRefused, match="not a manifest"):
        OwnedFolder.claim(root, MARKER)
