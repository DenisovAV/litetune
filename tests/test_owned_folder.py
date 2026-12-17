"""`owned_folder.OwnedFolder`: a path is a stage's own by its recorded digest, not its name."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from litetune.owned_folder import (
    MANIFEST_SCHEMA,
    FolderRefused,
    InstallError,
    OwnedFolder,
    sha256_of,
)

MARKER = ".test-run"
FILES = ("a.txt", "same.txt", "changed.txt", "linked.txt", "absent.txt")


def _owned(root: Path, files: dict[str, bytes]) -> OwnedFolder:
    root.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)
    (root / MARKER).write_text(
        json.dumps({"schema": MANIFEST_SCHEMA, "files": {n: sha256_of(root / n) for n in files}}),
        encoding="utf-8",
    )
    return OwnedFolder.claim(root, MARKER, files=FILES, folders=("pics",))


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

    assert set(folder.actual()) == {"same.txt"}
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


@pytest.mark.parametrize(
    "key",
    [
        "../outside.txt",
        "/tmp/outside.txt",
        "./a.txt",
        "pics/../a.txt",
        "notes.txt",
        "pics/deeper/x.png",
        "pics/..",
        "../pics/x.png",
        "a.txt/",
    ],
)
def test_a_manifest_key_that_is_not_a_file_the_stage_writes_is_refused(tmp_path, key):
    """Codex pass 3: a key pointing outside the folder made its file removable."""
    root = tmp_path / "out"
    root.mkdir()
    (tmp_path / "outside.txt").write_bytes(b"keep")
    (root / MARKER).write_text(
        json.dumps(
            {"schema": MANIFEST_SCHEMA, "files": {key: sha256_of(tmp_path / "outside.txt")}}
        ),
        encoding="utf-8",
    )

    with pytest.raises(FolderRefused, match="not a file this stage writes"):
        OwnedFolder.claim(root, MARKER, files=FILES, folders=("pics",))
    assert (tmp_path / "outside.txt").read_bytes() == b"keep"


def test_a_file_below_a_linked_folder_is_not_owned_and_not_removed(tmp_path):
    """Codex pass 3: a parent link made a file outside the folder look recorded."""
    folder = _owned(tmp_path / "out", {"pics/x.png": b"p"})
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "x.png").write_bytes(b"p")
    (folder.root / "pics" / "x.png").unlink()
    (folder.root / "pics").rmdir()
    (folder.root / "pics").symlink_to(elsewhere)

    assert not folder.owned("pics/x.png")
    assert folder.remove_owned(["pics/x.png"]) == ([], ["pics/x.png"])
    assert (elsewhere / "x.png").read_bytes() == b"p"
    with pytest.raises(FolderRefused, match="below a link"):
        folder.refuse_foreign(["pics/y.png"])


def test_a_parent_turned_into_a_link_just_before_the_move_stops_it(tmp_path, monkeypatch):
    folder = _owned(tmp_path / "out", {})
    staging = folder.stage()
    (staging / "pics").mkdir()
    (staging / "pics" / "y.png").write_bytes(b"new")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (folder.root / "pics").symlink_to(elsewhere)
    # As if the link appeared after the up-front check.
    monkeypatch.setattr(OwnedFolder, "refuse_foreign", lambda self, targets: None)

    with pytest.raises(InstallError, match="not a real folder"):
        folder.install(["pics/y.png"])
    assert not (elsewhere / "y.png").exists()


def test_a_file_this_run_moved_is_its_own_to_replace(tmp_path):
    folder = _owned(tmp_path / "out", {})
    staging = folder.stage()
    (staging / "a.txt").write_bytes(b"first")
    folder.install(["a.txt"])
    (staging / "a.txt").write_bytes(b"second")

    assert folder.owned("a.txt")
    folder.install(["a.txt"])
    assert (folder.root / "a.txt").read_bytes() == b"second"
