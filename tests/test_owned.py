"""`owned`: what a stage owns in its output folder, by its record, and how it writes there.

One rule for `prepare`, `tune`, `convert litertlm` and `bundle`: a path is a stage's own
when its record lists it, it is a regular file reached through real folders, and its
bytes are the recorded or pending ones.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from litetune import owned
from litetune.owned import (
    OWNED,
    SCHEMA,
    InstallError,
    NotOurs,
    OwnedFolder,
    OwnedRecord,
    RecordRefused,
    rename_owned,
    sha256_of,
    write_owned_file,
)

# -- the record --------------------------------------------------------------


def _write_record(root: Path, marker: str, body: dict) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / marker).write_text(json.dumps(body), encoding="utf-8")


def test_a_recorded_file_reached_through_a_link_is_not_owned(tmp_path):
    real = tmp_path / "elsewhere"
    real.mkdir()
    (real / "f").write_bytes(b"bytes")
    root = tmp_path / "out"
    root.mkdir()
    (root / "sub").symlink_to(real, target_is_directory=True)
    record = OwnedRecord(root, ".record")
    record.settle({"sub/f": hashlib.sha256(b"bytes").hexdigest()}, replace_all=True)

    assert not record.owns("sub/f")
    (root / "sub").unlink()
    (root / "sub").mkdir()
    (root / "sub" / "f").write_bytes(b"bytes")
    assert record.owns("sub/f")


def test_a_pending_digest_is_owned_until_settled(tmp_path):
    root = tmp_path / "out"
    root.mkdir()
    (root / "f").write_bytes(b"new")
    record = OwnedRecord(root, ".record")
    record.settle({"f": hashlib.sha256(b"old").hexdigest()}, replace_all=True)
    assert not record.owns("f")

    record.expect({"f": hashlib.sha256(b"new").hexdigest()})

    assert OwnedRecord.read(root, ".record").owns("f")
    record.settle({"f": hashlib.sha256(b"new").hexdigest()}, replace_all=True)
    assert "pending" not in json.loads((root / ".record").read_text(encoding="utf-8"))


def test_a_file_not_listed_is_not_owned_whatever_its_bytes(tmp_path):
    root = tmp_path / "out"
    root.mkdir()
    (root / "f").write_bytes(b"x")
    record = OwnedRecord(root, ".record")
    record.settle({"g": sha256_of(root / "f")}, replace_all=True)

    assert not record.owns("f")
    assert not record.owns("f", {"g": sha256_of(root / "f")})
    assert record.owns("f", {"f": sha256_of(root / "f")})


def test_a_link_to_the_recorded_bytes_and_a_folder_are_not_owned(tmp_path):
    root = tmp_path / "out"
    root.mkdir()
    (tmp_path / "elsewhere").write_bytes(b"x")
    (root / "link").symlink_to(tmp_path / "elsewhere")
    (root / "dir").mkdir()
    record = OwnedRecord(root, ".record")
    record.settle({"link": sha256_of(tmp_path / "elsewhere"), "dir": "0" * 64}, replace_all=True)

    assert not record.owns("link")
    assert not record.owns("dir")


def test_the_record_is_written_in_one_format(tmp_path):
    root = tmp_path / "out"
    root.mkdir()
    record = OwnedRecord(root, ".record")
    record.run_id = "r"
    record.written_by = "litetune tune"
    record.dirs = ["model"]
    record.expect({"model/a": "1" * 64})

    body = json.loads((root / ".record").read_text(encoding="utf-8"))
    assert body == {
        "schema": SCHEMA,
        "run_id": "r",
        "written_by": "litetune tune",
        "dirs": ["model"],
        "files": {},
        "pending": {"model/a": "1" * 64},
    }
    again = OwnedRecord.read(root, ".record")
    assert (again.run_id, again.written_by, again.dirs) == ("r", "litetune tune", ["model"])
    assert again.pending == {"model/a": "1" * 64}
    assert sorted(p.name for p in root.iterdir()) == [".record"], "no temporary file is left"


def test_no_record_reads_as_an_empty_one(tmp_path):
    record = OwnedRecord.read(tmp_path, ".record")

    assert (record.files, record.pending, record.dirs, record.run_id) == ({}, {}, [], None)


@pytest.mark.parametrize(
    "body",
    [
        "not json",
        json.dumps([]),
        json.dumps({"files": {}}),
        json.dumps({"schema": "litetune.owned-folder/2", "files": {}}),
        json.dumps({"schema": SCHEMA}),
        json.dumps({"schema": SCHEMA, "files": []}),
        json.dumps({"schema": SCHEMA, "files": {}, "pending": []}),
        json.dumps({"schema": SCHEMA, "files": {}, "dirs": {}}),
        json.dumps({"schema": SCHEMA, "files": {}, "run_id": 3}),
        json.dumps({"schema": SCHEMA, "files": {"a": 1}}),
        json.dumps({"schema": SCHEMA, "files": {}, "pending": {"a": None}}),
    ],
)
def test_a_record_that_is_not_this_schema_is_refused(tmp_path, body):
    (tmp_path / ".record").write_text(body, encoding="utf-8")

    with pytest.raises(RecordRefused):
        OwnedRecord.read(tmp_path, ".record")


def test_a_record_that_is_a_link_or_a_folder_is_refused(tmp_path):
    real = tmp_path / "real"
    real.write_text(json.dumps({"schema": SCHEMA, "files": {}}), encoding="utf-8")
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / ".record").symlink_to(real)
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / ".record").mkdir()

    for root in (tmp_path / "a", tmp_path / "b"):
        with pytest.raises(RecordRefused, match="not a regular file"):
            OwnedRecord.read(root, ".record")


@pytest.mark.parametrize(
    "key",
    [
        "",
        "../outside.txt",
        "/tmp/outside.txt",
        "./a.txt",
        "pics/../a.txt",
        "pics/..",
        "a.txt/",
        "a//b",
        "a\\b",
        ".record",
        ".record/x",
    ],
)
@pytest.mark.parametrize("where", ["files", "pending", "dirs"])
def test_a_key_that_is_not_a_plain_path_inside_the_folder_is_refused(tmp_path, key, where):
    body: dict = {"schema": SCHEMA, "files": {}}
    body[where] = [key] if where == "dirs" else {key: "0" * 64}
    _write_record(tmp_path, ".record", body)

    with pytest.raises(RecordRefused, match="not a file this stage writes"):
        OwnedRecord.read(tmp_path, ".record")


def test_a_key_the_stage_does_not_write_is_refused(tmp_path):
    _write_record(tmp_path, ".record", {"schema": SCHEMA, "files": {"other.txt": "0" * 64}})

    with pytest.raises(RecordRefused, match="not a file this stage writes"):
        OwnedRecord.read(tmp_path, ".record", accepts=lambda key: key == "mine.txt")
    assert OwnedRecord.read(tmp_path, ".record").files == {"other.txt": "0" * 64}


def test_a_key_is_refused_before_it_is_recorded(tmp_path):
    record = OwnedRecord(tmp_path, ".record", accepts=lambda key: key == "mine.txt")

    for bad in ("../x", "other.txt"):
        with pytest.raises(ValueError, match="cannot record"):
            record.expect({bad: "0" * 64})
        with pytest.raises(ValueError, match="cannot record"):
            record.settle({bad: "0" * 64}, replace_all=True)
    assert not (tmp_path / ".record").exists()


# -- one destination ---------------------------------------------------------


def test_a_file_is_written_only_where_nothing_is_or_its_owner_says_ours(tmp_path):
    path = tmp_path / "f.json"
    write_owned_file(path, "first\n", lambda _p: False)
    assert path.read_bytes() == b"first\n"

    with pytest.raises(NotOurs, match="not one litetune wrote"):
        write_owned_file(path, "second", lambda _p: False)
    assert path.read_bytes() == b"first\n"
    write_owned_file(path, "second", lambda held: held.read_bytes() == b"first\n")
    assert path.read_bytes() == b"second"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["f.json"]


def test_a_link_or_a_folder_at_the_destination_is_never_written_or_renamed_over(tmp_path):
    (tmp_path / "theirs").write_bytes(b"theirs")
    (tmp_path / "link").symlink_to(tmp_path / "theirs")
    (tmp_path / "dir").mkdir()
    source = tmp_path / "source"
    source.write_bytes(b"ours")

    for name in ("link", "dir"):
        with pytest.raises(NotOurs):
            write_owned_file(tmp_path / name, "ours", lambda _p: True)
        with pytest.raises(NotOurs):
            rename_owned(source, tmp_path / name, lambda _p: True)
    assert (tmp_path / "theirs").read_bytes() == b"theirs"
    assert source.read_bytes() == b"ours"


def test_a_rename_replaces_only_what_its_owner_says_is_ours(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"new")
    target = tmp_path / "target"
    target.write_bytes(b"old")

    with pytest.raises(NotOurs):
        rename_owned(source, target, lambda held: held.read_bytes() == b"other")
    assert target.read_bytes() == b"old"
    rename_owned(source, target, lambda held: held.read_bytes() == b"old")
    assert target.read_bytes() == b"new" and not source.exists()


# -- a folder installed from staging (`prepare`) -----------------------------

MARKER = ".test-run"
FILES = ("a.txt", "same.txt", "changed.txt", "linked.txt", "absent.txt")


def _owned(root: Path, files: dict[str, bytes]) -> OwnedFolder:
    root.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)
    (root / MARKER).write_text(
        json.dumps({"schema": SCHEMA, "files": {n: sha256_of(root / n) for n in files}}),
        encoding="utf-8",
    )
    return OwnedFolder.claim(root, MARKER, files=FILES, folders=("pics",))


def test_a_symlinked_folder_is_claimed_as_the_folder_it_points_at(tmp_path):
    """Owner, 2026-12-17: the output root may be a link; it is resolved once."""
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "link").symlink_to(real)

    assert OwnedFolder.claim(tmp_path / "link", MARKER).root == real.resolve()


def test_output_root_resolves_only_a_link(tmp_path):
    from litetune.owned import output_root

    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "link").symlink_to(real)
    assert output_root(tmp_path / "link") == real.resolve()
    assert output_root(real) == real
    assert output_root(tmp_path / "absent") == tmp_path / "absent"


def test_a_folder_holding_anything_and_no_record_is_refused(tmp_path):
    (tmp_path / "notes.txt").write_text("mine", encoding="utf-8")

    with pytest.raises(RecordRefused, match="no record of an earlier run"):
        OwnedFolder.claim(tmp_path, MARKER, files=FILES)
    assert OwnedFolder.claim(tmp_path / "new", MARKER, files=FILES).previous == {}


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


def test_an_unreadable_record_is_refused(tmp_path):
    root = tmp_path / "out"
    root.mkdir()
    (root / MARKER).write_text("not json", encoding="utf-8")

    with pytest.raises(RecordRefused, match="cannot be read as a record"):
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
def test_a_record_key_that_is_not_a_file_the_stage_writes_is_refused(tmp_path, key):
    """Codex pass 3: a key pointing outside the folder made its file removable."""
    root = tmp_path / "out"
    root.mkdir()
    (tmp_path / "outside.txt").write_bytes(b"keep")
    (root / MARKER).write_text(
        json.dumps({"schema": SCHEMA, "files": {key: sha256_of(tmp_path / "outside.txt")}}),
        encoding="utf-8",
    )

    with pytest.raises(RecordRefused, match="not a file this stage writes"):
        OwnedFolder.claim(root, MARKER, files=FILES, folders=("pics",))
    assert (tmp_path / "outside.txt").read_bytes() == b"keep"


def test_a_folder_below_another_is_written_into_when_it_is_named(tmp_path):
    """`prepare` writes a video's frames into `video/frames`, below its manifests."""
    root = tmp_path / "out"
    (root / "pics" / "deeper").mkdir(parents=True)
    (root / "pics" / "deeper" / "x.png").write_bytes(b"p")
    (root / MARKER).write_text(
        json.dumps(
            {
                "schema": SCHEMA,
                "files": {"pics/deeper/x.png": sha256_of(root / "pics/deeper/x.png")},
            }
        ),
        encoding="utf-8",
    )

    folder = OwnedFolder.claim(root, MARKER, files=FILES, folders=("pics", "pics/deeper"))
    assert folder.owned("pics/deeper/x.png")
    with pytest.raises(RecordRefused, match="not a file this stage writes"):
        OwnedFolder.claim(root, MARKER, files=FILES, folders=("pics/deeper/x",))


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
    with pytest.raises(NotOurs, match="below a link"):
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

    with pytest.raises(InstallError, match="symlink"):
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


def test_a_file_this_run_moved_and_changed_since_is_not_its_own(tmp_path):
    folder = _owned(tmp_path / "out", {"a.txt": b"old"})
    staging = folder.stage()
    (staging / "a.txt").write_bytes(b"new")
    folder.install(["a.txt"])
    (folder.root / "a.txt").write_bytes(b"old")

    assert not folder.owned("a.txt"), "the previous run's digest no longer counts once moved"


def test_an_install_stopped_part_way_leaves_files_the_next_run_owns(tmp_path, monkeypatch):
    """Each digest is recorded as pending before its file moves, so a run stopped
    between the move and the record can run again in place."""
    folder = _owned(tmp_path / "out", {"a.txt": b"old"})
    staging = folder.stage()
    (staging / "a.txt").write_bytes(b"new")
    (staging / "same.txt").write_bytes(b"s")
    real = owned.os.replace

    def stop_after_the_first(source, target):
        if Path(target).name == "same.txt":
            raise KeyboardInterrupt
        real(source, target)

    monkeypatch.setattr(owned.os, "replace", stop_after_the_first)
    with pytest.raises(KeyboardInterrupt):
        folder.install(["a.txt", "same.txt"])
    monkeypatch.setattr(owned.os, "replace", real)

    again = OwnedFolder.claim(folder.root, MARKER, files=FILES, folders=("pics",))
    assert (folder.root / "a.txt").read_bytes() == b"new"
    assert again.owned("a.txt")
    again.refuse_foreign(["a.txt", "same.txt"])


def test_the_previous_run_is_what_was_recorded_when_claimed(tmp_path):
    folder = _owned(tmp_path / "out", {"a.txt": b"old"})
    staging = folder.stage()
    (staging / "same.txt").write_bytes(b"s")
    folder.install(["same.txt"])

    assert set(folder.previous) == {"a.txt"}
    folder.record_files(folder.actual())
    body = json.loads((folder.root / MARKER).read_text(encoding="utf-8"))
    assert body == {
        "schema": SCHEMA,
        "files": {
            "a.txt": sha256_of(folder.root / "a.txt"),
            "same.txt": sha256_of(folder.root / "same.txt"),
        },
    }
    folder.discard_staging()
    assert sorted(p.name for p in folder.root.iterdir()) == [MARKER, "a.txt", "same.txt"]


# -- `tune`'s claim and record -----------------------------------------------


def test_a_tune_record_is_the_one_format_with_bare_digests(tmp_path):
    out = tmp_path / "tuned"
    (out / "model").mkdir(parents=True)
    (out / "model" / "a.bin").write_bytes(b"a")
    owned.write_marker(out, "r")
    owned.record_outputs(out, ("model",), run_id="r")

    body = json.loads((out / owned.MARKER).read_text(encoding="utf-8"))
    assert body == {
        "schema": SCHEMA,
        "run_id": "r",
        "written_by": "litetune tune",
        "dirs": ["model"],
        "files": {"model/a.bin": hashlib.sha256(b"a").hexdigest()},
    }
    assert owned.claim(out, ("model",)) == ("r", None)


def test_a_tune_marker_without_the_schema_is_refused(tmp_path):
    out = tmp_path / "tuned"
    out.mkdir()
    (out / owned.MARKER).write_text(json.dumps({"run_id": "r", "files": {}}), encoding="utf-8")

    run_id, why = owned.claim(out, ("model",))

    assert run_id is None and "could not be read" in str(why)


def test_a_tune_marker_naming_no_run_is_refused(tmp_path):
    out = tmp_path / "tuned"
    out.mkdir()
    (out / owned.MARKER).write_text(json.dumps({"schema": SCHEMA, "files": {}}), encoding="utf-8")

    assert owned.claim(out, ("model",)) == (
        None,
        f"{out / owned.MARKER} names no run id; litetune did not write it",
    )


def test_an_unrecorded_or_changed_entry_refuses_the_claim(tmp_path):
    out = tmp_path / "tuned"
    (out / "model").mkdir(parents=True)
    (out / "model" / "a.bin").write_bytes(b"a")
    owned.write_marker(out, "r")
    owned.record_outputs(out, ("model",), run_id="r")

    (out / "model" / "a.bin").write_bytes(b"changed")
    assert owned.unrecorded(out, ("model",)) == [out / "model" / "a.bin"]
    (out / "model" / "a.bin").write_bytes(b"a")
    (out / "model" / "sub").mkdir()
    assert owned.unrecorded(out, ("model",)) == [out / "model" / "sub"]
    run_id, why = owned.claim(out, ("model",))
    assert run_id is None and "is not what an earlier tune wrote there" in str(why)


# -- the primitives the training scripts carry --------------------------------


def test_a_write_or_removal_never_goes_through_a_link(tmp_path):
    owned = OWNED
    root = tmp_path / "out"
    root.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "f.txt").write_text("theirs", encoding="utf-8")
    (root / "linkdir").symlink_to(elsewhere, target_is_directory=True)
    (root / "link.txt").symlink_to(elsewhere / "f.txt")

    for path in (root / "linkdir" / "f.txt", root / "linkdir" / "new.txt", root / "link.txt"):
        with pytest.raises(owned["OwnedPathError"], match="is a symlink"):
            owned["write_owned"](root, path, b"ours")
        with pytest.raises(owned["OwnedPathError"], match="is a symlink"):
            owned["unlink_owned"](root, path)
    with pytest.raises(owned["OwnedPathError"], match="is a symlink"):
        owned["make_owned_dir"](root, root / "linkdir" / "sub")
    assert sorted(p.name for p in elsewhere.iterdir()) == ["f.txt"]
    assert (elsewhere / "f.txt").read_text(encoding="utf-8") == "theirs"


def test_a_write_replaces_a_file_and_refuses_a_directory(tmp_path):
    owned = OWNED
    root = tmp_path / "out"
    (root / "d").mkdir(parents=True)
    (root / "f.txt").write_text("old", encoding="utf-8")

    owned["write_owned"](root, root / "f.txt", b"new")
    assert (root / "f.txt").read_text(encoding="utf-8") == "new"
    with pytest.raises(owned["OwnedPathError"], match="not a file"):
        owned["write_owned"](root, root / "d", b"x")
    with pytest.raises(owned["OwnedPathError"], match="not a file"):
        owned["unlink_owned"](root, root / "d")
    assert (root / "d").is_dir()
    assert sorted(p.name for p in root.iterdir()) == ["d", "f.txt"]


def test_a_model_is_not_saved_into_a_directory_holding_a_link(tmp_path):
    owned = OWNED
    root = tmp_path / "out"
    (root / "model").mkdir(parents=True)
    (root / "model" / "config.json").symlink_to(tmp_path / "anywhere.json")

    with pytest.raises(owned["OwnedPathError"], match="is a symlink"):
        owned["save_dir"](root, root / "model")


def _snapshot(path: Path, run_id, files=None) -> Path:
    path.mkdir(parents=True)
    for name in files or ("weights.pt", "optimiser.pt", "rng.pt", "state.json"):
        (path / name).write_bytes(b"x")
    if files is None or "manifest.json" in files:
        (path / "manifest.json").write_text(
            json.dumps({"spec": {"run_id": run_id}}), encoding="utf-8"
        )
    return path


def test_only_a_complete_snapshot_of_this_run_is_its_own(tmp_path):
    owned = OWNED
    root = tmp_path / "checkpoint"
    mine = _snapshot(root / "step-00000001", "me")
    theirs = _snapshot(root / "step-00000002", "them")
    empty = root / "step-00000003"
    empty.mkdir()
    partial = _snapshot(root / "step-00000004", "me", files=("weights.pt", "manifest.json"))
    (root / "LATEST").write_text("not a step", encoding="utf-8")

    assert owned["own_snapshot"](mine, "me")
    for other in (theirs, empty, partial):
        assert not owned["own_snapshot"](other, "me")
    left = owned["remove_own_checkpoints"](root, "me")

    assert not mine.exists()
    assert sorted(p.name for p in left) == [
        "LATEST",
        "step-00000002",
        "step-00000003",
        "step-00000004",
    ]
    assert all(p.exists() for p in left)


def test_a_parent_that_is_a_file_is_not_written_through(tmp_path):
    owned = OWNED
    root = tmp_path / "out"
    root.mkdir()
    (root / "model").write_text("a file, not a directory", encoding="utf-8")

    assert owned["link_below"](root, root / "model" / "config.json") == root / "model"
    with pytest.raises(owned["OwnedPathError"], match="not a directory on the way"):
        owned["write_owned"](root, root / "model" / "config.json", b"x")


def test_removing_what_the_record_lists_stops_at_a_file_changed_since(tmp_path):
    out = tmp_path / "tuned"
    (out / "model").mkdir(parents=True)
    (out / "model" / "a.bin").write_bytes(b"a")
    owned.write_marker(out, "r")
    owned.record_outputs(out, ("model",), run_id="r")
    (out / "model" / "a.bin").write_bytes(b"changed")

    with pytest.raises(owned.OwnedPathError, match="is not what"):
        owned.remove_recorded(out, ("model",), ("model",), run_id="r")
    assert (out / "model" / "a.bin").read_bytes() == b"changed"


# -- review round: the gaps the first round left -------------------------------


def test_a_name_that_is_not_a_plain_path_is_never_owned(tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "f").write_bytes(b"x")
    record = OwnedRecord(tmp_path / "out", ".record")

    assert not record.owns("../f", {"../f": sha256_of(tmp_path / "f")})


def test_settling_the_whole_set_drops_what_it_does_not_name(tmp_path):
    record = OwnedRecord(tmp_path, ".record")
    record.settle({"a": "1" * 64, "b": "2" * 64}, replace_all=True)

    record.settle({"c": "3" * 64}, replace_all=False)
    assert set(record.files) == {"a", "b", "c"}
    record.settle({"c": "3" * 64}, replace_all=True)
    assert OwnedRecord.read(tmp_path, ".record").files == {"c": "3" * 64}


def _stop_before(monkeypatch, name):
    real = owned.os.replace

    def replace(source, target):
        if Path(target).name == name:
            raise KeyboardInterrupt
        real(source, target)

    monkeypatch.setattr(owned.os, "replace", replace)
    return real


def test_two_stopped_installs_in_a_row_leave_the_first_ones_file_owned(tmp_path, monkeypatch):
    """A second `expect` replaced the first run's pending digest of a file it had moved in,
    and the third run refused that file as changed."""
    real = owned.os.replace
    folder = _owned(tmp_path / "out", {"a.txt": b"old"})
    (folder.stage() / "a.txt").write_bytes(b"first")
    (folder.stage() / "same.txt").write_bytes(b"s1")
    _stop_before(monkeypatch, "same.txt")
    with pytest.raises(KeyboardInterrupt):
        folder.install(["a.txt", "same.txt"])
    folder.discard_staging()

    second = OwnedFolder.claim(folder.root, MARKER, files=FILES, folders=("pics",))
    (second.stage() / "same.txt").write_bytes(b"s2")
    (second.stage() / "a.txt").write_bytes(b"second")
    _stop_before(monkeypatch, "same.txt")
    with pytest.raises(KeyboardInterrupt):
        second.install(["same.txt", "a.txt"])
    monkeypatch.setattr(owned.os, "replace", real)

    third = OwnedFolder.claim(folder.root, MARKER, files=FILES, folders=("pics",))
    assert (folder.root / "a.txt").read_bytes() == b"first"
    assert third.owned("a.txt")
    third.refuse_foreign(["a.txt", "same.txt"])
    assert "same.txt" not in third.previous, "pending, and never moved in"


def test_a_record_that_cannot_be_written_moves_nothing(tmp_path, monkeypatch):
    folder = _owned(tmp_path / "out", {})
    (folder.stage() / "a.txt").write_bytes(b"new")

    def refuse(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(OwnedRecord, "write", refuse)
    with pytest.raises(InstallError) as exc:
        folder.install(["a.txt"])
    assert (exc.value.installed, exc.value.missing) == ([], ["a.txt"])
    assert not (folder.root / "a.txt").exists()


def test_a_file_is_not_written_into_a_folder_that_is_not_there(tmp_path):
    with pytest.raises(FileNotFoundError):
        write_owned_file(tmp_path / "absent" / "f.json", "x", lambda _p: True)
    assert not (tmp_path / "absent").exists()


def test_an_unreadable_record_is_a_value_error_for_the_callers_that_catch_one(tmp_path):
    out = tmp_path / "tuned"
    out.mkdir()
    (out / owned.MARKER).write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError):
        owned.record_outputs(out, ("model",), run_id="r")


def test_a_bundle_member_is_not_moved_through_a_link_made_after_the_claim(tmp_path):
    from litetune import bundle

    out = tmp_path / "bundle"
    out.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (out / "model").symlink_to(elsewhere, target_is_directory=True)
    staged = tmp_path / "staged"
    staged.write_bytes(b"x")
    token = bundle._LEDGER.set((OwnedRecord(out, bundle.OWNED_MARKER), out))
    try:
        with pytest.raises(owned.OwnedPathError, match="symlink"):
            bundle._expect({out / "model" / "weights.bin": staged})
    finally:
        bundle._LEDGER.reset(token)
    assert not (out / bundle.OWNED_MARKER).exists()


# -- mutation round: what the first run of mutants showed untested -------------


def test_a_staging_folder_turned_into_a_link_is_not_removed_through(tmp_path):
    folder = _owned(tmp_path / "out", {})
    staging = folder.stage()
    staging.rmdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "keep.txt").write_text("keep", encoding="utf-8")
    staging.symlink_to(elsewhere, target_is_directory=True)

    folder.discard_staging()

    assert (elsewhere / "keep.txt").read_text(encoding="utf-8") == "keep"
    assert folder.staging is None


def test_a_tune_record_naming_what_tune_does_not_write_is_refused(tmp_path):
    out = tmp_path / "tuned"
    out.mkdir()
    (out / owned.MARKER).write_text(
        json.dumps({"schema": SCHEMA, "run_id": "r", "files": {"notes.txt": "0" * 64}}),
        encoding="utf-8",
    )

    with pytest.raises(RecordRefused, match="not a file this stage writes"):
        owned.read_record(out, ("model", "tune.json"))
    assert not owned.valid_key("notes.txt", ("model",))
    assert owned.valid_key("model/a.bin", ("model",))


def test_what_a_stopped_run_vouches_for_never_covers_a_link(tmp_path):
    out = tmp_path / "tuned"
    (out / "checkpoint").mkdir(parents=True)
    owned.write_marker(out, "r")
    (out / "checkpoint" / "link").symlink_to(tmp_path)

    left = owned.unrecorded(out, ("checkpoint",), also=lambda _path: True)

    assert left == [out / "checkpoint" / "link"]


def test_removing_a_recorded_folder_keeps_what_else_it_holds(tmp_path):
    out = tmp_path / "tuned"
    (out / "model").mkdir(parents=True)
    (out / "model" / "a.bin").write_bytes(b"a")
    owned.write_marker(out, "r")
    owned.record_outputs(out, ("model",), run_id="r")
    (out / "model" / "theirs.txt").write_text("theirs", encoding="utf-8")

    removed = owned.remove_recorded(out, ("model",), ("model",), run_id="r")

    assert removed == [out / "model" / "a.bin"]
    assert (out / "model" / "theirs.txt").read_text(encoding="utf-8") == "theirs"


def test_a_file_a_stopped_run_moved_in_is_the_earlier_runs_to_keep(tmp_path, monkeypatch):
    real = owned.os.replace
    folder = _owned(tmp_path / "out", {})
    (folder.stage() / "a.txt").write_bytes(b"moved")
    (folder.stage() / "same.txt").write_bytes(b"not moved")
    _stop_before(monkeypatch, "same.txt")
    with pytest.raises(KeyboardInterrupt):
        folder.install(["a.txt", "same.txt"])
    monkeypatch.setattr(owned.os, "replace", real)

    again = OwnedFolder.claim(folder.root, MARKER, files=FILES, folders=("pics",))

    assert set(again.previous) == {"a.txt"}
    assert again.actual() == {"a.txt": sha256_of(folder.root / "a.txt")}


def test_a_write_is_flushed_to_disk_before_it_is_renamed_into_place(tmp_path, monkeypatch):
    calls: list[tuple[str, object]] = []
    real_fsync, real_replace = owned.os.fsync, owned.os.replace

    def fsync(fd):
        # The file behind the descriptor: the temporary one, still at its own name.
        temporaries = [p for p in tmp_path.iterdir() if p.name.startswith(".litetune-")]
        calls.append(("fsync", owned.os.fstat(fd).st_ino == temporaries[0].stat().st_ino))
        real_fsync(fd)

    def replace(source, target):
        calls.append(("replace", Path(source).name))
        real_replace(source, target)

    monkeypatch.setattr(owned.os, "fsync", fsync)
    monkeypatch.setattr(owned.os, "replace", replace)
    OWNED["write_owned"](tmp_path, tmp_path / "f.txt", b"bytes")

    assert [kind for kind, _ in calls] == ["fsync", "replace"]
    assert calls[0][1] is True, "the temporary file is the one flushed"
    assert calls[1][1].startswith(".litetune-"), "the temporary file, not the destination"
    assert (tmp_path / "f.txt").read_bytes() == b"bytes"


def test_has_schema_owns_only_a_json_object_naming_that_schema(tmp_path):
    from litetune.owned import has_schema

    ours = has_schema("litetune.thing/1")
    cases = {
        "mine.json": ('{"schema": "litetune.thing/1", "x": 1}', True),
        "other.json": ('{"schema": "someone.else/1"}', False),
        "list.json": ('["litetune.thing/1"]', False),
        "notes.txt": ("notes", False),
    }
    for name, (text, expected) in cases.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
        assert ours(tmp_path / name) is expected, name
    assert ours(tmp_path / "absent.json") is False


def test_the_lora_bundle_marker_is_bundles():
    from litetune import bundle, lora_export

    assert lora_export.BUNDLE_MARKER == bundle.OWNED_MARKER
