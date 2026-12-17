"""The owned-folder record: what a stage may replace, and what a stopped run may run again over."""

from __future__ import annotations

import hashlib

from litetune.owned_write import OwnedRecord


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

    assert OwnedRecord(root, ".record").owns("f")
