"""`source.json`: what a `.litertlm` was converted from, and the twin check verify makes with it.

Audit 2026-12-17 #4: a reference that was not the candidate's source was attributed as its
float twin, and the difference -- training and conversion together -- was called a conversion
cost, passed, exit 0.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from conftest import FakeBackend, correct_texts, labelled_rows

from litetune import litertlm_source
from litetune.litertlm_source import Relation, twin_check
from litetune.verify import BackendPair, ReferenceRole, Status, VerifyRequest, run_verify


def _checkpoint(path: Path, weights: bytes) -> Path:
    path.mkdir(parents=True)
    (path / "config.json").write_text("{}", encoding="utf-8")
    (path / "model.safetensors").write_bytes(weights)
    return path


def _candidate(tmp_path: Path, source: str, *, record: bool = True) -> tuple[Path, str]:
    model = tmp_path / "convert" / "none" / "model.litertlm"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"converted")
    sha = hashlib.sha256(b"converted").hexdigest()
    if record:
        litertlm_source.write(model, sha, litertlm_source.describe(source))
    return model, sha


def test_a_folder_source_is_the_same_checkpoint_by_its_files(tmp_path):
    base = _checkpoint(tmp_path / "base", b"base weights")
    model, sha = _candidate(tmp_path, str(base))

    assert twin_check(model, sha, str(base)).relation is Relation.SAME
    # Another path to the same files is the same checkpoint.
    copy = _checkpoint(tmp_path / "copy", b"base weights")
    assert twin_check(model, sha, str(copy)).relation is Relation.SAME


def test_a_tuned_folder_is_not_the_source_of_a_file_converted_from_the_base(tmp_path):
    base = _checkpoint(tmp_path / "base", b"base weights")
    tuned = _checkpoint(tmp_path / "tuned", b"tuned weights")
    model, sha = _candidate(tmp_path, str(base))

    check = twin_check(model, sha, str(tuned))
    assert check.relation is Relation.NOT_SHOWN
    assert "not shown to be one checkpoint" in check.detail
    assert "model.safetensors differ(s)" in check.detail


def test_a_vocab_file_path_rewritten_on_another_machine_is_the_same_checkpoint(tmp_path):
    """`convert` rewrites tokenizer_config.json's `vocab_file` to this machine's path
    (`export.repair_vocab_file`); the copy verify reads may still name the training host's."""
    base = _checkpoint(tmp_path / "base", b"base weights")
    config = {"vocab_file": "/train/host/model/tokenizer.model", "model_max_length": 8}
    (base / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
    copy = _checkpoint(tmp_path / "copy", b"base weights")
    moved = config | {"vocab_file": str(copy / "tokenizer.model")}
    (copy / "tokenizer_config.json").write_text(json.dumps(moved), encoding="utf-8")
    model, sha = _candidate(tmp_path, str(base))

    assert twin_check(model, sha, str(copy)).relation is Relation.SAME
    # Any other change to the file still counts.
    changed = moved | {"model_max_length": 9}
    (copy / "tokenizer_config.json").write_text(json.dumps(changed), encoding="utf-8")
    check = twin_check(model, sha, str(copy))
    assert check.relation is Relation.NOT_SHOWN
    assert "tokenizer_config.json differ(s)" in check.detail


def test_a_folder_changed_after_the_conversion_is_not_its_source(tmp_path):
    base = _checkpoint(tmp_path / "base", b"base weights")
    model, sha = _candidate(tmp_path, str(base))
    (base / "model.safetensors").write_bytes(b"trained again in place")

    assert twin_check(model, sha, str(base)).relation is Relation.NOT_SHOWN


def test_hub_ids_are_compared_by_name(tmp_path):
    model, sha = _candidate(tmp_path, "org/base")

    assert twin_check(model, sha, "org/base").relation is Relation.SAME
    other = twin_check(model, sha, "org/tuned")
    assert other.relation is Relation.NOT_SHOWN
    assert "converted from org/base, and the reference is org/tuned" in other.detail


def test_a_hub_source_and_a_folder_reference_are_not_shown_to_be_one(tmp_path):
    model, sha = _candidate(tmp_path, "org/base")
    tuned = _checkpoint(tmp_path / "tuned", b"tuned weights")

    check = twin_check(model, sha, str(tuned))
    assert check.relation is Relation.NOT_SHOWN
    assert "Pass --reference org/base" in check.detail


def test_a_folder_source_and_a_hub_reference_are_not_shown_to_be_one(tmp_path):
    base = _checkpoint(tmp_path / "base", b"base weights")
    model, sha = _candidate(tmp_path, str(base))

    check = twin_check(model, sha, "org/base")
    assert check.relation is Relation.NOT_SHOWN
    assert f"Pass --reference {base}" in check.detail


def test_a_file_with_no_record_is_unrecorded(tmp_path):
    model, sha = _candidate(tmp_path, "org/base", record=False)

    check = twin_check(model, sha, "org/anything")
    assert check.relation is Relation.UNRECORDED
    assert "has no source.json beside it" in check.detail


def test_a_record_of_another_file_shows_nothing_and_is_not_ignored(tmp_path):
    # A record that is there but describes another file is not "no record": the file beside it
    # was replaced after convert, and what it was converted from is unknown.
    model, _ = _candidate(tmp_path, "org/base")
    model.write_bytes(b"a later export over the same path")
    sha = hashlib.sha256(model.read_bytes()).hexdigest()

    check = twin_check(model, sha, "org/base")
    assert check.relation is Relation.NOT_SHOWN
    assert "describes another file" in check.detail


@pytest.mark.parametrize(
    "content",
    ["not json", json.dumps([1]), json.dumps({"schema": "other"}), json.dumps({"schema": None})],
)
def test_a_record_that_cannot_be_read_shows_nothing(tmp_path, content):
    model, sha = _candidate(tmp_path, "org/base", record=False)
    (model.parent / litertlm_source.NAME).write_text(content, encoding="utf-8")

    assert twin_check(model, sha, "org/base").relation is Relation.NOT_SHOWN


def test_the_record_is_written_whole_or_not_at_all(tmp_path, monkeypatch):
    model, sha = _candidate(tmp_path, "org/base", record=False)

    def broken(self, *args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(Path, "replace", broken)
    with pytest.raises(OSError):
        litertlm_source.write(model, sha, litertlm_source.describe("org/base"))
    assert sorted(p.name for p in model.parent.iterdir()) == [model.name]


def test_a_folder_that_could_not_be_digested_establishes_nothing(tmp_path):
    adapter = _checkpoint(tmp_path / "adapter", b"lora")
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    model, sha = _candidate(tmp_path, str(adapter))

    record = json.loads((model.parent / litertlm_source.NAME).read_text(encoding="utf-8"))
    assert record["source"]["checkpoint_sha256"] is None
    assert record["source"]["problem"]
    assert twin_check(model, sha, str(adapter)).relation is Relation.NOT_SHOWN


# -- through verify ----------------------------------------------------------------------------


def _verify(tmp_path: Path, model: Path, reference: str, **kwargs):
    rows = labelled_rows(16)
    data = tmp_path / "heldout.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    request = VerifyRequest(model=model, reference=reference, data=data, **kwargs)
    same = correct_texts(rows)
    backends = BackendPair(
        candidate=FakeBackend(texts=same), reference=FakeBackend(model=reference, texts=same)
    )
    return run_verify(request, backends=backends)


def test_verify_leaves_a_difference_against_another_checkpoint_unattributed(tmp_path):
    base = _checkpoint(tmp_path / "base", b"base weights")
    tuned = _checkpoint(tmp_path / "tuned", b"tuned weights")
    model, _ = _candidate(tmp_path, str(base))

    result = _verify(tmp_path, model, str(tuned))

    assert result.status is Status.UNMEASURED
    cost = result.manifest["attribution"]["conversion_cost"]
    assert cost["available"] is False
    assert "not a conversion cost" in cost["reason"]
    assert result.manifest["reference"]["twin"]["relation"] == "not_shown"


def test_verify_with_a_threshold_cannot_apply_it_against_another_checkpoint(tmp_path):
    base = _checkpoint(tmp_path / "base", b"base weights")
    tuned = _checkpoint(tmp_path / "tuned", b"tuned weights")
    model, _ = _candidate(tmp_path, str(base))

    result = _verify(tmp_path, model, str(tuned), max_conversion_cost=0.5)

    assert result.status is Status.FAILED_HARNESS
    assert Status.PASSED is not result.status


def test_verify_attributes_the_cost_against_the_source_it_records(tmp_path):
    base = _checkpoint(tmp_path / "base", b"base weights")
    model, _ = _candidate(tmp_path, str(base))

    result = _verify(tmp_path, model, str(base))

    assert result.status is Status.PASSED
    assert result.manifest["attribution"]["conversion_cost"]["available"] is True
    assert result.manifest["reference"]["twin"]["relation"] == "same"
    assert not any("not shown to be" in t for t in result.manifest["limitations"])


def test_verify_measures_a_file_with_no_record_and_says_the_relation_is_unchecked(tmp_path):
    model, _ = _candidate(tmp_path, "org/base", record=False)

    result = _verify(tmp_path, model, "org/reference")

    assert result.status is Status.PASSED
    assert result.manifest["attribution"]["conversion_cost"]["available"] is True
    assert result.manifest["reference"]["twin"]["relation"] == "unrecorded"
    assert any(
        t.startswith("the reference was not shown to be the candidate's source")
        for t in result.manifest["limitations"]
    )


def test_an_untuned_base_reference_is_not_twin_checked(tmp_path):
    base = _checkpoint(tmp_path / "base", b"base weights")
    model, _ = _candidate(tmp_path, str(base))

    result = _verify(tmp_path, model, "org/other", reference_role=ReferenceRole.UNTUNED_BASE)

    assert "twin" not in result.manifest["reference"]


def test_a_lora_file_run_is_not_twin_checked(tmp_path):
    """The base's record names what the base was converted from; with `--lora-file` the twin is
    the tuned checkpoint, which that record does not describe."""
    from litetune import verify
    from litetune.events import EventStream

    base = _checkpoint(tmp_path / "base", b"base weights")
    tuned = _checkpoint(tmp_path / "tuned", b"tuned weights")
    model, _ = _candidate(tmp_path, str(base))
    adapter = tmp_path / "task.lora.tflite"
    adapter.write_bytes(b"adapter")
    data = tmp_path / "heldout.jsonl"
    data.write_text(json.dumps(labelled_rows(1)[0]) + "\n", encoding="utf-8")
    request = VerifyRequest(model=model, reference=str(tuned), data=data, lora_file=adapter)
    run = verify._Run(request=request, events=EventStream(echo_json=False))

    assert verify._twin(run, request) is None
    assert "twin" not in run.manifest["reference"]
    without = VerifyRequest(model=model, reference=str(tuned), data=data)
    assert verify._twin(verify._Run(request=without, events=EventStream(echo_json=False)), without)
