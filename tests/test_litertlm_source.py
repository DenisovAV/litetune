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
    """`convert` points tokenizer_config.json's `vocab_file` at this machine's path
    (`export.vocab_file_repair`, in a copy); the copy verify reads may still name the training
    host's."""
    base = _checkpoint(tmp_path / "base", b"base weights")
    (base / "tokenizer.model").write_bytes(b"sentencepiece")
    # The training host's path, absent here: the file beside it is what the exporter reads.
    config = {"vocab_file": "/train/host/model/tokenizer.model", "model_max_length": 8}
    (base / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
    copy = _checkpoint(tmp_path / "copy", b"base weights")
    (copy / "tokenizer.model").write_bytes(b"sentencepiece")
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
    import os

    model, sha = _candidate(tmp_path, "org/base", record=False)

    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", broken)
    with pytest.raises(OSError):
        litertlm_source.write(model, sha, litertlm_source.describe("org/base"))
    assert sorted(p.name for p in model.parent.iterdir()) == [model.name]


def test_a_link_at_the_temporary_name_does_not_write_through(tmp_path):
    """Codex 2026-12-17: a fixed `.source.json.partial` was opened with truncation, through a
    link planted there."""
    model, sha = _candidate(tmp_path, "org/base", record=False)
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me", encoding="utf-8")
    (model.parent / ".source.json.partial").symlink_to(victim)

    litertlm_source.write(model, sha, litertlm_source.describe("org/base"))

    assert victim.read_text(encoding="utf-8") == "keep me"
    assert twin_check(model, sha, "org/base").relation is Relation.SAME


def test_a_link_at_the_record_is_refused_and_not_followed(tmp_path):
    model, sha = _candidate(tmp_path, "org/base", record=False)
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me", encoding="utf-8")
    (model.parent / litertlm_source.NAME).symlink_to(victim)

    with pytest.raises(litertlm_source.NotOurs, match="is a link"):
        litertlm_source.write(model, sha, litertlm_source.describe("org/base"))
    assert victim.read_text(encoding="utf-8") == "keep me"
    assert (model.parent / litertlm_source.NAME).is_symlink()


def test_a_link_to_a_record_of_this_very_file_is_refused_too(tmp_path):
    # Its target reads as ours; it is still not written through, nor replaced.
    model, sha = _candidate(tmp_path, "org/base")
    record = model.parent / litertlm_source.NAME
    kept = tmp_path / "kept.json"
    record.rename(kept)
    record.symlink_to(kept)

    with pytest.raises(litertlm_source.NotOurs, match="is a link"):
        litertlm_source.write(model, sha, litertlm_source.describe("org/other"))
    assert record.is_symlink()


def test_a_file_naming_this_sha_without_the_schema_is_not_ours(tmp_path):
    model, sha = _candidate(tmp_path, "org/base", record=False)
    existing = model.parent / litertlm_source.NAME
    existing.write_text(json.dumps({"sha256": sha, "mine": True}), encoding="utf-8")

    with pytest.raises(litertlm_source.NotOurs):
        litertlm_source.write(model, sha, litertlm_source.describe("org/base"))
    assert json.loads(existing.read_text(encoding="utf-8"))["mine"] is True


@pytest.mark.parametrize(
    "content",
    ['{"mine": true}', "not json", json.dumps({"schema": "litetune.litertlm.source/1"})],
)
def test_a_record_litetune_did_not_write_for_this_file_is_not_replaced(tmp_path, content):
    model, sha = _candidate(tmp_path, "org/base", record=False)
    existing = model.parent / litertlm_source.NAME
    existing.write_text(content, encoding="utf-8")

    with pytest.raises(litertlm_source.NotOurs):
        litertlm_source.write(model, sha, litertlm_source.describe("org/base"))
    assert existing.read_text(encoding="utf-8") == content


def test_its_own_record_for_this_file_is_replaced(tmp_path):
    model, sha = _candidate(tmp_path, "org/base")

    litertlm_source.write(model, sha, litertlm_source.describe("org/other"))

    assert twin_check(model, sha, "org/other").relation is Relation.SAME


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


def test_a_symlinked_candidate_reads_the_record_beside_the_file_it_points_at(tmp_path):
    """Codex 2026-12-17: the record was looked for beside the link, so a record naming another
    source read as absent and the cost was attributed."""
    model, sha = _candidate(tmp_path, "org/base")
    link = tmp_path / "elsewhere" / "candidate.litertlm"
    link.parent.mkdir()
    link.symlink_to(model)

    check = twin_check(link, sha, "org/tuned")
    assert check.relation is Relation.NOT_SHOWN
    assert twin_check(link, sha, "org/base").relation is Relation.SAME


@pytest.mark.parametrize("kind", ["dangling link", "folder"])
def test_a_record_that_is_there_and_cannot_be_read_is_not_absent(tmp_path, kind):
    model, sha = _candidate(tmp_path, "org/base", record=False)
    record = model.parent / litertlm_source.NAME
    if kind == "dangling link":
        record.symlink_to(tmp_path / "gone.json")
    else:
        record.mkdir()

    assert twin_check(model, sha, "org/base").relation is Relation.NOT_SHOWN


def _with_vocab(path: Path, vocab: Path, sentencepiece: bytes) -> Path:
    vocab.parent.mkdir(parents=True, exist_ok=True)
    vocab.write_bytes(sentencepiece)
    config = {"vocab_file": str(vocab), "model_max_length": 8}
    (path / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
    return path


def test_two_checkpoints_reading_different_external_vocabularies_are_not_one(tmp_path):
    """Codex 2026-12-17: `vocab_file` by name alone made two checkpoints whose exporters read
    different `tokenizer.model` files hash the same."""
    base = _with_vocab(
        _checkpoint(tmp_path / "base", b"w"), tmp_path / "a" / "tokenizer.model", b"sp one"
    )
    other = _with_vocab(
        _checkpoint(tmp_path / "other", b"w"), tmp_path / "b" / "tokenizer.model", b"sp two"
    )
    model, sha = _candidate(tmp_path, str(base))

    check = twin_check(model, sha, str(other))
    assert check.relation is Relation.NOT_SHOWN
    assert "tokenizer_config.json" in check.detail
    # A copy naming the same external file, which the exporter reads, is the same checkpoint.
    same = _checkpoint(tmp_path / "same", b"w")
    config = {"vocab_file": str(tmp_path / "a" / "tokenizer.model"), "model_max_length": 8}
    (same / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
    assert twin_check(model, sha, str(same)).relation is Relation.SAME


def test_a_vocabulary_that_cannot_be_read_establishes_nothing(tmp_path):
    base = _checkpoint(tmp_path / "base", b"w")
    config = {"vocab_file": str(tmp_path / "nowhere" / "tokenizer.model")}
    (base / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
    model, sha = _candidate(tmp_path, str(base))

    record = json.loads((model.parent / litertlm_source.NAME).read_text(encoding="utf-8"))
    assert record["source"]["checkpoint_sha256"] is None
    assert "vocab_file" in record["source"]["problem"]
    assert twin_check(model, sha, str(base)).relation is Relation.NOT_SHOWN


def test_re_converting_in_place_replaces_our_own_earlier_record(tmp_path):
    """Each build of the same checkpoint has a new sha256; the record convert wrote for the
    previous file at that name is ours, and is replaced, so the new file is attributed."""
    base = _checkpoint(tmp_path / "base", b"base weights")
    model, _ = _candidate(tmp_path, str(base))
    model.write_bytes(b"converted again, another sha")
    sha = hashlib.sha256(model.read_bytes()).hexdigest()

    litertlm_source.write(model, sha, litertlm_source.describe(str(base)))

    assert twin_check(model, sha, str(base)).relation is Relation.SAME
    result = _verify(tmp_path, model, str(base))
    assert result.status is Status.PASSED
    assert result.manifest["attribution"]["conversion_cost"]["available"] is True


def test_a_record_of_ours_for_another_artifact_name_is_kept(tmp_path):
    model, sha = _candidate(tmp_path, "org/base", record=False)
    existing = model.parent / litertlm_source.NAME
    other = {"schema": litertlm_source.SCHEMA, "artifact": "other.litertlm", "sha256": "0" * 64}
    existing.write_text(json.dumps(other), encoding="utf-8")

    with pytest.raises(litertlm_source.NotOurs):
        litertlm_source.write(model, sha, litertlm_source.describe("org/base"))
    assert json.loads(existing.read_text(encoding="utf-8")) == other


def test_a_file_naming_this_artifact_without_our_schema_is_kept(tmp_path):
    model, sha = _candidate(tmp_path, "org/base", record=False)
    existing = model.parent / litertlm_source.NAME
    theirs = {"schema": "someone.else/1", "artifact": model.name}
    existing.write_text(json.dumps(theirs), encoding="utf-8")

    with pytest.raises(litertlm_source.NotOurs):
        litertlm_source.write(model, sha, litertlm_source.describe("org/base"))
    assert json.loads(existing.read_text(encoding="utf-8")) == theirs


def _gemma3_text_checkpoint(path: Path) -> Path:
    """A local checkpoint with no litetune.json, whose config.json says only `gemma3_text`."""
    path.mkdir(parents=True)
    (path / "config.json").write_text('{"model_type": "gemma3_text"}', encoding="utf-8")
    (path / "model.safetensors").write_bytes(b"gemma weights")
    return path


def _rules_for(model: Path, reference: Path) -> str | None:
    from litetune.verify import _model_rules

    request = VerifyRequest(model=model, reference=str(reference), data=Path("held.jsonl"))
    _, rules = _model_rules(request)
    return rules.family if rules is not None else None


@pytest.mark.parametrize(
    "base_model, family",
    [
        ("google/gemma-3-270m-it", "gemma-3-text"),
        ("google/functiongemma-270m-it", "functiongemma"),
        (None, "gemma3-text-unidentified"),
    ],
)
def test_a_gemma3_text_reference_is_identified_by_the_base_model_convert_recorded(
    tmp_path, base_model, family
):
    """Audit 2: a local checkpoint convert --base-model accepted is not taken for an
    unknown family by verify on the .litertlm route."""
    reference = _gemma3_text_checkpoint(tmp_path / "ref")
    model, sha = _candidate(tmp_path, str(reference), record=False)
    litertlm_source.write(
        model, sha, litertlm_source.describe(str(reference)) | {"base_model": base_model}
    )

    assert _rules_for(model, reference) == family


def test_a_base_model_recorded_for_another_checkpoint_identifies_nothing(tmp_path):
    reference = _gemma3_text_checkpoint(tmp_path / "ref")
    other = _checkpoint(tmp_path / "other", b"other weights")
    model, sha = _candidate(tmp_path, str(other), record=False)
    litertlm_source.write(
        model,
        sha,
        litertlm_source.describe(str(other)) | {"base_model": "google/gemma-3-270m-it"},
    )

    found, why = litertlm_source.recorded_base_model(model, str(reference))
    assert found is None and why
    assert _rules_for(model, reference) == "gemma3-text-unidentified"


def test_why_a_recorded_identity_cannot_be_used_is_said(tmp_path):
    from litetune.verify import _unidentified_reference

    reference = _gemma3_text_checkpoint(tmp_path / "ref")
    model, sha = _candidate(tmp_path, str(reference), record=False)
    litertlm_source.write(model, sha, litertlm_source.describe(str(reference)))
    request = VerifyRequest(model=model, reference=str(reference), data=Path("held.jsonl"))
    note = _unidentified_reference(request)
    assert note is not None and "records no --base-model" in note
    litertlm_source.write(
        model,
        sha,
        litertlm_source.describe(str(reference)) | {"base_model": "google/gemma-3-270m-it"},
    )
    assert _unidentified_reference(request) is None


def _bare_gemma(path: Path) -> Path:
    path.mkdir(parents=True)
    config = {"model_type": "gemma3_text", "hidden_size": 640, "num_hidden_layers": 18}
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (path / "model.safetensors").write_bytes(b"weights")
    return path


def test_a_recorded_base_model_of_a_family_the_config_cannot_be_identifies_nothing(tmp_path):
    """Codex on 40871bc: a gemma3_text checkpoint recorded with --base-model Qwen/Qwen3.5-0.8B
    took Qwen 3.5's rules and its 0.05 float-twin tolerance."""
    from litetune.verify import _unidentified_reference

    reference = _bare_gemma(tmp_path / "ref")
    model, sha = _candidate(tmp_path, str(reference), record=False)
    litertlm_source.write(
        model, sha, litertlm_source.describe(str(reference)) | {"base_model": "Qwen/Qwen3.5-0.8B"}
    )
    assert _rules_for(model, reference) == "gemma3-text-unidentified"
    request = VerifyRequest(model=model, reference=str(reference), data=Path("held.jsonl"))
    note = _unidentified_reference(request)
    assert note is not None and "cannot be this checkpoint" in note


def test_convert_refuses_a_base_model_the_checkpoint_config_cannot_be(tmp_path):
    """Audit 1 #8, open for convert litertlm until now: a bring-your-own checkpoint given
    another family's --base-model exported with that family's flags."""
    from litetune.export import ExportRequest

    reference = _bare_gemma(tmp_path / "ref")
    request = ExportRequest(
        model=str(reference),
        output_dir=tmp_path / "out",
        recipes=("none",),
        base_model="Qwen/Qwen3.5-0.8B",
    )
    assert request.identity_conflict is not None
    assert "not that model" in request.identity_conflict
    fine = ExportRequest(
        model=str(reference),
        output_dir=tmp_path / "out",
        recipes=("none",),
        base_model="google/gemma-3-270m-it",
    )
    assert fine.identity_conflict is None
