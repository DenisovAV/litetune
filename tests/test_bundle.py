"""The deliverable: model + declarations + contract + report, and never less.

No network, no accelerator, no model load. The "model" here is a few bytes on
disk, because what is under test is what travels with it.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from litetune import envs
from litetune.bundle import (
    CONTRACT_NAME,
    DECLARATIONS_NAME,
    MANIFEST_NAME,
    MEASUREMENT_POINTS,
    REPORT_NAME,
    BundleError,
    BundleRequest,
    Contract,
    ContractError,
    MissingRenderingMode,
    build_bundle,
    versions_from,
)
from litetune.checks import Outcome
from litetune.declarations import canonical_text, read_declarations
from litetune.events import EventStream
from litetune.manifest import CacheOutcome, RunManifest, RunStatus, StageRecord
from litetune.prompt_mode import PromptMode
from litetune.storage import hash_file

REVISION = "0123456789abcdef0123456789abcdef01234567"


def a_contract(**overrides) -> Contract:
    params = {
        "prompt_mode": PromptMode.PRERENDERED,
        "established_against": {"litert-lm": "0.16.1", "transformers": "5.16.1"},
        "base_model": "google/functiongemma-270m-it",
        "base_model_revision": REVISION,
    }
    params.update(overrides)
    # A heterogeneous kwargs factory: the checker cannot narrow a `dict[str,
    # Collection[str]]` splat to seven differently-typed parameters, and
    # restructuring the helper to satisfy it would make every test that uses it
    # longer for no gain in what is actually verified.
    return Contract(**params)  # type: ignore[arg-type]


@pytest.fixture
def model_file(tmp_path) -> Path:
    path = tmp_path / "source" / "model.litertlm"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\0" * 4096)
    return path


@pytest.fixture
def declarations(tmp_path) -> Path:
    path = tmp_path / "source" / "tools.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            # The OpenAI function object the runtime requires: it refuses a tool
            # whose description has no `['function']['name']` before it renders
            # anything, and the reference chat template reads the same keys.
            [
                {
                    "type": "function",
                    "function": {
                        "name": "change_background_color",
                        "description": "Changes the app background colour",
                        "parameters": {
                            "type": "object",
                            "properties": {"color": {"type": "string"}},
                            "required": ["color"],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "open_app",
                        "description": "Opens an app by name",
                        "parameters": {
                            "type": "object",
                            "properties": {"app": {"type": "string"}},
                            "required": ["app"],
                        },
                    },
                },
            ]
        ),
        encoding="utf-8",
    )
    return path


@pytest.fixture
def request_for(tmp_path, model_file, declarations):
    def _build(**overrides) -> BundleRequest:
        params = {
            "output_dir": tmp_path / "bundle",
            "model": model_file,
            "declarations": declarations,
            "contract": a_contract(),
        }
        params.update(overrides)
        return BundleRequest(**params)

    return _build


def all_measurements() -> dict:
    return {name: {"exact_match": {"value": 0.87, "n": 640}} for name in MEASUREMENT_POINTS}


def check_named(result, name):
    return next(c for c in result.checks.checks if c.name == name)


# ---------------------------------------------------------------------------
# The rendering mode has no default
# ---------------------------------------------------------------------------


def test_a_contract_with_no_rendering_mode_is_an_error():
    # A runtime cannot infer which of the two conventions a model expects, and
    # the wrong one produces a fluent wrong answer rather than an error. So
    # there is nothing to default to.
    with pytest.raises(MissingRenderingMode):
        a_contract(prompt_mode=None)


def test_reading_a_contract_without_a_mode_is_an_error():
    with pytest.raises(MissingRenderingMode) as exc:
        Contract.read(
            {
                "established_against": {"litert-lm": "0.16.1"},
                "base_model": "m",
                "base_model_revision": REVISION,
            }
        )

    assert "prompt_mode" in str(exc.value)
    assert "runtime_rendered" in str(exc.value) and "prerendered" in str(exc.value)


def test_an_unrecognised_mode_is_an_error_not_a_fallback():
    with pytest.raises(MissingRenderingMode):
        Contract.read({"prompt_mode": "chatml", "established_against": {"x": "1"}})
    with pytest.raises(MissingRenderingMode):
        a_contract(prompt_mode="runtime_rendered")  # the string, not the enum


def test_a_mode_recorded_against_no_versions_is_an_error():
    # Which prompt a runtime renders is a property of that runtime's release, so
    # a mode established against nothing is a claim that resolves differently
    # over time -- the failure envs.StageEnv refuses unpinned requirements for.
    with pytest.raises(ContractError):
        a_contract(established_against={})


def test_a_contract_without_its_starting_weights_is_an_error():
    with pytest.raises(ContractError):
        a_contract(base_model_revision="")


def test_both_modes_round_trip_and_carry_their_meaning():
    for mode in PromptMode:
        contract = a_contract(prompt_mode=mode)
        record = contract.as_dict()
        assert record["prompt_mode"] == mode.value
        assert Contract.read(record).prompt_mode is mode
    assert (
        "--no-template"
        in a_contract(prompt_mode=PromptMode.PRERENDERED).as_dict()["prompt_mode_meaning"]
    )


def test_versions_from_reads_the_pins_a_mode_was_established_against():
    versions = versions_from(envs.RUNTIME, envs.TRAIN)

    assert versions["litert-lm"] == "0.21.0"
    assert versions["transformers"] == "5.27.1"


# ---------------------------------------------------------------------------
# A bundle is four things
# ---------------------------------------------------------------------------


def test_a_bundle_is_model_declarations_contract_and_report(request_for):
    result = build_bundle(request_for(status=RunStatus.PASSED, measurements=all_measurements()))

    root = result.request.output_dir
    assert (root / "model.litertlm").is_file()
    assert (root / DECLARATIONS_NAME).is_file()
    assert (root / CONTRACT_NAME).is_file()
    assert (root / REPORT_NAME).is_file()
    assert (root / MANIFEST_NAME).is_file()
    assert result.complete is True
    assert result.status is RunStatus.PASSED
    names = {m.name for m in result.members}
    assert {"model.litertlm", DECLARATIONS_NAME, CONTRACT_NAME, MANIFEST_NAME} <= names


def test_the_bundle_owns_its_copy_of_the_model(request_for, model_file):
    result = build_bundle(request_for())

    copied = result.request.output_dir / "model.litertlm"
    assert copied.is_file() and copied != model_file
    # Identified by content: a bundle pointing outside itself is a bundle whose
    # model can be swapped without the bundle changing.
    member = next(m for m in result.members if m.name == "model.litertlm")
    assert member.content_sha256 == hash_file(copied)


def test_a_checkpoint_directory_is_copied_wholesale(tmp_path, request_for):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"\0" * 64)
    (checkpoint / "config.json").write_text("{}", encoding="utf-8")

    result = build_bundle(request_for(model=checkpoint))

    assert (result.request.output_dir / "model" / "model.safetensors").is_file()
    assert {"model/model.safetensors", "model/config.json"} <= {m.name for m in result.members}


def test_the_contract_travels_in_the_bundle(request_for):
    result = build_bundle(request_for())

    recorded = json.loads((result.request.output_dir / CONTRACT_NAME).read_text(encoding="utf-8"))
    assert Contract.read(recorded).prompt_mode is PromptMode.PRERENDERED
    assert recorded["established_against"]["litert-lm"] == "0.16.1"


def test_a_missing_model_is_a_failed_check_not_an_exception(tmp_path, request_for):
    result = build_bundle(request_for(model=tmp_path / "gone.litertlm"))

    assert check_named(result, "model included").outcome is Outcome.FAILED
    assert result.complete is False
    # litetune could not assemble a deliverable; that says nothing about the
    # model, so it is a harness result rather than a verdict.
    assert result.status is RunStatus.FAILED_HARNESS


def test_missing_declarations_are_a_failed_check(tmp_path, request_for):
    result = build_bundle(request_for(declarations=tmp_path / "absent.json"))

    check = check_named(result, "declarations included")
    assert check.outcome is Outcome.FAILED
    assert "no record of the tools" in check.detail


def test_declarations_that_do_not_parse_are_shipped_and_rejected(tmp_path, request_for):
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")

    result = build_bundle(request_for(declarations=broken))

    check = check_named(result, "declarations included")
    assert check.outcome is Outcome.FAILED
    # Copied anyway, so whoever has to fix it can see what was there.
    assert (result.request.output_dir / DECLARATIONS_NAME).is_file()


@pytest.mark.parametrize(
    ("encoding", "named"),
    [
        ("utf-16", "UTF-16"),
        ("utf-8-sig", "UTF-8 with a byte-order mark"),
        ("utf-32", "UTF-32"),
        ("cp1252", "not UTF-8 ("),
    ],
)
def test_prerendered_declarations_not_in_utf8_are_refused_by_encoding(
    tmp_path, request_for, encoding, named
):
    """What Windows PowerShell 5.1's `>` writes is UTF-16 with a byte-order mark.

    `prepare` reads that file, and in prerendered mode `bundle` refused it as
    "not valid JSON", naming neither the encoding nor what to do. The file
    ships byte for byte there, so it is refused, up front and by encoding,
    and nothing is copied.
    """
    # Valid JSON in its own encoding, and not ASCII, so every encoding differs from UTF-8.
    text = json.dumps([{"type": "function", "function": {"name": "caf\u00e9"}}], ensure_ascii=False)
    given = tmp_path / "given.json"
    given.write_bytes(text.encode(encoding))

    result = build_bundle(request_for(declarations=given))

    check = check_named(result, "declarations included")
    assert check.outcome is Outcome.FAILED
    assert check.detail.startswith(f"the declarations at {given} are {named}")
    assert check.detail.endswith("save it as UTF-8 without a byte-order mark")
    assert "valid JSON" not in check.detail
    assert not (result.request.output_dir / DECLARATIONS_NAME).exists()


def test_prerendered_declarations_in_utf8_are_shipped_as_given(tmp_path, request_for):
    given = tmp_path / "given.json"
    given.write_bytes('[{"type": "function", "function": {"name": "caf\u00e9"}}]'.encode())

    result = build_bundle(request_for(declarations=given))

    assert check_named(result, "declarations included").outcome is Outcome.PASSED
    assert (result.request.output_dir / DECLARATIONS_NAME).read_bytes() == given.read_bytes()


def test_declarations_that_are_not_the_ones_the_contract_names_fail(request_for, declarations):
    contract = a_contract(declarations_sha256="f" * 64)

    result = build_bundle(request_for(contract=contract))

    check = check_named(result, "declarations included")
    assert check.outcome is Outcome.FAILED
    assert "different tool list" in check.detail


def test_matching_declarations_pass_the_hash_check(request_for, declarations):
    contract = a_contract(declarations_sha256=hash_file(declarations))

    result = build_bundle(request_for(contract=contract))

    assert check_named(result, "declarations included").outcome is Outcome.PASSED


# ---------------------------------------------------------------------------
# A non-passing run still bundles
# ---------------------------------------------------------------------------


def test_a_failed_run_still_produces_a_manifest_and_a_report(tmp_path, request_for):
    manifest = RunManifest(run_id="run-1", spec_hash="abc123")
    manifest.add(
        StageRecord(
            name="export",
            status=RunStatus.FAILED_GATE,
            cache=CacheOutcome.MISS,
            cache_key="k",
            env_identity="e",
            detail="conversion cost 0.09 exceeds the 0.05 threshold",
        )
    )

    result = build_bundle(
        request_for(
            status=RunStatus.FAILED_GATE,
            manifest=manifest,
            measurements={"tuned_converted": {"exact_match": {"value": 0.61}}},
        )
    )

    root = result.request.output_dir
    assert (root / MANIFEST_NAME).is_file()
    assert (root / REPORT_NAME).is_file()
    recorded = json.loads((root / MANIFEST_NAME).read_text(encoding="utf-8"))
    assert recorded["status"] == "failed_gate"
    assert recorded["stages"][0]["detail"].startswith("conversion cost")
    report = json.loads((root / REPORT_NAME).read_text(encoding="utf-8"))
    assert report["status"] == "failed_gate"
    assert report["verified"] is False
    # A run manifest was supplied, so none is synthesised and none is said to be.
    assert report["limitations"][0] == ASSEMBLED
    assert NO_RUN_MANIFEST not in report["limitations"]
    # Not a decision model, so no decision section was withheld from it.
    assert result.withheld_section is None
    assert report["withheld_section"] is None
    assert not any("litetune.decision" in t for t in result.limitations)


def test_the_report_names_the_measurements_that_were_not_made(request_for):
    result = build_bundle(
        request_for(measurements={"tuned_converted": {"exact_match": {"value": 0.61}}})
    )

    assert result.missing_measurements == ["base_float", "tuned_float"]
    # Three-valued, and deliberately outside the packaging CheckSet: an
    # incomplete measurement is a fact about the run, not a bundle litetune
    # failed to assemble.
    assert result.coverage.outcome is Outcome.UNCHECKED
    assert "measurements present" not in {c.name for c in result.checks.checks}
    report = json.loads((result.request.output_dir / REPORT_NAME).read_text(encoding="utf-8"))
    not_made = {entry["point"] for entry in report["measurements_not_made"]}
    assert not_made == {"base_float", "tuned_float"}
    # Every one of them says what it was for, so a reader knows which
    # attribution is missing rather than only that something is.
    assert all(entry["reason"] for entry in report["measurements_not_made"])
    assert any("which stage to fix" in text for text in result.limitations)


def test_all_three_points_present_makes_the_attribution_separable(request_for):
    result = build_bundle(request_for(measurements=all_measurements()))

    assert result.missing_measurements == []
    assert result.coverage.outcome is Outcome.PASSED
    assert result.complete is True


NO_RUN_MANIFEST = (
    "no run manifest was supplied to the bundle stage, so `manifest.json` lists no stages and its "
    "status is inconclusive: it does not record which stages produced or measured this model. "
    "The measurements the bundle stage was given are in `report.json`"
)
ASSEMBLED = (
    "this bundle was assembled from the files and records the bundle stage was given; "
    "assembling it establishes nothing about the model. Read `report.json` for which "
    "measurements were taken and which were not."
)
# Whatever the bundle was given, and whether or not it could be assembled.
BUNDLES = pytest.mark.parametrize(
    ("measurements", "missing_model", "status"),
    [
        ({}, False, "passed"),
        (all_measurements(), False, "passed"),
        (all_measurements(), True, "failed_harness"),
    ],
    ids=["none", "verify's", "model missing"],
)


@BUNDLES
def test_a_bundle_with_no_run_manifest_synthesises_one_and_says_so(
    tmp_path, request_for, measurements, missing_model, status
):
    model = {"model": tmp_path / "gone.litertlm"} if missing_model else {}
    result = build_bundle(request_for(status=RunStatus.PASSED, measurements=measurements, **model))

    out = result.request.output_dir
    recorded = json.loads((out / MANIFEST_NAME).read_text(encoding="utf-8"))
    report = json.loads((out / REPORT_NAME).read_text(encoding="utf-8"))
    # A field that could not be known is marked, not omitted.
    assert recorded["spec_hash"] == {"available": False, "reason": NO_RUN_MANIFEST}
    # What the limitation says of the synthesised manifest, and of the report.
    assert recorded["stages"] == []
    assert recorded["status"] == "inconclusive"
    assert report["status"] == status
    assert report["measurements"] == measurements
    assert NO_RUN_MANIFEST in result.limitations
    assert NO_RUN_MANIFEST in report["limitations"]
    # Up to 0.5.0 it said the bundle did not record "what was measured", beside
    # the measurements `report.json` carried.
    assert not any("what was measured" in text for text in report["limitations"])


@BUNDLES
def test_a_bundle_says_it_was_assembled_from_what_it_was_given(
    tmp_path, request_for, measurements, missing_model, status
):
    model = {"model": tmp_path / "gone.litertlm"} if missing_model else {}
    result = build_bundle(request_for(status=RunStatus.PASSED, measurements=measurements, **model))

    report = json.loads((result.request.output_dir / REPORT_NAME).read_text(encoding="utf-8"))
    assert report["status"] == status
    assert report["verified"] is False
    assert report["unverified_reason"] == ASSEMBLED
    assert report["limitations"][0] == ASSEMBLED
    # Up to 0.5.0 it said "from what the run recorded", of a bundle that may
    # have been given no run's record at all.
    assert not any("what the run recorded" in t for t in report["limitations"])


def test_an_unknown_measurement_point_is_refused(request_for):
    with pytest.raises(BundleError):
        request_for(measurements={"tuned_gpu": {}})


# ---------------------------------------------------------------------------
# Bundling establishes nothing
# ---------------------------------------------------------------------------


def test_a_bundle_never_reports_itself_as_verified(request_for):
    result = build_bundle(request_for(status=RunStatus.PASSED, measurements=all_measurements()))

    assert result.verified is False
    report = json.loads((result.request.output_dir / REPORT_NAME).read_text(encoding="utf-8"))
    assert report["verified"] is False
    with pytest.raises(AttributeError):
        result.verified = True


def test_the_run_status_is_carried_in_not_decided_here(request_for):
    # Bundling copies files; it cannot re-measure anything, so a bundle that
    # decided its own verdict would be deciding it from the fact that a copy
    # succeeded.
    for status in (RunStatus.PASSED, RunStatus.UNMEASURED, RunStatus.INCONCLUSIVE):
        result = build_bundle(request_for(status=status))
        assert result.status is status


def test_nothing_is_printed_and_everything_is_an_event(request_for, capsys):
    seen: list = []
    events = EventStream(echo_json=False)
    events.subscribe(seen.append)

    build_bundle(request_for(measurements=all_measurements()), events=events)

    assert capsys.readouterr().out == ""
    kinds = [event.kind for event in seen]
    assert kinds[0] == "stage_started" and kinds[-1] == "stage_finished"
    names = {e.data.get("name") for e in seen if e.kind == "check"}
    assert {"model included", "declarations included", "contract recorded"} <= names
    assert seen[0].data["prompt_mode"] == PromptMode.PRERENDERED.value


def test_a_rerun_does_not_inherit_the_previous_checkpoint(tmp_path):
    """`dirs_exist_ok=True` merged the new checkpoint over the old one.

    Files the new one no longer has survived, were hashed, and were reported as
    members — a manifest accurate about a checkpoint that never existed.
    """
    from litetune.bundle import _copy_model

    source = tmp_path / "ckpt"
    source.mkdir()
    (source / "model.safetensors").write_text("v2", encoding="utf-8")

    out = tmp_path / "bundle"
    out.mkdir()
    stale = out / "model" / "removed_in_v2.bin"
    stale.parent.mkdir(parents=True)
    stale.write_text("v1", encoding="utf-8")

    destination = _copy_model(source, out)

    assert not stale.exists()
    assert sorted(p.name for p in destination.iterdir()) == ["model.safetensors"]


def test_a_bundle_cannot_be_rebuilt_from_its_own_model_directory(tmp_path):
    """Refusing overlap, because the replace is destructive.

    `_copy_model` removes the destination before copying, so
    `--model ./b/model --output-dir ./b` -- rebuilding a bundle in place, a
    plausible command -- deleted the source before reading it. The refusal has
    to come first, and it has to be a refusal rather than a silent merge.
    """
    from litetune.bundle import BundleError, _copy_model

    out = tmp_path / "bundle"
    (out / "model").mkdir(parents=True)
    (out / "model" / "weights.bin").write_text("the only copy", encoding="utf-8")

    with pytest.raises(BundleError, match="overlaps the bundle directory"):
        _copy_model(out / "model", out)

    assert (out / "model" / "weights.bin").read_text(encoding="utf-8") == "the only copy"


def test_overlap_is_refused_in_the_other_direction_too(tmp_path):
    """The first version of the check only looked one way.

    It rejected `--model ./b/model --output-dir ./b` and still accepted
    `--model ./b --output-dir ./b`, which copied `./b/model` into staging and
    then deleted it -- the same data loss, through the fix for it.
    """
    from litetune.bundle import BundleError, _copy_model

    out = tmp_path / "bundle"
    (out / "model").mkdir(parents=True)
    (out / "model" / "weights.bin").write_text("the only copy", encoding="utf-8")

    with pytest.raises(BundleError, match="overlaps the bundle directory"):
        _copy_model(out, out)

    assert (out / "model" / "weights.bin").read_text(encoding="utf-8") == "the only copy"


def test_a_failed_swap_restores_the_previous_model(tmp_path, monkeypatch):
    """Removing the destination before the rename left no model when it raised."""
    from pathlib import Path

    from litetune.bundle import _copy_model

    out = tmp_path / "bundle"
    (out / "model").mkdir(parents=True)
    (out / "model" / "v1.bin").write_text("previous", encoding="utf-8")
    source = tmp_path / "ckpt"
    source.mkdir()
    (source / "v2.bin").write_text("incoming", encoding="utf-8")

    real_rename = Path.rename
    failed = []

    def fail_the_swap(self, target):
        # Only the first swap, so the restore -- which uses the same operation --
        # can run. If rename is broken outright the restore cannot work either,
        # and that case raises a BundleError naming where the checkpoint is.
        if Path(target).name == "model" and not failed:
            failed.append(True)
            raise OSError("rename failed")
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", fail_the_swap)

    with pytest.raises(OSError):
        _copy_model(source, out)

    assert (out / "model" / "v1.bin").read_text(encoding="utf-8") == "previous"


def test_a_failed_copy_leaves_the_previous_model_in_place(tmp_path, monkeypatch):
    """Staged and swapped, so a copy that dies partway is not a lost bundle."""
    import shutil

    from litetune.bundle import _copy_model

    out = tmp_path / "bundle"
    (out / "model").mkdir(parents=True)
    (out / "model" / "v1.bin").write_text("previous", encoding="utf-8")
    source = tmp_path / "ckpt"
    source.mkdir()
    (source / "v2.bin").write_text("incoming", encoding="utf-8")

    def explode(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(shutil, "copytree", explode)

    with pytest.raises(OSError):
        _copy_model(source, out)

    assert (out / "model" / "v1.bin").read_text(encoding="utf-8") == "previous"


def test_when_the_restore_also_fails_the_checkpoint_is_where_the_message_says(
    tmp_path, monkeypatch
):
    """The branch that raises was the one with no test, and it lost the data.

    A `finally` removed the previous copy on the way out of the very error that
    told the operator it was "intact ... and must be moved back by hand". The
    invariant is that nothing is removed until a copy is known to exist
    elsewhere, so this path must not touch it at all.
    """
    from pathlib import Path

    from litetune.bundle import BundleError, _copy_model

    out = tmp_path / "bundle"
    (out / "model").mkdir(parents=True)
    (out / "model" / "v1.bin").write_text("the previous checkpoint", encoding="utf-8")
    source = tmp_path / "ckpt"
    source.mkdir()
    (source / "v2.bin").write_text("incoming", encoding="utf-8")

    real_rename = Path.rename

    def rename_is_broken(self, target):
        if Path(target).name == "model":
            raise OSError("rename broken")
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", rename_is_broken)

    with pytest.raises(BundleError, match="must be moved back by hand") as raised:
        _copy_model(source, out)

    named = [word for word in str(raised.value).split() if ".model.previous." in word]
    assert named, "the message must name where the checkpoint is"
    recovered = Path(named[0])
    assert (recovered / "v1.bin").read_text(encoding="utf-8") == "the previous checkpoint"
    assert (source / "v2.bin").exists()


def test_a_scratch_symlink_does_not_survive_the_pre_clean(tmp_path):
    """`is_dir()` is True for a symlink to a directory, and `rmtree` refuses it.

    So the pre-clean silently left the link in place and the copy that follows
    failed on it. Removing the link must never touch what it points at.
    """
    from litetune.bundle import _clear

    target = tmp_path / "real"
    target.mkdir()
    (target / "keep.bin").write_text("live data", encoding="utf-8")

    to_a_directory = tmp_path / "link"
    to_a_directory.symlink_to(target)
    dangling = tmp_path / "dangling"
    dangling.symlink_to(tmp_path / "absent")

    _clear(to_a_directory)
    _clear(dangling)

    assert not to_a_directory.is_symlink()
    assert not dangling.is_symlink()
    assert (target / "keep.bin").read_text(encoding="utf-8") == "live data"


def test_a_rebuild_with_a_differently_named_model_leaves_no_stale_artifact(tmp_path):
    """Found by walking the CLI, not by a review.

    A single-file artifact keeps its own name, so the directory branch's
    "replace, never merge" did not apply: rebuilding with `model2.litertlm`
    left `model.litertlm` beside it — in the bundle, absent from `report.json`'s
    member list, in a module whose opening claim is that its four files travel
    together and are identified by content.
    """
    import json

    from litetune.bundle import BundleRequest, build_bundle
    from litetune.manifest import RunStatus

    declarations = tmp_path / "declarations.json"
    declarations.write_text("[]", encoding="utf-8")
    out = tmp_path / "bundle"

    for name in ("model.litertlm", "model2.litertlm"):
        artifact = tmp_path / name
        artifact.write_text(name, encoding="utf-8")
        build_bundle(
            BundleRequest(
                output_dir=out,
                model=artifact,
                declarations=declarations,
                contract=a_contract(),
                status=RunStatus.INCONCLUSIVE,
            )
        )

    recorded = {m["name"] for m in json.loads((out / "report.json").read_text())["members"]}
    on_disk = {p.name for p in out.iterdir()} - {"report.json", ".litetune-bundle-run"}

    assert on_disk == recorded
    assert "model.litertlm" not in on_disk


def test_a_report_naming_a_member_deletes_nothing(tmp_path, request_for):
    """Codex 2026-12-17: the cleanup removed whatever an existing `report.json` named, whole
    top-level entry included (`notes/draft.txt` took `notes/`). A report is never trusted for
    what to remove; only the bundle's own record is, and only for files with its bytes."""
    out = tmp_path / "bundle"
    (out / "notes").mkdir(parents=True)
    (out / "notes" / "draft.txt").write_text("mine", encoding="utf-8")
    victim = tmp_path / "victim.txt"
    victim.write_text("important", encoding="utf-8")
    (out / "report.json").write_text(
        json.dumps({"members": [{"name": "../victim.txt"}, {"name": "notes/draft.txt"}]}),
        encoding="utf-8",
    )

    with pytest.raises(BundleError, match="report.json"):
        build_bundle(request_for(output_dir=out))

    assert victim.read_text(encoding="utf-8") == "important"
    assert (out / "notes" / "draft.txt").read_text(encoding="utf-8") == "mine"


def test_a_record_that_is_not_one_is_refused(tmp_path, request_for):
    out = tmp_path / "bundle"
    out.mkdir()
    (out / ".litetune-bundle-run").write_text("{not json", encoding="utf-8")

    with pytest.raises(BundleError, match="cannot be read as a record"):
        build_bundle(request_for(output_dir=out))


def test_a_record_pointing_outside_the_folder_is_refused(tmp_path, request_for):
    out = tmp_path / "bundle"
    out.mkdir()
    victim = tmp_path / "victim.txt"
    victim.write_text("important", encoding="utf-8")
    record = {"schema": "litetune.owned-folder/1", "files": {"../victim.txt": "0" * 64}}
    (out / ".litetune-bundle-run").write_text(json.dumps(record), encoding="utf-8")

    with pytest.raises(BundleError, match="not a file this stage writes"):
        build_bundle(request_for(output_dir=out))
    assert victim.read_text(encoding="utf-8") == "important"


@pytest.mark.parametrize(
    "first,second",
    [("file", "dir"), ("dir", "file"), ("file", "file"), ("dir", "dir")],
)
def test_no_rebuild_shape_leaves_a_stale_model(tmp_path, first, second):
    """ "Replace, never merge" held for file->file and no other shape.

    A directory rebuilt as a file left `model/` behind; a file rebuilt as a
    directory left the old `.litertlm` beside it. Both are in the bundle and
    absent from `report.json`'s member list -- the one thing this module says
    cannot happen.
    """
    import json

    from litetune.bundle import BundleRequest, build_bundle
    from litetune.manifest import RunStatus

    as_file = tmp_path / "a.litertlm"
    as_file.write_text("file model", encoding="utf-8")
    as_dir = tmp_path / "ckpt"
    as_dir.mkdir()
    (as_dir / "weights.bin").write_text("dir model", encoding="utf-8")
    shapes = {"file": as_file, "dir": as_dir}

    declarations = tmp_path / "declarations.json"
    declarations.write_text("[]", encoding="utf-8")
    out = tmp_path / "bundle"

    for shape in (first, second):
        build_bundle(
            BundleRequest(
                output_dir=out,
                model=shapes[shape],
                declarations=declarations,
                contract=a_contract(),
                status=RunStatus.INCONCLUSIVE,
            )
        )

    recorded = {
        m["name"].split("/")[0]
        for m in json.loads((out / "report.json").read_text(encoding="utf-8"))["members"]
    }
    on_disk = {p.name for p in out.iterdir()} - {"report.json", ".litetune-bundle-run"}

    assert on_disk == recorded, f"{first}->{second} left {sorted(on_disk - recorded)}"


def test_the_adapter_travels_with_the_bundle(tmp_path):
    """`merge_and_unload()` is one-way, so a bundle without it loses it.

    `convert` is pointed at the merged checkpoint; nothing recovers the LoRA
    weights from it. Six rounds of code review missed this because it is a
    requirement in the result-bundle spec and not a defect in any file.
    """
    import json

    from litetune.bundle import BundleRequest, build_bundle
    from litetune.manifest import RunStatus

    model = tmp_path / "model.litertlm"
    model.write_text("{}", encoding="utf-8")
    declarations = tmp_path / "declarations.json"
    declarations.write_text("[]", encoding="utf-8")
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_text("lora", encoding="utf-8")

    out = tmp_path / "bundle"
    build_bundle(
        BundleRequest(
            output_dir=out,
            model=model,
            adapter=adapter,
            declarations=declarations,
            contract=a_contract(),
            status=RunStatus.INCONCLUSIVE,
        )
    )

    members = {m["name"] for m in json.loads((out / "report.json").read_text())["members"]}
    assert "adapter/adapter_model.safetensors" in members
    assert (out / "adapter" / "adapter_model.safetensors").read_text() == "lora"


def test_a_named_adapter_that_is_absent_is_a_failed_check_not_a_refusal(tmp_path):
    """The bundle is still worth writing; the report is where the gap is read."""
    from litetune.bundle import BundleRequest, build_bundle
    from litetune.checks import Outcome
    from litetune.manifest import RunStatus

    model = tmp_path / "model.litertlm"
    model.write_text("{}", encoding="utf-8")
    declarations = tmp_path / "declarations.json"
    declarations.write_text("[]", encoding="utf-8")

    result = build_bundle(
        BundleRequest(
            output_dir=tmp_path / "bundle",
            model=model,
            adapter=tmp_path / "absent",
            declarations=declarations,
            contract=a_contract(),
            status=RunStatus.INCONCLUSIVE,
        )
    )

    recorded = {c["name"]: c for c in result.checks.as_dict()["checks"]}
    assert recorded["adapter included"]["outcome"] == Outcome.FAILED.value
    assert (tmp_path / "bundle" / "report.json").is_file()


def test_a_rebuild_without_an_adapter_removes_the_previous_one(tmp_path):
    """ "Replace, never merge" covers the adapter too — and pins an ordering.

    `_copy_model` clears what the last build recorded; `_copy_adapter` runs
    after it and re-copies. Swapping the two would copy an adapter and then
    delete it, and nothing else in the suite would notice.
    """
    import json

    from litetune.bundle import BundleRequest, build_bundle
    from litetune.manifest import RunStatus

    model = tmp_path / "model.litertlm"
    model.write_text("{}", encoding="utf-8")
    declarations = tmp_path / "declarations.json"
    declarations.write_text("[]", encoding="utf-8")
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_text("lora", encoding="utf-8")
    out = tmp_path / "bundle"

    def build(with_adapter: bool) -> set[str]:
        build_bundle(
            BundleRequest(
                output_dir=out,
                model=model,
                declarations=declarations,
                contract=a_contract(),
                status=RunStatus.INCONCLUSIVE,
                adapter=adapter if with_adapter else None,
            )
        )
        recorded = {
            m["name"].split("/")[0]
            for m in json.loads((out / "report.json").read_text(encoding="utf-8"))["members"]
        }
        on_disk = {p.name for p in out.iterdir()} - {"report.json", ".litetune-bundle-run"}
        assert on_disk == recorded, f"stale: {sorted(on_disk - recorded)}"
        return on_disk

    assert "adapter" in build(with_adapter=True)
    assert "adapter" in build(with_adapter=True)
    assert "adapter" not in build(with_adapter=False)


def test_an_adapter_inside_the_output_directory_is_refused_not_deleted(tmp_path):
    """`tune` writes the adapter to `<output>/adapter`, so this is the likely command.

    `_copy_adapter` was written twelve lines below the comment explaining why
    clear-then-copy loses data, and did clear-then-copy. Bundling with
    `--adapter out/adapter --output-dir out` removed the only copy of the LoRA
    weights and then reported that the adapter "could not be copied" -- the
    weights this function calls unrecoverable, destroyed by the function that
    exists to preserve them.
    """
    from litetune.bundle import BundleRequest, BundleResult, _copy_adapter

    out = tmp_path / "bundle"
    (out / "adapter").mkdir(parents=True)
    weights = out / "adapter" / "adapter_model.safetensors"
    weights.write_bytes(b"the only copy")
    declarations = tmp_path / "declarations.json"
    declarations.write_text("[]", encoding="utf-8")

    request = BundleRequest(
        output_dir=out,
        model=out / "absent",
        declarations=declarations,
        contract={},
        adapter=out / "adapter",
    )
    check = _copy_adapter(request, BundleResult(request=request, checks=[]))

    assert weights.read_bytes() == b"the only copy", "the adapter must survive the refusal"
    assert check is not None
    assert check.outcome.value == "failed"
    assert "overlaps" in (check.detail or "")


def test_an_adapter_outside_the_output_directory_is_copied_and_left_intact(tmp_path):
    from litetune.bundle import BundleRequest, BundleResult, _copy_adapter

    source = tmp_path / "run" / "adapter"
    source.mkdir(parents=True)
    (source / "adapter_model.safetensors").write_bytes(b"weights")
    (source / "adapter_config.json").write_text("{}", encoding="utf-8")
    out = tmp_path / "bundle"
    out.mkdir()
    declarations = tmp_path / "declarations.json"
    declarations.write_text("[]", encoding="utf-8")

    request = BundleRequest(
        output_dir=out,
        model=out / "absent",
        declarations=declarations,
        contract={},
        adapter=source,
    )
    check = _copy_adapter(request, BundleResult(request=request, checks=[]))

    assert check is not None and check.outcome.value == "passed"
    assert (out / "adapter" / "adapter_model.safetensors").read_bytes() == b"weights"
    assert (source / "adapter_model.safetensors").exists(), "the source must not be consumed"


def test_the_wire_convention_is_recorded_or_declared_unknown():
    """`declarations_sha256` cannot carry this, which is why the field exists.

    The same declarations rendered in declaration order and in dictsort hash
    identically, so without this a bundle has no way to say which one it was
    built under. Measured on the base checkpoint twice, on disjoint samples:
    choosing wrong costs a resolved 0.019-0.036 exact match, and it fails as a
    *wrong argument value* -- argument dicts compare without regard to key
    order, so a merely reordered call would score the same.
    """
    from litetune.bundle import Contract, PromptMode, WireConvention

    versions = {"litert-lm": "0.16.1"}
    common = dict(
        prompt_mode=PromptMode.PRERENDERED,
        established_against=versions,
        base_model="google/functiongemma-270m-it",
        base_model_revision="a" * 40,
    )

    recorded = Contract(wire_convention=WireConvention.TEMPLATE_DICTSORT, **common).as_dict()
    assert recorded["wire_convention"] == "template_dictsort"
    assert "sorted by name" in recorded["wire_convention_meaning"]

    # Unset is "unrecorded", never a quiet default: a default here is a guess
    # with a measured, resolved cost.
    unknown = Contract(**common).as_dict()
    assert unknown["wire_convention"] is None
    assert "unrecorded" in unknown["wire_convention_meaning"]

    # And it survives the round trip, so a manifest can carry it forward.
    assert Contract.read(recorded).wire_convention is WireConvention.TEMPLATE_DICTSORT
    assert Contract.read(unknown).wire_convention is None


# ---------------------------------------------------------------------------
# The declarations ship in the order the model learned
# ---------------------------------------------------------------------------


def _unsorted_declarations(tmp_path) -> Path:
    """`send_email` with its properties in the order an application might write
    them: not the order litetune's reader sorts them into, which is the order a
    runtime_rendered model is trained against."""
    path = tmp_path / "source" / "unsorted_tools.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            [
                {
                    "type": "function",
                    "function": {
                        "name": "send_email",
                        # Not ASCII on purpose: the shipped text keeps UTF-8 as
                        # UTF-8, which `json.dumps`' default would escape.
                        "description": "Sends an email \u2014 now.",
                        "parameters": {
                            "type": "OBJECT",
                            "properties": {
                                "to": {"type": "STRING", "description": "recipient"},
                                "subject": {"type": "STRING", "description": "subject"},
                                "body": {"type": "STRING", "description": "body"},
                            },
                            "required": ["to", "subject"],
                        },
                    },
                }
            ]
        ),
        encoding="utf-8",
    )
    return path


def test_a_runtime_rendered_bundle_ships_the_declarations_in_the_order_the_model_learned(
    tmp_path, request_for
):
    """The runtime's grammar enforces the declared property order. Measured
    2026-09-17: declarations in an order other than the one the model was trained
    to write lost `send_email.body` on 110 of 110 rows. So a bundle an application
    loads its tools from ships them normalised by the same reader that shaped the
    training prompt, not as they were typed."""
    source = _unsorted_declarations(tmp_path)

    result = build_bundle(
        request_for(
            declarations=source, contract=a_contract(prompt_mode=PromptMode.RUNTIME_RENDERED)
        )
    )

    assert check_named(result, "declarations included").outcome is Outcome.PASSED
    shipped = json.loads((tmp_path / "bundle" / DECLARATIONS_NAME).read_text(encoding="utf-8"))
    properties = shipped[0]["function"]["parameters"]["properties"]
    assert list(properties) == ["body", "subject", "to"]
    # The digest names the tool list: the file supplied and the file shipped
    # are the same list, and the shipped bytes hash to the contract's digest.
    contract = json.loads((tmp_path / "bundle" / CONTRACT_NAME).read_text(encoding="utf-8"))
    assert contract["declarations_sha256"] == read_declarations(source)[1]
    assert contract["declarations_sha256"] == hash_file(tmp_path / "bundle" / DECLARATIONS_NAME)
    # Written as UTF-8, not escaped: it is a file an application developer reads.
    assert "\u2014" in (tmp_path / "bundle" / DECLARATIONS_NAME).read_text(encoding="utf-8")


def test_the_declarations_a_bundle_shipped_are_accepted_as_the_ones_it_was_built_from(
    tmp_path, request_for
):
    """Found in review: with a digest over the source file's bytes, the file a
    `runtime_rendered` bundle shipped -- the same list, sorted -- was refused as
    another tool list by `verify` and by a second `bundle`, though the README
    tells an application to send it as shipped."""
    source = _unsorted_declarations(tmp_path)
    recorded = read_declarations(source)[1]
    build_bundle(
        request_for(
            declarations=source,
            contract=a_contract(
                prompt_mode=PromptMode.RUNTIME_RENDERED, declarations_sha256=recorded
            ),
        )
    )
    shipped = tmp_path / "shipped.json"
    shipped.write_bytes((tmp_path / "bundle" / DECLARATIONS_NAME).read_bytes())

    again = build_bundle(
        request_for(
            declarations=shipped,
            output_dir=tmp_path / "again",
            contract=a_contract(
                prompt_mode=PromptMode.RUNTIME_RENDERED, declarations_sha256=recorded
            ),
        )
    )

    assert check_named(again, "declarations included").outcome is Outcome.PASSED


def test_a_runtime_rendered_bundle_refuses_declarations_the_model_did_not_train_on(
    tmp_path, request_for
):
    """The case this branch exists for had no test: every mismatch test was
    `prerendered`, and removing the check from the `runtime_rendered` path
    survived."""
    source = _unsorted_declarations(tmp_path)

    result = build_bundle(
        request_for(
            declarations=source,
            contract=a_contract(
                prompt_mode=PromptMode.RUNTIME_RENDERED, declarations_sha256="sha256:" + "0" * 64
            ),
        )
    )

    assert check_named(result, "declarations included").outcome is Outcome.FAILED


def test_declarations_already_inside_the_output_dir_are_refused_not_rewritten(
    tmp_path, request_for
):
    """`--declarations out/declarations.json --output-dir out` rewrote the
    user's own file with its normalised copy. Refused before anything is written."""
    out = tmp_path / "bundle"
    out.mkdir(exist_ok=True)
    source = _unsorted_declarations(tmp_path)
    inside = out / DECLARATIONS_NAME
    inside.write_bytes(source.read_bytes())
    before = inside.read_bytes()

    with pytest.raises(BundleError, match="declarations.json"):
        build_bundle(
            request_for(
                declarations=inside,
                output_dir=out,
                contract=a_contract(prompt_mode=PromptMode.RUNTIME_RENDERED),
            )
        )
    assert inside.read_bytes() == before


def test_a_digest_over_the_files_bytes_is_still_accepted(tmp_path, request_for):
    """A `Contract` built in code before digests named the tool list could only
    carry the bytes' digest, and main compared that one."""
    source = _unsorted_declarations(tmp_path)

    result = build_bundle(
        request_for(
            declarations=source,
            contract=a_contract(
                prompt_mode=PromptMode.RUNTIME_RENDERED, declarations_sha256=hash_file(source)
            ),
        )
    )

    assert check_named(result, "declarations included").outcome is Outcome.PASSED


def test_refused_declarations_give_the_contract_no_digest(tmp_path, request_for):
    """Found in review: the digest was filled in even when the declarations
    check failed, so the contract vouched for a list the bundle refused."""
    refused = tmp_path / "refused.json"
    refused.write_text(
        '[{"type": "function", "function": {"name": "t", "description": "d",'
        ' "parameters": {"type": "object", "properties": {"x": {"type": "string",'
        ' "description": "d", "nullable": true}}}}}]',
        encoding="utf-8",
    )

    result = build_bundle(
        request_for(
            declarations=refused, contract=a_contract(prompt_mode=PromptMode.RUNTIME_RENDERED)
        )
    )

    assert check_named(result, "declarations included").outcome is Outcome.FAILED
    contract = json.loads((tmp_path / "bundle" / CONTRACT_NAME).read_text(encoding="utf-8"))
    assert contract["declarations_sha256"] is None


def test_the_same_file_under_another_spelling_is_refused_not_rewritten(tmp_path, request_for):
    """Found in review: a hard link to the user's file in --output-dir was rewritten."""
    out = tmp_path / "bundle"
    out.mkdir(exist_ok=True)
    source = _unsorted_declarations(tmp_path)
    linked = out / DECLARATIONS_NAME
    os.link(source, linked)
    before = source.read_bytes()

    with pytest.raises(BundleError, match="declarations.json"):
        build_bundle(
            request_for(
                declarations=source,
                output_dir=out,
                contract=a_contract(prompt_mode=PromptMode.RUNTIME_RENDERED),
            )
        )
    assert source.read_bytes() == before


def test_a_prerendered_bundle_refuses_the_same_tools_in_another_order(tmp_path, request_for):
    """Found in review: with the digest over the sorted list, a prerendered file
    with the properties in another order matched -- and there the order is the
    convention the application renders, measured to move the score."""
    source = _unsorted_declarations(tmp_path)
    recorded = hash_file(source)
    reordered = tmp_path / "reordered.json"
    entries = json.loads(source.read_text(encoding="utf-8"))
    properties = entries[0]["function"]["parameters"]["properties"]
    entries[0]["function"]["parameters"]["properties"] = dict(reversed(list(properties.items())))
    reordered.write_text(json.dumps(entries), encoding="utf-8")

    result = build_bundle(
        request_for(
            declarations=reordered,
            contract=a_contract(prompt_mode=PromptMode.PRERENDERED, declarations_sha256=recorded),
        )
    )

    assert check_named(result, "declarations included").outcome is Outcome.FAILED


def test_a_prerendered_bundle_compares_bytes_even_where_they_are_the_lists_text(
    tmp_path, request_for
):
    """Found in review: a record of a file already in canonical form -- one
    taken from a runtime_rendered bundle -- is also the list's digest, and the
    list's digest was accepted in either mode. The refusal prints the digest
    the contract's mode records, so the two are comparable."""
    listed, _ = read_declarations(_unsorted_declarations(tmp_path))
    canonical = tmp_path / "canonical.json"
    canonical.write_text(canonical_text(listed), encoding="utf-8")
    reformatted = tmp_path / "reformatted.json"
    reformatted.write_text(json.dumps(listed), encoding="utf-8")

    result = build_bundle(
        request_for(
            declarations=reformatted,
            contract=a_contract(
                prompt_mode=PromptMode.PRERENDERED, declarations_sha256=hash_file(canonical)
            ),
        )
    )

    check = check_named(result, "declarations included")
    assert check.outcome is Outcome.FAILED
    assert hash_file(reformatted).split(":", 1)[1][:16] in check.detail


@pytest.mark.parametrize("prompt_mode", list(PromptMode))
def test_a_link_where_the_declarations_go_is_refused_not_written_through(
    tmp_path, request_for, prompt_mode
):
    """Found in review: a link at `out/declarations.json` was followed, and the
    bundle wrote outside --output-dir. Now it is refused, and left as it is."""
    out = tmp_path / "bundle"
    out.mkdir(exist_ok=True)
    elsewhere = tmp_path / "elsewhere.json"
    elsewhere.write_text("not yours", encoding="utf-8")
    (out / DECLARATIONS_NAME).symlink_to(elsewhere)

    with pytest.raises(BundleError, match="a link"):
        build_bundle(
            request_for(
                declarations=_unsorted_declarations(tmp_path),
                output_dir=out,
                contract=a_contract(prompt_mode=prompt_mode),
            )
        )
    assert elsewhere.read_text(encoding="utf-8") == "not yours"
    assert (out / DECLARATIONS_NAME).is_symlink()


def test_a_directory_where_the_declarations_go_is_refused(tmp_path, request_for):
    """Found in review: runtime_rendered raised `IsADirectoryError` out of the stage."""
    out = tmp_path / "bundle"
    (out / DECLARATIONS_NAME).mkdir(parents=True)

    with pytest.raises(BundleError, match="a folder"):
        build_bundle(
            request_for(
                declarations=_unsorted_declarations(tmp_path),
                output_dir=out,
                contract=a_contract(prompt_mode=PromptMode.RUNTIME_RENDERED),
            )
        )
    assert (out / DECLARATIONS_NAME).is_dir()


def test_a_prerendered_contract_names_the_bytes_it_ships(tmp_path, request_for):
    source = _unsorted_declarations(tmp_path)

    build_bundle(
        request_for(declarations=source, contract=a_contract(prompt_mode=PromptMode.PRERENDERED))
    )

    contract = json.loads((tmp_path / "bundle" / CONTRACT_NAME).read_text(encoding="utf-8"))
    assert contract["declarations_sha256"] == hash_file(tmp_path / "bundle" / DECLARATIONS_NAME)


def test_a_digest_no_training_run_recorded_is_said_to_be_the_shipped_list(tmp_path, request_for):
    """With no `--train-metrics` the contract still names its tool list, but it
    must not pass for what the model was trained against."""
    result = build_bundle(
        request_for(
            declarations=_unsorted_declarations(tmp_path),
            contract=a_contract(prompt_mode=PromptMode.RUNTIME_RENDERED),
        )
    )

    assert any("no training record" in text for text in result.limitations)


def test_a_prerendered_bundle_ships_the_declarations_exactly_as_given(tmp_path, request_for):
    """There the application renders the declarations itself and the order in
    the file is the convention `WireConvention` records -- sorting it would
    change the contract, not normalise it."""
    source = _unsorted_declarations(tmp_path)

    build_bundle(request_for(declarations=source))

    assert (tmp_path / "bundle" / DECLARATIONS_NAME).read_bytes() == source.read_bytes()


def test_a_runtime_rendered_bundle_refuses_what_the_two_renderers_disagree_on(
    tmp_path, request_for
):
    """The same reader, so the same refusals: shipping `nullable` would put a
    declaration in front of the runtime that the model was never trained on."""
    source = tmp_path / "source" / "nullable.json"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(
        json.dumps(
            [
                {
                    "type": "function",
                    "function": {
                        "name": "t",
                        "description": "d",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "x": {"type": "string", "description": "d", "nullable": True}
                            },
                        },
                    },
                }
            ]
        ),
        encoding="utf-8",
    )

    result = build_bundle(
        request_for(
            declarations=source, contract=a_contract(prompt_mode=PromptMode.RUNTIME_RENDERED)
        )
    )

    check = check_named(result, "declarations included")
    assert check.outcome is Outcome.FAILED
    assert "nullable" in check.detail


def test_the_contract_records_which_declarations_even_when_nobody_supplied_the_digest(
    tmp_path, request_for, declarations
):
    """A contract shipped with `declarations_sha256: null` beside a declarations
    file -- measured on a real bundle -- could not say which tool list it was
    written against."""
    build_bundle(request_for())

    contract = json.loads((tmp_path / "bundle" / CONTRACT_NAME).read_text(encoding="utf-8"))
    assert contract["declarations_sha256"] == hash_file(declarations)


def test_the_training_digest_matches_the_file_supplied_not_its_normalised_copy(
    tmp_path, request_for
):
    """The file supplied is compared with the training record, not the copy the
    bundle writes: the copy is the same declarations normalised, and a record
    over the supplied file's bytes -- what a `prerendered` run keeps -- would
    refuse it."""
    source = _unsorted_declarations(tmp_path)

    result = build_bundle(
        request_for(
            declarations=source,
            contract=a_contract(
                prompt_mode=PromptMode.RUNTIME_RENDERED, declarations_sha256=hash_file(source)
            ),
        )
    )

    check = check_named(result, "declarations included")
    assert check.outcome is Outcome.PASSED
    shipped = tmp_path / "bundle" / DECLARATIONS_NAME
    assert hash_file(shipped) != hash_file(source)
    # Found in review: the contract kept the supplied file's digest, which the
    # shipped copy does not hash to, and a bundle made again from the shipped
    # file was refused. It names what ships, and says it changed it.
    contract = json.loads((tmp_path / "bundle" / CONTRACT_NAME).read_text(encoding="utf-8"))
    assert contract["declarations_sha256"] == hash_file(shipped)
    assert any("now names that list's digest" in text for text in result.limitations)


@pytest.mark.parametrize("member", [CONTRACT_NAME, MANIFEST_NAME, REPORT_NAME, "model.litertlm"])
@pytest.mark.parametrize("link", ["symbolic", "hard"])
def test_no_member_is_written_through_a_link_already_at_its_path(
    tmp_path, request_for, model_file, member, link
):
    """Found in review: the contract, manifest, report and model were written
    through a link planted in --output-dir, over a file outside it -- a bundle
    received as an archive can carry such links. Refused, before anything is written."""
    out = tmp_path / "bundle"
    out.mkdir(exist_ok=True)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.write_text("not yours", encoding="utf-8")
    at = out / (model_file.name if member == "model.litertlm" else member)
    if link == "symbolic":
        at.symlink_to(elsewhere)
    else:
        os.link(elsewhere, at)

    with pytest.raises(BundleError):
        build_bundle(request_for(output_dir=out))

    assert elsewhere.read_text(encoding="utf-8") == "not yours"
    assert sorted(p.name for p in out.iterdir()) == [at.name]


def _umask() -> int:
    mask = os.umask(0)
    os.umask(mask)
    return mask


def test_members_get_the_mode_a_plain_write_gives(tmp_path, request_for):
    build_bundle(request_for())
    for name in (CONTRACT_NAME, MANIFEST_NAME, REPORT_NAME):
        assert (tmp_path / "bundle" / name).stat().st_mode & 0o777 == 0o666 & ~_umask()


def test_a_rewritten_contract_is_the_one_reported(tmp_path, request_for):
    """The report, the manifest and `contract.json` describe one contract,
    including where the bundle rewrote its digest."""
    source = _unsorted_declarations(tmp_path)

    result = build_bundle(
        request_for(
            declarations=source,
            contract=a_contract(
                prompt_mode=PromptMode.RUNTIME_RENDERED, declarations_sha256=hash_file(source)
            ),
        )
    )

    written = json.loads((tmp_path / "bundle" / CONTRACT_NAME).read_text(encoding="utf-8"))
    assert result.request.contract.declarations_sha256 == written["declarations_sha256"]
    assert written["declarations_sha256"] != hash_file(source)


def test_a_runtime_rendered_disagreement_prints_both_kinds_of_digest(tmp_path, request_for):
    """Found in review: where the mode accepts a record of the list or of the
    file, the refusal printed only the list's, beside what may be a record of
    the file."""
    source = _unsorted_declarations(tmp_path)

    result = build_bundle(
        request_for(
            declarations=source,
            contract=a_contract(
                prompt_mode=PromptMode.RUNTIME_RENDERED, declarations_sha256="sha256:" + "0" * 64
            ),
        )
    )

    detail = check_named(result, "declarations included").detail
    assert read_declarations(source)[1].split(":")[1][:16] + " as a tool list" in detail
    assert hash_file(source).split(":")[1][:16] + " as a file" in detail


@pytest.mark.parametrize("spell", [str, str.upper])
def test_a_runtime_rendered_contract_that_names_the_shipped_list_is_left_alone(
    tmp_path, request_for, spell
):
    """Only a record of the file's bytes is rewritten; one of the list the
    bundle ships -- in any case -- already names what ships."""
    source = _unsorted_declarations(tmp_path)
    listed = read_declarations(source)[1]
    algorithm, hex_ = listed.split(":")

    result = build_bundle(
        request_for(
            declarations=source,
            contract=a_contract(
                prompt_mode=PromptMode.RUNTIME_RENDERED,
                declarations_sha256=f"{algorithm}:{spell(hex_)}",
            ),
        )
    )

    assert check_named(result, "declarations included").outcome is Outcome.PASSED
    assert not any("now names that list's digest" in text for text in result.limitations)


def test_a_link_to_a_directory_where_the_declarations_go_is_refused(tmp_path, request_for):
    out = tmp_path / "bundle"
    out.mkdir(exist_ok=True)
    elsewhere = tmp_path / "a-directory"
    elsewhere.mkdir()
    (out / DECLARATIONS_NAME).symlink_to(elsewhere)

    with pytest.raises(BundleError, match="a link"):
        build_bundle(
            request_for(
                declarations=_unsorted_declarations(tmp_path),
                output_dir=out,
                contract=a_contract(prompt_mode=PromptMode.RUNTIME_RENDERED),
            )
        )
    assert elsewhere.is_dir() and not any(elsewhere.iterdir())


def test_the_shipped_declarations_hash_to_the_contract_on_a_platform_that_rewrites_newlines(
    tmp_path, request_for, windows_text_writes
):
    """The contract's digest is of the text; the file must be those bytes.

    `contract.declarations_sha256` is `declarations.content_digest`, taken over
    the canonical text in memory, and the module says in so many words that a
    shipped file's bytes hash to it. A text write that translates `\n` --
    which is what `open()` does on Windows unless told otherwise -- breaks that
    silently: the bundle still reports `passed`, and `report.json` and
    `contract.json` then carry two different digests for one file.
    """
    result = build_bundle(
        request_for(
            declarations=_unsorted_declarations(tmp_path),
            contract=a_contract(prompt_mode=PromptMode.RUNTIME_RENDERED),
        )
    )

    assert check_named(result, "declarations included").outcome is Outcome.PASSED
    shipped = tmp_path / "bundle" / DECLARATIONS_NAME
    contract = json.loads((tmp_path / "bundle" / CONTRACT_NAME).read_text(encoding="utf-8"))
    assert contract["declarations_sha256"] == hash_file(shipped)
    assert b"\r\n" not in shipped.read_bytes(), (
        "a member whose digest a reader is invited to check carries the bytes "
        "it was hashed as, on every platform"
    )
    # Every member `_write_member` writes, not only the two with a digest to
    # match: each is recorded in `report.json` as `content_sha256` of its bytes,
    # and a reader who hashes the file compares against that.
    for name in (CONTRACT_NAME, "manifest.json", "report.json"):
        assert b"\r\n" not in (tmp_path / "bundle" / name).read_bytes(), name


def test_versions_are_read_without_markers_and_only_where_they_apply(monkeypatch):
    """`established_against` names the version a pin installs here, not its marker."""
    from conftest import machine

    from litetune import wheels

    env = envs.StageEnv(
        name="x",
        requirements=(
            "a==1",
            'b==2.0; python_version < "3.13"',
            'b==2.1; python_version >= "3.13"',
        ),
    )
    asked = wheels.marker_environment(machine("linux_x86_64", (3, 12)))
    monkeypatch.setattr(wheels, "marker_environment", lambda host=None: asked)

    assert versions_from(env) == {"a": "1", "b": "2.0"}


# ---------------------------------------------------------------------------
# Nothing at a name the bundle writes is replaced, removed or followed unless it is the
# bundle's own (Codex 2026-12-17)
# ---------------------------------------------------------------------------

_PLANTED = "someone's"


def _plant(path: Path, kind: str, victim: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if kind == "file":
        path.write_text(_PLANTED, encoding="utf-8")
    elif kind == "folder":
        path.mkdir()
        (path / "inside.txt").write_text(_PLANTED, encoding="utf-8")
    else:
        path.symlink_to(victim, target_is_directory=victim.is_dir())


def _untouched(path: Path, kind: str, victim: Path) -> None:
    assert (victim / "inside.txt" if victim.is_dir() else victim).read_text(
        encoding="utf-8"
    ) == "keep me"
    if kind == "file":
        assert path.read_text(encoding="utf-8") == _PLANTED
    elif kind == "folder":
        assert (path / "inside.txt").read_text(encoding="utf-8") == _PLANTED
    else:
        assert path.is_symlink()


@pytest.mark.parametrize("kind", ["file", "folder", "link"])
@pytest.mark.parametrize(
    "name",
    [
        CONTRACT_NAME,
        MANIFEST_NAME,
        REPORT_NAME,
        DECLARATIONS_NAME,
        "model.litertlm",
        "model",
        "adapter",
        ".litetune-bundle-run",
    ],
)
def test_nothing_planted_where_the_bundle_writes_is_touched(tmp_path, request_for, name, kind):
    victim_dir = tmp_path / "victim-dir"
    victim_dir.mkdir()
    (victim_dir / "inside.txt").write_text("keep me", encoding="utf-8")
    victim_file = tmp_path / "victim.txt"
    victim_file.write_text("keep me", encoding="utf-8")
    victim = victim_dir if name in ("model", "adapter") else victim_file
    checkpoint = tmp_path / "ckpt"
    checkpoint.mkdir()
    (checkpoint / "weights.bin").write_bytes(b"w")
    adapter = tmp_path / "lora"
    adapter.mkdir()
    (adapter / "adapter.bin").write_bytes(b"a")
    overrides: dict = {}
    if name == "model":
        overrides["model"] = checkpoint
    if name == "adapter":
        overrides["adapter"] = adapter
    out = tmp_path / "bundle"
    _plant(out / name, kind, victim)

    with pytest.raises(BundleError):
        build_bundle(request_for(output_dir=out, **overrides))

    _untouched(out / name, kind, victim)
    assert sorted(p.name for p in out.iterdir()) == [name]


def test_a_file_dropped_into_the_bundles_model_folder_is_not_removed(tmp_path, request_for):
    checkpoint = tmp_path / "ckpt"
    checkpoint.mkdir()
    (checkpoint / "weights.bin").write_bytes(b"w")
    out = tmp_path / "bundle"
    build_bundle(request_for(output_dir=out, model=checkpoint))
    (out / "model" / "notes.txt").write_text(_PLANTED, encoding="utf-8")

    with pytest.raises(BundleError, match="model/notes.txt"):
        build_bundle(request_for(output_dir=out, model=checkpoint))
    assert (out / "model" / "notes.txt").read_text(encoding="utf-8") == _PLANTED


def test_a_member_edited_since_the_bundle_wrote_it_is_not_replaced(tmp_path, request_for):
    out = tmp_path / "bundle"
    build_bundle(request_for(output_dir=out))
    (out / CONTRACT_NAME).write_text("edited by hand", encoding="utf-8")

    with pytest.raises(BundleError, match="changed since"):
        build_bundle(request_for(output_dir=out))
    assert (out / CONTRACT_NAME).read_text(encoding="utf-8") == "edited by hand"


def test_a_rebuild_replaces_and_removes_only_its_own(tmp_path, request_for, model_file):
    out = tmp_path / "bundle"
    build_bundle(request_for(output_dir=out))
    (out / "notes.txt").write_text(_PLANTED, encoding="utf-8")
    renamed = tmp_path / "other" / "second.litertlm"
    renamed.parent.mkdir()
    renamed.write_bytes(b"\1" * 64)

    build_bundle(request_for(output_dir=out, model=renamed))

    assert not (out / model_file.name).exists(), "the previous model is the bundle's own"
    assert (out / "second.litertlm").is_file()
    assert (out / "notes.txt").read_text(encoding="utf-8") == _PLANTED, "beside it is not"
    record = json.loads((out / ".litetune-bundle-run").read_text(encoding="utf-8"))
    assert "notes.txt" not in record["files"] and "second.litertlm" in record["files"]


def test_a_link_at_a_recorded_name_to_the_same_bytes_is_not_ours(tmp_path, request_for):
    out = tmp_path / "bundle"
    build_bundle(request_for(output_dir=out))
    copy = tmp_path / "copy.json"
    copy.write_bytes((out / CONTRACT_NAME).read_bytes())
    (out / CONTRACT_NAME).unlink()
    (out / CONTRACT_NAME).symlink_to(copy)

    with pytest.raises(BundleError, match="a link"):
        build_bundle(request_for(output_dir=out))
    assert (out / CONTRACT_NAME).is_symlink()


def test_a_record_of_another_schema_is_refused(tmp_path, request_for):
    out = tmp_path / "bundle"
    out.mkdir()
    record = {"schema": "someone.else/1", "files": {}}
    (out / ".litetune-bundle-run").write_text(json.dumps(record), encoding="utf-8")

    with pytest.raises(BundleError, match="cannot be read as a record"):
        build_bundle(request_for(output_dir=out))


def test_a_previous_file_changed_after_the_check_is_left_not_removed(tmp_path):
    from litetune.bundle import OWNED_MARKER, _remove_previous
    from litetune.owned import OwnedRecord

    out = tmp_path / "bundle"
    out.mkdir()
    (out / "old.litertlm").write_text("edited after the check", encoding="utf-8")
    recorded = {"old.litertlm": hashlib.sha256(b"what was written").hexdigest()}
    ledger = OwnedRecord(out, OWNED_MARKER)
    ledger.settle(recorded, replace_all=True)

    assert _remove_previous(out, ledger, set()) == ["old.litertlm"]
    assert (out / "old.litertlm").read_text(encoding="utf-8") == "edited after the check"


# Codex 2026-12-17: an input inside --output-dir, and a rebuild that stopped part way.


@pytest.mark.parametrize("which", ["adapter", "declarations", "model folder", "model file"])
def test_an_input_inside_the_output_folder_is_refused_and_kept(
    tmp_path, request_for, model_file, which
):
    checkpoint = tmp_path / "ckpt"
    checkpoint.mkdir()
    (checkpoint / "weights.bin").write_bytes(b"w")
    lora = tmp_path / "lora"
    lora.mkdir()
    (lora / "adapter.bin").write_bytes(b"a")
    out = tmp_path / "bundle"
    first = {"model": checkpoint} if which == "model folder" else {}
    build_bundle(request_for(output_dir=out, adapter=lora, **first))
    inside = {
        "adapter": {"adapter": out / "adapter"},
        "declarations": {"declarations": out / DECLARATIONS_NAME},
        "model folder": {"model": out / "model"},
        "model file": {"model": out / model_file.name},
    }[which]
    before = {p.relative_to(out).as_posix(): p.read_bytes() for p in out.rglob("*") if p.is_file()}

    with pytest.raises(BundleError, match="inside --output-dir"):
        build_bundle(request_for(**{"output_dir": out, "adapter": lora, **first, **inside}))

    after = {p.relative_to(out).as_posix(): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    assert after == before


def test_a_rebuild_stopped_after_one_replacement_runs_again_in_place(
    tmp_path, request_for, monkeypatch, model_file
):
    """The model is replaced with new bytes, then the run stops before the record names them."""
    import litetune.bundle as bundle_module

    out = tmp_path / "bundle"
    build_bundle(request_for(output_dir=out, contract=a_contract(notes=("first",))))
    model_file.write_bytes(b"\1" * 4096)
    real = os.replace
    calls = []

    def stop_after_one(src, dst):
        # The record's own writes go through too; members stop after the first.
        if Path(dst).name != ".litetune-bundle-run":
            calls.append(dst)
            if len(calls) > 1:
                # A stop, not an error the build could report: a kill, a power cut.
                raise KeyboardInterrupt("power cut")
        return real(src, dst)

    monkeypatch.setattr(bundle_module.os, "replace", stop_after_one)
    with pytest.raises(KeyboardInterrupt, match="power cut"):
        build_bundle(request_for(output_dir=out, contract=a_contract(notes=("second",))))
    monkeypatch.setattr(bundle_module.os, "replace", real)
    assert Path(calls[0]).name == model_file.name
    assert (out / model_file.name).read_bytes() == b"\1" * 4096, "replaced, not yet recorded"

    result = build_bundle(request_for(output_dir=out, contract=a_contract(notes=("second",))))

    assert result.complete or result.members
    contract = json.loads((out / CONTRACT_NAME).read_text(encoding="utf-8"))
    assert "second" in contract["notes"]
    assert (out / model_file.name).read_bytes() == b"\1" * 4096
    record = json.loads((out / ".litetune-bundle-run").read_text(encoding="utf-8"))
    assert "pending" not in record


def test_a_rebuild_that_fails_writing_the_manifest_leaves_an_honest_report(
    tmp_path, request_for, monkeypatch, model_file
):
    """Codex 2026-12-17: members were replaced, the manifest write failed, and the previous
    build's report stayed beside them saying that build had passed."""
    import litetune.bundle as bundle_module

    out = tmp_path / "bundle"
    first = build_bundle(request_for(output_dir=out, contract=a_contract(notes=("first",))))
    assert json.loads((out / "report.json").read_text(encoding="utf-8"))["complete"]
    model_file.write_bytes(b"\2" * 4096)
    real = bundle_module._write_member

    def no_space_for_the_manifest(destination, text):
        if destination.name == "manifest.json":
            raise OSError(28, "No space left on device")
        return real(destination, text)

    monkeypatch.setattr(bundle_module, "_write_member", no_space_for_the_manifest)
    result = build_bundle(request_for(output_dir=out, contract=a_contract(notes=("second",))))
    monkeypatch.setattr(bundle_module, "_write_member", real)

    assert result.status.value == "failed_harness"
    assert check_named(result, "bundle written").outcome is Outcome.UNCHECKED
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["status"] == "failed_harness" and not report["complete"]
    assert "No space left on device" in json.dumps(report["checks"])
    names = {m["name"] for m in report["members"]}
    assert model_file.name in names and "manifest.json" not in names
    record = json.loads((out / ".litetune-bundle-run").read_text(encoding="utf-8"))
    assert "pending" not in record
    assert record["files"][model_file.name] == hashlib.sha256(b"\2" * 4096).hexdigest()
    assert first.status.value != "failed_harness"

    again = build_bundle(request_for(output_dir=out, contract=a_contract(notes=("second",))))

    assert again.complete
    assert json.loads((out / "report.json").read_text(encoding="utf-8"))["complete"]


def test_a_failed_rebuild_that_cannot_write_its_report_removes_the_previous_one(
    tmp_path, request_for, monkeypatch, model_file
):
    import litetune.bundle as bundle_module

    out = tmp_path / "bundle"
    build_bundle(request_for(output_dir=out))
    model_file.write_bytes(b"\3" * 4096)
    real = bundle_module._write_member

    def no_space(destination, text):
        if destination.name in ("manifest.json", "report.json"):
            raise OSError(28, "No space left on device")
        return real(destination, text)

    monkeypatch.setattr(bundle_module, "_write_member", no_space)
    result = build_bundle(request_for(output_dir=out))
    monkeypatch.setattr(bundle_module, "_write_member", real)

    assert result.status.value == "failed_harness"
    assert not (out / "report.json").exists()
    record = json.loads((out / ".litetune-bundle-run").read_text(encoding="utf-8"))
    assert "report.json" not in record["files"] and "pending" not in record
    assert build_bundle(request_for(output_dir=out)).complete


def test_a_linked_output_root_is_written_under_the_folder_it_points_at(request_for, tmp_path):
    disk = tmp_path / "other-disk"
    disk.mkdir()
    (tmp_path / "bundle").symlink_to(disk, target_is_directory=True)
    result = build_bundle(request_for())
    assert result.request.output_dir == disk.resolve()
    assert (disk / "model.litertlm").is_file()


def test_a_bundle_without_tools_does_not_explain_its_prompt_mode_by_tool_declarations():
    """Audit 2026-12-17: a decision bundle's contract said the runtime renders the tool
    declarations, and a decision declares none."""
    runtime = PromptMode.RUNTIME_RENDERED
    decision = a_contract(prompt_mode=runtime, decision={"name": "litetune.decision"})
    assert "decider" in decision.as_dict()["prompt_mode_meaning"]
    assert "no tools are declared" in decision.as_dict()["prompt_mode_meaning"]
    payload = {"method": "fresh_engine"}
    fresh = a_contract(prompt_mode=runtime, decision={"payload": payload})
    meaning = fresh.as_dict()["prompt_mode_meaning"]
    assert "generated" in meaning and "no tools are declared" in meaning
    assert "scores" not in meaning
    bare = a_contract(prompt_mode=runtime)
    assert "declares no tools" in bare.as_dict()["prompt_mode_meaning"]
    tools = a_contract(prompt_mode=runtime, declarations_sha256="sha256:" + "0" * 64)
    assert "renders the tool declarations" in tools.as_dict()["prompt_mode_meaning"]


def test_a_structured_output_bundle_explains_its_prompt_mode_by_its_schema():
    contract = a_contract(prompt_mode=PromptMode.RUNTIME_RENDERED)
    object.__setattr__(contract, "structured_output", {"schema": {}})
    meaning = contract.prompt_mode_meaning()
    assert "JSON value the schema describes" in meaning and "no tools are declared" in meaning


def test_a_prerendered_bundle_without_tools_does_not_mention_declarations():
    meaning = a_contract(prompt_mode=PromptMode.PRERENDERED).prompt_mode_meaning()
    assert "declarations" not in meaning and "--no-template" in meaning
    tools = a_contract(prompt_mode=PromptMode.PRERENDERED, declarations_sha256="sha256:" + "0" * 64)
    assert "renders the declarations" in tools.prompt_mode_meaning()


# -- a model trained on video ---------------------------------------------------------------


SMOLVLM2 = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"


def a_video_record(**changed) -> dict:
    """The `video` record `tune` writes for SmolVLM2 (`llm_video.record_problem`)."""
    from litetune import llm_video

    record = {
        **llm_video.script_spec(llm_video.SMOLVLM2_500M_VIDEO),
        "frames": {"min": 3, "max": 64, "rows": 2},
    }
    record.update(changed)
    return record


def _bundle_file(tmp_path, name="model.litertlm"):
    model = tmp_path / name
    model.write_bytes(b"weights")
    return model


def _tokens(value):
    """A reading of a bundle's LlmMetadata `max_num_tokens` that gives `value`."""
    return lambda path: value


def _onnx_folder(tmp_path, monkeypatch, observed, outcome="passed"):
    """An ONNX folder whose convert.json records the parts check's `observed`."""
    import types

    from litetune import onnx_convert

    folder = tmp_path / "cpu-fp32"
    folder.mkdir()
    (folder / onnx_convert.GENAI_CONFIG).write_text("{}", encoding="utf-8")
    checks = ({"name": onnx_convert.PARTS_CHECK, "outcome": outcome, "observed": observed},)
    read = types.SimpleNamespace(
        path=folder, report=types.SimpleNamespace(checks=checks), report_problem=None
    )
    monkeypatch.setattr(onnx_convert, "onnx_folder", lambda path: read)
    return folder


def test_a_model_with_no_video_record_has_no_video_block(tmp_path):
    from litetune.bundle import video_section

    never = lambda path: pytest.fail("no record, nothing to read")  # noqa: E731
    assert video_section(None, SMOLVLM2, _bundle_file(tmp_path), never) is None
    # And its contract keeps the keys it always had.
    assert "video" not in a_contract().as_dict()


def test_a_video_block_says_how_a_bundle_is_sent_a_video(tmp_path):
    from litetune import llm_video
    from litetune.bundle import video_section

    spec = llm_video.SMOLVLM2_500M_VIDEO
    read = []

    def tokens(path):
        read.append(path)
        return 8192

    model = _bundle_file(tmp_path)
    block = video_section(a_video_record(), SMOLVLM2, model, tokens)
    # Read from the bundle itself.
    assert read == [model]
    assert block is not None
    assert block["recipe"] == "smolvlm2-video/1" == spec.recipe
    assert block["revision"] == spec.revision
    assert block["sampling"] == {"fps": 1, "num_frames": 64}
    assert block["max_frames"] == 64
    assert block["order"] == "video,text"
    assert block["frame_tokens"] == spec.picture.vision_tokens
    assert block["frames_as"] == "image parts"
    assert block["parts"] == dict(llm_video.PARTS_GRAMMAR[spec.recipe])
    assert block["trained_frames"] == {"min": 3, "max": 64, "rows": 2}
    # The bundle's cache, and the max_num_tokens an application must pass at least.
    assert block["context_length"] == 8192 == spec.cache_length
    assert "in place of the bundle's 8192" in block["max_num_tokens"]
    assert "must pass at least 8192" in block["max_num_tokens"]
    assert "on every backend" in block["max_num_tokens"]
    assert "outside Apple platforms" in block["max_num_tokens"]
    assert "engine_settings.cc:477-495" in block["max_num_tokens"]
    assert "(fast_vlm) has no video type" in block["runtime"]
    assert '{"type": "video"}' in block["runtime"]


@pytest.mark.parametrize("bound", [64, 96])
def test_an_onnx_folder_s_video_block_names_its_own_bound_and_no_litert_cache(
    tmp_path, monkeypatch, bound
):
    from litetune.bundle import video_section

    folder = _onnx_folder(tmp_path, monkeypatch, {"vision_batch": bound, "max_frames": 64})
    never = lambda path: pytest.fail("an ONNX folder has no LlmMetadata")  # noqa: E731
    block = video_section(a_video_record(), SMOLVLM2, folder, never)
    assert block is not None
    assert "onnxruntime-genai" in block["runtime"]
    # The bound the folder's own convert.json records, not a constant of this litetune.
    assert (
        f"at most {bound} pictures, the bound the folder's convert.json records"
        in (block["runtime"])
    )
    assert "context_length" not in block and "max_num_tokens" not in block
    # A checkpoint has no runtime to speak of.
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    plain = video_section(a_video_record(), SMOLVLM2, checkpoint, never)
    assert plain is not None
    assert not {"runtime", "context_length", "max_num_tokens"} & set(plain)
    assert plain["recipe"] == block["recipe"]


@pytest.mark.parametrize("tokens", [4096, None, 16384])
def test_a_bundle_whose_cache_is_not_the_videos_is_refused(tmp_path, tokens):
    from litetune.bundle import VideoArtifactError, video_section

    model = _bundle_file(tmp_path)
    with pytest.raises(VideoArtifactError) as refused:
        video_section(a_video_record(), SMOLVLM2, model, _tokens(tokens))
    said = str(refused.value)
    assert said.startswith(f"{model} holds a session to max_num_tokens {tokens}")
    assert "built for 8192" in said and "up to 64 frames" in said


@pytest.mark.parametrize(
    ("observed", "outcome", "said"),
    [
        ({"vision_batch": 16, "max_frames": None}, "passed", "exported for 16 pictures"),
        ({"vision_batch": 64, "max_frames": 16}, "passed", "and run on 16"),
        ({"vision_batch": 64, "max_frames": 64}, "failed", "records no passed"),
    ],
    ids=["16-frame-folder", "run-on-fewer", "parts-failed"],
)
def test_an_onnx_folder_not_shown_to_take_a_videos_frames_is_refused(
    tmp_path, monkeypatch, observed, outcome, said
):
    from litetune.bundle import VideoArtifactError, video_section

    folder = _onnx_folder(tmp_path, monkeypatch, observed, outcome)
    with pytest.raises(VideoArtifactError, match=said) as refused:
        video_section(a_video_record(), SMOLVLM2, folder, _tokens(8192))
    assert "a video of 64 frames the folder is not shown to take" in str(refused.value)


def test_the_bundles_max_num_tokens_is_read_by_verifys_own_reading(tmp_path, monkeypatch):
    import subprocess

    from litetune import bundle, envs
    from litetune.evaluate import BUNDLE_MAX_NUM_TOKENS_SOURCE

    model = _bundle_file(tmp_path)
    seen = []

    def run(self, args, timeout=None, **kwargs):
        seen.append((self.name, args, timeout, Path(args[1]).read_text(encoding="utf-8")))
        Path(args[3]).write_text(json.dumps({"max_num_tokens": 8192}), encoding="utf-8")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(envs.StageEnv, "run", run)
    assert bundle.bundle_max_num_tokens(model, auto_provision=False) == 8192
    [(env, args, timeout, script)] = seen
    assert env == envs.RUNTIME.name and args[2] == str(model.absolute())
    assert timeout == bundle.MAX_NUM_TOKENS_TIMEOUT_S
    assert BUNDLE_MAX_NUM_TOKENS_SOURCE in script

    def fails(self, args, timeout=None, **kwargs):
        return subprocess.CompletedProcess(args, 1, "", "ModuleNotFoundError: litert_lm_builder")

    monkeypatch.setattr(envs.StageEnv, "run", fails)
    with pytest.raises(bundle.VideoArtifactError, match="exited 1: ModuleNotFoundError"):
        bundle.bundle_max_num_tokens(model, auto_provision=False)


@pytest.mark.parametrize(
    ("record", "base", "said"),
    [
        (a_video_record(recipe="smolvlm2-video/0"), SMOLVLM2, "'video.recipe'"),
        (a_video_record(frames={"min": 0, "max": 2, "rows": 1}), SMOLVLM2, "'video.frames'"),
        ("frames", SMOLVLM2, "not an object"),
        (a_video_record(), "google/gemma-4-E2B-it", "the models litetune trains on video"),
    ],
    ids=["another-recipe", "no-frames", "not-an-object", "no-video-spec"],
)
def test_a_video_record_the_spec_does_not_read_is_refused(tmp_path, record, base, said):
    from litetune.bundle import ContractError, video_section

    with pytest.raises(ContractError, match=said):
        video_section(record, base, _bundle_file(tmp_path), _tokens(8192))


def test_a_video_block_round_trips_through_the_contract(tmp_path):
    from litetune.bundle import video_section

    block = video_section(a_video_record(), SMOLVLM2, _bundle_file(tmp_path), _tokens(8192))
    contract = a_contract(base_model=SMOLVLM2, video=block)
    said = contract.as_dict()
    assert said["video"] == block
    assert Contract.read(said).video == block


def test_the_parts_grammar_is_the_text_the_frames_script_writes(monkeypatch):
    # `FRAMES_SCRIPT`'s own `smolvlm2_parts`, run on a clip's metadata, against the grammar
    # filled in for the same clip: the text an application is told to write is the text the
    # manifests the model was trained on hold.
    import sys
    import types
    from datetime import timedelta

    from litetune import llm_video

    words = types.ModuleType("num2words")
    words.num2words = lambda n: f"<{n} in words>"
    monkeypatch.setitem(sys.modules, "num2words", words)
    script = llm_video.FRAMES_SCRIPT
    source = script[script.index("def smolvlm2_parts(") : script.index("\ndef smolvlm2_frame(")]
    scope: dict = {}
    exec(compile(source, "smolvlm2_parts", "exec"), scope)  # noqa: S102
    grammar = llm_video.PARTS_GRAMMAR["smolvlm2-video/1"]
    for times, duration, length in (
        ([0.0, 1.5, 65.2], 70.9, 70),
        ([0.0, 0.9], None, 0),
        ([12.0], 12.4, 12),
    ):
        metadata = types.SimpleNamespace(timestamps=times, duration=duration)
        parts = scope["smolvlm2_parts"](metadata)
        expected = [
            {
                "text": grammar["opening"].format(
                    frames_in_words=f"<{len(times)} in words>",
                    duration=str(timedelta(seconds=length)),
                )
            }
        ]
        for index, second in enumerate(times):
            text = grammar["before_each_frame"].format(
                minutes=int(second // 60), seconds=int(second % 60)
            )
            expected += [{"text": text}, {"frame": index}]
        expected.append({"text": grammar["after_the_frames"]})
        assert parts == expected, times


def _video_bundle_argv(tmp_path, *extra):
    model = tmp_path / "model.litertlm"
    model.write_bytes(b"weights")
    declarations = tmp_path / "tools.json"
    declarations.write_text(
        json.dumps([{"type": "function", "function": {"name": "f", "description": "d"}}]),
        encoding="utf-8",
    )
    return [
        "bundle",
        "--output-dir",
        str(tmp_path / "bundle"),
        "--model",
        str(model),
        "--declarations",
        str(declarations),
        "--prompt-mode",
        "prerendered",
        "--base-model",
        SMOLVLM2,
        "--base-model-revision",
        "4cde9d208e19519c36917aa170fffc7e381aa0ad",
        *extra,
    ]


def _metrics(tmp_path, **record) -> str:
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    return str(path)


@pytest.fixture
def bundle_cache(monkeypatch):
    """The bundle's LlmMetadata read as declaring `value[0]` tokens, without an environment."""
    from litetune import bundle

    value = [8192]
    monkeypatch.setattr(bundle, "bundle_max_num_tokens", lambda path, *a, **k: value[0])
    return value


def test_bundle_writes_the_video_block_of_a_checkpoint_trained_on_video(tmp_path, bundle_cache):
    from litetune.bundle import video_section
    from litetune.cli import main

    metrics = _metrics(tmp_path, images={"model": SMOLVLM2}, video=a_video_record())
    main(_video_bundle_argv(tmp_path, "--train-metrics", metrics))
    contract = json.loads((tmp_path / "bundle" / CONTRACT_NAME).read_text(encoding="utf-8"))
    assert contract["video"] == video_section(
        a_video_record(), SMOLVLM2, tmp_path / "model.litertlm", _tokens(8192)
    )


def test_bundle_refuses_a_bundle_built_for_a_shorter_cache_naming_the_file(
    tmp_path, bundle_cache, capsys
):
    from litetune import cli

    bundle_cache[0] = 4096
    metrics = _metrics(tmp_path, images={"model": SMOLVLM2}, video=a_video_record())
    code = cli.main(_video_bundle_argv(tmp_path, "--train-metrics", metrics))
    assert code == cli.EXIT_CODES[cli.Status.ERROR]
    err = capsys.readouterr().err
    assert "model.litertlm holds a session to max_num_tokens 4096" in err
    assert "metrics.json" not in err
    assert not (tmp_path / "bundle" / CONTRACT_NAME).exists()


@pytest.mark.parametrize(
    "metrics", [{"images": {"model": SMOLVLM2}}, None], ids=["pictures", "none"]
)
def test_bundle_writes_no_video_block_for_a_checkpoint_not_trained_on_video(tmp_path, metrics):
    from litetune.cli import main

    extra = () if metrics is None else ("--train-metrics", _metrics(tmp_path, **metrics))
    main(_video_bundle_argv(tmp_path, *extra))
    contract = json.loads((tmp_path / "bundle" / CONTRACT_NAME).read_text(encoding="utf-8"))
    assert "video" not in contract


def test_bundle_refuses_a_video_record_of_another_recipe(tmp_path, capsys):
    from litetune import cli

    metrics = _metrics(tmp_path, video=a_video_record(recipe="smolvlm2-video/0"))
    code = cli.main(_video_bundle_argv(tmp_path, "--train-metrics", metrics))
    assert code == cli.EXIT_CODES[cli.Status.ERROR]
    assert "metrics.json" in capsys.readouterr().err
    assert not (tmp_path / "bundle" / CONTRACT_NAME).exists()


def _video_verify_manifest(tmp_path, video) -> str:
    measured = {"sha256": hashlib.sha256((tmp_path / "model.litertlm").read_bytes()).hexdigest()}
    path = tmp_path / "verify.json"
    pictures = {"vision_tokens": 64, "video": video}
    path.write_text(
        json.dumps({"model": measured, "status": "passed", "harness": {"pictures": pictures}}),
        encoding="utf-8",
    )
    return str(path)


@pytest.mark.parametrize(
    "metrics", [None, {"images": {"model": SMOLVLM2}}], ids=["no-record", "pictures-only"]
)
def test_bundle_refuses_a_verify_of_video_rows_without_the_video_record(tmp_path, metrics, capsys):
    """The video block is read from the training record: a bundle whose verify measured rows
    with a video, given no record of that training, would leave it out and say nothing."""
    from litetune import cli

    argv = _video_bundle_argv(tmp_path)
    extra = () if metrics is None else ("--train-metrics", _metrics(tmp_path, **metrics))
    manifest = _video_verify_manifest(tmp_path, {"recipe": "smolvlm2-video/1", "rows": 3})
    code = cli.main([*argv, "--verify-manifest", manifest, *extra])
    assert code == cli.EXIT_CODES[cli.Status.ERROR]
    err = capsys.readouterr().err
    assert "measured rows with a video (harness.pictures.video)" in err
    said = "no --train-metrics gives" if metrics is None else "records no training on video"
    assert said in err
    assert not (tmp_path / "bundle" / CONTRACT_NAME).exists()


def test_bundle_takes_a_verify_of_picture_rows_without_a_video_record(tmp_path):
    from litetune.cli import main

    argv = _video_bundle_argv(tmp_path)
    manifest = _video_verify_manifest(tmp_path, None)
    main([*argv, "--verify-manifest", manifest])
    contract = json.loads((tmp_path / "bundle" / CONTRACT_NAME).read_text(encoding="utf-8"))
    assert "video" not in contract
