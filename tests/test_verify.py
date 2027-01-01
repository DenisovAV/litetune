"""End-to-end `verify`, with faked backends.

Each test below is a failure that happened, or a claim the tool must refuse to
make. The three load-bearing ones: a dead model never reaches the quality tier,
a model that merely runs is never reported as verified, and a comparison whose
two sides were not measured the same way is refused rather than annotated.
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import (
    FakeBackend,
    call_text,
    correct_texts,
    labelled_rows,
    mark_provisioned,
    probe_answer,
)

from litetune import envs, models
from litetune.evaluate import (
    BACKEND_OBSERVED,
    Generation,
    HuggingFaceBackend,
    LiteRtLmBackend,
)
from litetune.metrics import COST_RESOLVED, Z95
from litetune.prompt_mode import PromptMode
from litetune.verify import (
    DEVICE_CHECK,
    BackendPair,
    ReferenceRole,
    Status,
    VerifyRequest,
    run_verify,
)


def text_rows(n: int) -> list[dict]:
    """`n` examples whose target is a plain string, for the `exact-text` scorer.

    A string target, not `labelled_rows`' call dict, because the tests below
    append a terminator to it -- which is what they are about.
    """
    return [{"prompt": f"classify {i}", "target": f"label_{i % 5}"} for i in range(n)]


def markup_rows(n: int) -> list[dict]:
    """`n` examples whose target ends in `</s>` as content, not as termination.

    A strikethrough close tag is also a terminator, which is what makes these
    the rows where trimming the target rather than holding the generation to it
    would be wrong.
    """
    return [{"prompt": f"restore {i}", "target": f"<b>bold {i}</s>"} for i in range(n)]


def wrong_texts(rows, n_wrong: int) -> list[str]:
    """Correct calls, except the first `n_wrong`, which get the wrong argument."""
    texts = correct_texts(rows)
    for i in range(n_wrong):
        texts[i] = call_text(rows[i]["target"]["name"], color="wrong")
    return texts


def verify(
    write_split,
    rows,
    candidate: FakeBackend,
    reference: FakeBackend,
    **request_kwargs,
):
    request = VerifyRequest(
        model=write_split(rows).parent / "model.litertlm",
        reference="org/reference",
        data=write_split(rows),
        **request_kwargs,
    )
    return run_verify(request, backends=BackendPair(candidate=candidate, reference=reference))


def test_gpu_run_names_only_existing_beside_model_mldrift_caches_without_modifying_them(
    write_split, tmp_path, monkeypatch
):
    monkeypatch.setattr(sys, "platform", "linux")
    rows = labelled_rows(8)
    data = write_split(rows)
    model = tmp_path / "model.litertlm"
    model.write_bytes(b"model")
    os.utime(model, (1700000000, 1700000000))
    caches = [
        tmp_path / "model.litertlm_1700000000_5_mldrift_weight_cache.bin",
        tmp_path / "model.litertlm_1700000000_5_mldrift_program_cache.bin",
        tmp_path / "model.litertlm.vision_encoder_1700000000_5_mldrift_weight_cache.bin",
    ]
    # Not this file's: another model's, one whose name only starts with this one's, and
    # one keyed to an earlier version of this file (another mtime).
    strangers = [
        "other.litertlm_1700000000_5_mldrift_weight_cache.bin",
        "model.litertlm_backup_1700000000_5_mldrift_weight_cache.bin",
        "model.litertlm_1600000000_5_mldrift_weight_cache.bin",
        # This file's key, but not a cache LiteRT-LM writes.
        "model.litertlm_1700000000_5_mldrift_cache_notes.txt",
        "model.litertlm_1700000000_5_mldrift_foo_cache.bin",
        # A copy's cache: same mtime and size, another file's name.
        "model.litertlm.bak_1700000000_5_mldrift_weight_cache.bin",
    ]
    for name in strangers:
        (tmp_path / name).write_bytes(b"x")
    # A directory with a cache's name is not a cache.
    cache_named_dir = "model.litertlm.vision_encoder_1700000000_5_mldrift_program_cache.bin"
    (tmp_path / cache_named_dir).mkdir()
    for index, cache in enumerate(caches):
        cache.write_bytes(f"cache-{index}".encode())
    request = VerifyRequest(
        model=model,
        reference="org/reference",
        data=data,
        backend="gpu",
    )

    result = run_verify(
        request,
        backends=BackendPair(
            candidate=FakeBackend(texts=correct_texts(rows)),
            reference=FakeBackend(model="org/reference", texts=correct_texts(rows)),
        ),
    )

    (notice,) = [text for text in result.manifest["limitations"] if "mldrift" in text]
    assert all(cache.name in notice for cache in caches)
    assert "an app or the CLI" in notice
    assert cache_named_dir not in notice
    assert "litetune gives its text, picture and tool-path GPU engines a cache directory" in notice
    assert not [name for name in strangers if name in notice]
    assert [cache.read_bytes() for cache in caches] == [b"cache-0", b"cache-1", b"cache-2"]

    clean = tmp_path / "clean"
    clean.mkdir()
    clean_request = VerifyRequest(
        model=clean / "model.litertlm",
        reference="org/reference",
        data=data,
        backend="gpu",
    )
    clean_result = run_verify(
        clean_request,
        backends=BackendPair(
            candidate=FakeBackend(texts=correct_texts(rows)),
            reference=FakeBackend(model="org/reference", texts=correct_texts(rows)),
        ),
    )

    assert not [text for text in clean_result.manifest["limitations"] if "mldrift" in text]

    cpu_request = VerifyRequest(
        model=model,
        reference="org/reference",
        data=data,
        backend="cpu",
    )
    cpu_result = run_verify(
        cpu_request,
        backends=BackendPair(
            candidate=FakeBackend(texts=correct_texts(rows)),
            reference=FakeBackend(model="org/reference", texts=correct_texts(rows)),
        ),
    )

    assert not [text for text in cpu_result.manifest["limitations"] if "mldrift" in text]

    # A directory that cannot be listed ends the scan, not the run.
    def unlistable(self):
        raise PermissionError("not listable")

    monkeypatch.setattr(Path, "iterdir", unlistable)
    hidden = run_verify(
        request,
        backends=BackendPair(
            candidate=FakeBackend(texts=correct_texts(rows)),
            reference=FakeBackend(model="org/reference", texts=correct_texts(rows)),
        ),
    )
    monkeypatch.undo()
    monkeypatch.setattr(sys, "platform", "linux")
    assert hidden.status is result.status
    assert not [text for text in hidden.manifest["limitations"] if "mldrift" in text]
    (could_not,) = [t for t in hidden.manifest["limitations"] if t.startswith("could not look")]
    assert "not listable" in could_not

    # The cache was shown read by a later run on Linux only; elsewhere nothing is claimed.
    monkeypatch.setattr(sys, "platform", "darwin")
    mac_result = run_verify(
        request,
        backends=BackendPair(
            candidate=FakeBackend(texts=correct_texts(rows)),
            reference=FakeBackend(model="org/reference", texts=correct_texts(rows)),
        ),
    )
    assert not [text for text in mac_result.manifest["limitations"] if "mldrift" in text]


# -- the ordinary case ------------------------------------------------------


def test_conversion_cost_is_measured_and_attributed(write_split):
    rows = labelled_rows(400)
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=wrong_texts(rows, 20)),
        reference=FakeBackend(model="org/reference", texts=correct_texts(rows)),
    )
    assert result.status is Status.PASSED
    quality = result.manifest["quality"]
    assert quality["available"]
    assert quality["candidate"]["exact_match"]["value"] == pytest.approx(0.95)
    assert quality["reference"]["exact_match"]["value"] == pytest.approx(1.0)

    cost = result.manifest["attribution"]["conversion_cost"]
    assert cost["available"]
    assert cost["value"] == pytest.approx(0.05)
    assert cost["resolved"]
    assert cost["discordant"] == 20
    # Said loudly, and the status is the gate's alone (no threshold here: passed).
    (loud,) = [t for t in result.manifest["limitations"] if t.startswith(COST_RESOLVED)]
    assert "loses 0.0500 of exact match" in loud and "20 discordant" in loud
    from litetune.cli import summarise

    lines = summarise(result.manifest)
    assert lines[1] == f"  ⚠ {loud}"
    assert not any(line.startswith("  note: ") and COST_RESOLVED in line for line in lines)


def test_a_resolved_improvement_is_not_warned_about(write_split):
    rows = labelled_rows(400)
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=correct_texts(rows)),
        reference=FakeBackend(model="org/reference", texts=wrong_texts(rows, 20)),
    )
    cost = result.manifest["attribution"]["conversion_cost"]
    assert cost["resolved"] and cost["value"] == pytest.approx(-0.05)
    assert not [t for t in result.manifest["limitations"] if t.startswith(COST_RESOLVED)]


def test_training_gain_is_unavailable_rather_than_inferred(write_split):
    # Standalone verify has two measurement points. Deriving the third from
    # them is the attribution mistake this reports as unavailable instead.
    rows = labelled_rows(20)
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=correct_texts(rows)),
        reference=FakeBackend(model="org/reference", texts=correct_texts(rows)),
    )
    gain = result.manifest["attribution"]["training_gain"]
    assert gain["available"] is False
    assert "untuned baseline" in gain["reason"]


def test_operation_and_argument_accuracy_reach_the_manifest(write_split):
    rows = labelled_rows(20)
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=wrong_texts(rows, 4)),
        reference=FakeBackend(model="org/reference", texts=correct_texts(rows)),
    )
    candidate = result.manifest["quality"]["candidate"]
    assert candidate["name_accuracy"]["value"] == pytest.approx(1.0)
    assert candidate["argument_accuracy"]["value"] == pytest.approx(0.8)


# -- liveness gates quality -------------------------------------------------


def test_a_dead_model_never_reaches_the_quality_tier(write_split):
    rows = labelled_rows(8)
    reference = FakeBackend(model="org/reference", texts=correct_texts(rows))
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=[""], returncode=1),
        reference=reference,
    )
    assert result.status is Status.FAILED_SMOKE
    assert result.manifest["quality"]["available"] is False
    # Not merely unscored: the reference was never even run, because a
    # comparison against output that failed to be produced is meaningless.
    assert reference.prompts_seen == []
    assert "reference" not in result.manifest["measurements"]


def test_a_model_that_could_not_run_is_not_reported_as_failed(write_split):
    rows = labelled_rows(8)
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=[""], harness_error="libvulkan.so.1 missing"),
        reference=FakeBackend(model="org/reference", texts=correct_texts(rows)),
    )
    assert result.status is Status.FAILED_HARNESS
    assert result.status is not Status.FAILED_SMOKE
    assert result.manifest["quality"]["available"] is False


def test_a_reference_that_did_not_generate_invalidates_the_comparison(write_split):
    rows = labelled_rows(8)
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=correct_texts(rows)),
        reference=FakeBackend(model="org/reference", texts=[""], harness_error="env missing"),
    )
    assert result.status is Status.FAILED_HARNESS
    # The candidate itself was alive; the failure belongs to the harness.
    assert result.manifest["liveness"]["candidate"]["outcome"] == "passed"
    assert result.manifest["quality"]["available"] is False


def test_backend_that_raises_is_could_not_check_not_a_crash(write_split):
    class ExplodingBackend(FakeBackend):
        def generate(self, prompts, events=None):
            raise RuntimeError("the runtime went away")

    rows = labelled_rows(4)
    result = verify(
        write_split,
        rows,
        candidate=ExplodingBackend(),
        reference=FakeBackend(model="org/reference", texts=correct_texts(rows)),
    )
    assert result.status is Status.FAILED_HARNESS
    assert any(c["outcome"] == "could_not_check" for c in result.manifest["checks"])


# -- liveness is never a quality claim -------------------------------------


def test_a_live_but_wrong_model_is_measured_not_waved_through(write_split):
    # The LoRA run that scored 0.0625 against a 0.5625 base passed every
    # label-free check. Only held-out measurement caught it.
    rows = labelled_rows(64)
    candidate_texts = [call_text("change_background_color", color="always-this") for _ in rows]
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=candidate_texts),
        reference=FakeBackend(model="org/reference", texts=correct_texts(rows)),
        max_conversion_cost=0.05,
    )
    assert result.manifest["liveness"]["candidate"]["outcome"] == "passed"
    assert result.status is Status.FAILED_GATE
    assert result.manifest["quality"]["candidate"]["exact_match"]["value"] < 0.05


def test_without_labels_quality_is_unmeasured_never_verified(write_split):
    rows = [{"prompt": f"do thing {i}"} for i in range(8)]
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=[call_text("a", x="1")]),
        reference=FakeBackend(model="org/reference", texts=[call_text("a", x="1")]),
    )
    assert result.status is Status.UNMEASURED
    assert result.exit_code != 0
    assert result.manifest["quality"]["available"] is False
    assert "not the same as verified" in result.manifest["quality"]["reason"]
    assert result.manifest["attribution"]["conversion_cost"]["available"] is False


# -- the comparison must be like for like ----------------------------------


def test_a_comparison_across_prompt_modes_is_refused(write_split):
    rows = labelled_rows(8)
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=correct_texts(rows)),
        reference=FakeBackend(
            model="org/reference",
            texts=correct_texts(rows),
            prompt_mode=PromptMode.RUNTIME_RENDERED,
        ),
    )
    assert result.status is Status.FAILED_HARNESS
    assert "mode" in result.manifest["harness"]["mismatch"]
    assert result.manifest["attribution"]["conversion_cost"]["available"] is False
    assert result.manifest["quality"]["available"] is False


# -- reference roles --------------------------------------------------------


def test_against_an_untuned_base_neither_quantity_is_attributed(write_split):
    rows = labelled_rows(16)
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=correct_texts(rows)),
        reference=FakeBackend(model="org/base", texts=[call_text("something_else", x="1")]),
        reference_role=ReferenceRole.UNTUNED_BASE,
    )
    # Not PASSED. Quality was measured on both sides, but neither difference
    # could be attributed, so there is nothing a threshold would have judged --
    # and exit 0 for that made the *presence* of a threshold decide whether the
    # run counted as established: the same run exited 0 without one and
    # FAILED_HARNESS with one.
    assert result.status is Status.UNMEASURED
    for name in ("conversion_cost", "training_gain"):
        assert result.manifest["attribution"][name]["available"] is False
        assert "confounds" in result.manifest["attribution"][name]["reason"]


def test_a_conversion_cost_threshold_against_an_untuned_base_is_refused_before_anything_runs(
    write_split,
):
    """No run against an untuned base can apply the threshold: the difference it
    gates confounds training with conversion. Measuring both models first, and
    only then reporting that, spent the whole run on an answer known up front."""
    rows = labelled_rows(16)
    candidate = FakeBackend(texts=correct_texts(rows))
    reference = FakeBackend(model="org/base", texts=[call_text("something_else", x="1")])

    result = verify(
        write_split,
        rows,
        candidate=candidate,
        reference=reference,
        reference_role=ReferenceRole.UNTUNED_BASE,
        max_conversion_cost=0.5,
    )

    assert result.status is Status.FAILED_HARNESS
    assert result.exit_code == 4
    assert candidate.prompts_seen == [] and reference.prompts_seen == []
    refused = [c for c in result.manifest["checks"] if c["name"] == "request"]
    assert len(refused) == 1 and refused[0]["outcome"] == "failed"
    assert "--max-conversion-cost" in refused[0]["detail"]
    assert "confounds training with conversion" in refused[0]["detail"]


def test_a_candidate_indistinguishable_from_its_base_fails_divergence(write_split):
    rows = labelled_rows(16)
    same = correct_texts(rows)
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=same),
        reference=FakeBackend(model="org/base", texts=same),
        reference_role=ReferenceRole.UNTUNED_BASE,
    )
    assert result.status is Status.FAILED_SMOKE
    names = [c["name"] for c in result.manifest["liveness"]["candidate"]["checks"]]
    assert names[-1] == "divergence from baseline"


def test_against_the_float_twin_divergence_is_skipped_with_a_reason(write_split):
    # Agreement with the float twin is the desired outcome of a lossless
    # conversion, so requiring divergence from it would fail a perfect result.
    rows = labelled_rows(16)
    same = correct_texts(rows)
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=same),
        reference=FakeBackend(model="org/reference", texts=same),
    )
    assert result.status is Status.PASSED
    skipped = result.manifest["liveness"]["candidate"]["skipped"]
    assert skipped[0]["name"] == "divergence from baseline"
    assert "float twin" in skipped[0]["reason"]


# -- gates ------------------------------------------------------------------


def test_a_threshold_finer_than_the_interval_is_inconclusive(write_split):
    # The n=64 mistake, mechanised: the instrument is blunter than the question,
    # so the answer is "cannot tell", not "fails".
    rows = labelled_rows(64)
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=wrong_texts(rows, 2)),
        reference=FakeBackend(model="org/reference", texts=correct_texts(rows)),
        max_conversion_cost=0.01,
    )
    assert result.status is Status.INCONCLUSIVE
    assert result.exit_code == 2
    assert result.manifest["gates"][0]["outcome"] == "could_not_check"


@pytest.mark.parametrize(
    ("n", "threshold", "status"),
    [
        (1, 0.0, Status.INCONCLUSIVE),
        (1, 0.5, Status.INCONCLUSIVE),
        (1, 1.0, Status.PASSED),
        (400, 0.0, Status.INCONCLUSIVE),
        (400, 0.0094, Status.INCONCLUSIVE),
        (400, 0.0096, Status.PASSED),
    ],
)
def test_agreement_on_every_row_does_not_prove_a_zero_cost(write_split, n, threshold, status):
    """Audit 2026-12-17 #3: one agreeing row reported 0.0000 ±0.0000, and
    `--max-conversion-cost 0` passed, exit 0."""
    rows = labelled_rows(n)
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=correct_texts(rows)),
        reference=FakeBackend(model="org/reference", texts=correct_texts(rows)),
        max_conversion_cost=threshold,
    )
    assert result.status is status
    gate = result.manifest["gates"][0]
    # With no discordant row the interval reaches z²/(n + z²) on either side.
    assert gate["ci95"] == pytest.approx(Z95**2 / (n + Z95**2), abs=1e-6)
    reach = Z95**2 / (n + Z95**2)
    assert gate["low"] == pytest.approx(-reach, abs=1e-6)
    assert gate["high"] == pytest.approx(reach, abs=1e-6)
    assert f"{-reach:+.4f}..{reach:+.4f}" in gate["detail"] and "±" not in gate["detail"]
    # A positive gate this sample is too small for says how many rows it needs.
    assert ("needs at least" in gate["detail"]) == (status is Status.INCONCLUSIVE and threshold > 0)


def test_a_cost_within_the_threshold_passes(write_split):
    rows = labelled_rows(400)
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=correct_texts(rows)),
        reference=FakeBackend(model="org/reference", texts=correct_texts(rows)),
        max_conversion_cost=0.03,
    )
    assert result.status is Status.PASSED
    assert result.exit_code == 0


def test_without_a_threshold_passed_means_measured_not_good(write_split):
    rows = labelled_rows(16)
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=correct_texts(rows)),
        reference=FakeBackend(model="org/reference", texts=correct_texts(rows)),
    )
    assert result.status is Status.PASSED
    assert result.manifest["gates"][0]["outcome"] == "could_not_check"
    assert "not that it met a bar" in result.manifest["gates"][0]["detail"]


# -- the manifest -----------------------------------------------------------


def test_manifest_records_what_produced_the_numbers(write_split, tmp_path):
    rows = labelled_rows(16)
    model = tmp_path / "model.litertlm"
    model.write_bytes(b"not really a model")
    request = VerifyRequest(model=model, reference="org/reference", data=write_split(rows))
    result = run_verify(
        request,
        backends=BackendPair(
            candidate=FakeBackend(texts=correct_texts(rows)),
            reference=FakeBackend(model="org/reference", texts=correct_texts(rows)),
        ),
    )
    manifest = result.manifest
    assert manifest["schema"] == "litetune.verify/1"
    assert manifest["model"]["sha256"]
    assert manifest["model"]["bytes"] == len(b"not really a model")
    assert manifest["data"]["id"]
    assert manifest["harness"]["prompt_mode"] == "prerendered"
    assert manifest["harness"]["liveness_thresholds"]["repetition_ratio"]
    assert manifest["measurements"]["candidate"]["engine"]["engine"] == "fake"


def test_a_small_split_says_so(write_split):
    rows = labelled_rows(16)
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=correct_texts(rows)),
        reference=FakeBackend(model="org/reference", texts=correct_texts(rows)),
    )
    assert any("below 200" in note for note in result.manifest["limitations"])


def test_a_near_zero_reference_is_flagged_as_unremarkable(write_split):
    rows = labelled_rows(16)
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=correct_texts(rows)),
        reference=FakeBackend(model="org/reference", texts=[call_text("nothing_like_it", x="1")]),
    )
    assert any("at or near zero" in note for note in result.manifest["limitations"])


def test_a_reference_exactly_at_near_zero_is_still_flagged(write_split):
    """`<=` not `<`: `verify.py`'s own near-zero limitation (distinct from
    `_attribute`'s guard, pinned separately below) must fire when the
    reference sits exactly on `NEAR_ZERO`, not only strictly under it.
    """
    rows = labelled_rows(400)
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=correct_texts(rows)),
        reference=FakeBackend(model="org/reference", texts=wrong_texts(rows, 380)),
    )
    quality = result.manifest["quality"]
    assert quality["reference"]["exact_match"]["value"] == pytest.approx(0.05)
    assert any("at or near zero" in note for note in result.manifest["limitations"])


def test_every_run_reports_which_backend_measured_it(write_split):
    rows = labelled_rows(4)
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=correct_texts(rows), backend="npu"),
        reference=FakeBackend(model="org/reference", texts=correct_texts(rows)),
    )
    # The backend that produced the numbers, not the GPU sentence around it.
    # That sentence has been wrong twice, and a test pinning its wording stays
    # green for as long as the wording is wrong -- it only breaks when someone
    # fixes it, which is the wrong way round. Four words of prose are matched
    # here, and they are the four that carry the interpolation.
    #
    # The candidate says `npu` deliberately. Against the double's default this
    # assertion could not fail, because that default is the same word the
    # production `.get(..., "unknown")` falls back to -- so code that ignored
    # the manifest and hardcoded the fallback would have passed.
    backend = result.manifest["measurements"]["candidate"]["engine"]["backend"]
    assert backend == "npu"
    # Not the verb: it now varies with whether anything read the backend back,
    # and this test is about the backend reaching the sentence at all. Pinning
    # the verb here is what the comment above warns against.
    assert any(f"{backend} backend" in note for note in result.manifest["limitations"])


def test_a_cpu_measurement_is_warned_that_the_gpu_is_a_different_executor(write_split):
    """The positive half, and the reason this test exists.

    Before this pair, the only assertion about this limitation was that it
    contained the words "optimistic estimate". Replacing that with a check on
    the backend it names left nothing asserting the warning is emitted at all,
    so a gate keyed on the wrong value silenced it on every real run and passed
    the whole suite. A negative test alone cannot see that: it is satisfied by
    a warning that never appears.
    """
    rows = labelled_rows(4)
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=correct_texts(rows), backend="cpu"),
        reference=FakeBackend(model="org/reference", texts=correct_texts(rows)),
    )

    notes = result.manifest["limitations"]
    gpu_note = next(note for note in notes if "different executor" in note)
    # And it carries no figure, in any notation. Every review finding against
    # the old wording but the first was about a measurement borrowed from
    # another model, task and device that this run has no claim on. `N/M` was
    # how it was written; this file writes counts as "N of M", so pinning the
    # slash alone would wave the same borrowing through in the house style.
    # No digit belongs in the clause at all.
    # `partition`, not `split`: if the separator ever changes this should
    # fail on the assertion with the note printed, not on an IndexError.
    caveat = gpu_note.partition(". ")[2]
    assert not re.search(r"\d", caveat), caveat


def test_an_npu_measurement_still_keeps_the_gpu_warning(write_split):
    """An NPU is a third executor, not the one the caveat is about.

    The condition was written as "already ran on an accelerator" and silenced
    the warning here, which is wrong for the same reason it would be wrong on
    the CPU: the GPU is as different from an NPU as from a CPU, and an NPU
    number predicts GPU behaviour no better. The criterion is whether the run
    was on the GPU itself, not whether it was on something fast.
    """
    rows = labelled_rows(4)
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=correct_texts(rows), backend="npu"),
        reference=FakeBackend(model="org/reference", texts=correct_texts(rows)),
    )

    assert any("different executor" in note for note in result.manifest["limitations"])


def test_a_backend_nobody_established_keeps_the_warning(write_split):
    """`unknown` is not an accelerator, and the caveat is exactly for it.

    A run whose device was never established has not measured what the GPU
    does. Silencing the warning there would read as "this ran somewhere that
    makes the question moot", which is the one thing not known.
    """
    rows = labelled_rows(4)
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=correct_texts(rows)),
        reference=FakeBackend(model="org/reference", texts=correct_texts(rows)),
    )

    assert any("different executor" in note for note in result.manifest["limitations"])


def test_a_litertlm_run_on_its_own_gpu_backend_is_told_nothing_about_it(write_split):
    """The one measurement that answers the caveat, and the only one silenced.

    The sentence is about litert-lm's on-device text executor. A litert-lm run
    on that executor has measured it, so repeating "the GPU backend is a
    different executor" directly after naming the gpu backend it used would be
    worse than noise. Every other case keeps the caveat, including a torch
    `cuda` run: `backend` holds two vocabularies under one key, and a
    transformers measurement on cuda says least of all about litert-lm's GPU.

    And only a run that *established* it ran there. `verify --backend gpu`
    reaches this branch on macOS when the kernel shows the candidate's process
    doing GPU work; the sentence is then replaced, not dropped -- see
    `test_an_observed_gpu_run_replaces_the_caveat_rather_than_dropping_it`.
    """

    class LiteRtLmOnGpu(FakeBackend):
        def describe(self) -> dict:
            return {"engine": "litert-lm", "backend": "gpu", BACKEND_OBSERVED: True}

    rows = labelled_rows(4)
    result = verify(
        write_split,
        rows,
        candidate=LiteRtLmOnGpu(texts=correct_texts(rows)),
        reference=FakeBackend(model="org/reference", texts=correct_texts(rows)),
    )

    notes = result.manifest["limitations"]
    assert any("measured on the gpu backend of litert-lm" in note for note in notes)
    assert not any("different executor" in note for note in notes)


def test_a_gpu_backend_nobody_read_back_keeps_the_caveat(write_split):
    """A flag is not a measurement, and this is the trap that was armed.

    `describe()["backend"]` carries a device the run read back on the
    transformers side and the flag it passed on the litert-lm side. Reading
    the second as the first would, the day a `--backend gpu` flag exists, put
    "measured on the gpu backend of litert-lm" into a manifest on the strength
    of the ask. See `evaluate.BACKEND_OBSERVED` for what an ask is worth.

    Same describe() as the test above but for the one key, and the caveat has
    to survive.
    """

    class ClaimsGpu(FakeBackend):
        def describe(self) -> dict:
            return {"engine": "litert-lm", "backend": "gpu", BACKEND_OBSERVED: False}

    rows = labelled_rows(4)
    result = verify(
        write_split,
        rows,
        candidate=ClaimsGpu(texts=correct_texts(rows)),
        reference=FakeBackend(model="org/reference", texts=correct_texts(rows)),
    )

    notes = result.manifest["limitations"]
    # Asked for litert-lm's GPU and not shown to have used it: the doubt is
    # whether it ran there, not which executor it predicts.
    assert any("may not be a GPU number" in note for note in notes)
    assert not any("different executor" in note for note in notes)


def test_a_truthy_answer_that_is_not_true_keeps_the_caveat(write_split):
    """`is True`, not `bool(...)`, and this is what tells them apart.

    Replacing the check with `bool(...)` passes every other test here: they
    cover `True`, `False` and absent, and all three agree under either
    spelling. The population that can reach this branch at all is third-party
    backends -- litetune's own three all answer `False` -- and a backend
    writing `"no"` or `"unverified"` is exactly the caller `verify.py` already
    reasons about when it refuses to trust a `.get` default.
    """

    class SaysYes(FakeBackend):
        def describe(self) -> dict:
            return {"engine": "litert-lm", "backend": "gpu", BACKEND_OBSERVED: "yes"}

    rows = labelled_rows(4)
    result = verify(
        write_split,
        rows,
        candidate=SaysYes(texts=correct_texts(rows)),
        reference=FakeBackend(model="org/reference", texts=correct_texts(rows)),
    )

    notes = result.manifest["limitations"]
    # Asked for litert-lm's GPU and not shown to have used it: the doubt is
    # whether it ran there, not which executor it predicts.
    assert any("may not be a GPU number" in note for note in notes)
    assert not any("different executor" in note for note in notes)
    assert any("asked litert-lm for its gpu backend" in note for note in notes)


def test_the_shipped_runtime_backend_on_a_gpu_flag_keeps_the_caveat(write_split, tmp_path):
    """The real backend, not a double, on the flag this all exists for.

    Every other test on this branch hand-writes a `describe()`. This one asks
    `LiteRtLmBackend` itself, so that flipping its answer to `True` -- which
    re-arms the whole defect -- cannot stay green.
    """
    rows = labelled_rows(4)
    candidate = LiteRtLmBackend(model=tmp_path / "m.litertlm", backend_flag="gpu")
    described = candidate.describe()
    assert (described["engine"], described["backend"]) == ("litert-lm", "gpu")
    assert described[BACKEND_OBSERVED] is False

    # And what that produces where it matters.
    class ShippedDescribe(FakeBackend):
        def describe(self) -> dict:
            return described

    result = verify(
        write_split,
        rows,
        candidate=ShippedDescribe(texts=correct_texts(rows)),
        reference=FakeBackend(model="org/reference", texts=correct_texts(rows)),
    )
    notes = result.manifest["limitations"]
    # Asked for litert-lm's GPU and not shown to have used it: the doubt is
    # whether it ran there, not which executor it predicts.
    assert any("may not be a GPU number" in note for note in notes)
    assert not any("different executor" in note for note in notes)
    assert not any("measured on the gpu backend" in note for note in notes)


def test_a_backend_that_omits_the_observed_key_keeps_the_caveat(write_split):
    """The default is "not established", not "true".

    A third-party backend, or one written before this key existed, says
    nothing about it. Reading that silence as an observation is the same
    mistake as reading a flag as one.
    """

    class SaysNothing(FakeBackend):
        def describe(self) -> dict:
            return {"engine": "litert-lm", "backend": "gpu"}

    rows = labelled_rows(4)
    result = verify(
        write_split,
        rows,
        candidate=SaysNothing(texts=correct_texts(rows)),
        reference=FakeBackend(model="org/reference", texts=correct_texts(rows)),
    )

    # Asked for litert-lm's GPU and not shown to have used it: the doubt is
    # whether it ran there, not which executor it predicts.
    assert any("may not be a GPU number" in note for note in result.manifest["limitations"])
    assert not any("different executor" in note for note in result.manifest["limitations"])


def test_a_backend_that_reports_a_null_device_does_not_crash_the_run(write_split):
    """`verify` promises never to raise, and `.get(key, default)` does not help.

    A default covers an absent key, not a key present with a null value.
    `GenerationBackend.describe()` is a Protocol returning `dict[str, Any]`, so
    a third-party backend may well put `None` there -- the first-party ones map
    it to the unknown sentinel precisely because it happens. Before this was
    guarded the value went into an f-string and read "the None backend"; once
    the gate started calling `.lower()` on it, it became an AttributeError out
    of `run_verify`, outside any guard.
    """

    class NullDevice(FakeBackend):
        def describe(self) -> dict:
            return {"engine": "custom", "backend": None}

    rows = labelled_rows(4)
    result = verify(
        write_split,
        rows,
        candidate=NullDevice(texts=correct_texts(rows)),
        reference=FakeBackend(model="org/reference", texts=correct_texts(rows)),
    )

    assert any("measured on the unknown backend" in n for n in result.manifest["limitations"])


def test_some_other_engine_on_a_gpu_keeps_the_warning(write_split):
    """The engine half of the pair, which nothing else varies.

    Three tests vary the backend and hold the engine at something that is not
    litert-lm, so a gate that dropped the engine check entirely and asked only
    `backend != "gpu"` passed all of them. Both reviewers found that by
    mutation. This is the case that separates the two: a backend named `gpu`
    under an engine that is not litert-lm has not measured litert-lm's text
    executor, so the caveat stands.
    """

    class SomeoneElsesGpu(FakeBackend):
        def describe(self) -> dict:
            return {"engine": "vllm", "backend": "gpu"}

    rows = labelled_rows(4)
    result = verify(
        write_split,
        rows,
        candidate=SomeoneElsesGpu(texts=correct_texts(rows)),
        reference=FakeBackend(model="org/reference", texts=correct_texts(rows)),
    )

    notes = result.manifest["limitations"]
    # And "asked for", not "measured on": this double reads nothing back, so
    # the stem says what it did -- ask. The caveat below is the assertion this
    # test exists for; the stem is here because both used to say "measured on"
    # whatever the evidence was.
    assert any("asked vllm for its gpu backend" in note for note in notes)
    assert any("different executor" in note for note in notes)


def test_a_torch_cuda_run_keeps_the_warning_about_litertlms_gpu(write_split):
    """cuda is a torch device, not litert-lm's `--backend=gpu`.

    They are two vocabularies under one manifest key, overlapping only at
    `cpu`. Treating them as the same word would silence the caveat for the
    measurement that establishes least about the executor it describes.
    """

    class TransformersOnCuda(FakeBackend):
        def describe(self) -> dict:
            return {"engine": "transformers", "backend": "cuda"}

    rows = labelled_rows(4)
    result = verify(
        write_split,
        rows,
        candidate=TransformersOnCuda(texts=correct_texts(rows)),
        reference=FakeBackend(model="org/reference", texts=correct_texts(rows)),
    )

    assert any("different executor" in note for note in result.manifest["limitations"])


def test_missing_held_out_file_is_an_error_not_a_verdict(tmp_path):
    request = VerifyRequest(
        model=tmp_path / "model.litertlm",
        reference="org/reference",
        data=tmp_path / "absent.jsonl",
    )
    result = run_verify(
        request,
        backends=BackendPair(candidate=FakeBackend(), reference=FakeBackend()),
    )
    assert result.status is Status.ERROR
    assert result.manifest["checks"][0]["outcome"] == "could_not_check"


def test_limit_reaches_the_backends(write_split):
    rows = labelled_rows(20)
    candidate = FakeBackend(texts=[call_text("change_background_color", color="c0")])
    reference = FakeBackend(model="org/reference", texts=[call_text("x", y="1")])
    data = write_split(rows)
    result = run_verify(
        VerifyRequest(model=Path("m.litertlm"), reference="r", data=data, limit=5),
        backends=BackendPair(candidate=candidate, reference=reference),
    )
    assert len(candidate.prompts_seen[0]) == 5
    assert result.manifest["data"]["limit"] == 5


def test_a_decoding_parameter_only_one_side_received_is_named(write_split):
    # The pinned runtime CLI takes no decoding flags, so the two sides declare
    # the same decoding while only one of them was handed it. That gap belongs
    # in the report rather than in a comment nobody reads.
    # Declared as a field, not as a key in `describe()`. Read from the dict this
    # defaulted to None on both sides for any backend that omitted it, so the
    # two compared equal and the limitation disappeared.
    class RuntimeLikeBackend(FakeBackend):
        def describe(self) -> dict:
            return {"engine": "fake-runtime", "backend": "cpu"}

    class LibraryLikeBackend(FakeBackend):
        def describe(self) -> dict:
            return {"engine": "fake-library", "backend": "cpu"}

    rows = labelled_rows(8)
    result = verify(
        write_split,
        rows,
        candidate=RuntimeLikeBackend(texts=correct_texts(rows), decode_enforced=False),
        reference=LibraryLikeBackend(
            model="org/reference", texts=correct_texts(rows), decode_enforced=True
        ),
    )
    assert any("token limit is unverified" in note for note in result.manifest["limitations"])


def test_the_decoding_parameter_limitation_counts_unterminated_candidate_generations(write_split):
    """README's *Decoding parameters reach only one side* bullet says the
    manifest states this "and counts unterminated generations" -- the count
    is `loose = unterminated_count(candidate)` in the same limitation the
    test above pins a different clause of. Nothing pinned the count itself:
    `loose` forced to `0` or to `candidate.n` still reads as a well-formed
    sentence and survives the test above, which only asserts "token limit is
    unverified" is present. 3 of 8 candidate generations lack a terminator
    here; the other 5 carry one.
    """

    class RuntimeLikeBackend(FakeBackend):
        def describe(self) -> dict:
            return {"engine": "fake-runtime", "backend": "cpu"}

    class LibraryLikeBackend(FakeBackend):
        def describe(self) -> dict:
            return {"engine": "fake-library", "backend": "cpu"}

    rows = labelled_rows(8)
    candidate_texts = correct_texts(rows)
    for i in range(3, 8):
        candidate_texts[i] += "<eos>"

    result = verify(
        write_split,
        rows,
        candidate=RuntimeLikeBackend(texts=candidate_texts, decode_enforced=False),
        reference=LibraryLikeBackend(
            model="org/reference", texts=correct_texts(rows), decode_enforced=True
        ),
    )
    assert any("3 of 8" in note for note in result.manifest["limitations"]), result.manifest[
        "limitations"
    ]


def test_an_unknown_scorer_is_refused_before_anything_runs():
    """The scorer decides what "correct" means; litetune will not guess it.

    Refused in `__post_init__` rather than at the scoring call, which happens
    after both sides have generated — several minutes and a provisioned
    environment later, for a typo.
    """
    from litetune.evaluate import DataError
    from litetune.verify import VerifyRequest

    with pytest.raises(DataError, match="unknown scorer 'bleu'"):
        VerifyRequest(
            model=Path("m.litertlm"),
            reference="checkpoint",
            data=Path("held.jsonl"),
            scorer="bleu",
        )


def test_an_unasked_scorer_is_left_for_the_rows_to_choose():
    """No default: `run_verify` chooses from the rows (`choose_scorer`), and the
    manifest names the one it chose and how (tests/test_scorer_choice.py)."""
    from litetune.verify import VerifyRequest

    request = VerifyRequest(
        model=Path("m.litertlm"),
        reference="checkpoint",
        data=Path("held.jsonl"),
    )
    assert request.scorer is None


# -- a trailing terminator is termination, not part of the answer ----------


def test_exact_text_forgives_the_terminator_the_reference_backend_leaves_on(write_split):
    """The transformers reference decodes with skip_special_tokens=False so the
    liveness tier can see leakage. Under `exact-text` that trailing marker is
    not part of the answer -- liveness already treats one as normal termination
    -- and it must not turn a right answer into a wrong one.

    Found by the first end-to-end exact-text measurement: a reference that
    scores 0.6933 measured 0.0000 because every generation ended in `<eos>`,
    while the runtime side, which strips it, measured 0.6767. The tool reported
    a *resolved* conversion cost of -0.6767 across 406 discordant pairs; after
    the fix the same artifacts give an unresolved +0.0167 ±0.0201 across 38.

    The two sides carry *different* markers here on purpose. They are different
    decoders, and the normalisation has to be invariant to which one strips
    what -- with the candidate left bare, half of it is untested.
    """
    rows = text_rows(40)
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=[r["target"] + "<end_of_turn>" for r in rows]),
        reference=FakeBackend(model="org/reference", texts=[r["target"] + "<eos>" for r in rows]),
        scorer="exact-text",
    )
    quality = result.manifest["quality"]
    assert quality["reference"]["exact_match"]["value"] == pytest.approx(1.0)
    assert quality["candidate"]["exact_match"]["value"] == pytest.approx(1.0)
    # Label-free, and silently wrong before this: it read 0.0 for two models
    # that agreed on every prompt.
    assert quality["agreement_with_reference"]["value"] == pytest.approx(1.0)
    assert result.manifest["attribution"]["conversion_cost"]["value"] == pytest.approx(0.0)


def test_a_target_that_ends_in_a_terminator_is_held_to_the_same_convention(write_split):
    """A constructed case, not a measured one: `</s>` is a strikethrough close
    tag as well as a terminator, so a markup task carries one at the END of a
    legitimate answer. Trimming generations but not targets would mirror the
    bug onto that axis. The reference additionally leaks `<eos>` the way the
    real transformers decoder does, so the "beyond the target's own markers"
    branch is exercised end-to-end rather than at the scorer alone.
    """
    rows = markup_rows(40)
    answers = [r["target"] for r in rows]
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=answers),
        reference=FakeBackend(model="org/reference", texts=[a + "<eos>" for a in answers]),
        scorer="exact-text",
    )
    assert result.manifest["quality"]["candidate"]["exact_match"]["value"] == pytest.approx(1.0)
    assert result.manifest["quality"]["reference"]["exact_match"]["value"] == pytest.approx(1.0)


def test_a_model_that_drops_the_targets_own_marker_is_scored_wrong(write_split):
    """The mirror of the case above, end-to-end: a candidate that drops the
    target's own `</s>` is wrong on every row, even though the reference --
    which reproduces the target and leaks its own decoder's `<eos>` beyond it
    -- is right on all of them. Quality is measured, not refused: `available`
    is True, and the run fails the gate on a real difference rather than
    coming back could-not-check.
    """
    rows = markup_rows(40)
    candidate_texts = [r["target"].removesuffix("</s>") for r in rows]
    reference_texts = [r["target"] + "<eos>" for r in rows]
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=candidate_texts),
        reference=FakeBackend(model="org/reference", texts=reference_texts),
        scorer="exact-text",
        max_conversion_cost=0.05,
    )
    quality = result.manifest["quality"]
    assert quality["available"] is True
    assert quality["candidate"]["exact_match"]["value"] == pytest.approx(0.0)
    assert quality["reference"]["exact_match"]["value"] == pytest.approx(1.0)
    assert result.status is Status.FAILED_GATE


def test_two_sides_that_genuinely_differ_are_scored_not_refused(write_split):
    """A real disagreement between the two sides must still be scored.

    A reference that emits a constant one-character tail on every row is not a
    decoder leaking its own marker -- it is a model that differs from the
    candidate. Quality is measured (`available` is True); a tool that refused
    here would be asserting a cause -- "this is a decoding convention, not a
    model difference" -- it never established.

    The reference is `TransformersLikeBackend`, not the plain `FakeBackend`:
    with `describe()["engine"] == "fake"` the terminator-recognition check is
    unreachable by scoping alone, which is exactly what
    `test_a_fake_reference_backend_does_not_trip_the_terminator_check` already
    covers, and this test's name would otherwise be true for the wrong reason.
    The tail is a genuine `<eos>`-terminated difference -- the reference is
    recognisably terminated -- so what is scored, and not refused, is the
    disagreement itself.
    """
    rows = text_rows(40)
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=[r["target"] for r in rows]),
        reference=TransformersLikeBackend(
            model="org/reference", texts=[r["target"] + ".<eos>" for r in rows]
        ),
        scorer="exact-text",
    )
    quality = result.manifest["quality"]
    assert quality["available"] is True
    assert quality["candidate"]["exact_match"]["value"] == pytest.approx(1.0)
    assert quality["reference"]["exact_match"]["value"] == pytest.approx(0.0)
    assert result.status is not Status.FAILED_HARNESS


class CpuCandidateBackend(FakeBackend):
    """A candidate that names a device, the way `LiteRtLmBackend` does with its
    `--backend` flag. `FakeBackend` itself reports `UNKNOWN_BACKEND`, which is
    not a device and so cannot differ from one."""

    def describe(self) -> dict:
        return {"engine": "litert-lm", "backend": "cpu"}


class TransformersLikeBackend(FakeBackend):
    """A reference that describes itself the way `HuggingFaceBackend` does.

    The refusal below is scoped to `describe()["engine"] == "transformers"`, so
    triggering or dodging it needs a fake that carries that engine name --
    `FakeBackend` itself reports "fake" and must never trip it.
    """

    def describe(self) -> dict:
        return {"engine": "transformers", "backend": "cpu"}


class CudaReferenceBackend(TransformersLikeBackend):
    """A reference that resolved to cuda, as `HuggingFaceBackend` now can."""

    def describe(self) -> dict:
        return {"engine": "transformers", "backend": "cuda"}


def test_a_cross_device_comparison_is_annotated_and_still_measured(write_split):
    """By default the candidate runs on litert-lm's CPU backend and the
    reference resolves its own device, so on a GPU box the "cost of
    conversion" carries a hardware difference too. Recorded, not refused:
    refusing would leave a GPU box unable to verify at all, which is worse
    than a number that says what else is in it.
    """
    rows = text_rows(200)
    result = verify(
        write_split,
        rows,
        candidate=CpuCandidateBackend(texts=[r["target"] for r in rows]),
        reference=CudaReferenceBackend(
            model="org/reference", texts=[r["target"] + "<end_of_turn>\n<eos>" for r in rows]
        ),
        scorer="exact-text",
    )

    assert result.status is Status.PASSED
    note = result.manifest["harness"]["device_mismatch"]
    assert "cpu" in note and "cuda" in note
    assert note in result.manifest["limitations"]
    assert result.manifest["harness"]["equivalent"] is True


def test_two_points_on_the_same_device_carry_no_such_note(write_split):
    rows = text_rows(200)
    result = verify(
        write_split,
        rows,
        candidate=CpuCandidateBackend(texts=[r["target"] for r in rows]),
        reference=TransformersLikeBackend(
            model="org/reference", texts=[r["target"] + "<end_of_turn>\n<eos>" for r in rows]
        ),
        scorer="exact-text",
    )

    assert result.status is Status.PASSED
    assert "device_mismatch" not in result.manifest["harness"]


def _fake_reference_run(
    rows, *, probe_stdout: str, probe_returncode: int = 0, run_report: dict | None = None
):
    """A `StageEnv.run` double answering both calls a real `HuggingFaceBackend`
    makes: the device probe (`-c`), then the generation script. `run_report`,
    when given, is what the script writes about its own run."""

    def fake_run(self, args, timeout=3600, **kwargs):
        if args[1] == "-c":
            return subprocess.CompletedProcess(args, probe_returncode, probe_stdout, "")
        spec = json.loads(Path(args[2]).read_text())
        if run_report is not None:
            Path(spec["run_report"]).write_text(json.dumps(run_report), encoding="utf-8")
        Path(spec["out"]).write_text(
            "\n".join(
                json.dumps({"index": i, "text": rows[i]["target"] + "<end_of_turn>\n<eos>"})
                for i in range(len(rows))
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(args, 0, "", "")

    return fake_run


def _ready_train_env(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))
    mark_provisioned(envs.TRAIN)


def test_an_unanswered_reference_probe_reaches_the_manifest(write_split, monkeypatch, tmp_path):
    """`tune.py` records a limitation when its own device probe cannot answer
    (see `run_tune`); the reference side asks the identical question through
    the identical `envs.resolve_device` and used to drop the answer after
    `events.note`, which `--json` never captures."""
    _ready_train_env(monkeypatch, tmp_path)
    rows = text_rows(5)
    monkeypatch.setattr(
        envs.StageEnv, "run", _fake_reference_run(rows, probe_stdout="", probe_returncode=1)
    )

    result = verify(
        write_split,
        rows,
        candidate=CpuCandidateBackend(texts=[r["target"] for r in rows]),
        reference=HuggingFaceBackend(model="org/reference", auto_provision=False),
        scorer="exact-text",
    )

    assert any(
        "could not answer" in text and "reference run's device was not established" in text
        for text in result.manifest["limitations"]
    )


def test_a_reference_cuda_build_with_no_device_reaches_the_manifest(
    write_split, monkeypatch, tmp_path
):
    """The other half of the same asymmetry: `tune.py` also records a
    limitation when a CUDA build answers "cpu" because it cannot reach the
    device it was built against, and the reference side used to say nothing
    at all -- an ordinary `cpu` backend in the manifest, indistinguishable
    from a laptop with no GPU."""
    _ready_train_env(monkeypatch, tmp_path)
    rows = text_rows(5)
    answer = probe_answer("cpu", cuda_build="12.4", device_count=0)
    monkeypatch.setattr(envs.StageEnv, "run", _fake_reference_run(rows, probe_stdout=answer))

    result = verify(
        write_split,
        rows,
        candidate=CpuCandidateBackend(texts=[r["target"] for r in rows]),
        reference=HuggingFaceBackend(model="org/reference", auto_provision=False),
        scorer="exact-text",
    )

    assert any(
        "CUDA 12.4 build" in text and "0 devices" in text for text in result.manifest["limitations"]
    )


def _verify_with_reference_report(write_split, monkeypatch, tmp_path, run_report):
    """`verify` with a real `HuggingFaceBackend` whose script wrote `run_report`."""
    _ready_train_env(monkeypatch, tmp_path)
    rows = text_rows(5)
    answer = probe_answer("cpu")
    monkeypatch.setattr(
        envs.StageEnv, "run", _fake_reference_run(rows, probe_stdout=answer, run_report=run_report)
    )
    return verify(
        write_split,
        rows,
        candidate=CpuCandidateBackend(texts=[r["target"] for r in rows]),
        reference=HuggingFaceBackend(model="org/reference", auto_provision=False),
        scorer="exact-text",
    )


def test_settings_the_reference_left_out_are_named_in_the_manifest(
    write_split, monkeypatch, tmp_path
):
    """Qwen2.5-0.5B-Instruct's `generation_config.json` asks for
    `repetition_penalty: 1.1`, and the reference decodes greedily without it.
    A reader comparing this reference with another harness's run of the same
    checkpoint has to be told. Each value is written as JSON, so a string
    reads as one."""
    left_out = {"repetition_penalty": 1.1, "dola_layers": "low"}
    result = _verify_with_reference_report(
        write_split,
        monkeypatch,
        tmp_path,
        {"device": "cpu", "generation_settings_not_applied": left_out},
    )

    engine = result.manifest["measurements"]["reference"]["engine"]
    assert engine["generation_settings_not_applied"] == left_out
    named = [
        t
        for t in result.manifest["limitations"]
        if 'dola_layers="low", repetition_penalty=1.1' in t
    ]
    assert len(named) == 1


def test_nothing_is_said_when_the_reference_left_no_setting_out(write_split, monkeypatch, tmp_path):
    # A report with no record at all names nothing either: there is nothing to name.
    unrecorded = _verify_with_reference_report(
        write_split, monkeypatch, tmp_path, {"device": "cpu"}
    )
    none_left_out = _verify_with_reference_report(
        write_split,
        monkeypatch,
        tmp_path,
        {"device": "cpu", "generation_settings_not_applied": {}},
    )

    assert none_left_out.manifest["limitations"] == unrecorded.manifest["limitations"]
    assert not any("generation config" in t for t in unrecorded.manifest["limitations"])


def test_a_reference_whose_terminator_is_unknown_is_not_a_conversion_cost(write_split):
    """The gate this check exists to close.

    Before it: a reference whose only defect is ending in a marker
    `harness.terminators` does not list scored 0.0000 under `exact-text` --
    the unrecognised suffix stayed attached to its "core" and never matched a
    bare target -- while a genuinely mediocre candidate, right on 60% of rows,
    scored above it. `paired_difference` read that as a *resolved* conversion
    cost of -0.6000 +/-0.1074, and a 0.05 gate read "within 0.0500" and exited
    0: a model that lost 40% of its accuracy, shipped clean.
    """
    rows = text_rows(200)
    candidate_texts = [r["target"] for r in rows[:120]] + ["not the label"] * 80
    reference_texts = [r["target"] + "<|assistant_end|>" for r in rows]
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=candidate_texts),
        reference=TransformersLikeBackend(model="org/reference", texts=reference_texts),
        scorer="exact-text",
        max_conversion_cost=0.05,
    )
    assert result.status is Status.FAILED_HARNESS
    assert result.manifest["quality"]["available"] is False
    assert not any(gate.get("outcome") == "passed" for gate in result.manifest["gates"])


def test_the_refusal_records_its_evidence_and_withdraws_attribution(write_split):
    """Four independent mutants survive without this: `first_unrecognised_tail`
    forced to `""`, `generations_ran` forced to `0`, `observed["terminators"]`
    forced to `[]`, and deleting the line that sets
    `run.manifest["attribution"] = _unattributable(detail)` -- which makes
    `attribution` *absent* from the manifest rather than present-and-unavailable,
    so a consumer reading it gets a `KeyError` instead of an explicit "not
    measured".
    """
    from litetune.metrics import TERMINATORS

    rows = text_rows(40)
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=[r["target"] for r in rows]),
        reference=TransformersLikeBackend(
            model="org/reference", texts=[r["target"] + "<|assistant_end|>" for r in rows]
        ),
        scorer="exact-text",
    )
    assert result.status is Status.FAILED_HARNESS
    check = next(
        c for c in result.manifest["checks"] if c["name"] == "reference terminator recognised"
    )
    assert "<|assistant_end|>" in check["observed"]["first_unrecognised_tail"]
    assert check["observed"]["generations_ran"] == 40
    assert check["observed"]["terminators"] == list(TERMINATORS)
    assert result.manifest["attribution"]["conversion_cost"]["available"] is False


def test_a_reference_that_did_not_finish_is_reported_as_such_not_as_a_bad_vocabulary(
    write_split,
):
    """Ordering: the reference's own liveness tier judges before the vocabulary does.

    A generation that never ran carries no text, so it can never have had a
    terminator trimmed. If the unrecognised-terminator check ran first, a
    reference that simply failed to finish would be reported as one whose turn
    marker this tool does not know -- a claim about a vocabulary made from a
    run that produced nothing. The tier above rejects any failed generation, so
    at the check's own line every generation it sees has run; the `g.ok` filter
    there is what keeps its population the same as `terminators_trimmed`'s
    rather than a live guard.
    """
    rows = text_rows(40)

    class LastGenerationNeverRan(TransformersLikeBackend):
        def generate(self, prompts, events=None):
            generations = super().generate(prompts, events=events)
            last = generations[-1]
            return [
                *generations[:-1],
                Generation(index=last.index, prompt=last.prompt, harness_error="did not run"),
            ]

    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=[r["target"] for r in rows]),
        reference=LastGenerationNeverRan(
            model="org/reference",
            texts=[r["target"] + "<|assistant_end|>" for r in rows],
        ),
        scorer="exact-text",
    )
    assert result.status is Status.FAILED_HARNESS
    names = [check["name"] for check in result.manifest["checks"]]
    assert "reference is comparable" in names
    assert "reference terminator recognised" not in names


def test_one_recognised_generation_does_not_vouch_for_the_rest(write_split):
    """The evidence is per generation, not an all-or-nothing aggregate.

    An earlier form of this check refused only when *no* generation had a
    terminator trimmed. A reference ending in an unlisted `<|assistant_end|>`
    on 199 of 200 rows and, by accident, a recognised `<eos>` on the last one
    passed that test and reproduced the whole failure: reference 0.005,
    candidate 0.600, a resolved conversion cost of -0.595, exit 0. One row
    cannot speak for the other 199.
    """
    rows = text_rows(200)
    candidate_texts = [r["target"] for r in rows[:120]] + ["not the label"] * 80
    reference_texts = [r["target"] + "<|assistant_end|>" for r in rows[:-1]]
    reference_texts.append(rows[-1]["target"] + "<eos>")
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=candidate_texts),
        reference=TransformersLikeBackend(model="org/reference", texts=reference_texts),
        scorer="exact-text",
        max_conversion_cost=0.05,
    )
    assert result.status is Status.FAILED_HARNESS
    assert result.manifest["quality"]["available"] is False
    assert not any(gate.get("outcome") == "passed" for gate in result.manifest["gates"])
    observed = next(
        check["observed"]
        for check in result.manifest["checks"]
        if check["name"] == "reference terminator recognised"
    )
    assert observed["unterminated"] == 199
    assert observed["generations_ran"] == 200


def test_a_reference_that_sometimes_runs_to_the_token_bound_is_still_scored(write_split):
    """The threshold is what separates a short vocabulary from a long answer.

    A generation that hit the token bound carries no terminator either, and
    the text cannot tell the two apart -- which is why this is a share with a
    named threshold recorded beside the other liveness numbers rather than a
    per-row verdict. README's own run had 8 of 640 reach the bound; two of two
    hundred here must not cost the measurement.

    Under the threshold, nothing about this run is reported beyond the ordinary
    limitations -- no check and no extra note naming the 2 unterminated rows.
    The limitation count is asserted, not the absence of one wording: a
    withdrawn version of this file once reported such a note, and a test that
    only checks a given phrase is gone stays green if the same note comes back
    under different wording.
    """
    rows = text_rows(200)
    reference_texts = [r["target"] + "<end_of_turn>\n<eos>" for r in rows[:-2]]
    reference_texts += ["an answer that was still going when the bound cut it"] * 2
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=[r["target"] for r in rows]),
        reference=TransformersLikeBackend(model="org/reference", texts=reference_texts),
        scorer="exact-text",
    )
    assert result.status is Status.PASSED
    assert not [
        check
        for check in result.manifest["checks"]
        if check["name"] == "reference terminator recognised"
    ]
    # 6 limitations: the inferred prompt mode, the rendering check the supplied
    # backends could not run, the candidate backend's supplied-vs-resolved mode
    # mismatch, the CPU-vs-GPU note, the candidate that records no source (no
    # source.json beside it), and the unresolved-difference note from the
    # paired comparison. Any seventh -- regardless of wording -- would be a
    # sub-threshold terminator note that must not exist.
    assert len(result.manifest["limitations"]) == 6, result.manifest["limitations"]
    limitations = result.manifest["limitations"]
    assert any("not shown to be the candidate's source" in t for t in limitations)


def test_a_reference_just_over_the_unterminated_share_threshold_is_refused(write_split):
    """`max_unterminated_share` survives being set to 0.99: every fixture for
    this check elsewhere sits at an extreme -- about 1% (still scored, see
    the test above) or effectively 100% (refused). 15 of 100 is just over the
    shipped 0.10 default (`LivenessThresholds.max_unterminated_share`,
    asserted below), and nothing else here proves that boundary.
    """
    from litetune.liveness import DEFAULT_THRESHOLDS

    assert DEFAULT_THRESHOLDS.max_unterminated_share == 0.10

    rows = text_rows(100)
    reference_texts = [r["target"] + "<|assistant_end|>" for r in rows[:15]]
    reference_texts += [r["target"] + "<eos>" for r in rows[15:]]
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=[r["target"] for r in rows]),
        reference=TransformersLikeBackend(model="org/reference", texts=reference_texts),
        scorer="exact-text",
    )
    assert result.status is Status.FAILED_HARNESS
    check = next(
        c for c in result.manifest["checks"] if c["name"] == "reference terminator recognised"
    )
    assert check["outcome"] == "could_not_check"
    assert check["observed"]["unterminated"] == 15
    assert check["observed"]["unterminated_share"] == pytest.approx(0.15)


def test_a_reference_exactly_at_the_unterminated_share_threshold_is_scored_not_refused(
    write_split,
):
    """`>` not `>=`: a share landing exactly on `max_unterminated_share`'s
    default must not trip the refusal. 10 of 100 sits exactly on the shipped
    0.10 default; the sibling above proves 15 of 100 refuses, and nothing
    else here proves this side of the same boundary.
    """
    from litetune.liveness import DEFAULT_THRESHOLDS

    assert DEFAULT_THRESHOLDS.max_unterminated_share == 0.10

    rows = text_rows(100)
    reference_texts = [r["target"] + "<|assistant_end|>" for r in rows[:10]]
    reference_texts += [r["target"] + "<eos>" for r in rows[10:]]
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=[r["target"] for r in rows]),
        reference=TransformersLikeBackend(model="org/reference", texts=reference_texts),
        scorer="exact-text",
    )
    assert result.status is Status.PASSED


def test_a_healthy_gemma_reference_is_not_refused(write_split):
    """The guard against the refusal firing on a healthy reference.

    Two markers here -- a chat template's close in front of the tokenizer's
    own eos. A reference that trimmed anything has a recognised terminator and
    must not be refused as if its marker were absent from the vocabulary.
    Measured, gemma-3-270m-it returns one marker rather than two, because
    `<end_of_turn>` is in its `eos_token_id` and generation stops there; the
    two-marker shape is the harder case and the one worth pinning.
    """
    rows = text_rows(40)
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=[r["target"] for r in rows]),
        reference=TransformersLikeBackend(
            model="org/reference", texts=[r["target"] + "<end_of_turn>\n<eos>" for r in rows]
        ),
        scorer="exact-text",
    )
    assert result.status is Status.PASSED
    assert result.manifest["quality"]["available"] is True


def test_a_fake_reference_backend_does_not_trip_the_terminator_check(write_split):
    """Scoped to the `transformers` engine specifically.

    Without that scoping, every fixture in this file that uses the default
    `FakeBackend` -- none of which ends its generations in a terminator at all
    -- would have to grow one just to keep passing.
    """
    rows = text_rows(40)
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=[r["target"] for r in rows]),
        reference=FakeBackend(model="org/reference", texts=[r["target"] for r in rows]),
        scorer="exact-text",
    )
    assert result.status is Status.PASSED
    assert result.manifest["quality"]["available"] is True


def test_targets_that_carry_a_turn_marker_are_named_as_a_limitation(write_split):
    """Observable from the targets alone, so it names a fact about the data,
    not a claim about either model."""
    rows = markup_rows(40)  # every target ends in </s>, a real terminator
    answers = [r["target"] for r in rows]
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=answers),
        reference=FakeBackend(model="org/reference", texts=answers),
        scorer="exact-text",
    )
    assert any(
        "40 of 40 held-out targets end in a turn marker" in note
        for note in result.manifest["limitations"]
    )


def test_targets_that_carry_a_turn_marker_are_named_when_the_rows_chose_exact_text(write_split):
    """The limitation reads the scorer the run uses, not the one asked: with no
    --scorer, string rows choose exact-text and the limitation still applies."""
    from litetune.verify import BY_STRINGS

    rows = markup_rows(40)
    answers = [r["target"] for r in rows]
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=answers),
        reference=FakeBackend(model="org/reference", texts=answers),
    )
    assert result.manifest["scorer"]["chosen_by"] == BY_STRINGS
    assert any(
        "40 of 40 held-out targets end in a turn marker" in note
        for note in result.manifest["limitations"]
    )


def test_a_candidate_that_emits_its_terminator_as_text_is_named_as_a_limitation(write_split):
    """On a litert-lm candidate the runtime consumes its own stop token before
    this tool ever sees the text, so a candidate generation ending in one is
    the model emitting a terminator as text and continuing -- named with both
    the count and the worst offender, not folded into a single number.
    """
    rows = text_rows(40)
    candidate_texts = [r["target"] for r in rows[:-1]]
    candidate_texts.append(rows[-1]["target"] + "<eos><eos><eos>")
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=candidate_texts),
        reference=FakeBackend(model="org/reference", texts=[r["target"] for r in rows]),
        scorer="exact-text",
    )
    assert any(
        "1 of 40 candidate generations end in a" in note and "carrying 3" in note
        for note in result.manifest["limitations"]
    )


def test_a_clean_exact_text_run_names_neither_terminator_limitation(write_split):
    """A false limitation is the same class of defect as a false number, for a
    tool whose product is a manifest that refuses to claim what it did not
    observe.

    Two mutants make one of these fire on *every* clean run regardless of what
    happened: `_strip_terminators(...)[1]` weakened to always return `[0]`
    makes every held-out target look marked, and the candidate-count condition
    weakened to always-true makes every candidate generation look like it kept
    a terminator. Both existing tests for these notes are presence-only, so
    neither would catch either mutant printing "40 of 40 held-out targets end
    in a turn marker" against plain, unmarked `label_3` targets.
    """
    rows = text_rows(40)
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=[r["target"] for r in rows]),
        reference=FakeBackend(model="org/reference", texts=[r["target"] for r in rows]),
        scorer="exact-text",
    )
    notes = result.manifest["limitations"]
    assert not any("end in a turn marker" in note for note in notes), notes
    assert not any("candidate generations end in a" in note for note in notes), notes


def test_how_many_terminators_were_trimmed_reaches_the_manifest(write_split):
    """A generation needing one marker removed stopped normally; one needing
    seven never stopped, and both score the same once they are off. README
    leads "Known to be broken" with a model that does not stop, so the count
    has to survive the normalisation that hides it.

    Non-uniform on purpose, in both dimensions: a fixture where every
    generation carries a marker cannot tell "how many needed trimming" from
    `n`, and one where every generation carries the same count cannot tell
    `max` from `min`. Half the candidate's rows are bare, the way a runtime
    that consumes its own stop token returns them; one row carries seven.

    The reference's last generation never ran at all, which pins the
    ran-only denominator: it must not count in `generations_trimmed`, in
    `most_trimmed_from_one_generation`, or in the renamed third key -- the
    old `n` duplicated `generations.n`, written by `MeasurementPoint.as_dict()`
    two keys above it in the same manifest object.
    """
    rows = text_rows(40)
    candidate_texts = [r["target"] for r in rows[:20]]
    candidate_texts += [r["target"] + "<eos>" for r in rows[20:-1]]
    candidate_texts.append(rows[-1]["target"] + "<eos>" * 7)

    class LastReferenceGenerationNeverRan(FakeBackend):
        def generate(self, prompts, events=None):
            generations = super().generate(prompts, events=events)
            last = generations[-1]
            return [
                *generations[:-1],
                Generation(index=last.index, prompt=last.prompt, harness_error="did not run"),
            ]

    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=candidate_texts),
        reference=LastReferenceGenerationNeverRan(
            model="org/reference", texts=[r["target"] + "<eos>" for r in rows]
        ),
        scorer="exact-text",
    )
    candidate_trimmed = result.manifest["measurements"]["candidate"]["terminators_trimmed"]
    assert candidate_trimmed["generations_trimmed"] == 20
    assert candidate_trimmed["most_trimmed_from_one_generation"] == 7
    assert candidate_trimmed["over_generations_that_ran"] == 40
    reference_trimmed = result.manifest["measurements"]["reference"]["terminators_trimmed"]
    assert reference_trimmed["generations_trimmed"] == 39
    assert reference_trimmed["most_trimmed_from_one_generation"] == 1
    assert reference_trimmed["over_generations_that_ran"] == 39
    assert "terminators_trimmed" not in result.manifest["quality"]


def test_the_terminator_vocabulary_reaches_the_manifest(write_split):
    """Two runs scored under different vocabularies are not comparable, and
    nothing else in the file would say so -- the reason `liveness_thresholds`
    is recorded beside it. The whole list, not mere membership: a `[:1]` slice
    of the vocabulary would still contain `<eos>`.
    """
    from litetune.metrics import TERMINATORS

    rows = labelled_rows(20)
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=correct_texts(rows)),
        reference=FakeBackend(model="org/reference", texts=correct_texts(rows)),
    )
    assert result.manifest["harness"]["terminators"] == list(TERMINATORS)


def test_the_terminator_vocabulary_reaches_the_manifest_even_on_a_dead_run(write_split):
    """Written in `_Run.__post_init__`, before any check runs.

    The liveness tier's own checks close over `metrics.TERMINATORS` directly,
    not over this field -- `harness.terminators` is written for whoever reads
    the manifest later, and nothing in litetune reads it back. This test is
    what holds it there: a `failed_smoke` manifest still has to carry it,
    because a comparison between two runs scored under different vocabularies
    would not be valid, and this field is what a reader would check.
    """
    rows = labelled_rows(8)
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=[""], returncode=1),
        reference=FakeBackend(model="org/reference", texts=correct_texts(rows)),
    )
    assert result.status is Status.FAILED_SMOKE
    assert "terminators" in result.manifest["harness"]


def test_the_reference_generate_comment_does_not_claim_a_universal_minimum():
    """A pure comment, not a runtime value -- pinned by reading `verify.py`'s
    own source. It used to claim "at least one terminator is trimmed per
    generation that ran", contradicted by the code a few lines below it,
    which tolerates a share of generations ending with none.
    """
    import inspect

    import litetune.verify as verify_module

    source = inspect.getsource(verify_module)
    assert "at least one terminator is trimmed per" not in source
    assert "a generation that stopped on its own carries" in source


# -- a reference already at the floor cannot baseline a conversion cost -----


def _floored_reference_rows_and_texts():
    """200 rows, a candidate right on 60%, and a reference zeroed by a marker
    `harness.terminators` does not list. The reference's generation trims the
    listed `<eos>` -- so it reads as recognisably terminated and the
    unterminated-share refusal (G2 above) never fires -- but is left holding
    the unlisted `<|assistant_end|>` as content, so it reproduces no target at
    all: exact_match 0.0000. This is the case that slips past every other
    check to reach `_attribute`'s own guard.
    """
    rows = text_rows(200)
    candidate_texts = [r["target"] for r in rows[:120]] + ["not the label"] * 80
    reference_texts = [r["target"] + "<|assistant_end|><eos>" for r in rows]
    return rows, candidate_texts, reference_texts


def test_a_reference_zeroed_by_an_unrecognised_terminator_is_not_a_conversion_cost_baseline(
    write_split,
):
    """The guard in `_attribute`'s `FLOAT_TWIN` branch: `if
    reference.exact_match.value <= NEAR_ZERO`. It is deliberately blind to
    *why* the reference is on the floor -- an unrecognised turn terminator
    here, but the wrong prompt mode or targets in a format the reference was
    never trained for would land on the same floor -- only that a conversion
    cost measures how far a model fell below its own float twin, and nothing
    falls below a baseline already at zero.

    Before this guard existed: reference 0.0000, candidate 0.6000, a
    *resolved* conversion cost of -0.6000 against a 0.05 threshold, exited 0.
    Mutating the guard's condition to `if False:` reproduces exactly that.
    """
    rows, candidate_texts, reference_texts = _floored_reference_rows_and_texts()
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=candidate_texts),
        reference=FakeBackend(model="org/reference", texts=reference_texts),
        scorer="exact-text",
        max_conversion_cost=0.05,
    )
    assert result.status is Status.FAILED_HARNESS
    assert result.manifest["attribution"]["conversion_cost"]["available"] is False
    assert not any(gate.get("outcome") == "passed" for gate in result.manifest["gates"])


def test_the_same_floored_reference_still_leaves_quality_reported(write_split):
    """Only the *attribution* is meaningless here, not the measurement: both
    sides were genuinely scored, so `quality` must still carry both
    `exact_match` values even though nothing can be attributed from them.
    Without a threshold the run is `UNMEASURED`, not `PASSED` -- there is
    nothing for a gate to have judged.
    """
    rows, candidate_texts, reference_texts = _floored_reference_rows_and_texts()
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=candidate_texts),
        reference=FakeBackend(model="org/reference", texts=reference_texts),
        scorer="exact-text",
    )
    assert result.status is Status.UNMEASURED
    assert result.manifest["attribution"]["conversion_cost"]["available"] is False
    quality = result.manifest["quality"]
    assert quality["available"] is True
    assert quality["candidate"]["exact_match"]["value"] == pytest.approx(0.6)
    assert quality["reference"]["exact_match"]["value"] == pytest.approx(0.0)


def test_a_healthy_reference_is_not_floored_by_the_zero_guard(write_split):
    """The guard must not fire on the ordinary case: a reference scoring 1.0 is
    nowhere near the floor, and the run this branch exists for must come back
    exactly as every other healthy-reference test in this file does -- a real,
    numeric conversion cost, not withdrawn.
    """
    rows = text_rows(200)
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=[r["target"] for r in rows]),
        reference=FakeBackend(
            model="org/reference", texts=[r["target"] + "<end_of_turn>\n<eos>" for r in rows]
        ),
        scorer="exact-text",
        max_conversion_cost=0.60,
    )
    assert result.status is Status.PASSED
    cost = result.manifest["attribution"]["conversion_cost"]
    assert cost["available"] is True
    assert cost["value"] == pytest.approx(0.0)


def test_a_genuinely_bad_conversion_is_still_gated_when_the_reference_is_healthy(write_split):
    """The guard against Change 1 firing on the case it must not excuse: a
    reference that is right and cleanly terminated on every row, against a
    candidate that is wrong on every row, is a real conversion cost -- not a
    reference at the floor -- and must still fail the gate.
    """
    rows = text_rows(200)
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=["not the label"] * len(rows)),
        reference=FakeBackend(
            model="org/reference", texts=[r["target"] + "<end_of_turn>\n<eos>" for r in rows]
        ),
        scorer="exact-text",
        max_conversion_cost=0.05,
    )
    assert result.status is Status.FAILED_GATE
    cost = result.manifest["attribution"]["conversion_cost"]
    assert cost["available"] is True
    assert cost["value"] == pytest.approx(1.0)


# -- NEAR_ZERO's boundary is pinned, not merely present -----------------------


def _quality_at(value: float, correct: tuple[bool, ...]):
    from litetune.metrics import Proportion, QualityMetrics, Unavailable

    no_split = Unavailable("exact-text has no operation/argument split")
    return QualityMetrics(
        n=len(correct),
        parse_rate=Proportion(value=1.0, n=len(correct), ci95=0.0),
        name_accuracy=no_split,
        argument_accuracy=no_split,
        # `n` and `ci95` are not what `_attribute`'s guard reads; only
        # `.value` and `.correct` are, so those are fixed and the rest filled
        # in rather than derived.
        exact_match=Proportion(value=value, n=len(correct), ci95=0.01),
        correct=correct,
    )


def test_near_zero_is_pinned_at_point_zero_five():
    """`NEAR_ZERO` is free in both directions unless its value itself is
    pinned: 0.0 disables the near-zero attribution guard entirely, and 0.80
    would read the shipped gemma-3 reference (0.6933, MEASUREMENTS.md) as
    unavailable. The two tests below pin the boundary this constant draws;
    this one pins the constant itself.
    """
    from litetune.verify import NEAR_ZERO

    assert NEAR_ZERO == 0.05


def test_attribute_floors_a_float_twin_reference_exactly_at_near_zero():
    from litetune.metrics import Unavailable
    from litetune.verify import NEAR_ZERO, _attribute

    request = VerifyRequest(
        model=Path("m.litertlm"), reference="org/reference", data=Path("d.jsonl")
    )
    reference = _quality_at(NEAR_ZERO, correct=(False,) * 100)
    candidate = _quality_at(0.6, correct=(True,) * 60 + (False,) * 40)

    cost, gain = _attribute(request, candidate, reference, None)

    assert isinstance(cost, Unavailable)
    assert isinstance(gain, Unavailable)


def test_attribute_resolves_a_float_twin_reference_one_cent_above_near_zero():
    from litetune.metrics import Difference
    from litetune.verify import NEAR_ZERO, _attribute

    request = VerifyRequest(
        model=Path("m.litertlm"), reference="org/reference", data=Path("d.jsonl")
    )
    just_above = NEAR_ZERO + 0.01
    reference = _quality_at(just_above, correct=(True,) * 6 + (False,) * 94)
    candidate = _quality_at(0.6, correct=(True,) * 60 + (False,) * 40)

    cost, gain = _attribute(request, candidate, reference, None)

    # Paired over the aligned booleans above: candidate is right on 0-59 and
    # wrong on 60-99; reference is right on 0-5 and wrong on 6-99. The only
    # discordant rows are 6-59, where candidate is right and reference is
    # not -- 54 of 100 -- so `paired_difference`'s `(a_only - b_only) / n`
    # is `(0 - 54) / 100`. A negated value would read as the candidate
    # scoring *below* a reference it in fact outscores by 54 points.
    assert isinstance(cost, Difference)
    assert cost.value == pytest.approx(-0.54)
    assert cost.resolved


# -- reasoning ----------------------------------------------------------------


def test_a_family_whose_prompt_opens_reasoning_counts_answers_without_its_close_as_unclosed(
    write_split,
):
    """LFM2.5-2.6B's prompt ends in `<think>` (`ModelRules.prompt_opens_reasoning`): an
    answer that never writes `</think>` left that block open, on both sides, and is
    scored as written; a family whose prompt opens nothing counts it as plain text."""
    rows = text_rows(20)
    counts = {}
    for reference in ("LiquidAI/LFM2.5-2.6B", "org/reference"):
        request = VerifyRequest(
            model=write_split(rows).parent / "model.litertlm",
            reference=reference,
            data=write_split(rows),
            scorer="exact-text",
        )
        result = run_verify(
            request,
            backends=BackendPair(
                candidate=FakeBackend(
                    texts=[r["target"] for r in rows[:15]]
                    + [f"steps</think>{r['target']}" for r in rows[15:]]
                ),
                reference=FakeBackend(model=reference, texts=[r["target"] for r in rows]),
            ),
        )
        measured = result.manifest["measurements"]
        counts[reference] = (
            measured["candidate"]["reasoning_removed"],
            measured["reference"]["reasoning_removed"],
        )
        assert result.manifest["quality"]["candidate"]["exact_match"]["value"] == 1.0
    candidate, reference = counts["LiquidAI/LFM2.5-2.6B"]
    assert candidate["generations_with_unclosed_reasoning"] == 15
    assert candidate["generations_with_reasoning"] == 5
    assert reference["generations_with_unclosed_reasoning"] == 20
    candidate, reference = counts["org/reference"]
    assert candidate["generations_with_unclosed_reasoning"] == 0
    assert reference["generations_with_unclosed_reasoning"] == 0


def test_reasoning_is_removed_from_both_sides_before_scoring_and_counted(write_split):
    rows = text_rows(40)
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(
            texts=[f"[thought]\nthinking\n[/thought]\n{r['target']}" for r in rows[:30]]
            + [r["target"] for r in rows[30:]]
        ),
        reference=FakeBackend(
            model="org/reference",
            texts=[f"<think>\nthinking\n</think>\n\n{r['target']}" for r in rows],
        ),
        scorer="exact-text",
    )

    quality = result.manifest["quality"]
    assert quality["candidate"]["exact_match"]["value"] == 1.0
    assert quality["reference"]["exact_match"]["value"] == 1.0
    measurements = result.manifest["measurements"]
    assert measurements["candidate"]["reasoning_removed"] == {
        "generations_with_reasoning": 30,
        "generations_with_unclosed_reasoning": 0,
        "over_generations_that_ran": 40,
    }
    assert measurements["reference"]["reasoning_removed"] == {
        "generations_with_reasoning": 40,
        "generations_with_unclosed_reasoning": 0,
        "over_generations_that_ran": 40,
    }
    assert result.manifest["harness"]["reasoning_blocks"] == [
        ["[thought]", "[/thought]"],
        ["<think>", "</think>"],
    ]


def test_reasoning_on_every_row_changes_no_verdict(write_split):
    rows = text_rows(40)

    def run(candidate_prefix, reference_prefix):
        return verify(
            write_split,
            rows,
            candidate=FakeBackend(
                texts=[candidate_prefix + r["target"] for r in rows[:-4]]
                + [candidate_prefix + "label_none"] * 4
            ),
            reference=FakeBackend(
                model="org/reference", texts=[reference_prefix + r["target"] for r in rows]
            ),
            scorer="exact-text",
            max_conversion_cost=0.05,
        )

    plain = run("", "")
    reasoning = run("[thought]\nx\n[/thought]\n", "<think>\nx\n</think>\n\n")

    assert reasoning.status is plain.status
    assert (
        reasoning.manifest["attribution"]["conversion_cost"]
        == plain.manifest["attribution"]["conversion_cost"]
    )
    assert (
        reasoning.manifest["measurements"]["candidate"]["reasoning_removed"][
            "generations_with_reasoning"
        ]
        == 40
    )


def test_a_generation_that_failed_is_not_counted_as_reasoning(write_split):
    """The same population as `terminators_trimmed`: generations that ran and exited cleanly."""
    rows = text_rows(40)

    class LastCandidateGenerationFailed(FakeBackend):
        def generate(self, prompts, events=None):
            generations = super().generate(prompts, events=events)
            last = generations[-1]
            return [
                *generations[:-1],
                Generation(
                    index=last.index,
                    prompt=last.prompt,
                    text=f"[thought]\nx\n[/thought]\n{rows[-1]['target']}",
                    returncode=1,
                ),
            ]

    result = verify(
        write_split,
        rows,
        candidate=LastCandidateGenerationFailed(texts=[r["target"] for r in rows]),
        reference=FakeBackend(model="org/reference", texts=[r["target"] for r in rows]),
        scorer="exact-text",
    )

    assert result.manifest["measurements"]["candidate"]["reasoning_removed"] == {
        "generations_with_reasoning": 0,
        "generations_with_unclosed_reasoning": 0,
        "over_generations_that_ran": 39,
    }


def test_reasoning_that_never_closed_is_scored_unchanged_and_counted(write_split):
    rows = text_rows(40)
    cut_off = [f"<think>\nstill going {r['target']}" for r in rows[:10]]
    result = verify(
        write_split,
        rows,
        candidate=FakeBackend(texts=cut_off + [r["target"] for r in rows[10:]]),
        reference=FakeBackend(model="org/reference", texts=[r["target"] for r in rows]),
        scorer="exact-text",
    )

    removed = result.manifest["measurements"]["candidate"]["reasoning_removed"]
    assert removed["generations_with_reasoning"] == 0
    assert removed["generations_with_unclosed_reasoning"] == 10
    assert result.manifest["quality"]["candidate"]["exact_match"]["value"] == 0.75


# -- what a GPU run is told about itself --------------------------------------


def _gpu_engine(**extra) -> dict:
    return {"engine": "litert-lm", "backend": "gpu", BACKEND_OBSERVED: False, **extra}


def _limitations_for(write_split, engine: dict) -> list[str]:
    class Described(FakeBackend):
        def describe(self) -> dict:
            return engine

    rows = labelled_rows(4)
    result = verify(
        write_split,
        rows,
        candidate=Described(texts=correct_texts(rows)),
        reference=FakeBackend(model="org/reference", texts=correct_texts(rows)),
    )
    return result.manifest["limitations"]


def test_a_gpu_run_the_kernel_shows_unused_says_so_where_it_is_read(write_split):
    """In the limitations, which the console prints, and not only in the JSON:
    a run under `backend: gpu` that the kernel says never worked there is a
    CPU number, and nothing else would tell its reader."""
    notes = _limitations_for(write_split, _gpu_engine(gpu_unused=True, bundle_activation="fp32"))
    assert any("the GPU was not used" in n and "not every number here" in n for n in notes)


def test_an_unused_gpu_still_warns_about_the_bundle_but_not_about_this_number(write_split):
    """On the tool path one mode may have used the GPU, with the override, and
    the other not: the app shipping an unkeyed bundle still needs the F16
    warning. What goes is only "this number is for the bundle plus that
    override", which beside "the GPU was not used" says two opposite things."""
    notes = _limitations_for(write_split, _gpu_engine(gpu_unused=True, bundle_activation=None))
    joined = " ".join(notes)
    assert "the GPU was not used" in joined
    assert "the bundle declares none" in joined
    assert "F16 default" in joined
    assert "This number is for the bundle plus that override" not in joined
    assert "Where this run used the GPU it did so with that override" in joined


def test_a_bundle_that_declares_no_activations_is_said_to_rely_on_the_override(write_split):
    """The decision: measure, and say what was measured. litetune passes fp32
    itself; an app loading the same file without an override gets F16."""
    notes = _limitations_for(write_split, _gpu_engine(bundle_activation=None))
    joined = " ".join(notes)
    assert "the bundle declares none" in joined
    assert "not for the bundle as shipped" in joined


def test_a_bundle_that_declares_something_else_is_named(write_split):
    notes = _limitations_for(write_split, _gpu_engine(bundle_activation="fp32_fp16"))
    assert any("'fp32_fp16'" in n and "did not measure" in n for n in notes)


def test_a_bundle_that_declares_fp32_needs_no_word(write_split):
    notes = _limitations_for(write_split, _gpu_engine(bundle_activation="fp32"))
    assert not any("the bundle declares" in n for n in notes)


def test_a_bundle_key_nobody_could_read_is_not_reported_as_absent(write_split):
    """ "Declares none" is a finding about the bundle; "could not read" is not."""
    notes = _limitations_for(
        write_split,
        _gpu_engine(bundle_activation=None, bundle_activation_error="ModuleNotFoundError: x"),
    )
    joined = " ".join(notes)
    assert "could not read" in joined
    assert "declares none" not in joined


def test_an_observed_gpu_run_replaces_the_caveat_rather_than_dropping_it(write_split):
    """What the caveat warned about is still true of every GPU but this one:
    a phone's GPU is a different backend, and an app there gets the bundle's
    own activations."""
    notes = _limitations_for(
        write_split, _gpu_engine(**{BACKEND_OBSERVED: True, "bundle_activation": "fp32"})
    )
    measured = [n for n in notes if n.startswith("measured on the gpu backend of litert-lm")]
    assert measured, notes
    # Said as the backend recorded it, and only "not how" when it recorded nothing.
    assert "the backend reported GPU work from the candidate's process, not how" in measured[0]
    assert "a phone's GPU is a different backend" in measured[0]


def test_a_cpu_run_is_told_nothing_about_gpu_activations(write_split):
    notes = _limitations_for(
        write_split,
        {
            "engine": "litert-lm",
            "backend": "cpu",
            BACKEND_OBSERVED: False,
            "bundle_activation": None,
        },
    )
    assert not any("the bundle declares" in n or "GPU was not used" in n for n in notes)


@pytest.mark.parametrize(
    ("ran", "said"),
    [
        (None, "did not report which litert-lm it was"),
        ("0.16.1", "ran on litert-lm 0.16.1, not the pinned 0.17.1"),
        ("0.17.1", None),
    ],
)
def test_a_litert_lm_run_names_its_runtime_or_says_it_cannot(write_split, ran, said):
    """Runtimes do not give each other's answers, on either path."""
    engine = {"engine": "litert-lm", "backend": "cpu", "requirements": ["litert-lm==0.17.1"]}
    if ran is not None:
        engine["runtime_version"] = ran
    notes = _limitations_for(write_split, engine)
    about = [n for n in notes if "litert-lm" in n and ("pinned" in n or "report which" in n)]
    if said is None:
        assert about == []
    else:
        assert any(said in n for n in about)


def test_a_candidate_that_is_not_litert_lm_gets_no_runtime_or_cpu_note(write_split):
    """Found by mutation: only a limitation count elsewhere noticed."""
    notes = _limitations_for(write_split, {"engine": "transformers", "backend": "cpu"})
    assert not any("litert-lm" in n and ("pinned" in n or "report which" in n) for n in notes)
    assert not any("CPU model the candidate" in n for n in notes)


def test_a_litert_lm_run_that_cannot_name_its_cpu_says_so(write_split):
    engine = {
        "engine": "litert-lm",
        "backend": "cpu",
        "requirements": ["litert-lm==0.17.1"],
        "runtime_version": "0.17.1",
    }
    unnamed = _limitations_for(write_split, {**engine, "cpu": {"model": None}})
    assert any("which CPU model the candidate computed on is not recorded" in n for n in unnamed)

    named = _limitations_for(write_split, {**engine, "cpu": {"model": "AMD EPYC 7B12"}})
    assert not any("CPU model the candidate" in n for n in named)

    mixed = _limitations_for(write_split, {**engine, "cpu": {"models": ["Big", "Little"]}})
    assert any("more than one kind of core (Big, Little)" in n for n in mixed)


# -- the reference's device: LITETUNE_DEVICE, macOS, MPS memory ---------------


def test_an_unknown_litetune_device_refuses_verify_before_anything_is_measured(
    write_split, monkeypatch
):
    monkeypatch.setenv("LITETUNE_DEVICE", "mps")
    rows = labelled_rows(16)
    candidate = FakeBackend(texts=correct_texts(rows))
    reference = FakeBackend(model="org/reference", texts=correct_texts(rows))

    result = verify(write_split, rows, candidate=candidate, reference=reference)

    assert result.status is Status.FAILED_HARNESS
    (check,) = result.manifest["checks"]
    assert check["name"] == DEVICE_CHECK
    assert check["outcome"] == "could_not_check"
    assert "auto, cpu" in check["detail"]
    assert candidate.prompts_seen == [] and reference.prompts_seen == []


def test_a_reference_mac_on_its_cpu_says_what_torch_said(write_split, monkeypatch, tmp_path):
    _ready_train_env(monkeypatch, tmp_path)
    rows = text_rows(5)
    answer = probe_answer(
        "cpu", mps_built=True, mps_available=False, os="Darwin", os_version="12.7"
    )
    monkeypatch.setattr(envs.StageEnv, "run", _fake_reference_run(rows, probe_stdout=answer))

    result = verify(
        write_split,
        rows,
        candidate=CpuCandidateBackend(texts=[r["target"] for r in rows]),
        reference=HuggingFaceBackend(model="org/reference", auto_provision=False),
        scorer="exact-text",
    )

    assert any(
        "macOS 12.7" in text and "is_available() is False" in text
        for text in result.manifest["limitations"]
    ), result.manifest["limitations"]


def test_the_reference_engine_records_the_host_and_the_mps_memory(
    write_split, monkeypatch, tmp_path
):
    _ready_train_env(monkeypatch, tmp_path)
    rows = text_rows(5)
    monkeypatch.setattr(
        envs.StageEnv, "run", _fake_reference_run(rows, probe_stdout=probe_answer("mps"))
    )

    result = verify(
        write_split,
        rows,
        candidate=CpuCandidateBackend(texts=[r["target"] for r in rows]),
        reference=HuggingFaceBackend(model="org/reference", auto_provision=False),
        scorer="exact-text",
    )

    engine = result.manifest["measurements"]["reference"]["engine"]
    assert engine["device_source"] == "probe"
    assert engine["host"]["os"] == "Darwin"
    assert engine["host"]["machine"] == "arm64"
    memory = engine["mps_memory"]
    assert memory["computed_budget_bytes"] == 13 * 1024**3
    assert memory["recommended_max_memory_bytes"] == 16 * 1024**3
    assert memory["available_bytes"] == 16 * 1024**3
    assert memory["pressure_level"] == 1
    assert memory["swapusage"] is not None
    assert memory["variables"]["PYTORCH_MPS_HIGH_WATERMARK_RATIO"]["value"] == "0.812500"
    assert memory["variables"]["PYTORCH_MPS_LOW_WATERMARK_RATIO"]["value"] == "0.650000"


def test_a_reference_at_warn_pressure_runs_and_the_manifest_says_the_level(
    write_split, monkeypatch, tmp_path
):
    from conftest import fake_sysctl, sysctl_available

    from litetune import devices

    _ready_train_env(monkeypatch, tmp_path)
    rows = text_rows(5)
    monkeypatch.setattr(
        envs.StageEnv, "run", _fake_reference_run(rows, probe_stdout=probe_answer("mps"))
    )
    monkeypatch.setattr(
        devices, "read_sysctl", fake_sysctl(sysctl_available(16 * 1024**3, pressure=2))
    )

    result = verify(
        write_split,
        rows,
        candidate=CpuCandidateBackend(texts=[r["target"] for r in rows]),
        reference=HuggingFaceBackend(model="org/reference", auto_provision=False),
        scorer="exact-text",
    )

    assert result.status is Status.PASSED
    engine = result.manifest["measurements"]["reference"]["engine"]
    assert engine["mps_memory"]["pressure_level"] == 2
    assert any(
        "pressure_level was 2 (warn)" in text and "measured no run under warn" in text
        for text in result.manifest["limitations"]
    ), result.manifest["limitations"]


def test_litetune_device_cpu_on_the_reference_is_on_the_record(write_split, monkeypatch, tmp_path):
    _ready_train_env(monkeypatch, tmp_path)
    monkeypatch.setenv("LITETUNE_DEVICE", "cpu")
    rows = text_rows(5)
    monkeypatch.setattr(
        envs.StageEnv,
        "run",
        _fake_reference_run(rows, probe_stdout=probe_answer("cuda", cuda_build="12.4")),
    )

    result = verify(
        write_split,
        rows,
        candidate=CpuCandidateBackend(texts=[r["target"] for r in rows]),
        reference=HuggingFaceBackend(model="org/reference", auto_provision=False),
        scorer="exact-text",
    )

    limitations = result.manifest["limitations"]
    assert any(
        t.startswith("LITETUNE_DEVICE=cpu places this run on the CPU") for t in limitations
    ), limitations
    # A CUDA build the operator moved to the CPU is not one that cannot reach a GPU.
    assert not any("cannot reach a GPU" in t for t in limitations), limitations


def test_a_reference_that_saw_other_mps_variables_reaches_the_manifest(
    write_split, monkeypatch, tmp_path
):
    _ready_train_env(monkeypatch, tmp_path)
    rows = text_rows(5)
    seen = {
        "PYTORCH_MPS_HIGH_WATERMARK_RATIO": None,
        "PYTORCH_MPS_LOW_WATERMARK_RATIO": None,
        "PYTORCH_ENABLE_MPS_FALLBACK": None,
    }
    monkeypatch.setattr(
        envs.StageEnv,
        "run",
        _fake_reference_run(
            rows,
            probe_stdout=probe_answer("mps"),
            run_report={"device": "mps", "mps_environment": seen},
        ),
    )

    result = verify(
        write_split,
        rows,
        candidate=CpuCandidateBackend(texts=[r["target"] for r in rows]),
        reference=HuggingFaceBackend(model="org/reference", auto_provision=False),
        scorer="exact-text",
    )

    assert any(
        "reference generation script did not see the MPS variables" in text
        for text in result.manifest["limitations"]
    ), result.manifest["limitations"]


def test_the_operators_mps_fallback_reaches_the_manifest(write_split, monkeypatch, tmp_path):
    _ready_train_env(monkeypatch, tmp_path)
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    rows = text_rows(5)
    monkeypatch.setattr(
        envs.StageEnv, "run", _fake_reference_run(rows, probe_stdout=probe_answer("mps"))
    )

    result = verify(
        write_split,
        rows,
        candidate=CpuCandidateBackend(texts=[r["target"] for r in rows]),
        reference=HuggingFaceBackend(model="org/reference", auto_provision=False),
        scorer="exact-text",
    )

    assert any(
        "PYTORCH_ENABLE_MPS_FALLBACK=1" in text and "`device: mps` does not mean every" in text
        for text in result.manifest["limitations"]
    ), result.manifest["limitations"]


def test_a_reference_refused_for_memory_reaches_the_manifest(write_split, monkeypatch, tmp_path):
    from conftest import fake_sysctl, sysctl_available

    from litetune import devices

    _ready_train_env(monkeypatch, tmp_path)
    rows = text_rows(5)
    monkeypatch.setattr(
        envs.StageEnv, "run", _fake_reference_run(rows, probe_stdout=probe_answer("mps"))
    )
    monkeypatch.setattr(devices, "read_sysctl", fake_sysctl(sysctl_available(15 * 1024**3 // 10)))

    result = verify(
        write_split,
        rows,
        candidate=CpuCandidateBackend(texts=[r["target"] for r in rows]),
        reference=HuggingFaceBackend(model="org/reference", auto_provision=False),
        scorer="exact-text",
    )

    assert result.status is Status.FAILED_HARNESS
    assert any(
        "not started on mps" in text and "LITETUNE_DEVICE=cpu" in text
        for text in result.manifest["limitations"]
    ), result.manifest["limitations"]


# -- a reference that runs out of memory on mps is generated on the CPU (#132) --

_MPS_OOM = (
    "Traceback (most recent call last):\n"
    "RuntimeError: MPS backend out of memory (MPS allocated: 1.55 GB, other allocations: "
    "0.00 B, max allowed: 1024.00 MB). Tried to allocate 64.00 MB on private pool."
)


def _reference_that_fails_on_mps(
    rows,
    runs: list,
    *,
    returncode: int = 1,
    stderr: str = _MPS_OOM,
    probe: str = "mps",
    fails_on: str = "mps",
    failing_report: dict | None = None,
    specs: list | None = None,
):
    """A `StageEnv.run` double whose generation on `fails_on` writes one row and
    then ends with `returncode` and `stderr`; on any other device it answers
    every row. `runs` collects each generation's device and child environment,
    `specs` each spec. `failing_report` adds to the failing run's report."""

    def fake_run(self, args, timeout=3600, **kwargs):
        if args[1] == "-c":
            return subprocess.CompletedProcess(args, 0, probe_answer(probe), "")
        spec = json.loads(Path(args[2]).read_text())
        runs.append((spec["device"], kwargs.get("env")))
        if specs is not None:
            specs.append(spec)
        # The failing run read none of the MPS variables, so a mismatch is
        # recorded for it and the CPU run has one to not inherit.
        extra = {"mps_environment": {}, **(failing_report or {})}
        extra = extra if spec["device"] == fails_on else {}
        Path(spec["run_report"]).write_text(
            json.dumps({"device": spec["device"], **extra}), encoding="utf-8"
        )
        answered = 1 if spec["device"] == fails_on else len(rows)
        Path(spec["out"]).write_text(
            "".join(
                json.dumps({"index": i, "text": rows[i]["target"] + "<end_of_turn>\n<eos>"}) + "\n"
                for i in range(answered)
            ),
            encoding="utf-8",
        )
        if spec["device"] == fails_on:
            return subprocess.CompletedProcess(args, returncode, "", stderr)
        return subprocess.CompletedProcess(args, 0, "", "")

    return fake_run


def test_a_reference_on_the_cpu_is_not_generated_again(monkeypatch, tmp_path):
    """Only a run on mps is retried, whatever the CPU run's stderr says."""
    _ready_train_env(monkeypatch, tmp_path)
    rows = text_rows(3)
    runs: list = []
    monkeypatch.setattr(
        envs.StageEnv,
        "run",
        _reference_that_fails_on_mps(rows, runs, probe="cpu", fails_on="cpu"),
    )
    backend = HuggingFaceBackend(model="org/reference", auto_provision=False)

    backend.generate([r["prompt"] for r in rows])

    assert [device for device, _ in runs] == ["cpu"]
    assert backend.mps_out_of_memory is None


def test_a_reference_out_of_memory_on_mps_is_generated_again_on_the_cpu(
    write_split, monkeypatch, tmp_path
):
    _ready_train_env(monkeypatch, tmp_path)
    rows = text_rows(5)
    runs: list = []
    monkeypatch.setattr(envs.StageEnv, "run", _reference_that_fails_on_mps(rows, runs))

    result = verify(
        write_split,
        rows,
        candidate=CpuCandidateBackend(texts=[r["target"] for r in rows]),
        reference=HuggingFaceBackend(model="org/reference", auto_provision=False),
        scorer="exact-text",
    )

    assert result.status is Status.PASSED, result.manifest["limitations"]
    assert [device for device, _ in runs] == ["mps", "cpu"]
    assert "PYTORCH_MPS_HIGH_WATERMARK_RATIO" in runs[0][1]
    assert runs[1][1] is None
    engine = result.manifest["measurements"]["reference"]["engine"]
    assert engine["backend"] == "cpu"
    assert engine[BACKEND_OBSERVED] is True
    assert engine["backend_probed"] == "mps"
    assert engine["mps_memory"] is None
    record = engine["mps_out_of_memory"]
    assert record["retried_on"] == "cpu"
    assert record["returncode"] == 1
    assert record["rows_generated_on_mps"] == 1
    assert "max allowed: 1024.00 MB" in record["stderr_tail"]
    assert record["mps_memory"]["computed_budget_bytes"] == 13 * 1024**3
    limitations = result.manifest["limitations"]
    assert any(
        t.startswith("the float reference ran out of memory on mps and was started again")
        and "budget litetune set" in t
        for t in limitations
    ), limitations
    # The CPU run is not held to the MPS variables it was never sent: the
    # attempt's mismatch is named only inside the retry's own limitation.
    assert not any(
        t.startswith("the reference generation script did not see") for t in limitations
    ), limitations


@pytest.mark.parametrize(
    ("returncode", "stderr"),
    [
        (1, "ValueError: something that is not memory"),
        (-9, _MPS_OOM),
    ],
    ids=["not-memory", "killed"],
)
def test_other_reference_endings_on_mps_are_not_generated_again(
    monkeypatch, tmp_path, returncode, stderr
):
    _ready_train_env(monkeypatch, tmp_path)
    rows = text_rows(3)
    runs: list = []
    monkeypatch.setattr(
        envs.StageEnv,
        "run",
        _reference_that_fails_on_mps(rows, runs, returncode=returncode, stderr=stderr),
    )
    backend = HuggingFaceBackend(model="org/reference", auto_provision=False)

    generations = backend.generate([r["prompt"] for r in rows])

    assert [device for device, _ in runs] == ["mps"]
    assert backend.mps_out_of_memory is None
    assert backend.describe()["backend"] == "mps"
    assert not all(g.ok for g in generations)


def test_the_mps_attempts_own_report_is_kept_and_a_mismatch_qualifies_the_advice(
    write_split, monkeypatch, tmp_path
):
    _ready_train_env(monkeypatch, tmp_path)
    rows = text_rows(5)
    runs: list = []
    seen = {
        "PYTORCH_MPS_HIGH_WATERMARK_RATIO": None,
        "PYTORCH_MPS_LOW_WATERMARK_RATIO": None,
        "PYTORCH_ENABLE_MPS_FALLBACK": None,
    }
    sampled = {"bytes": 123, "source": "test"}
    monkeypatch.setattr(
        envs.StageEnv,
        "run",
        _reference_that_fails_on_mps(
            rows,
            runs,
            failing_report={"mps_environment": seen, "mps_memory_sampled_max": sampled},
        ),
    )

    result = verify(
        write_split,
        rows,
        candidate=CpuCandidateBackend(texts=[r["target"] for r in rows]),
        reference=HuggingFaceBackend(model="org/reference", auto_provision=False),
        scorer="exact-text",
    )

    engine = result.manifest["measurements"]["reference"]["engine"]
    record = engine["mps_out_of_memory"]
    assert record["mps_environment_seen"] == seen
    assert record["mps_memory_sampled_max"] == sampled
    assert "did not see the MPS variables" in record["mps_environment_mismatch"]
    # The CPU run's own fields describe the CPU run.
    assert engine["mps_environment_seen"] is None
    (said,) = [
        t
        for t in result.manifest["limitations"]
        if t.startswith("the float reference ran out of memory on mps")
    ]
    assert "LITETUNE_DEVICE" not in said
    assert "On that attempt, the reference generation script did not see the MPS variables" in said


def test_a_picture_reference_out_of_memory_on_mps_is_generated_again_on_the_cpu(
    monkeypatch, tmp_path
):
    _ready_train_env(monkeypatch, tmp_path)
    rows = text_rows(2)
    runs: list = []
    specs: list = []
    monkeypatch.setattr(envs.StageEnv, "run", _reference_that_fails_on_mps(rows, runs, specs=specs))
    pictures = (
        {"path": "/p/a.jpg", "sha256": "a" * 64},
        {"path": "/p/b.jpg", "sha256": "b" * 64},
    )
    backend = HuggingFaceBackend(
        model="org/reference",
        auto_provision=False,
        declared_prompt_mode=PromptMode.RUNTIME_RENDERED,
        images=pictures,
        template="{{ messages }}",
        vision_tokens=70,
    )

    generations = backend.generate([r["prompt"] for r in rows])

    assert [device for device, _ in runs] == ["mps", "cpu"]
    assert [s["images"] for s in specs] == [list(pictures), list(pictures)]
    assert all(g.ok for g in generations)
    assert backend.mps_out_of_memory["retried_on"] == "cpu"
    assert backend.describe()["pictures"] == 2


def test_the_reference_retry_is_announced_before_it_starts(monkeypatch, tmp_path):
    from litetune.events import EventStream

    _ready_train_env(monkeypatch, tmp_path)
    rows = text_rows(3)
    runs: list = []
    order: list = []
    monkeypatch.setattr(envs.StageEnv, "run", _reference_that_fails_on_mps(rows, runs))
    events = EventStream(echo_json=False)
    events.subscribe(lambda e: order.append(("note", e.data.get("message"), len(runs))))

    HuggingFaceBackend(model="org/reference", auto_provision=False).generate(
        [r["prompt"] for r in rows], events=events
    )

    (note,) = [o for o in order if "ran out of memory" in (o[1] or "")]
    assert note[1] == (
        "the float reference ran out of memory on MPS; starting it again on the CPU from the "
        "first prompt"
    )
    # After the attempt on mps, before the CPU run.
    assert note[2] == 1


def _reference_with_reports(rows, runs, *, mps_report, cpu_report, returncode=1):
    """Generation on mps answers one row and ends with `returncode` and the MPS
    out-of-memory text; on the CPU it answers every row. A report of `None` is
    a child that stopped before writing one."""

    def fake_run(self, args, timeout=3600, **kwargs):
        if args[1] == "-c":
            return subprocess.CompletedProcess(args, 0, probe_answer("mps"), "")
        spec = json.loads(Path(args[2]).read_text())
        runs.append(spec["device"])
        report = mps_report if spec["device"] == "mps" else cpu_report
        if report is not None:
            Path(spec["run_report"]).write_text(json.dumps(report), encoding="utf-8")
        answered = 1 if spec["device"] == "mps" else len(rows)
        Path(spec["out"]).write_text(
            "".join(
                json.dumps({"index": i, "text": rows[i]["target"] + "<end_of_turn>\n<eos>"}) + "\n"
                for i in range(answered)
            ),
            encoding="utf-8",
        )
        if spec["device"] == "mps":
            return subprocess.CompletedProcess(args, returncode, "", _MPS_OOM)
        return subprocess.CompletedProcess(args, 0, "", "")

    return fake_run


_MPS_REPORT = {"device": "mps", "mps_environment": {}, "mps_memory_sampled_max": {"x": 1}}


def test_a_cpu_reference_that_wrote_no_report_claims_no_observation(monkeypatch, tmp_path):
    _ready_train_env(monkeypatch, tmp_path)
    rows = text_rows(3)
    runs: list = []
    monkeypatch.setattr(
        envs.StageEnv,
        "run",
        _reference_with_reports(rows, runs, mps_report=_MPS_REPORT, cpu_report=None),
    )
    backend = HuggingFaceBackend(model="org/reference", auto_provision=False)

    backend.generate([r["prompt"] for r in rows])

    described = backend.describe()
    assert runs == ["mps", "cpu"]
    assert described["backend"] == "cpu"
    assert described[BACKEND_OBSERVED] is False
    assert described["mps_memory_sampled_max"] is None
    assert described["mps_environment_seen"] is None
    assert backend.mps_environment_mismatch is None
    # The attempt's own observations are in its record.
    record = described["mps_out_of_memory"]
    assert record["mps_memory_sampled_max"] == {"x": 1}
    assert record["mps_environment_seen"] == {}
    assert record["mps_environment_mismatch"] is not None


def test_a_reference_that_exits_zero_is_not_generated_again(monkeypatch, tmp_path):
    """Out-of-memory text on a clean exit is not an ending."""
    _ready_train_env(monkeypatch, tmp_path)
    rows = text_rows(3)
    runs: list = []
    monkeypatch.setattr(
        envs.StageEnv,
        "run",
        _reference_with_reports(
            rows, runs, mps_report={"device": "mps"}, cpu_report={"device": "cpu"}, returncode=0
        ),
    )
    backend = HuggingFaceBackend(model="org/reference", auto_provision=False)

    backend.generate([r["prompt"] for r in rows])

    assert runs == ["mps"]
    assert backend.mps_out_of_memory is None


def test_the_reference_record_keeps_the_memory_policys_limitations(monkeypatch, tmp_path):
    from conftest import fake_sysctl, sysctl_available

    from litetune import devices

    _ready_train_env(monkeypatch, tmp_path)
    monkeypatch.setattr(
        devices, "read_sysctl", fake_sysctl(sysctl_available(16 * 1024**3, pressure=2))
    )
    rows = text_rows(3)
    runs: list = []
    monkeypatch.setattr(envs.StageEnv, "run", _reference_that_fails_on_mps(rows, runs))
    backend = HuggingFaceBackend(model="org/reference", auto_provision=False)

    backend.generate([r["prompt"] for r in rows])

    record = backend.describe()["mps_out_of_memory"]
    assert record["returncode"] == 1
    assert any("pressure_level was 2" in t for t in record["mps_limitations"])
    assert backend.mps_memory is None


def test_a_reference_reused_after_a_cpu_retry_starts_clean(monkeypatch, tmp_path):
    _ready_train_env(monkeypatch, tmp_path)
    rows = text_rows(3)
    runs: list = []
    monkeypatch.setattr(envs.StageEnv, "run", _reference_that_fails_on_mps(rows, runs))
    backend = HuggingFaceBackend(model="org/reference", auto_provision=False)
    backend.generate([r["prompt"] for r in rows])
    assert backend.mps_out_of_memory is not None

    monkeypatch.setattr(
        envs.StageEnv, "run", _fake_reference_run(rows, probe_stdout=probe_answer("mps"))
    )
    backend.generate([r["prompt"] for r in rows])

    assert backend.mps_out_of_memory is None
    assert backend.mps_memory is not None


def test_a_qwen35_candidate_gets_an_engine_per_prompt(write_split):
    from litetune.verify import build_backends

    data = write_split(labelled_rows(2))
    qwen35 = VerifyRequest(model=Path("m.litertlm"), reference="Qwen/Qwen3.5-0.8B", data=data)
    candidate = build_backends(qwen35).candidate
    assert (
        candidate.engine_per_prompt_reason
        == models.identify("Qwen/Qwen3.5-0.8B").engine_per_prompt_reason
    )
    assert "google-ai-edge/LiteRT-LM#3165" in candidate.engine_per_prompt_reason
    # The part of #3165 about a new conversation is fixed in v0.20.0; what stays is a rewind.
    assert "v0.20.0 zeroes it for a new conversation" in candidate.engine_per_prompt_reason
    assert "has not landed" not in candidate.engine_per_prompt_reason
    # LFM2.5 generates on one Engine (measured, MEASUREMENTS.md "LiquidAI LFM2.5"); only
    # its scoring is kept off a rewind (`ModelRules.rewind_refused_reason`).
    for reference in ("Qwen/Qwen3-0.6B", "org/unknown-model", "LiquidAI/LFM2.5-350M"):
        request = VerifyRequest(model=Path("m.litertlm"), reference=reference, data=data)
        assert build_backends(request).candidate.engine_per_prompt_reason == ""


def test_only_qwen35_needs_an_engine_per_prompt():
    assert {r.family for r in models.RULES if r.engine_per_prompt_reason} == {"qwen-3.5"}


# -- the candidate's CPU threads on a CPU with SME2 ---------------------------


def _shipped_text_candidate(monkeypatch, tmp_path, rows) -> LiteRtLmBackend:
    """The real text backend, its driver script answered with every row right."""
    texts = correct_texts(rows)
    seen: list[dict] = []

    def fake_run(self, args, timeout=3600, **kwargs):
        spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
        seen.append(spec)
        Path(spec["out"]).write_text(
            "".join(json.dumps({"index": i, "text": texts[i]}) + "\n" for i in range(len(texts))),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    monkeypatch.setattr(envs.StageEnv, "run", fake_run)
    candidate = LiteRtLmBackend(model=tmp_path / "m.litertlm", auto_provision=False)
    candidate.specs_seen = seen  # type: ignore[attr-defined]
    return candidate


def test_on_a_cpu_with_sme2_the_text_candidate_says_it_ran_one_thread(
    write_split, tmp_path, monkeypatch, sme2_host
):
    rows = labelled_rows(4)
    candidate = _shipped_text_candidate(monkeypatch, tmp_path, rows)

    result = verify(
        write_split,
        rows,
        candidate=candidate,
        reference=FakeBackend(model="org/reference", texts=correct_texts(rows)),
    )

    assert candidate.specs_seen[0]["thread_count"] == 1
    said = [t for t in result.manifest["limitations"] if "on one thread" in t]
    assert len(said) == 1
    assert said[0].startswith(
        "the candidate's generation ran LiteRT-LM on the CPU on one thread (no count asked for, "
        "which leaves the runtime's default): this CPU has SME2"
    )
    assert said[0].endswith(
        "One thread is used as on the decision path; its effect on generated text was not measured"
    )
    engine = result.manifest["measurements"]["candidate"]["engine"]
    assert engine["cpu_threads"]["threads"] == 1


def test_off_such_a_cpu_the_text_candidate_says_nothing_of_threads(
    write_split, tmp_path, monkeypatch
):
    rows = labelled_rows(4)
    candidate = _shipped_text_candidate(monkeypatch, tmp_path, rows)

    result = verify(
        write_split,
        rows,
        candidate=candidate,
        reference=FakeBackend(model="org/reference", texts=correct_texts(rows)),
    )

    assert "thread_count" not in candidate.specs_seen[0]
    assert not any("one thread" in t for t in result.manifest["limitations"])


def test_verifys_threads_do_not_reach_the_text_path(tmp_path):
    """--threads is the decision and embedding paths'; text keeps the runtime's default."""
    from litetune.verify import build_backends

    request = VerifyRequest(
        model=tmp_path / "m.litertlm",
        reference="org/reference",
        data=tmp_path / "heldout.jsonl",
        prompt_mode=PromptMode.RUNTIME_RENDERED,
        threads=8,
    )
    candidate = build_backends(request).candidate
    assert isinstance(candidate, LiteRtLmBackend)
    assert candidate.threads is None


@pytest.mark.parametrize(
    ("evidence", "said"),
    [
        (
            "the runtime reported selecting a hardware adapter, NVIDIA L4 (vendor nvidia, "
            "Vulkan, Discrete GPU)",
            "measured on the gpu backend of litert-lm: the runtime reported selecting a hardware "
            "adapter, NVIDIA L4 (vendor nvidia, Vulkan, Discrete GPU). That is",
        ),
        # A backend that records no evidence is not given one.
        (None, "the backend reported GPU work from the candidate's process, not how"),
    ],
    ids=["adapter-evidence", "no-evidence"],
)
def test_an_observed_gpu_run_says_what_established_it(write_split, evidence, said):
    class Observed(FakeBackend):
        def describe(self) -> dict:
            return {
                "engine": "litert-lm",
                "backend": "gpu",
                BACKEND_OBSERVED: True,
                "gpu_evidence": evidence,
            }

    rows = labelled_rows(4)
    result = verify(
        write_split,
        rows,
        candidate=Observed(texts=correct_texts(rows)),
        reference=FakeBackend(model="org/reference", texts=correct_texts(rows)),
    )
    assert any(said in note for note in result.manifest["limitations"])


def test_an_unobserved_gpu_run_says_how_each_platform_is_read(write_split):
    class Asked(FakeBackend):
        def describe(self) -> dict:
            return {"engine": "litert-lm", "backend": "gpu", BACKEND_OBSERVED: False}

    rows = labelled_rows(4)
    result = verify(
        write_split,
        rows,
        candidate=Asked(texts=correct_texts(rows)),
        reference=FakeBackend(model="org/reference", texts=correct_texts(rows)),
    )
    (note,) = [n for n in result.manifest["limitations"] if "may not be a GPU number" in n]
    assert "kernel on macOS" in note and "GPU engine counters on Windows" in note
    assert "on Linux takes the hardware adapter the runtime names" in note


def test_a_gpu_run_whose_runtime_only_selected_an_adapter_says_so(write_split):
    note = "the runtime selected NVIDIA L4 (...) for the GPU backend, but nothing showed it"

    class Selected(FakeBackend):
        def describe(self) -> dict:
            return {
                "engine": "litert-lm",
                "backend": "gpu",
                BACKEND_OBSERVED: False,
                "adapter_selected_note": note,
            }

    rows = labelled_rows(4)
    result = verify(
        write_split,
        rows,
        candidate=Selected(texts=correct_texts(rows)),
        reference=FakeBackend(model="org/reference", texts=correct_texts(rows)),
    )
    assert note in result.manifest["limitations"]
