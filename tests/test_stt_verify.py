"""`verify` for a converted Whisper: the request's refusals, each way a run ends before it scores,
what the stage scripts are handed, the gate's edges, and what a caller reads back (`summarise`,
`is_stt_run`).

The stage scripts are answered by `test_stt.FakeSttToolchain`; `StagedToolchain` below adds what
that fake does not carry: a return code and stderr per script, a script that times out or cannot
start, and the timeout each run was given.
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from test_stt import (
    TOKENIZER,
    FakeSttToolchain,
    _record_digests,
    converted_folder,
    decoded,
    graph_report,
    prepare,
    toolchain,
    trained,
    tune,
)

from litetune import envs, stt_dataset, stt_litert, stt_verify
from litetune.checks import Outcome

__all__ = ["toolchain"]  # the fixture, imported so that pytest finds it here

PROMPT_TEXT = "<|startoftranscript|><|sw|><|transcribe|><|notimestamps|>"


@dataclass
class StagedToolchain(FakeSttToolchain):
    """`FakeSttToolchain`, with per-script return codes, stderr and faults, and the timeouts."""

    codes: dict[str, int] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    faults: dict[str, BaseException] = field(default_factory=dict)
    timeouts: list[int] = field(default_factory=list)
    # The `env=` each script was started with, by script name.
    script_envs: dict[str, Any] = field(default_factory=dict)

    def __call__(self, args, timeout: int = 3600, **kwargs) -> subprocess.CompletedProcess:
        if len(args) >= 2 and args[1] != "-c":
            script = Path(args[1]).name
            self.timeouts.append(timeout)
            self.script_envs[script] = kwargs.get("env")
            if script in self.faults:
                raise self.faults[script]
            proc = super().__call__(args, timeout, **kwargs)
            return subprocess.CompletedProcess(
                args,
                self.codes.get(script, proc.returncode),
                proc.stdout,
                self.errors.get(script, proc.stderr),
            )
        return super().__call__(args, timeout, **kwargs)


@pytest.fixture
def staged(toolchain, monkeypatch) -> StagedToolchain:
    fake = StagedToolchain()
    monkeypatch.setattr(envs.StageEnv, "run", fake)
    return fake


def _tuned(tmp_path: Path, fake: FakeSttToolchain) -> Path:
    fake.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED
    return tmp_path / "tune"


def _onnx_folder(tmp_path: Path, tuned: Path, provider: str | None) -> Path:
    folder = tmp_path / "onx" / f"{provider or 'cpu'}-int4"
    folder.mkdir(parents=True)
    options: dict[str, Any] = {}
    if provider is not None:
        options = {"provider_options": [{provider: {}}]}
    cfg = {"model": {"decoder": {"session_options": options}}}
    (folder / "genai_config.json").write_text(json.dumps(cfg))
    (folder / "tokenizer.json").write_text(json.dumps(TOKENIZER))
    (folder.parent / "convert.json").write_text(
        json.dumps(
            {
                "direction": "stt",
                "format": "onnx",
                "outcome": "passed",
                "language": "sw",
                "model": str(tuned),
                "folders": {folder.name: {"path": str(folder)}},
            }
        )
    )
    return folder


def _run(model: Path, tuned: Path | str | None, **kw: Any) -> stt_verify.SttVerifyRun:
    reference = str(tuned) if tuned is not None else None
    return stt_verify.run_stt_verify(
        stt_verify.SttVerifyRequest(model=model, reference=reference, **kw)
    )


def _detail(run: stt_verify.SttVerifyRun, name: str) -> str:
    return next(c["detail"] for c in run.manifest["checks"] if c["name"] == name)


def _spec(fake: FakeSttToolchain, script: str) -> dict[str, Any]:
    return next(spec for name, spec in reversed(fake.specs) if name == script)


def _rewrite_heldout(tmp_path: Path, change) -> None:
    path = tmp_path / "prep" / "split.json"
    split = json.loads(path.read_text(encoding="utf-8"))
    split["heldout"] = change(split["heldout"])
    path.write_text(json.dumps(split), encoding="utf-8")


# --- the tokenizer's ids --------------------------------------------------------------------------


@pytest.mark.parametrize("drop", ["end", "space"])
def test_a_tokenizer_without_the_end_token_or_the_space_is_refused(tmp_path, drop):
    tokenizer = json.loads(json.dumps(TOKENIZER))
    if drop == "end":
        tokenizer["added_tokens"] = [
            t for t in tokenizer["added_tokens"] if t["content"] != "<|endoftext|>"
        ]
    else:
        tokenizer["model"]["vocab"] = {}
    (tmp_path / "tokenizer.json").write_text(json.dumps(tokenizer))
    with pytest.raises(stt_verify.SttVerifyError, match="lacks <|endoftext|> or Ġ"):
        stt_verify.special_ids(tmp_path, "sw")


# --- refusals ---------------------------------------------------------------------------------


def test_a_folder_no_conversion_wrote_is_refused(tmp_path):
    (tmp_path / "model.litertlm").write_bytes(b"x")
    with pytest.raises(stt_verify.SttVerifyError, match="is not a precision folder of a Whisper"):
        _run(tmp_path, None)


def test_a_litert_file_on_another_backend_is_refused(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned)
    with pytest.raises(stt_verify.SttVerifyError, match="runs on cpu or gpu"):
        _run(folder, tuned, backend="npu")


def test_an_onnx_folder_on_the_wrong_backend_names_the_one_it_runs_with(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = _onnx_folder(tmp_path, tuned, "cuda")
    with pytest.raises(
        stt_verify.SttVerifyError, match="built for cuda, which runs with --backend gpu"
    ):
        _run(folder, tuned, backend="cpu")


def test_a_request_cannot_be_changed_after_it_is_made(tmp_path):
    request = stt_verify.SttVerifyRequest(model=tmp_path, reference=None)
    with pytest.raises(dataclasses.FrozenInstanceError):
        request.backend = "gpu"


# --- what the candidate is handed ----------------------------------------------------------------


def test_a_litert_candidate_takes_four_threads_unless_told(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned)
    staged.answer = decoded(lambda i: [7], lambda ids: "habari")
    assert _run(folder, tuned).status == "passed"
    assert _spec(staged, "candidate.py")["threads"] == 4
    assert _run(folder, tuned, threads=2).status == "passed"
    assert _spec(staged, "candidate.py")["threads"] == 2


def test_a_run_waits_twelve_hours_for_each_script_by_default(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned)
    staged.answer = decoded(lambda i: [7], lambda ids: "habari")
    staged.timeouts.clear()
    assert _run(folder, tuned).status == "passed"
    assert staged.timeouts == [12 * 60 * 60, 12 * 60 * 60]


@pytest.mark.parametrize(("provider", "backend"), [(None, "cpu"), ("cuda", "gpu")])
def test_an_onnx_candidate_runs_on_the_provider_it_was_built_for(
    staged, tmp_path, provider, backend
):
    tuned = _tuned(tmp_path, staged)
    folder = _onnx_folder(tmp_path, tuned, provider)
    staged.answer = decoded(lambda i: [7], lambda ids: "habari")
    run = _run(folder, tuned, backend=backend)
    assert run.status == "passed", run.manifest
    assert run.manifest["format"] == "onnx"
    spec = _spec(staged, "candidate.py")
    assert spec["provider"] == (provider or "cpu")
    assert spec["prompt_text"] == PROMPT_TEXT


@pytest.mark.parametrize("provider", [None, "cuda", "webgpu"])
def test_only_a_cuda_candidate_is_shown_the_cuda_libraries(staged, tmp_path, monkeypatch, provider):
    asked: list[envs.StageEnv] = []

    def libraries(env: envs.StageEnv) -> str:
        asked.append(env)
        return "/env/nvidia/cublas/lib"

    monkeypatch.setattr(stt_verify.onnx_verify, "cuda_library_path", libraries)
    tuned = _tuned(tmp_path, staged)
    folder = _onnx_folder(tmp_path, tuned, provider)
    staged.answer = decoded(lambda i: [7], lambda ids: "habari")
    backend = "cpu" if provider is None else "gpu"
    assert _run(folder, tuned, backend=backend).status == "passed"
    if provider == "cuda":
        assert asked == [envs.ONNX_RUNTIME_CUDA]
        assert staged.script_envs["candidate.py"] == {"LD_LIBRARY_PATH": "/env/nvidia/cublas/lib"}
    else:
        assert asked == []
        assert staged.script_envs["candidate.py"] is None
    assert staged.script_envs["reference.py"] is None


def test_rows_keep_their_own_language_and_a_mixed_split_is_noted(staged, tmp_path):
    assert prepare(tmp_path, language="en").outcome is Outcome.PASSED
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned)
    staged.answer = decoded(lambda i: [7], lambda ids: "habari")
    run = _run(folder, tuned)
    assert {r["language"] for r in _spec(staged, "candidate.py")["rows"]} == {"en"}
    assert any("held-out rows in en" in t for t in run.manifest["limitations"])


def test_rows_in_the_checkpoints_language_carry_no_language_note(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned)
    staged.answer = decoded(lambda i: [7], lambda ids: "habari")
    run = _run(folder, tuned)
    assert run.status == "passed"
    assert not any("held-out rows in" in t for t in run.manifest["limitations"])


# --- the reference side --------------------------------------------------------------------------


def test_by_default_only_the_tuned_checkpoint_is_decoded(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned)
    staged.answer = decoded(lambda i: [7], lambda ids: "habari")
    run = _run(folder, tuned)
    assert [s["name"] for s in _spec(staged, "reference.py")["sides"]] == ["reference"]
    assert "tuning_gain" not in run.manifest


def test_with_base_decodes_the_base_at_the_revision_tune_recorded(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned)
    staged.answer = decoded(lambda i: [7], lambda ids: "habari")
    _run(folder, tuned, with_base=True)
    base = _spec(staged, "reference.py")["sides"][1]
    assert base["revision"] == stt_dataset.MODELS["openai/whisper-tiny"]


def test_verify_builds_the_reference_environment_it_needs(staged, tmp_path, monkeypatch):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned)
    # a machine where tune never ran: no environment built yet
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "fresh-envs"))
    staged.answer = decoded(lambda i: [7], lambda ids: "habari")
    run = _run(folder, tuned)
    assert run.status == "passed", run.manifest


# --- runs that end before the score --------------------------------------------------------------


def test_no_data_and_a_reference_without_a_split_is_could_not_check(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned)
    run = _run(folder, "openai/whisper-tiny")
    assert run.status == "failed_harness"
    assert run.manifest["status"] == "failed_harness"
    assert "records no split" in _detail(run, stt_verify.ROWS_CHECK)


def test_data_that_is_not_a_split_is_could_not_check(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned)
    other = tmp_path / "other.json"
    other.write_text("{}")
    run = _run(folder, tuned, data=other)
    assert run.status == "failed_harness"
    assert f"--data {other}" in _detail(run, stt_verify.ROWS_CHECK)


def test_a_split_with_no_held_out_clips_is_could_not_check(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned)
    _rewrite_heldout(tmp_path, lambda rows: [])
    run = _run(folder, tuned)
    assert run.status == "failed_harness"
    assert "has no held-out clips" in _detail(run, stt_verify.ROWS_CHECK)


@pytest.mark.parametrize(
    ("env_name", "check"),
    [
        (envs.EXPORT.name, stt_verify.CANDIDATE_ENV_CHECK),
        (envs.TRAIN.name, stt_verify.REFERENCE_ENV_CHECK),
    ],
)
def test_an_environment_that_cannot_be_built_is_could_not_check(
    staged, tmp_path, monkeypatch, env_name, check
):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned)
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "fresh-envs"))
    built = envs.StageEnv.provision

    def provision(self, events=None, force: bool = False) -> Path:
        if self.name == env_name:
            raise OSError("no space left on device")
        return built(self, events=events, force=force)

    monkeypatch.setattr(envs.StageEnv, "provision", provision)
    staged.answer = decoded(lambda i: [7], lambda ids: "habari")
    staged.specs.clear()
    run = _run(folder, tuned)
    assert run.status == "failed_harness"
    assert "no space left on device" in _detail(run, check)
    ran = [name for name, _ in staged.specs]
    assert ran == ([] if check == stt_verify.CANDIDATE_ENV_CHECK else ["candidate.py"])


@pytest.mark.parametrize(
    ("fault", "said"),
    [
        (subprocess.TimeoutExpired("python", 5), "no result after 5s (timeout)"),
        (OSError("exec format error"), "could not start: exec format error"),
    ],
)
def test_a_candidate_that_times_out_or_cannot_start_is_could_not_check(
    staged, tmp_path, fault, said
):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned)
    staged.faults["candidate.py"] = fault
    run = _run(folder, tuned, timeout_s=5)
    assert run.status == "failed_harness"
    assert said in _detail(run, stt_verify.CANDIDATE_CHECK)


def test_a_candidate_that_crashes_reports_its_stderr(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned)
    staged.answer = lambda script, spec: None
    staged.codes["candidate.py"] = 1
    staged.errors["candidate.py"] = "Traceback\nRuntimeError: tensor shape mismatch"
    run = _run(folder, tuned)
    assert run.status == "failed_harness"
    assert "tensor shape mismatch" in _detail(run, stt_verify.CANDIDATE_CHECK)


def test_a_reference_that_does_not_finish_reports_its_stderr(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned)
    answer = decoded(lambda i: [7], lambda ids: "habari")

    def stalls(script: str, spec: dict[str, Any]) -> dict[str, Any] | None:
        return {"stage": "load"} if script == "reference.py" else answer(script, spec)

    staged.answer = stalls
    staged.errors["reference.py"] = "Killed: out of memory"
    run = _run(folder, tuned)
    assert run.status == "failed_harness"
    assert run.manifest["status"] == "failed_harness"
    assert "out of memory" in _detail(run, stt_verify.REFERENCE_CHECK)


def test_targets_without_words_are_unmeasured(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned)

    def wordless(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{**r, "completion": "?!"} for r in rows]

    _rewrite_heldout(tmp_path, wordless)
    _record_digests(folder, stt_dataset.checkpoint_digests(tuned))
    staged.answer = decoded(lambda i: [7], lambda ids: "habari")
    run = _run(folder, tuned, max_conversion_cost=0.05)
    assert run.status == "unmeasured"
    assert run.manifest["status"] == "unmeasured"
    assert "hold no words" in _detail(run, stt_verify.GATE_CHECK)


# --- what the run leaves behind ------------------------------------------------------------------


def test_dumped_rows_keep_non_ascii_transcripts_as_written(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned)
    staged.answer = decoded(lambda i: [9], lambda ids: "habarí")
    dump = tmp_path / "dumped.jsonl"
    _run(folder, tuned, dump_rows=dump)
    lines = dump.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 8
    assert '"candidate": "habarí"' in lines[0]


@pytest.mark.parametrize("kind", ["file", "link"])
def test_a_rows_path_that_exists_is_refused_before_anything_runs(staged, tmp_path, kind):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned)
    staged.answer = decoded(lambda i: [9], lambda ids: "habari")
    keep = tmp_path / "split-copy.json"
    keep.write_text("keep")
    dump = tmp_path / "dumped.jsonl"
    if kind == "file":
        dump.write_text("keep")
    else:
        dump.symlink_to(keep)
    run = _run(folder, tuned, dump_rows=dump)
    assert run.status == "failed_harness"
    assert "already exists" in _detail(run, "request")
    assert keep.read_text() == "keep" and (kind == "link" or dump.read_text() == "keep")
    assert not any(name == "candidate.py" for name, _ in staged.specs)


def test_a_rows_file_that_appears_while_verify_runs_is_not_written_over(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned)
    dump = tmp_path / "dumped.jsonl"
    answer = decoded(lambda i: [9], lambda ids: "habari")

    def appearing(script: str, spec: dict[str, Any]) -> dict[str, Any] | None:
        if script == "reference.py":
            dump.write_text("someone else's")
        return answer(script, spec)

    staged.answer = appearing
    run = _run(folder, tuned, dump_rows=dump)
    assert dump.read_text() == "someone else's"
    assert run.manifest["rows_file"]["written"] is False
    assert any("the rows file was not written" in t for t in run.manifest["limitations"])


def test_a_run_without_an_event_stream_prints_nothing(staged, tmp_path, capsys):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned)
    staged.answer = decoded(lambda i: [7], lambda ids: "habari")
    capsys.readouterr()
    assert _run(folder, tuned).status == "passed"
    out = capsys.readouterr()
    assert out.out == "" and out.err == ""


# --- the gate ------------------------------------------------------------------------------------


def _cost(low: float, high: float) -> stt_dataset.PairedDifference:
    return stt_dataset.PairedDifference(0.25, 0.375, 0.125, low, high, 40, 6)


def test_an_interval_ending_at_the_threshold_passes():
    status, check, entry = stt_verify.gate(_cost(0.125, 0.25), 0.25)
    assert status == "passed" and check is not None and check.outcome is Outcome.PASSED
    assert entry["outcome"] == "passed"


def test_an_interval_starting_at_the_threshold_is_inconclusive():
    status, check, _ = stt_verify.gate(_cost(0.25, 0.5), 0.25)
    assert status == "inconclusive" and check is not None and check.outcome is Outcome.UNCHECKED


# --- what a caller reads back --------------------------------------------------------------------


def test_summary_shows_scores_failed_checks_and_notes_but_not_the_cost_twice():
    manifest = {
        "status": "failed_gate",
        "limitations": [
            "conversion cost resolved: x loses 0.1250 WER — not a drop-in replacement",
            "--epochs does not apply to a Whisper run and was not used",
        ],
        "metrics": {"reference": {"wer": 0.25, "cer": 0.125, "rows": 8}},
        "checks": [
            {"name": "speech rows", "outcome": "passed", "detail": "8 held-out clips"},
            {"name": "conversion cost", "outcome": "failed", "detail": "entirely above"},
        ],
    }
    lines = stt_verify.summarise(manifest)
    assert "  reference: WER 0.2500, CER 0.1250 on 8 clips" in lines
    assert "  failed: conversion cost: entirely above" in lines
    assert not any("speech rows" in line for line in lines)
    assert "  note: --epochs does not apply to a Whisper run and was not used" in lines
    assert not any(line.startswith("  note: conversion cost resolved") for line in lines)


def test_a_whisper_run_is_known_by_its_folder_or_its_reference(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    litert = converted_folder(tmp_path, tuned)
    onnx = _onnx_folder(tmp_path, tuned, None)
    assert stt_verify.is_stt_run(litert, None) is True
    assert stt_verify.is_stt_run(onnx, None) is True
    assert stt_verify.is_stt_run(tmp_path / "x.litertlm", "openai/whisper-tiny") is True
    assert stt_verify.is_stt_run(tmp_path / "x.litertlm", "google/gemma-3-270m") is False
    assert stt_verify.is_stt_run(tmp_path / "x.litertlm", None) is False


# --- review fixes ---------------------------------------------------------------------------------


@pytest.mark.parametrize("fully", [False, None])
def test_a_litert_file_not_fully_on_the_gpu_is_could_not_check(staged, tmp_path, fully):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned)
    answer = decoded(lambda i: [7], lambda ids: "habari")

    def partly(script: str, spec: dict[str, Any]) -> dict[str, Any] | None:
        out = answer(script, spec)
        if script == "candidate.py" and out is not None:
            out["runtime"] = {"accelerator": "gpu", "fully_accelerated": fully}
        return out

    staged.answer = partly
    run = _run(folder, tuned, backend="gpu")
    assert run.status == "failed_harness"
    assert "not fully accelerated" in _detail(run, stt_verify.CANDIDATE_CHECK)
    assert not any(name == "reference.py" for name, _ in staged.specs)


def test_a_litert_file_on_the_cpu_is_not_asked_to_be_fully_accelerated(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned)
    answer = decoded(lambda i: [7], lambda ids: "habari")

    def cpu(script: str, spec: dict[str, Any]) -> dict[str, Any] | None:
        out = answer(script, spec)
        if script == "candidate.py" and out is not None:
            out["runtime"] = {"accelerator": "cpu", "fully_accelerated": False}
        return out

    staged.answer = cpu
    assert _run(folder, tuned).status == "passed"


def test_a_clip_that_comes_back_without_a_transcription_is_could_not_check(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned)
    answer = decoded(lambda i: [7], lambda ids: "habari")

    def drops(script: str, spec: dict[str, Any]) -> dict[str, Any] | None:
        out = answer(script, spec)
        if script == "reference.py" and out is not None:
            out["texts"].pop(spec["rows"][0]["id"])
        return out

    staged.answer = drops
    run = _run(folder, tuned)
    assert run.status == "failed_harness"
    assert any(
        c["outcome"] == "could_not_check" and "without a transcription" in c["detail"]
        for c in run.manifest["checks"]
        if c["name"] == stt_verify.REFERENCE_CHECK
    )
    assert "conversion_cost" not in run.manifest


@pytest.mark.parametrize(
    ("code", "said"), [(-9, "ended by signal 9"), (1, "exit code 1"), (0, "exit code 0")]
)
def test_a_script_that_dies_silently_says_how(staged, tmp_path, code, said):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned)
    staged.answer = lambda script, spec: None
    staged.codes["candidate.py"] = code
    staged.errors["candidate.py"] = ""
    run = _run(folder, tuned)
    assert run.status == "failed_harness"
    assert said in _detail(run, stt_verify.CANDIDATE_CHECK)


def test_the_summary_counts_clips_transcribed_differently_not_error_counts():
    manifest = {
        "status": "passed",
        "metrics": {
            "candidate": {"wer": 0.5, "cer": 0.25, "rows": 8, "rows_identical_to_reference": 5}
        },
        "conversion_cost": {
            "difference": 0.0,
            "interval_95": [-0.1, 0.1],
            "rows": 8,
            "rows_differing": 1,
        },
    }
    lines = stt_verify.summarise(manifest)
    assert any("3 of 8 clips transcribed differently" in line for line in lines)


def test_a_litert_file_fully_on_the_gpu_is_measured(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned)
    staged.answer = decoded(lambda i: [7], lambda ids: "habari")
    run = _run(folder, tuned, backend="gpu")
    assert run.status == "passed", run.manifest["checks"]
    assert run.manifest["runtime"]["fully_accelerated"] is True


# --- the file is the one convert.json records ----------------------------------------------------


def _edit_record(folder: Path, change) -> None:
    path = folder.parent / "convert.json"
    record = json.loads(path.read_text())
    change(record)
    path.write_text(json.dumps(record))


@pytest.mark.parametrize(
    ("change", "said"),
    [
        (lambda r: r.update(outcome="failed"), "whose outcome is 'failed'"),
        (lambda r: r.update(files={}), "does not list 'int8'"),
        (lambda r: r["files"]["int8"].update(sha256="0" * 64), "sha256 differs"),
    ],
)
def test_a_file_convert_json_does_not_vouch_for_is_could_not_check(staged, tmp_path, change, said):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned)
    _edit_record(folder, change)
    before = len(staged.specs)
    run = _run(folder, tuned)
    assert run.status == "failed_harness"
    assert said in _detail(run, stt_verify.TWIN_CHECK)
    assert len(staged.specs) == before  # nothing decoded


def test_the_candidates_digest_is_recorded(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned)
    staged.answer = decoded(lambda i: [7], lambda ids: "habari")
    run = _run(folder, tuned)
    assert run.manifest["candidate_sha256"] == stt_dataset.sha256_file(folder / "model.litertlm")


def test_an_onnx_folder_convert_json_does_not_list_is_could_not_check(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = _onnx_folder(tmp_path, tuned, None)
    _edit_record(folder, lambda r: r.update(folders={}))
    run = _run(folder, tuned)
    assert run.status == "failed_harness"
    assert "does not list 'cpu-int4'" in _detail(run, stt_verify.TWIN_CHECK)


def _with_digests(folder: Path) -> None:
    files = stt_dataset.folder_digests(folder)
    _edit_record(folder, lambda r: r["folders"][folder.name].update(files=files))


@pytest.mark.parametrize(
    ("change", "said"),
    [
        (lambda f: (f / "tokenizer.json").write_text("{}"), "tokenizer.json differs or is gone"),
        (lambda f: (f / "tokenizer.json").unlink(), "tokenizer.json differs or is gone"),
        (
            lambda f: (f / "decoder.onnx.data").write_bytes(b"w"),
            "decoder.onnx.data was not written",
        ),
    ],
)
def test_an_onnx_folder_whose_files_are_not_the_ones_written_fails_the_harness(
    staged, tmp_path, change, said
):
    tuned = _tuned(tmp_path, staged)
    folder = _onnx_folder(tmp_path, tuned, None)
    _with_digests(folder)
    change(folder)
    run = _run(folder, tuned)
    assert run.status == "failed_harness"
    assert said in _detail(run, stt_verify.TWIN_CHECK)
    assert not any(name == "candidate.py" for name, _ in staged.specs)


def test_an_onnx_folder_whose_files_are_the_ones_written_is_measured(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = _onnx_folder(tmp_path, tuned, None)
    _with_digests(folder)
    staged.answer = decoded(lambda i: [7], lambda ids: "habari")
    run = _run(folder, tuned)
    assert run.status == "passed", run.manifest["checks"]
    assert run.manifest["candidate_files"] == 2
    assert not any("records no file digests" in t for t in run.manifest["limitations"])


@pytest.mark.parametrize(
    "name",
    [".DS_Store", "._decoder.onnx", "notes/bench.md", "bench.json", "rows.jsonl", "run.log"],
)
def test_a_file_loading_does_not_read_added_to_an_onnx_folder_is_passed_over(
    staged, tmp_path, name
):
    tuned = _tuned(tmp_path, staged)
    folder = _onnx_folder(tmp_path, tuned, None)
    _with_digests(folder)
    (folder / name).parent.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text("{}")
    staged.answer = decoded(lambda i: [7], lambda ids: "habari")
    run = _run(folder, tuned)
    assert run.status == "passed", run.manifest["checks"]


@pytest.mark.parametrize(
    "name",
    [
        "extra.onnx",
        "weights",
        "decoder.onnx_data",
        "tokenizer_config.json",
        "audio_processor_config.json",
        "merges.txt",
        "sub/encoder.onnx",
    ],
)
def test_a_file_loading_could_read_added_to_an_onnx_folder_is_refused(staged, tmp_path, name):
    tuned = _tuned(tmp_path, staged)
    folder = _onnx_folder(tmp_path, tuned, None)
    _with_digests(folder)
    (folder / name).parent.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text("{}")
    run = _run(folder, tuned)
    assert run.status == "failed_harness"
    assert f"{name} was not written by it" in _detail(run, stt_verify.TWIN_CHECK)


def test_an_onnx_record_from_before_file_digests_passes_no_cost_gate(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = _onnx_folder(tmp_path, tuned, None)
    staged.answer = decoded(lambda i: [7], lambda ids: "habari")
    run = _run(folder, tuned, max_conversion_cost=0.5)
    assert run.status == "failed_harness"
    assert "records no file digests" in _detail(run, stt_verify.TWIN_CHECK)
    assert not any(name == "candidate.py" for name, _ in staged.specs)


def test_an_onnx_record_from_before_file_digests_is_measured_as_before(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = _onnx_folder(tmp_path, tuned, None)
    staged.answer = decoded(lambda i: [7], lambda ids: "habari")
    run = _run(folder, tuned)
    assert run.status == "passed", run.manifest["checks"]
    assert any("records no file digests" in t for t in run.manifest["limitations"])


def test_a_hub_reference_is_decoded_at_the_commit_the_file_came_from(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned)
    _edit_record(folder, lambda r: r.update(revision="169d4a43"))
    staged.answer = decoded(lambda i: [7], lambda ids: "habari")
    _run(folder, "openai/whisper-tiny", data=tmp_path / "prep" / "split.json")
    sides = _spec(staged, "reference.py")["sides"]
    assert sides[0] == {"name": "reference", "model": "openai/whisper-tiny", "revision": "169d4a43"}


def test_a_local_reference_carries_no_revision(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned)
    _edit_record(folder, lambda r: r.update(revision="169d4a43"))
    staged.answer = decoded(lambda i: [7], lambda ids: "habari")
    _run(folder, tuned)
    assert "revision" not in _spec(staged, "reference.py")["sides"][0]


# --- what a run notes ----------------------------------------------------------------------------


def test_few_clips_and_clips_cut_at_the_cap_are_noted(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned)
    answer = decoded(lambda i: [7], lambda ids: "habari")

    def capped(script: str, spec: dict[str, Any]) -> dict[str, Any] | None:
        out = answer(script, spec)
        if script == "candidate.py" and out is not None:
            out["rows"][spec["rows"][0]["id"]]["capped"] = True
        return out

    staged.answer = capped
    notes = _run(folder, tuned).manifest["limitations"]
    assert any(n.startswith("8 held-out clips, below 200") for n in notes)
    assert any(n.startswith("1 held-out clip(s) ran to the 128-token cap") for n in notes)


def test_clips_within_the_cap_carry_no_cap_note(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned)
    staged.answer = decoded(lambda i: [7], lambda ids: "habari")
    notes = _run(folder, tuned).manifest["limitations"]
    assert not any("token cap" in n for n in notes)


def test_a_gpu_onnx_folder_and_threads_are_noted(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = _onnx_folder(tmp_path, tuned, "cuda")
    staged.answer = decoded(lambda i: [7], lambda ids: "habari")
    notes = _run(folder, tuned, backend="gpu", threads=2).manifest["limitations"]
    assert any("the cuda provider its genai_config.json names" in n for n in notes)
    assert any(n.startswith("--threads sets the reference's CPU threads only") for n in notes)


def test_a_cpu_onnx_folder_carries_no_provider_note(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = _onnx_folder(tmp_path, tuned, None)
    staged.answer = decoded(lambda i: [7], lambda ids: "habari")
    notes = _run(folder, tuned).manifest["limitations"]
    assert not any("provider its genai_config.json names" in n for n in notes)
    assert not any("--threads" in n for n in notes)


@pytest.mark.parametrize("limit", [0, -1])
def test_a_limit_below_one_clip_is_refused(tmp_path, limit):
    with pytest.raises(stt_verify.SttVerifyError, match="at least one clip"):
        stt_verify.SttVerifyRequest(model=tmp_path, reference=None, limit=limit)


def test_an_empty_provider_entry_is_the_cpu_and_an_unknown_one_is_refused(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = _onnx_folder(tmp_path, tuned, None)
    cfg = {"model": {"decoder": {"session_options": {"provider_options": [{}]}}}}
    (folder / "genai_config.json").write_text(json.dumps(cfg))
    staged.answer = decoded(lambda i: [7], lambda ids: "habari")
    assert _run(folder, tuned).status == "passed"
    cfg = {"model": {"decoder": {"session_options": {"provider_options": [{"qnn": {}}]}}}}
    (folder / "genai_config.json").write_text(json.dumps(cfg))
    with pytest.raises(stt_verify.SttVerifyError, match="names the provider 'qnn'"):
        _run(folder, tuned)


# --- a timed-out stage keeps what it said ---------------------------------------------------------


def test_a_tune_that_times_out_keeps_its_output(staged, tmp_path):
    from test_stt import prepare as prep

    from litetune import stt_tune

    assert prep(tmp_path).outcome is Outcome.PASSED
    staged.faults[stt_tune.SCRIPT_NAME] = subprocess.TimeoutExpired(
        ["python"], 5, output=b"step 3 loss 1.2\n", stderr="slow"
    )
    result = tune(tmp_path, timeout_s=5)
    assert result.outcome is not Outcome.PASSED
    log = (tmp_path / "tune" / stt_tune.LOG_NAME).read_text()
    assert "step 3 loss 1.2" in log and "slow" in log


def test_a_convert_that_times_out_keeps_its_output(staged, tmp_path):
    from litetune import stt_litert, stt_onnx

    tuned = _tuned(tmp_path, staged)
    staged.faults[stt_litert.SCRIPT_NAME] = subprocess.TimeoutExpired(
        ["python"], 5, output="exporting fp32\n"
    )
    stt_litert.run_stt_convert(
        stt_litert.SttConvertRequest(model=str(tuned), output_dir=tmp_path / "lit", timeout_s=5)
    )
    assert "exporting fp32" in (tmp_path / "lit" / stt_litert.LOG_NAME).read_text()
    staged.faults[stt_onnx.SCRIPT_NAME] = subprocess.TimeoutExpired(
        ["python"], 5, stderr=b"building cpu-int4\n"
    )
    stt_onnx.run_stt_onnx(
        stt_onnx.SttOnnxRequest(model=str(tuned), output_dir=tmp_path / "onx", timeout_s=5)
    )
    assert "building cpu-int4" in (tmp_path / "onx" / stt_onnx.LOG_NAME).read_text()


def test_a_tune_from_a_tune_output_reads_its_merged_checkpoint(staged, tmp_path):
    from litetune import stt_tune

    first = _tuned(tmp_path, staged)
    staged.answer = trained
    result = stt_tune.run_stt_tune(
        stt_tune.SttTuneRequest(
            data=tmp_path / "prep" / "split.json", output_dir=tmp_path / "again", model=str(first)
        )
    )
    assert result.outcome is Outcome.PASSED, result.checks.as_dict()
    assert _spec(staged, stt_tune.SCRIPT_NAME)["model"] == str(first / "model")


def test_a_limit_of_one_clip_is_taken(tmp_path):
    assert stt_verify.SttVerifyRequest(model=tmp_path, reference=None, limit=1).limit == 1


@pytest.mark.parametrize(("floor", "noted"), [(8, False), (9, True)])
def test_the_few_clips_note_starts_below_the_floor(staged, tmp_path, monkeypatch, floor, noted):
    monkeypatch.setattr(stt_verify, "MIN_HELDOUT_CLIPS", floor)
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned)
    staged.answer = decoded(lambda i: [7], lambda ids: "habari")
    notes = _run(folder, tuned).manifest["limitations"]
    assert any(n.startswith("8 held-out clips, below") for n in notes) is noted


def test_the_container_is_read_from_the_folder_and_its_graph_run(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned)
    staged.answer = decoded(lambda i: [7], lambda ids: "habari")
    run = _run(folder, tuned)
    assert run.status == "passed", run.manifest
    spec = _spec(staged, "candidate.py")
    # The script is given the container; it copies the graph section out itself.
    assert spec["container"] == str(folder / stt_litert.FILE_NAME) and "file" not in spec
    assert run.manifest["container"]["graph_same"] is True
    check = stt_litert.CONTAINER_CHECK.format(precision="int8")
    assert any(c["name"] == check and c["outcome"] == "passed" for c in run.manifest["checks"])


def test_a_container_whose_graph_convert_json_does_not_record_fails_the_harness(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned)
    _edit_record(folder, lambda r: r["files"]["int8"].update(graph_sha256="another"))
    staged.answer = decoded(lambda i: [7], lambda ids: "habari")
    run = _run(folder, tuned)
    assert run.status == "failed_harness"
    detail = _detail(run, stt_litert.CONTAINER_CHECK.format(precision="int8"))
    assert "the graph section is not the file the export wrote" in detail
    assert not any(name == "reference.py" for name, _ in staged.specs)  # nothing compared


# --- a bare model.tflite folder ------------------------------------------------------------------


def test_a_tflite_folder_is_measured_from_its_own_graph(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned, fmt="tflite")
    staged.answer = decoded(lambda i: [7], lambda ids: "habari")
    run = _run(folder, tuned)
    assert run.status == "passed", run.manifest["checks"]
    spec = _spec(staged, "candidate.py")
    # The script is given the folder's model.tflite, the graph that runs; no container.
    assert spec["graph"] == str(folder / "model.tflite")
    assert "container" not in spec and "file" not in spec
    assert spec["backend"] == "cpu" and spec["threads"] == 4
    assert run.manifest["format"] == "tflite"
    assert run.manifest["candidate_sha256"] == stt_dataset.sha256_file(folder / "model.tflite")
    assert run.manifest["graph"]["graph_same"] is True and "container" not in run.manifest
    names = {c["name"]: c["outcome"] for c in run.manifest["checks"]}
    assert names[stt_litert.GRAPH_CHECK.format(precision="int8")] == "passed"
    assert stt_litert.CONTAINER_CHECK.format(precision="int8") not in names
    assert any(name == "reference.py" for name, _ in staged.specs)
    assert any(
        line.startswith("  candidate (tflite): WER") for line in stt_verify.summarise(run.manifest)
    )


def _folder_0133(tmp_path: Path, tuned: Path, sep: str = "/") -> Path:
    """The int8 folder litetune 0.13.3's `convert litertlm` wrote: the bare model.tflite under a
    record of format "litertlm" naming that file and its sha256 (v0.13.3 stt_litert.py)."""
    root = tmp_path / "lit"
    (root / "int8").mkdir(parents=True)
    (root / "int8" / "model.tflite").write_bytes(b"x")
    (root / "int8" / "tokenizer.json").write_text(json.dumps(TOKENIZER))
    entry = {
        "path": sep.join([str(root), "int8", "model.tflite"]),
        "bytes": 1,
        "sha256": stt_dataset.sha256_file(root / "int8" / "model.tflite"),
        "recipe": "dynamic_wi8_afp32",
        "storage": "int8",
    }
    record = {
        "schema": "litetune.convert-stt/1",
        "litetune_version": "0.13.3",
        "direction": "stt",
        "format": "litertlm",
        "outcome": "passed",
        "language": "sw",
        "model": str(tuned),
        "files": {"int8": entry},
    }
    (root / "convert.json").write_text(json.dumps(record))
    return root / "int8"


@pytest.mark.parametrize("sep", ["/", "\\"])
def test_a_folder_litetune_0133_wrote_is_measured_from_its_graph(staged, tmp_path, sep):
    tuned = _tuned(tmp_path, staged)
    folder = _folder_0133(tmp_path, tuned, sep)
    assert stt_verify.is_stt_run(folder, None) is True
    assert stt_verify.is_stt_run(folder / "model.tflite", None) is True
    staged.answer = decoded(lambda i: [7], lambda ids: "habari")
    with_graph = staged.answer

    def answer(script: str, spec: dict[str, Any]) -> dict[str, Any] | None:
        out = with_graph(script, spec)
        if script == "candidate.py":
            out["graph"] = {
                **out["graph"],
                "graph_sha256": stt_dataset.sha256_file(folder / "model.tflite"),
            }
        return out

    staged.answer = answer
    run = _run(folder, tuned)
    assert run.status == "passed", run.manifest["checks"]
    assert run.manifest["format"] == "tflite" and run.manifest["graph"]["graph_same"] is True
    assert _spec(staged, "candidate.py")["graph"] == str(folder / "model.tflite")


def test_a_0133_record_whose_file_is_another_is_not_taken(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = _folder_0133(tmp_path, tuned)
    (folder / "model.tflite").write_bytes(b"y")
    staged.answer = decoded(lambda i: [7], lambda ids: "habari")
    run = _run(folder, tuned)
    assert run.status == "failed_harness"
    assert "sha256 differs" in _detail(run, stt_verify.TWIN_CHECK)


def test_a_litertlm_folder_runs_no_graph_check(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned)
    staged.answer = decoded(lambda i: [7], lambda ids: "habari")
    run = _run(folder, tuned)
    assert run.status == "passed"
    names = [c["name"] for c in run.manifest["checks"]]
    assert stt_litert.GRAPH_CHECK.format(precision="int8") not in names
    assert "graph" not in run.manifest
    assert any(
        line.startswith("  candidate (litertlm): WER")
        for line in stt_verify.summarise(run.manifest)
    )


def test_a_tflite_folders_file_names_the_folder(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned, fmt="tflite")
    assert stt_verify.is_stt_run(folder / "model.tflite", None) is True
    assert stt_verify.is_stt_run(folder, None) is True
    staged.answer = decoded(lambda i: [7], lambda ids: "habari")
    run = _run(folder / "model.tflite", tuned)
    assert run.status == "passed", run.manifest["checks"]
    assert _spec(staged, "candidate.py")["graph"] == str(folder / "model.tflite")


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({"graph_sha256": "another"}, "model.tflite is not the file the export wrote"),
        ({"graph_sha256": None}, "model.tflite is not the file the export wrote"),
        ({"graph_metadata": ["LiteRtStamp"]}, "compiled for an NPU"),
    ],
)
def test_a_tflite_graph_convert_did_not_write_fails_the_harness(staged, tmp_path, change, said):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned, fmt="tflite")
    answer = decoded(lambda i: [7], lambda ids: "habari")

    def other(script: str, spec: dict[str, Any]) -> dict[str, Any] | None:
        out = answer(script, spec)
        if script == "candidate.py" and out is not None:
            out["graph"] = graph_report("int8", **change)
        return out

    staged.answer = other
    run = _run(folder, tuned)
    assert run.status == "failed_harness"
    assert said in _detail(run, stt_litert.GRAPH_CHECK.format(precision="int8"))
    assert not any(name == "reference.py" for name, _ in staged.specs)  # nothing compared


def test_a_tflite_graph_convert_json_does_not_record_fails_the_harness(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned, fmt="tflite")
    _edit_record(folder, lambda r: r["files"]["int8"].update(graph_sha256="another"))
    staged.answer = decoded(lambda i: [7], lambda ids: "habari")
    run = _run(folder, tuned)
    assert run.status == "failed_harness"
    detail = _detail(run, stt_litert.GRAPH_CHECK.format(precision="int8"))
    assert "model.tflite is not the file the export wrote" in detail


def test_a_tflite_file_convert_json_does_not_vouch_for_is_could_not_check(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned, fmt="tflite")
    _edit_record(folder, lambda r: r["files"]["int8"].update(sha256="0" * 64))
    before = len(staged.specs)
    run = _run(folder, tuned)
    assert run.status == "failed_harness"
    assert "its model.tflite is not the file convert.json records" in _detail(
        run, stt_verify.TWIN_CHECK
    )
    assert len(staged.specs) == before


def test_a_tflite_file_not_fully_on_the_gpu_is_could_not_check(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned, fmt="tflite")
    answer = decoded(lambda i: [7], lambda ids: "habari")

    def partly(script: str, spec: dict[str, Any]) -> dict[str, Any] | None:
        out = answer(script, spec)
        if script == "candidate.py" and out is not None:
            out["runtime"] = {"accelerator": "gpu", "fully_accelerated": False}
        return out

    staged.answer = partly
    run = _run(folder, tuned, backend="gpu")
    assert run.status == "failed_harness"
    assert "not fully accelerated" in _detail(run, stt_verify.CANDIDATE_CHECK)


def test_a_tflite_file_on_another_backend_is_refused(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned, fmt="tflite")
    with pytest.raises(stt_verify.SttVerifyError, match="runs on cpu or gpu"):
        _run(folder, tuned, backend="npu")


def test_a_folder_of_no_conversion_names_every_file_a_folder_is_known_by(tmp_path):
    with pytest.raises(stt_verify.SttVerifyError) as raised:
        _run(tmp_path, None)
    assert "(a model.litertlm, model.tflite or genai_config.json," in str(raised.value)


# --- an untuned checkpoint: each row in its own language -----------------------------------------

LANGUAGE_TOKENS = [
    {"id": 50259, "content": "<|en|>"},
    {"id": 50266, "content": "<|ja|>"},
]


def _untuned(tmp_path: Path, staged: StagedToolchain, folder: Path) -> Path:
    """`folder`'s checkpoint with its tune record gone, as the Hub's own checkpoint has none,
    the conversion recorded in litetune's default language, the held-out rows in ja, sw and none."""
    tuned = tmp_path / "tune"
    (tuned / stt_dataset.RECORD_NAME).unlink()
    tokenizer = json.loads(json.dumps(TOKENIZER))
    tokenizer["added_tokens"] += LANGUAGE_TOKENS
    (folder / "tokenizer.json").write_text(json.dumps(tokenizer))
    record_path = folder.parent / "convert.json"
    record = json.loads(record_path.read_text())
    record["language"] = stt_dataset.DEFAULT_LANGUAGE
    record_path.write_text(json.dumps(record))
    languages = ["ja", "sw", None]

    def relabel(rows):
        out = []
        for i, row in enumerate(rows):
            row = dict(row)
            row.pop("language", None)
            if languages[i % 3]:
                row["language"] = languages[i % 3]
            out.append(row)
        return out

    _rewrite_heldout(tmp_path, relabel)
    staged.answer = decoded(lambda i: [7], lambda ids: "habari")
    return tuned


def _prompts(spec: dict[str, Any]) -> list[tuple[str, list[int] | None]]:
    return [(r["language"], r.get("prompt")) for r in spec["rows"]]


EN, JA, SW = 50259, 50266, 50318


def test_an_untuned_checkpoint_decodes_each_row_with_its_own_language(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned)
    _untuned(tmp_path, staged, folder)
    run = _run(folder, tuned, data=tmp_path / "prep" / "split.json")
    assert run.status == "passed", run.manifest["checks"]
    want = {"ja": [50258, JA, 50359, 50363], "sw": [50258, SW, 50359, 50363], "en": None}
    for script in ("candidate.py", "reference.py"):
        rows = _prompts(_spec(staged, script))
        assert {lang for lang, _ in rows} == {"ja", "sw", "en"}
        assert all(prompt == want[lang] for lang, prompt in rows), rows
    # A row without a language keeps the conversion's, decoded with the spec's own prompt.
    assert _spec(staged, "candidate.py")["ids"]["prompt"] == [50258, EN, 50359, 50363]
    assert run.manifest["row_languages"] == ["en", "ja", "sw"]
    assert not any("held-out rows in" in t for t in run.manifest["limitations"])


def test_the_decoding_follows_the_conversions_record_not_where_the_reference_sits(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned)
    # A tuned checkpoint's conversion, measured against a copy that left its litetune.json behind.
    _untuned(tmp_path, staged, folder)
    _edit_record(folder, lambda r: r.update(decode=stt_dataset.DECODE_TUNED))
    run = _run(folder, tuned, data=tmp_path / "prep" / "split.json")
    assert run.status == "passed", run.manifest["checks"]
    assert run.manifest["decode"] == stt_dataset.DECODE_TUNED
    assert all(prompt is None for _, prompt in _prompts(_spec(staged, "candidate.py")))
    assert "row_languages" not in run.manifest
    assert any("held-out rows in ja, sw" in t for t in run.manifest["limitations"])


def test_a_conversion_recorded_before_its_decoding_was_reads_the_reference(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned)
    _untuned(tmp_path, staged, folder)
    _edit_record(folder, lambda r: r.pop("decode", None))
    run = _run(folder, tuned, data=tmp_path / "prep" / "split.json")
    assert run.status == "passed", run.manifest["checks"]
    assert run.manifest["decode"] == stt_dataset.DECODE_PER_ROW
    assert run.manifest["row_languages"] == ["en", "ja", "sw"]


def test_an_untuned_onnx_folder_gives_each_row_its_own_prompt_text(staged, tmp_path):
    tuned = _tuned(tmp_path, staged)
    folder = _onnx_folder(tmp_path, tuned, None)
    _untuned(tmp_path, staged, folder)
    assert _run(folder, tuned, data=tmp_path / "prep" / "split.json").status == "passed"
    rows = _spec(staged, "candidate.py")["rows"]
    texts = {r["language"]: r.get("prompt_text") for r in rows}
    assert texts == {
        "ja": "<|startoftranscript|><|ja|><|transcribe|><|notimestamps|>",
        "sw": PROMPT_TEXT,
        "en": None,
    }


def test_a_tuned_checkpoint_still_decodes_every_row_in_its_language(staged, tmp_path):
    assert prepare(tmp_path, language="en").outcome is Outcome.PASSED
    tuned = _tuned(tmp_path, staged)
    folder = converted_folder(tmp_path, tuned)
    staged.answer = decoded(lambda i: [7], lambda ids: "habari")
    run = _run(folder, tuned)
    for script in ("candidate.py", "reference.py"):
        assert all("prompt" not in r for r in _spec(staged, script)["rows"])
    assert "row_languages" not in run.manifest


@pytest.mark.parametrize(
    "script", [stt_verify.LITERT_SCRIPT, stt_verify.ONNX_SCRIPT, stt_verify.REFERENCE_SCRIPT]
)
def test_every_decoder_takes_a_rows_own_prompt_before_the_specs(script):
    assert script.count('clip.get("prompt", ids["prompt"])') == 1
    if script is stt_verify.ONNX_SCRIPT:
        assert 'clip.get("prompt_text", prompt_text)' in script
        assert 'ids["prompt"]' not in script.split('clip.get("prompt", ids["prompt"])')[1]
