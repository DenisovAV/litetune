"""`tune` for a Whisper checkpoint: the request's refusals, how each way a training run ends is
judged, what the run records, and what a caller reads back (`summarise`, `model_language`).

The training script is answered by `test_stt.FakeSttToolchain`; `RecordingToolchain` below adds
what that fake does not carry: the device probe's own fields, the script's stdout, and the
timeout each run was given.
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from conftest import probe_answer
from test_stt import MODEL_FILES, FakeSttToolchain, prepare, toolchain, trained, tune

from litetune import envs, owned, stt_dataset, stt_tune
from litetune.checks import Check, CheckSet, Outcome

__all__ = ["toolchain"]  # the fixture, imported so that pytest finds it here


@dataclass
class RecordingToolchain(FakeSttToolchain):
    """`FakeSttToolchain`, with the probe's extra fields, a stdout, and the timeouts recorded."""

    probe_fields: dict[str, Any] = field(default_factory=dict)
    stdout: str = ""
    timeouts: list[int] = field(default_factory=list)

    def __call__(self, args, timeout: int = 3600, **kwargs) -> subprocess.CompletedProcess:
        if len(args) >= 2 and args[1] == "-c" and self.probe_fields:
            answer = probe_answer(self.probe_device, **self.probe_fields)
            return subprocess.CompletedProcess(args, 0, answer + "\n", "")
        proc = super().__call__(args, timeout=timeout, **kwargs)
        if not (len(args) >= 2 and args[1] == "-c"):
            self.timeouts.append(timeout)
            proc.stdout = self.stdout
        return proc


@pytest.fixture
def rig(toolchain, monkeypatch) -> RecordingToolchain:
    fake = RecordingToolchain()
    monkeypatch.setattr(envs.StageEnv, "run", fake)
    return fake


def _ending(
    rig: RecordingToolchain, returncode: int, script: dict[str, Any], stderr: str = ""
) -> None:
    rig.returncode = returncode
    rig.stderr = stderr
    rig.answer = lambda name, spec: dict(script)


def _only_not_passed(result: stt_tune.SttTuneResult) -> Check:
    others = [c for c in result.checks.checks if c.outcome is not Outcome.PASSED]
    assert len(others) == 1, [(c.name, c.outcome, c.detail) for c in others]
    return others[0]


def _whisper_folder(path: Path) -> Path:
    path.mkdir(parents=True)
    for name, text in MODEL_FILES.items():
        (path / name).write_text(text)
    return path


def _edit_split(tmp_path: Path, edit: Any) -> None:
    path = tmp_path / "prep" / "split.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    edit(record)
    path.write_text(json.dumps(record), encoding="utf-8")


def _request(tmp_path: Path, **kw: Any) -> stt_tune.SttTuneRequest:
    return stt_tune.SttTuneRequest(data=tmp_path / "s.json", output_dir=tmp_path / "t", **kw)


# --- the request ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kw", "said"),
    [
        ({"learning_rate": float("inf")}, "--learning-rate"),
        ({"learning_rate": -1.0}, "--learning-rate"),
        ({"epochs": 0.0}, "--epochs"),
        ({"seed": -1}, "--seed"),
        ({"seed": True}, "--seed"),
        ({"timeout_s": 0}, "--timeout-s"),
        ({"lora_dropout": 1.0}, "--lora-dropout"),
        ({"lora_dropout": -0.1}, "--lora-dropout"),
        ({"lora_dropout": float("nan")}, "--lora-dropout"),
        ({"lora_dropout": True}, "--lora-dropout"),
        ({"lora_dropout": False}, "--lora-dropout"),
        ({"method": "full", "lora_dropout": 0.1}, "--lora-dropout"),
    ],
)
def test_a_request_out_of_range_is_refused_by_its_flag(tmp_path, kw, said):
    with pytest.raises(stt_tune.SttTuneError, match=said):
        _request(tmp_path, **kw)


@pytest.mark.parametrize(
    "kw",
    [
        {"batch_size": 1},
        {"lora_rank": 1, "lora_alpha": 1},
        {"seed": 0},
        {"timeout_s": 1},
        {"epochs": 0.5, "learning_rate": 1e-6},
    ],
)
def test_the_smallest_valid_values_are_accepted(tmp_path, kw):
    request = _request(tmp_path, **kw)
    settings = request.settings()
    for key, value in kw.items():
        if key in settings:
            assert settings[key] == value


def test_a_hub_model_takes_a_revision(tmp_path):
    request = _request(tmp_path, revision="abc123")
    assert request.resolved_revision == "abc123"


def test_a_local_folder_takes_no_revision(tmp_path):
    local = _whisper_folder(tmp_path / "base")
    with pytest.raises(stt_tune.SttTuneError, match="local folder, which has no revision"):
        _request(tmp_path, model=str(local), revision="abc123")
    request = _request(tmp_path, model=str(local))
    assert request.model_is_local and request.resolved_revision is None


def test_a_request_cannot_be_changed_after_its_checks(tmp_path):
    request = _request(tmp_path)
    with pytest.raises(dataclasses.FrozenInstanceError):
        request.method = "qlora"


def test_a_single_small_batch_is_one_step():
    assert stt_tune.plan_steps(1.0, 1, 16) == 1
    assert stt_tune.plan_steps(1.0, 33, 16) == 3
    # each pass ends on its own partial batch: 20 rows at 16 is two steps a pass
    assert stt_tune.plan_steps(5.0, 20, 16) == 10
    assert stt_tune.plan_steps(5.0, 2931, 16) == 920


# --- what the script is handed -------------------------------------------------------------------


def test_the_script_gets_the_documented_defaults_and_the_run_its_timeout(rig, tmp_path):
    rig.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED
    spec = rig.specs[-1][1]
    assert spec["seed"] == 0
    assert spec["warmup_steps"] == 50
    assert spec["lora_dropout"] == 0.05
    assert spec["lora_targets"] == ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]
    assert spec["detect_clips"] == 64
    assert rig.timeouts == [12 * 3600]


def test_a_given_lora_dropout_reaches_the_script(rig, tmp_path):
    rig.answer = trained
    assert tune(tmp_path, lora_dropout=0.1).outcome is Outcome.PASSED
    spec = rig.specs[-1][1]
    assert spec["lora_dropout"] == 0.1
    assert (spec["lora_rank"], spec["lora_alpha"], spec["seed"]) == (32, 64, 0)


def test_a_given_seed_and_timeout_reach_the_script(rig, tmp_path):
    rig.answer = trained
    tune(tmp_path, seed=7, timeout_s=600)
    assert rig.specs[-1][1]["seed"] == 7
    assert rig.timeouts == [600]


# --- refusals before training --------------------------------------------------------------------


def test_a_missing_split_is_refused_by_data(tmp_path):
    with pytest.raises(stt_tune.SttTuneError, match="--data"):
        stt_tune.run_stt_tune(
            stt_tune.SttTuneRequest(data=tmp_path / "none.json", output_dir=tmp_path / "t")
        )


def test_a_split_without_training_clips_is_refused(tmp_path):
    assert prepare(tmp_path).outcome is Outcome.PASSED
    _edit_split(tmp_path, lambda r: r.update(train=[]))
    with pytest.raises(stt_tune.SttTuneError, match="has no training clips"):
        tune(tmp_path)


def test_an_output_folder_that_is_someone_elses_is_refused(tmp_path):
    (tmp_path / "tune").mkdir()
    (tmp_path / "tune" / "mine.txt").write_text("not litetune's")
    with pytest.raises(stt_tune.SttTuneError, match="--output-dir"):
        tune(tmp_path)


# --- a run that passes ---------------------------------------------------------------------------


def test_a_passing_run_reports_its_numbers(rig, tmp_path, monkeypatch, capsys):
    clock: Iterator[float] = iter([10.0, 12.3456789])
    monkeypatch.setattr(stt_tune, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    rig.stdout = "out-line\n"
    rig.stderr = "err-line"
    rig.answer = lambda name, spec: {**(trained(name, spec) or {}), "train_seconds": 3.04}
    result = tune(tmp_path)
    assert result.outcome is Outcome.PASSED
    report = json.loads((tmp_path / "tune" / "tune.json").read_text())
    assert report["outcome"] == "passed"
    assert report["seconds"] == 2.346
    assert report["train_rows"] == 32
    assert (tmp_path / "tune" / "train.log").read_text() == "out-line\nerr-line"
    training = next(c for c in result.checks.checks if c.name == stt_tune.TRAINING_CHECK)
    assert " on cuda, " in training.detail
    assert training.observed["seconds"] == 3.0
    record = json.loads((tmp_path / "tune" / "litetune.json").read_text())
    assert record["loss"] == {"first": 2.5, "last": 0.5, "last_20_mean": 0.7}
    assert result.limitations == []
    # No `events` given: nothing is echoed for a library caller.
    assert '"stage_started"' not in capsys.readouterr().err


def test_a_script_that_gives_no_training_time_reports_zero(rig, tmp_path):
    def answer(name: str, spec: dict[str, Any]) -> dict[str, Any] | None:
        out = trained(name, spec) or {}
        out.pop("train_seconds")
        return out

    rig.answer = answer
    result = tune(tmp_path)
    training = next(c for c in result.checks.checks if c.name == stt_tune.TRAINING_CHECK)
    assert training.observed["seconds"] == 0.0


@pytest.mark.parametrize(
    "fields",
    [
        {"os": "Darwin", "machine": "arm64"},  # the CPU on a Mac: MPS not there
        {"cuda_build": "12.8"},  # a CUDA build that reaches no device
    ],
)
def test_a_cpu_the_probe_had_to_choose_is_a_limitation(rig, tmp_path, fields):
    rig.probe_device = "cpu"
    rig.probe_fields = fields
    rig.answer = trained
    result = tune(tmp_path)
    assert result.outcome is Outcome.PASSED
    assert len(result.limitations) == 1 and "cpu" in result.limitations[0].lower()


def test_rows_without_a_language_are_counted_in_the_detected_note(rig, tmp_path):
    assert prepare(tmp_path).outcome is Outcome.PASSED

    def drop(record: dict[str, Any]) -> None:
        for row in record["train"][:3]:
            row.pop("language", None)

    _edit_split(tmp_path, drop)
    detected = {"language": "sw", "clips": 3}
    rig.answer = lambda name, spec: {**(trained(name, spec) or {}), "detected": detected}
    result = tune(tmp_path)
    assert result.outcome is Outcome.PASSED
    notes = [t for t in result.limitations if "give no language" in t]
    assert len(notes) == 1 and notes[0].startswith("3 training row(s) give no language")


def test_a_second_run_removes_the_files_the_first_left_and_it_did_not(rig, tmp_path):
    def with_extra(name: str, spec: dict[str, Any]) -> dict[str, Any] | None:
        out = trained(name, spec)
        (Path(spec["model_out"]) / "old.bin").write_text("first run only")
        return out

    rig.answer = with_extra
    assert tune(tmp_path).outcome is Outcome.PASSED
    assert (tmp_path / "tune" / "model" / "old.bin").is_file()
    rig.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED
    assert not (tmp_path / "tune" / "model" / "old.bin").exists()
    assert (tmp_path / "tune" / "model" / "config.json").is_file()


def test_a_checkpoint_that_cannot_be_moved_leaves_the_previous_one(rig, tmp_path, monkeypatch):
    rig.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED
    first = (tmp_path / "tune" / "litetune.json").read_text()
    real_install = owned.OwnedFolder.install

    def refuse_the_checkpoint(self, relatives):
        relatives = list(relatives)
        if stt_tune.LOG_NAME in relatives and len(relatives) > 1:
            raise OSError("disk went away")
        return real_install(self, relatives)

    monkeypatch.setattr(owned.OwnedFolder, "install", refuse_the_checkpoint)
    result = tune(tmp_path)
    failed = _only_not_passed(result)
    assert failed.name == stt_tune.CHECKPOINT_CHECK and "disk went away" in failed.detail
    assert (tmp_path / "tune" / "model" / "config.json").is_file()
    assert (tmp_path / "tune" / "litetune.json").read_text() == first


# --- each way a run ends -------------------------------------------------------------------------


def test_a_killed_run_names_its_stderr(rig, tmp_path):
    _ending(rig, -9, {"stage": "train"}, stderr="oom-killer was here")
    check = _only_not_passed(tune(tmp_path))
    assert check.outcome is Outcome.UNCHECKED and check.name == stt_tune.TRAINING_CHECK
    assert "oom-killer was here" in check.detail


def test_a_killed_run_without_stderr_says_none(rig, tmp_path):
    _ending(rig, -9, {"stage": "train"})
    check = _only_not_passed(tune(tmp_path))
    assert check.detail.endswith("stderr: none")


def test_a_refusal_of_the_base_model_fails_the_model_check(rig, tmp_path):
    _ending(rig, stt_tune.REFUSED_EXIT, {"stage": "model", "refused": "not a Whisper"})
    check = _only_not_passed(tune(tmp_path))
    assert check.outcome is Outcome.FAILED and check.name == stt_tune.MODEL_CHECK
    assert check.detail == "not a Whisper"


def test_the_refused_exit_without_a_refusal_is_a_plain_failure(rig, tmp_path):
    _ending(rig, stt_tune.REFUSED_EXIT, {"stage": "train"}, stderr="Traceback: boom")
    check = _only_not_passed(tune(tmp_path))
    assert check.outcome is Outcome.FAILED and check.name == stt_tune.TRAINING_CHECK
    assert f"exited {stt_tune.REFUSED_EXIT}" in check.detail and "boom" in check.detail


def test_a_gpu_failure_is_could_not_check_and_names_the_machine(rig, tmp_path):
    stderr = "Traceback\ntorch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2 GiB"
    _ending(rig, 1, {"stage": "train"}, stderr=stderr)
    check = _only_not_passed(tune(tmp_path))
    assert check.outcome is Outcome.UNCHECKED and check.name == stt_tune.TRAINING_CHECK
    assert "machine failure (OutOfMemoryError)" in check.detail
    assert "Tried to allocate 2 GiB" in check.detail


def test_a_base_that_cannot_load_is_could_not_check(rig, tmp_path):
    _ending(rig, 1, {"stage": "model"}, stderr="RepositoryNotFoundError: nope")
    check = _only_not_passed(tune(tmp_path))
    assert check.outcome is Outcome.UNCHECKED and check.name == stt_tune.MODEL_CHECK
    assert "RepositoryNotFoundError: nope" in check.detail


def test_a_script_failure_while_training_fails_the_training_check(rig, tmp_path):
    _ending(rig, 1, {"stage": "train"}, stderr="ValueError: bad batch")
    check = _only_not_passed(tune(tmp_path))
    assert check.outcome is Outcome.FAILED and check.name == stt_tune.TRAINING_CHECK
    assert "at its 'train' stage: ValueError: bad batch" in check.detail


def test_a_script_failure_while_saving_fails_the_checkpoint_check(rig, tmp_path):
    _ending(rig, 1, {"stage": "save", "failed": "tensors differ on read-back"})
    result = tune(tmp_path)
    check = _only_not_passed(result)
    assert check.outcome is Outcome.FAILED and check.name == stt_tune.CHECKPOINT_CHECK
    assert check.detail.endswith("at its 'save' stage: tensors differ on read-back")
    assert any("the training script's output is in" in t for t in result.limitations)


def test_an_exit_0_that_wrote_no_checkpoint_is_could_not_check(rig, tmp_path):
    _ending(rig, 0, {"stage": "done", "loss": {"first": 1.0, "last": 0.5}})
    check = _only_not_passed(tune(tmp_path))
    assert check.outcome is Outcome.UNCHECKED and check.name == stt_tune.CHECKPOINT_CHECK
    assert not (tmp_path / "tune" / "model").exists()


# --- what a caller reads back --------------------------------------------------------------------


def test_the_summary_of_a_passing_run(rig, tmp_path):
    rig.answer = trained
    lines = stt_tune.summarise(tune(tmp_path))
    assert lines[0] == "outcome: passed"
    assert "  loss 2.5000 → 0.5000" in lines
    assert f"  {tmp_path / 'tune' / 'model'}" in lines
    assert not any(line.startswith("  passed:") for line in lines)


def test_the_summary_of_a_failed_run_names_the_check(rig, tmp_path):
    _ending(
        rig,
        stt_tune.REFUSED_EXIT,
        {"stage": "data", "refused": "row-000003 (140 tokens)", "refused_check": "rows"},
    )
    lines = stt_tune.summarise(tune(tmp_path))
    assert f"  failed: {stt_tune.ROWS_CHECK}: row-000003 (140 tokens)" in lines
    assert any(line.startswith("  note: the training script's output is in") for line in lines)


def test_the_summary_leaves_out_a_loss_it_has_half_of(tmp_path):
    result = stt_tune.SttTuneResult(
        request=_request(tmp_path),
        checks=CheckSet(name="t"),
        script={"loss": {"first": 2.5, "last": None}},
    )
    assert not any("loss" in line for line in stt_tune.summarise(result))


def test_a_tuned_checkpoint_gives_its_recorded_language(rig, tmp_path):
    rig.answer = trained
    tune(tmp_path)
    assert stt_tune.model_language(tmp_path / "tune" / "model") == "sw"
    assert stt_tune.model_language(tmp_path / "tune") == "sw"


def test_model_language_skips_another_stages_record(tmp_path):
    model = tmp_path / "t" / "model"
    model.mkdir(parents=True)
    (model / stt_dataset.RECORD_NAME).write_text(json.dumps({"direction": "llm", "language": "x"}))
    record = {"direction": stt_dataset.DIRECTION, "language": "sw"}
    (model.parent / stt_dataset.RECORD_NAME).write_text(json.dumps(record))
    assert stt_tune.model_language(model) == "sw"


@pytest.mark.parametrize(
    "record",
    [[1, 2], {"direction": stt_dataset.DIRECTION, "language": 5}],
)
def test_model_language_is_none_for_a_record_without_one(tmp_path, record):
    (tmp_path / stt_dataset.RECORD_NAME).write_text(json.dumps(record))
    assert stt_tune.model_language(tmp_path / "model") is None


def test_the_tuned_language_is_the_rows_majority_not_the_detected_one():
    # 1000 rows tagged sw and 5 untagged ones Whisper hears as en must tune and verify as sw: the
    # detected language fills in only the rows that gave none.
    script = stt_tune._TRAIN_SCRIPT
    assert 'out["language"] = max(sorted(languages), key=lambda k: languages[k])' in script
    assert 'out["language"] = detected["language"] if detected' not in script
    assert 'lang = r.get("language") or detected["language"]' in script


# --- the recipe flags of the LLM path: --micro-batch-size, --dtype, --max-seq-length -------------


def test_without_a_micro_batch_or_dtype_the_spec_and_settings_are_as_before(rig, tmp_path):
    rig.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED
    spec = rig.specs[-1][1]
    assert "micro_batch_size" not in spec and "dtype" not in spec
    assert "micro_batch_size" not in _request(tmp_path).settings()


def test_a_given_micro_batch_reaches_the_script_and_keeps_the_steps(rig, tmp_path):
    rig.answer = trained
    assert tune(tmp_path, micro_batch_size=4).outcome is Outcome.PASSED
    spec = rig.specs[-1][1]
    # 32 clips at batch 16 for the default 5 epochs, as without one.
    assert (spec["micro_batch_size"], spec["batch_size"], spec["steps"]) == (4, 16, 10)
    assert _request(tmp_path, micro_batch_size=4).settings()["micro_batch_size"] == 4


def test_a_dtype_of_float32_is_read_and_another_refused(tmp_path):
    assert _request(tmp_path, dtype="float32").dtype == "float32"
    with pytest.raises(stt_tune.SttTuneError, match="trains in float32 on every device"):
        _request(tmp_path, dtype="bfloat16")


@pytest.mark.parametrize(
    ("kw", "said"),
    [
        ({"micro_batch_size": 0}, "--micro-batch-size must be a positive integer"),
        ({"micro_batch_size": True}, "--micro-batch-size must be a positive integer"),
        ({"micro_batch_size": 17}, "more than the batch of 16"),
        ({"batch_size": 4, "micro_batch_size": 5}, "more than the batch of 4"),
    ],
)
def test_a_micro_batch_that_does_not_fit_the_batch_is_refused(tmp_path, kw, said):
    with pytest.raises(stt_tune.SttTuneError, match=said):
        _request(tmp_path, **kw)


def _row(prompt: int, transcript: int) -> tuple[str, list[int], list[int]]:
    return ("clip", [1] * prompt, [1] * prompt + [2] * transcript)


def test_the_scripts_passes_weigh_each_part_by_its_labelled_tokens():
    from test_stt import _scope

    passes = _scope(stt_tune._TRAIN_SCRIPT)["passes"]
    batch = [_row(4, 3), _row(4, 7), _row(4, 1), _row(4, 9), _row(4, 5)]
    # Without a micro-batch, or one the batch fits in: one pass, its mean as it is.
    for micro in (None, 5, 8):
        assert passes(batch, micro) == [(batch, None)]
    got = passes(batch, 2)
    assert [part for part, _ in got] == [batch[0:2], batch[2:4], batch[4:5]]
    # 25 labelled tokens: 3 + 7, 1 + 9 and 5 of them.
    assert [share for _, share in got] == [10 / 25, 10 / 25, 5 / 25]
    assert sum(share for _, share in got) == pytest.approx(1.0)
    # Each pass's mean, weighted by its share, is the mean over the whole batch's tokens.
    losses = [[0.5] * 3, [1.5] * 7, [2.0] * 1, [0.25] * 9, [3.0] * 5]
    flat = [v for row in losses for v in row]
    weighted = 0.0
    for first, (part, share) in zip((0, 2, 4), got, strict=True):
        tokens = [v for row in losses[first : first + len(part)] for v in row]
        weighted += sum(tokens) / len(tokens) * share
    assert weighted == pytest.approx(sum(flat) / len(flat))


def test_the_training_loop_runs_the_micro_batch_passes_and_weighs_each():
    script = stt_tune._TRAIN_SCRIPT
    # The loop's own uses of `passes`, which a test cannot run without torch; a run comparing
    # whole and micro-batched training on whisper-tiny is in the pull request that added them.
    assert 'for part, share in passes(batch, spec.get("micro_batch_size")):' in script
    assert "if share is not None:\n                loss = loss * share" in script


class _Stop(Exception):
    """Raised by the fake model once training is over: what follows needs real weights."""


def _fake_training_modules(log: list[tuple[Any, ...]], mel_bins: int):
    """Stand-ins for torch and transformers that record each backward pass and step."""
    import contextlib
    import types

    np = pytest.importorskip("numpy")

    class Loss:
        def __init__(self, rows, labelled, weight=None):
            self.rows, self.labelled, self.weight = rows, labelled, weight

        def __mul__(self, share):
            return Loss(self.rows, self.labelled, share)

        def item(self):
            return 1.0

        def backward(self):
            log.append(("backward", self.rows, self.weight, self.labelled))

    class Tensor:
        # Counts the tokens written into it: for the labels, the pass's labelled tokens.
        def __init__(self, shape):
            self.shape, self.written = shape, 0

        def __setitem__(self, key, value):
            self.written += len(value)

        def to(self, device):
            return self

    class Param:
        requires_grad = True

        def numel(self):
            return 1

    class Model:
        def to(self, device):
            return self

        def train(self):
            pass

        def eval(self):
            return self

        def float(self):
            raise _Stop

        def parameters(self):
            return [Param()]

        def state_dict(self):
            return {}

        def __call__(self, input_features, decoder_input_ids, labels):
            return types.SimpleNamespace(loss=Loss(decoder_input_ids.shape[0], labels.written))

    class Opt:
        def __init__(self, params, lr, weight_decay):
            pass

        def step(self):
            log.append(("step",))

        def zero_grad(self):
            pass

    class Sched:
        def __init__(self, opt, fn):
            pass

        def step(self):
            pass

        def get_last_lr(self):
            return [0.0]

    torch = types.SimpleNamespace()
    torch.__version__ = "fake"
    torch.float32, torch.long = "float32", "long"
    torch.manual_seed = lambda seed: None
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))
    torch.full = lambda shape, value, dtype=None: Tensor(shape)
    torch.tensor = lambda values: values
    torch.from_numpy = lambda array: Tensor(array.shape)
    torch.no_grad = contextlib.nullcontext
    scheduler = types.SimpleNamespace(LambdaLR=Sched)
    torch.optim = types.SimpleNamespace(AdamW=Opt, lr_scheduler=scheduler)
    torch.nn = types.SimpleNamespace(utils=types.SimpleNamespace(clip_grad_norm_=lambda p, n: None))

    class Tokenizer:
        def convert_tokens_to_ids(self, token):
            return 1

        def encode(self, text, add_special_tokens=False):
            return [3] * len(text.split())

    processor = types.SimpleNamespace(
        tokenizer=Tokenizer(),
        feature_extractor=lambda clips, sampling_rate, return_tensors: types.SimpleNamespace(
            input_features=np.zeros((len(clips), mel_bins, 3000), np.float32)
        ),
    )
    transformers = types.SimpleNamespace()
    transformers.__version__ = "fake"
    transformers.AutoConfig = types.SimpleNamespace(
        from_pretrained=lambda name, **kw: types.SimpleNamespace(
            model_type="whisper", num_mel_bins=mel_bins
        )
    )
    transformers.WhisperProcessor = types.SimpleNamespace(from_pretrained=lambda n, **kw: processor)
    transformers.WhisperForConditionalGeneration = types.SimpleNamespace(
        from_pretrained=lambda n, **kw: Model()
    )
    return torch, transformers


@pytest.mark.parametrize(("micro", "parts"), [(None, [5]), (2, [2, 2, 1])])
def test_the_training_loop_backpropagates_every_micro_batch_before_the_step(
    tmp_path, monkeypatch, micro, parts
):
    from test_stt import _scope

    scope = _scope(stt_tune._TRAIN_SCRIPT)
    log: list[tuple[Any, ...]] = []
    torch, transformers = _fake_training_modules(log, scope["MEL_BINS"])
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    scope["clip_samples"] = lambda path, sha256: []
    rows = [
        {"id": f"c{i}", "audio": "a.wav", "sha256": "x", "language": "en", "completion": "w " * n}
        for i, n in enumerate((3, 7, 1, 9, 5))
    ]
    spec = {
        "result_out": str(tmp_path / "out.json"),
        "seed": 0,
        "device": "cpu",
        "revision": None,
        "model": "whisper",
        "train": rows,
        "detect_clips": 8,
        "method": "full",
        "batch_size": 5,
        "steps": 2,
        "learning_rate": 1e-5,
        "warmup_steps": 0,
        "model_out": str(tmp_path / "model"),
        **({"micro_batch_size": micro} if micro else {}),
    }
    (tmp_path / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["train.py", str(tmp_path / "spec.json")])

    with pytest.raises(_Stop):
        scope["main"]()

    steps = [i for i, entry in enumerate(log) if entry == ("step",)]
    assert len(steps) == 2
    for first, last in zip([-1, *steps[:-1]], steps, strict=True):
        passes = log[first + 1 : last]
        assert [rows for _, rows, _, _ in passes] == parts
        weights = [weight for _, _, weight, _ in passes]
        if micro is None:
            assert weights == [None]
        else:
            # Each pass counts by its share of the step's labelled tokens.
            labelled = [count for _, _, _, count in passes]
            assert weights == pytest.approx([count / sum(labelled) for count in labelled])


def test_a_given_dtype_is_recorded_in_the_settings(tmp_path):
    assert _request(tmp_path, dtype="float32").settings()["dtype"] == "float32"
    assert "dtype" not in _request(tmp_path).settings()
