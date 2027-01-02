"""Fine-tuning, with no torch, no accelerator and no model load in this process.

`StageEnv.run` is faked: it reads the config the stage wrote and produces the
files a real run would, so every branch -- a non-zero exit, a clean exit with no
checkpoint, a run whose loss was never masked -- is exercised in milliseconds.
The fake matches `StageEnv.run`'s contract exactly: it returns a
`CompletedProcess` and never raises on a non-zero exit, because "the subprocess
failed" is data this module has to record rather than an exception.

The generated training script is exercised too, without torch: its masking and
batching functions are module-level and import nothing, so they are `exec`'d
against a fake tokenizer. That matters more than the wrapper -- the mask is the
one thing in this tool that failed silently and cost nine times the base score.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import subprocess
import sys
import types
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

import planting
import pytest
from conftest import (
    fake_sysctl,
    fake_torch,
    mark_provisioned,
    probe_answer,
    progress_records,
    sysctl_available,
    write_progress,
)

from litetune import envs, owned, tune
from litetune.checks import Outcome
from litetune.cli import OUTCOME_EXIT_CODES, main
from litetune.declarations import read_declarations
from litetune.events import EventStream
from litetune.metrics import ToolCall
from litetune.models import identify
from litetune.owned import SCHEMA as OWNED_SCHEMA
from litetune.prepare import read_rows, render_call
from litetune.prompt_mode import PromptMode, PromptModeDecision
from litetune.storage import hash_file
from litetune.tune import (
    _TRAIN_SCRIPT,
    _WRITTEN_NAMES,
    CALL_PROBE_NAME,
    CALLS_CHECK,
    CHECKPOINT_DIR_NAME,
    CHECKPOINT_EVERY,
    COMPLETIONS_CHECK,
    DECLARATIONS_CHECK,
    DEFAULT_ATTN_IMPLEMENTATION,
    DEFAULT_DTYPE,
    DEVICE_CHECK,
    DTYPE_UNDECIDED,
    DTYPE_UNDECIDED_MPS_REFUSED,
    ENV_CHECK,
    EXPECTED_SUPERVISED_FRACTION,
    FORCE_PROMPT_MODE_FLAG,
    LEARNING_RATES,
    MASKING_CHECK,
    MERGE_CHECK,
    MPS_DTYPE_SOURCE,
    MPS_MICRO_BATCH_SOURCE,
    NON_FINITE_STOP,
    NOT_VERIFIED,
    OUTPUT_DIR_CHECK,
    OWNER_MARKER,
    PROMPT_MODE_CHECK,
    RESUME_CHECK,
    RESUME_FLAG,
    RUN_REFUSED_MARKER,
    TRAINING_CHECK,
    TrainingMetrics,
    TuneError,
    TuneRequest,
    _left_by_a_stopped_run,
    checkpoint_manifest,
    decide_dtype,
    decide_micro_batch_size,
    decide_prompt_mode,
    manifest_differences,
    masking_check,
    read_checkpoint,
    run_tune,
    write_report,
)

IGNORE_INDEX = -100


# ---------------------------------------------------------------------------
# A fake training environment
# ---------------------------------------------------------------------------


@dataclass
class Call:
    argv: list[str]
    timeout: int
    # The `env` overrides `StageEnv.run` was handed: where the MPS memory
    # policy reaches the child, and nothing else in `run_tune` passes any.
    env: dict | None = None


@dataclass
class FakeTrainer:
    """Stands in for `envs.StageEnv.run`, doing what the real script would do."""

    returncode: int = 0
    stderr: str = ""
    stdout: str = ""
    supervised_tokens: int = 24
    total_tokens: int = 350
    # Positions whose label is the ignore index, as the script counts them
    # from the labels; `None` is every prompt token, a correctly masked run.
    masked_tokens: int | None = None
    epoch_losses: tuple[float, ...] = (1.45,)
    # `None` is what the script does: it saves the model and the adapter as it
    # finishes, so a run killed by a signal (a negative return code) leaves
    # neither. A bool forces either way.
    write_model: bool | None = None
    write_adapter: bool | None = None
    write_metrics: bool = True
    drop_fraction: bool = False
    device: str | None = None
    raises: BaseException | None = None
    calls: list[Call] = field(default_factory=list)
    configs: list[dict] = field(default_factory=list)

    # -- the device probe ---------------------------------------------------
    # `run_tune` makes two calls into the environment, and they are different
    # commands with different contracts: `python -c <source>` for
    # `envs.resolve_device`, then `python <script> <config>` for the training
    # run. The fake has to answer both. Until it did, every probe here fell
    # into the training branch, tried to read the probe's *source code* as a
    # config path, raised `FileNotFoundError`, and `resolve_device` swallowed
    # that into "could not answer" -- so every test in this file ran against a
    # failed probe and could not tell one from a working one.
    #
    # `probe_device`/`probe_cuda_build`/`probe_device_count` compose the JSON
    # line a real probe prints. `probe_stdout` overrides them verbatim, which
    # is how a banner, an empty answer or an unparseable one are expressed;
    # `probe_returncode`, `probe_stderr` and `probe_raises` cover the ways a
    # probe fails to produce one at all.
    probe_device: str | None = "cpu"
    probe_cuda_build: str | None = None
    probe_device_count: int = 0
    probe_stdout: str | None = None
    probe_returncode: int = 0
    probe_stderr: str = ""
    probe_raises: BaseException | None = None
    # Any other field the probe prints -- `mps_available`, `os` and the rest --
    # by the names `conftest.probe_answer` takes.
    probe_fields: dict = field(default_factory=dict)
    # Fields the fake script adds to its metrics on top of the usual ones.
    metrics_extra: dict = field(default_factory=dict)
    # What the fake script appends to `progress_out` while it "trains": by
    # default `conftest.progress_records` for its epochs at five steps each,
    # as the metrics below say; a string replaces that verbatim, "" writes none.
    progress_text: str | None = None
    # A step number: the fake leaves a checkpoint taken there in the config's
    # checkpoint directory, in the layout `read_checkpoint` reads and with the
    # manifest the config carries, as a script stopped after that step does.
    # The script always keeps one while it trains, so a finished run leaves
    # one too until `run_tune` removes it.
    checkpoint_step: int | None = 5
    # Per training run, in order: the fields above that run uses instead, so
    # an MPS attempt that runs out of memory can be followed by a CPU retry
    # that does something else. A run past the end uses the fields as set.
    attempts: list[dict] = field(default_factory=list)

    @staticmethod
    def is_probe(args) -> bool:
        return len(args) >= 2 and args[1] == "-c"

    def probe_result(self, args) -> subprocess.CompletedProcess:
        if self.probe_raises is not None:
            raise self.probe_raises
        stdout = self.probe_stdout
        if stdout is None:
            stdout = (
                probe_answer(
                    self.probe_device,
                    cuda_build=self.probe_cuda_build,
                    device_count=self.probe_device_count,
                    **self.probe_fields,
                )
                + "\n"
            )
        return subprocess.CompletedProcess(args, self.probe_returncode, stdout, self.probe_stderr)

    def __call__(self, args, timeout: int = 3600, **kwargs) -> subprocess.CompletedProcess:
        self.calls.append(Call(argv=list(args), timeout=timeout, env=kwargs.get("env")))
        if self.is_probe(args):
            # Ahead of `raises`, which describes the training run: a test that
            # makes training time out is not also asking the probe to.
            return self.probe_result(args)
        run = sum(1 for c in self.calls if not self.is_probe(c.argv)) - 1
        if run < len(self.attempts):
            # A copy with this run's fields; `calls` and `configs` stay shared.
            this = replace(self, attempts=[], calls=self.calls, configs=self.configs)
            for name, value in self.attempts[run].items():
                setattr(this, name, value)
            return this._train(args)
        return self._train(args)

    def _train(self, args) -> subprocess.CompletedProcess:
        if self.raises is not None:
            raise self.raises
        config = json.loads(Path(args[2]).read_text(encoding="utf-8"))
        self.configs.append(config)
        epochs = len(self.epoch_losses)
        write_progress(
            config,
            progress_records(epochs, 5 * epochs)
            if self.progress_text is None
            else self.progress_text,
        )
        if self.checkpoint_step is not None and config.get("checkpoint"):
            leave_checkpoint(
                Path(config["checkpoint"]["dir"]),
                self.checkpoint_step,
                config["checkpoint"].get("manifest"),
                steps=5 * len(self.epoch_losses),
                # As the script records it: taken by a CPU retry after mps ran
                # out of memory.
                cpu_after_mps_oom=config.get("mps_out_of_memory") is not None,
                recorded=False,
            )

        finished = self.returncode >= 0
        if self.write_model if self.write_model is not None else finished:
            model_dir = Path(config["model_dir"])
            model_dir.mkdir(parents=True, exist_ok=True)
            (model_dir / "model.safetensors").write_bytes(b"\0" * 32)
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
        if (self.write_adapter if self.write_adapter is not None else finished) and config.get(
            "adapter_dir"
        ):
            adapter = Path(config["adapter_dir"])
            adapter.mkdir(parents=True, exist_ok=True)
            (adapter / "adapter_model.safetensors").write_bytes(b"\0" * 8)
        if self.write_metrics:
            fraction = self.supervised_tokens / self.total_tokens if self.total_tokens else None
            payload = {
                "method": config["method"],
                "learning_rate": config["learning_rate"],
                "dtype": config["dtype"],
                "attn_implementation": config["attn_implementation"],
                "prompt_mode": config["prompt_mode"],
                "prompt_mode_decision": config.get("prompt_mode_decision"),
                "n_examples": 40,
                "supervised_tokens": self.supervised_tokens,
                "total_tokens": self.total_tokens,
                "masked_tokens": (
                    self.total_tokens - self.supervised_tokens
                    if self.masked_tokens is None
                    else self.masked_tokens
                ),
                "prompt_tokens": self.total_tokens - self.supervised_tokens,
                "supervised_token_fraction": fraction,
                "trainable_parameters": 1234,
                "base_parameters": 270_000_000,
                "epochs": [
                    {"epoch": i + 1, "portion": 1.0, "loss": loss, "steps": 5}
                    for i, loss in enumerate(self.epoch_losses)
                ],
                "model_dir": config["model_dir"],
                "adapter_dir": config.get("adapter_dir"),
            }
            if self.device is not None:
                payload["device"] = self.device
            if self.drop_fraction:
                payload.pop("supervised_token_fraction")
            payload.update(self.metrics_extra)
            Path(config["metrics_out"]).write_text(json.dumps(payload), encoding="utf-8")
        return subprocess.CompletedProcess(args, self.returncode, self.stdout, self.stderr)


def claim(output_dir: Path, run_id: str = "test-run") -> Path:
    """Mark `output_dir` as a directory an earlier tune wrote into (`OWNER_MARKER`)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    marker = output_dir / OWNER_MARKER
    if not marker.exists():
        marker.write_text(
            json.dumps({"schema": OWNED_SCHEMA, "run_id": run_id, "files": {}}), encoding="utf-8"
        )
    return output_dir


def record(output_dir: Path) -> Path:
    """Record what is now in `output_dir` as an earlier tune's (`OWNER_MARKER`)."""
    from litetune import tune

    claim(output_dir)
    tune._record_outputs(output_dir, "test-run")
    return output_dir


def leave_checkpoint(
    root: Path,
    step: int,
    manifest: dict | None,
    steps: int = 10,
    epoch_index: int | None = None,
    cpu_after_mps_oom: bool = False,
    recorded: bool = True,
) -> Path:
    """A checkpoint in the training script's layout: a snapshot, and `LATEST` naming it.

    In a directory a run claimed, as only such a directory can hold one, and
    recorded there, unless `recorded` is False: as the script leaves it, which
    records nothing itself."""
    claim(root.parent)
    snapshot = root / f"step-{step:08d}"
    snapshot.mkdir(parents=True, exist_ok=True)
    (snapshot / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    state: dict = {"step": step, "steps": steps, "cpu_after_mps_oom": cpu_after_mps_oom}
    if epoch_index is not None:
        state["epoch_index"] = epoch_index
    (snapshot / "state.json").write_text(json.dumps(state), encoding="utf-8")
    for name in ("weights.pt", "optimiser.pt", "rng.pt"):
        (snapshot / name).write_bytes(name.encode())
    (root / "LATEST").write_text(snapshot.name, encoding="utf-8")
    if recorded:
        record(root.parent)
    return snapshot


@pytest.fixture
def trainer(monkeypatch, tmp_path) -> FakeTrainer:
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))

    def fake_provision(self, events=None, force: bool = False) -> Path:
        mark_provisioned(self)
        return self.path

    fake = FakeTrainer()
    monkeypatch.setattr(envs.StageEnv, "provision", fake_provision)
    monkeypatch.setattr(envs.StageEnv, "run", fake)
    return fake


def _rendered(text: str) -> str:
    """A prompt that is already a turn, the way FunctionGemma's application sends it."""
    return f"<start_of_turn>user\n{text}<end_of_turn>\n<start_of_turn>model\n"


@pytest.fixture
def train_data(tmp_path) -> Path:
    # Rendered, because the requests below declare `prerendered` for
    # FunctionGemma and `tune` refuses that declaration on bare text.
    path = tmp_path / "train.jsonl"
    path.write_text(
        "".join(
            json.dumps(
                {
                    "prompt": _rendered(f"set the background to colour swatch{i}"),
                    "completion": (
                        f"call:change_background_color{{color:<escape>swatch{i}<escape>}}"
                    ),
                    "source_line": i + 1,
                }
            )
            + "\n"
            for i in range(40)
        ),
        encoding="utf-8",
    )
    return path


@pytest.fixture
def request_for(tmp_path, train_data):
    def _build(**kwargs) -> TuneRequest:
        params = {
            "model": "google/functiongemma-270m-it",
            "data": train_data,
            "output_dir": tmp_path / "tuned",
            # Declared, and agreeing with `train_data`'s rendered prompts.
            "prompt_mode": PromptMode.PRERENDERED,
        }
        params.update(kwargs)
        return TuneRequest(**params)

    return _build


@pytest.fixture
def bare_train_data(tmp_path) -> Path:
    """The same rows as bare text, the way a caller of the runtime's own template sends them."""
    path = tmp_path / "bare.jsonl"
    path.write_text(
        "".join(
            json.dumps(
                {
                    "prompt": f"set the background to colour swatch{i}",
                    "completion": (
                        f"call:change_background_color{{color:<escape>swatch{i}<escape>}}"
                    ),
                    "source_line": i + 1,
                }
            )
            + "\n"
            for i in range(40)
        ),
        encoding="utf-8",
    )
    return path


def check_named(result, name):
    return next(c for c in result.checks.checks if c.name == name)


# ---------------------------------------------------------------------------
# The parent process never touches the training stack
# ---------------------------------------------------------------------------


def test_the_parent_process_imports_neither_torch_nor_transformers(trainer, request_for):
    run_tune(request_for())

    # The entire reason the per-stage environments exist: torch/transformers and
    # litert-torch/numpy<2.1 cannot share an interpreter, so this one loads
    # neither.
    assert "torch" not in sys.modules
    assert "transformers" not in sys.modules
    assert "peft" not in sys.modules


def test_the_run_happens_inside_the_train_environment(trainer, request_for):
    """Two calls now, both in the same environment, in this order.

    The device probe goes first and deliberately: it is what lets the run say
    where it is about to train before the training happens, rather than after.
    It runs in the train environment because that is the torch whose answer
    matters -- asking any other interpreter would answer about a machine this
    run is not using.
    """
    request = request_for()
    run_tune(request)

    assert len(trainer.calls) == 2
    probe, training = trainer.calls
    assert probe.argv[:2] == ["python", "-c"]
    assert "cuda.is_available" in probe.argv[2]
    assert probe.timeout < training.timeout
    assert training.argv[0] == "python"
    assert Path(training.argv[1]).name == "train_script.py"
    assert training.timeout == request.timeout_s
    assert request.env is envs.TRAIN


# ---------------------------------------------------------------------------
# Learning rates are per method
# ---------------------------------------------------------------------------


def test_each_method_gets_its_own_default_learning_rate(trainer, request_for):
    run_tune(request_for(method="full"))
    run_tune(request_for(method="lora", output_dir=request_for().output_dir / "lora"))

    assert trainer.configs[0]["learning_rate"] == LEARNING_RATES["full"] == 1e-5
    assert trainer.configs[1]["learning_rate"] == LEARNING_RATES["lora"] == 2e-4
    # A single shared rate starves one of the two, and a comparison run that way
    # measures the rate rather than the method.
    assert LEARNING_RATES["lora"] / LEARNING_RATES["full"] == 20.0


def test_a_declared_learning_rate_is_used_and_marked_as_declared(trainer, request_for):
    request = request_for(method="lora", learning_rate=5e-5)
    result = run_tune(request)

    assert trainer.configs[0]["learning_rate"] == 5e-5
    assert request.rate_is_default is False
    assert result.as_dict()["request"]["learning_rate_source"] == "declared"


def test_an_unknown_method_is_refused(tmp_path, train_data):
    with pytest.raises(TuneError):
        TuneRequest(
            model="m",
            data=train_data,
            output_dir=tmp_path,
            method="qlora",
            prompt_mode=PromptMode.PRERENDERED,
        )


# ---------------------------------------------------------------------------
# The mask is the finding
# ---------------------------------------------------------------------------


def test_a_supervised_fraction_near_one_is_reported_as_masking_not_applied(trainer, request_for):
    # The measured failure: without masking the tool declarations are ~330 of
    # ~350 tokens, the run reaches a *lower* loss (0.50 against 1.45), and it
    # scores 0.0625 against a 0.5625 base -- nine times worse than not training.
    trainer.supervised_tokens = 350
    trainer.total_tokens = 350
    trainer.epoch_losses = (0.50,)

    result = run_tune(request_for(method="lora"))

    mask = check_named(result, MASKING_CHECK)
    assert mask.outcome is Outcome.FAILED
    assert "0.0625" in mask.detail and "0.5625" in mask.detail
    assert mask.observed["supervised_token_fraction"] == 1.0
    assert result.outcome is Outcome.FAILED
    # The training check itself passed: the process exited zero and wrote a
    # checkpoint. That is exactly why the fraction has to be a separate,
    # reported number rather than an assumption.
    assert check_named(result, TRAINING_CHECK).outcome is Outcome.PASSED
    assert any("expected to be worse" in text for text in result.limitations)


def test_a_masked_run_reports_the_fraction_it_actually_trained_on(trainer, request_for):
    trainer.supervised_tokens = 24
    trainer.total_tokens = 350

    result = run_tune(request_for())

    mask = check_named(result, MASKING_CHECK)
    assert mask.outcome is Outcome.PASSED
    assert mask.observed["supervised_token_fraction"] == pytest.approx(0.0686, abs=1e-4)
    # ~0.07 is what a correctly masked run looks like on this data shape.
    assert abs(mask.observed["supervised_token_fraction"] - EXPECTED_SUPERVISED_FRACTION) < 0.02
    assert result.outcome is Outcome.PASSED


def test_a_run_that_masked_nothing_at_all_fails_even_below_the_threshold():
    metrics = TrainingMetrics(
        n_examples=10,
        supervised_tokens=90,
        total_tokens=100,
        masked_tokens=0,
        supervised_token_fraction=0.9,
        epochs=(),
    )
    check = masking_check(metrics, "unused")

    # No prompt token count is reported here, but zero masked tokens is
    # conclusive on its own.
    assert check.outcome is Outcome.FAILED


def test_a_missing_fraction_is_could_not_check_not_a_pass(trainer, request_for):
    trainer.drop_fraction = True

    result = run_tune(request_for())

    mask = check_named(result, MASKING_CHECK)
    assert mask.outcome is Outcome.UNCHECKED
    assert "0.0625" in mask.detail
    assert result.outcome is Outcome.UNCHECKED


def test_no_metrics_file_leaves_the_mask_unobserved(trainer, request_for):
    trainer.write_metrics = False

    result = run_tune(request_for())

    assert result.metrics is None
    assert check_named(result, MASKING_CHECK).outcome is Outcome.UNCHECKED
    assert any("reported no metrics" in text for text in result.limitations)


def test_a_stale_metrics_file_is_not_read_as_this_run(trainer, request_for):
    # Another run's is refused before anything runs; a stopped attempt's stays
    # beside the checkpoint a --resume continues.
    trainer.returncode = -9
    trainer.write_model = False
    stopped = run_tune(request_for())
    assert (stopped.request.output_dir / "metrics.json").is_file()
    trainer.returncode = 0
    trainer.write_model = True
    trainer.write_metrics = False

    result = run_tune(request_for(resume=True))

    # A previous attempt's numbers read as this attempt's is the same failure as
    # an export inheriting a stale artifact.
    assert result.metrics is None
    assert check_named(result, MASKING_CHECK).outcome is Outcome.UNCHECKED


# ---------------------------------------------------------------------------
# The generated script's masking, exercised without torch
# ---------------------------------------------------------------------------


class FakeTokenizer:
    """One id per whitespace word, plus an optional leading BOS.

    No `apply_chat_template`: this stands in for the prerendered path, where
    the terminator falls back to `eos_token_id`.
    """

    eos_token_id = 99
    pad_token_id = 0

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict:
        ids = [1000 + i for i, _ in enumerate(text.split())]
        return {"input_ids": ([2] if add_special_tokens else []) + ids}

    def decode(self, ids) -> str:
        return " ".join(f"<{i}>" for i in ids)


class FakeTemplateTokenizer(FakeTokenizer):
    """A tokenizer whose chat template closes the turn with something other
    than `eos_token_id` -- the case that made models fail to stop."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        out = "".join(f"<start>{m['role']}\n{m['content']}<end_of_turn>\n" for m in messages)
        return out + ("<start>model\n" if add_generation_prompt else "")


@pytest.fixture(scope="module")
def script_namespace() -> dict:
    """The training script's module-level functions, without running `main`.

    `main` is where torch is imported, and it only runs under
    `__name__ == "__main__"`, so the masking logic can be tested directly.
    """
    namespace: dict = {"__name__": "litetune_train_script_under_test"}
    exec(compile(_TRAIN_SCRIPT, "train_script.py", "exec"), namespace)
    return namespace


def test_the_terminator_comes_from_the_chat_template_when_there_is_one(script_namespace):
    """A model must be trained to emit the token its runtime waits for.

    Gemma closes an assistant turn with `<end_of_turn>` while `eos_token_id` is
    a different token. Training the second while the runtime waits for the
    first produces a model that never stops -- observed as
    34 of 40 generations emitting more than one tool call, the same call
    repeated up to eight times. The score barely moves; the device fires every
    call.
    """
    turn_terminator = script_namespace["turn_terminator"]

    ids, source = turn_terminator(FakeTemplateTokenizer(), runtime_rendered=True)

    assert source == "chat_template"
    assert ids and ids != [FakeTokenizer.eos_token_id]


def test_the_terminator_falls_back_to_eos_without_a_template(script_namespace):
    turn_terminator = script_namespace["turn_terminator"]

    assert turn_terminator(FakeTokenizer(), runtime_rendered=False) == (
        [FakeTokenizer.eos_token_id],
        "tokenizer_eos",
    )


def test_the_terminator_is_supervised_not_merely_appended(script_namespace):
    """Appending it to the input while masking it would teach nothing."""
    build_examples = script_namespace["build_examples"]
    rows = [{"prompt": "a b", "completion": "x", "source_line": 1}]

    examples, _, _, terminator = build_examples(FakeTokenizer(), rows, 64, False)

    input_ids, labels = examples[0]
    assert input_ids[-len(terminator["ids"]) :] == terminator["ids"]
    assert labels[-len(terminator["ids"]) :] == terminator["ids"]


def test_which_terminator_was_used_is_recorded(script_namespace):
    """A terminator chosen silently is one nobody can check."""
    build_examples = script_namespace["build_examples"]
    rows = [{"prompt": "a", "completion": "x", "source_line": 1}]

    _, _, _, terminator = build_examples(FakeTokenizer(), rows, 64, False)

    assert terminator["source"] == "tokenizer_eos"
    assert terminator["ids"] == [FakeTokenizer.eos_token_id]
    assert terminator["text"]


def test_which_terminator_was_used_is_recorded_from_the_chat_template(script_namespace):
    """Distinct from the test above on purpose: that one drives the fallback
    path, where `terminator_source` genuinely is "tokenizer_eos" -- a
    `build_examples` that hardcoded that string into the metrics dict instead
    of using the value `turn_terminator` returned would still pass it. This
    drives the chat-template path, where the two values differ, so the
    metrics dict has to be carrying the real one.
    """
    build_examples = script_namespace["build_examples"]
    rows = [{"prompt": "a", "completion": "x", "source_line": 1}]

    _, _, _, terminator = build_examples(FakeTemplateTokenizer(), rows, 64, True)

    assert terminator["source"] == "chat_template"


def test_the_script_masks_every_prompt_token(script_namespace):
    build_examples = script_namespace["build_examples"]
    rows = [{"prompt": "a b c d e", "completion": "x y", "source_line": 1}]

    examples, supervised, total, terminator = build_examples(FakeTokenizer(), rows, 64, False)

    input_ids, labels = examples[0]
    assert len(input_ids) == len(labels)
    # 1 BOS + 5 prompt words masked; 2 completion words + EOS supervised.
    assert labels[:6] == [IGNORE_INDEX] * 6
    assert labels[6:] == input_ids[6:]
    assert supervised == 3
    assert total == 9
    assert supervised / total < 0.4


def test_the_script_reports_a_fraction_that_matches_the_declaration_ratio(script_namespace):
    build_examples = script_namespace["build_examples"]
    # The real shape: ~330 declaration tokens against a ~25-token answer.
    rows = [
        {
            "prompt": " ".join(["decl"] * 330),
            "completion": " ".join(["ans"] * 24),
            "source_line": 1,
        }
    ]

    _, supervised, total, _term = build_examples(FakeTokenizer(), rows, 1024, False)

    assert supervised / total == pytest.approx(EXPECTED_SUPERVISED_FRACTION, abs=0.01)


def test_the_script_refuses_to_truncate_and_names_the_row(script_namespace):
    build_examples = script_namespace["build_examples"]
    rows = [{"prompt": " ".join(["w"] * 200), "completion": "answer", "source_line": 42}]

    with pytest.raises(ValueError) as exc:
        build_examples(FakeTokenizer(), rows, 32, False)

    assert "42" in str(exc.value)
    assert "Truncating" in str(exc.value)


def test_prerendered_training_uses_the_prompt_verbatim(script_namespace):
    render_prompt = script_namespace["render_prompt"]

    text, add_special = render_prompt(FakeTokenizer(), "make it blue", False)

    assert text == "make it blue"
    # No template applied, so the tokenizer supplies the BOS.
    assert add_special is True


def test_runtime_rendered_training_applies_the_chat_template_once(script_namespace):
    class TemplatingTokenizer(FakeTokenizer):
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
            return "<bos><start_of_turn>user\n" + messages[0]["content"] + "<end_of_turn>\n"

    render_prompt = script_namespace["render_prompt"]

    text, add_special = render_prompt(TemplatingTokenizer(), "make it blue", True)

    assert text.startswith("<bos>") and "make it blue" in text
    # The template already emitted the BOS. A second one shifts every position
    # by one and is invisible in the loss.
    assert add_special is False


def test_the_trained_prompt_mode_reaches_the_script_and_the_report(
    trainer, request_for, bare_train_data
):
    result = run_tune(request_for(prompt_mode=PromptMode.RUNTIME_RENDERED, data=bare_train_data))

    assert trainer.configs[0]["prompt_mode"] == "runtime_rendered"
    # This is the field `bundle.Contract` refuses to default, so the stage that
    # decided it has to publish it.
    assert result.prompt_mode is PromptMode.RUNTIME_RENDERED
    assert result.as_dict()["prompt_mode"] == "runtime_rendered"


def test_a_prompt_mode_that_is_not_one_of_the_two_is_refused(tmp_path, train_data):
    with pytest.raises(TuneError):
        TuneRequest(model="m", data=train_data, output_dir=tmp_path, prompt_mode="runtime_rendered")


def test_the_script_masks_padding_out_of_the_loss(script_namespace):
    class FakeTensorLib:
        long = "long"

        @staticmethod
        def tensor(values, dtype=None):
            return values

    batches = script_namespace["batches"]
    examples = [([1, 2, 3], [IGNORE_INDEX, 2, 3]), ([4, 5], [IGNORE_INDEX, 5])]

    ((input_ids, attention, labels),) = list(batches(examples, 2, 0, FakeTensorLib))

    assert input_ids == [[1, 2, 3], [4, 5, 0]]
    assert attention == [[1, 1, 1], [1, 1, 0]]
    # Padding contributes no gradient either, or the shorter rows in a batch
    # would teach the model to emit pad tokens.
    assert labels == [[IGNORE_INDEX, 2, 3], [IGNORE_INDEX, 5, IGNORE_INDEX]]


def test_microbatch_loss_weights_count_shifted_supervised_tokens(script_namespace):
    """Unequal completions keep the full batch's token-mean loss.

    Averaging the two microbatch means would give each a weight of one half;
    the full batch gives the one-token completion one quarter and the
    three-token completion three quarters. Position zero is excluded because
    causal LM loss shifts labels before cross-entropy.
    """
    micro_batches = script_namespace["micro_batches"]
    examples = [
        ([1, 2, 3], [7, IGNORE_INDEX, 9]),
        ([4, 5, 6, 7], [8, 5, 6, 7]),
    ]

    weighted = list(micro_batches(examples, 1))

    assert [chunk for chunk, _ in weighted] == [[examples[0]], [examples[1]]]
    assert [weight for _, weight in weighted] == [0.25, 0.75]
    assert sum(weight for _, weight in weighted) == pytest.approx(1.0)


def test_an_effective_batch_without_targets_is_refused(script_namespace):
    micro_batches = script_namespace["micro_batches"]
    examples = [([1, 2], [5, IGNORE_INDEX])]

    with pytest.raises(ValueError, match="no supervised shifted tokens"):
        list(micro_batches(examples, 1))


# ---------------------------------------------------------------------------
# The adapter is an artifact
# ---------------------------------------------------------------------------


def test_lora_retains_the_adapter_beside_the_merged_checkpoint(trainer, request_for):
    request = request_for(method="lora")
    result = run_tune(request)

    assert result.adapter_dir is not None and result.adapter_dir.is_dir()
    assert any(result.adapter_dir.iterdir())
    assert result.model_dir == request.model_dir and result.model_dir.is_dir()
    # Distinct directories: a merged checkpoint cannot be un-merged, so the
    # adapter is the only recoverable form of what was learned.
    assert result.adapter_dir != result.model_dir
    assert check_named(result, MERGE_CHECK).outcome is Outcome.PASSED


def test_a_lora_run_that_kept_no_adapter_fails(trainer, request_for):
    trainer.write_adapter = False

    result = run_tune(request_for(method="lora"))

    merge = check_named(result, MERGE_CHECK)
    assert merge.outcome is Outcome.FAILED
    assert "cannot be un-merged" in merge.detail
    assert result.outcome is Outcome.FAILED


def test_a_full_fine_tune_has_no_adapter_and_says_so(trainer, request_for):
    result = run_tune(request_for(method="full"))

    assert result.request.adapter_dir is None
    assert result.adapter_dir is None
    assert check_named(result, MERGE_CHECK).outcome is Outcome.PASSED


# ---------------------------------------------------------------------------
# A non-zero exit is data
# ---------------------------------------------------------------------------


def test_a_non_zero_exit_is_recorded_not_raised(trainer, request_for):
    trainer.returncode = 1
    trainer.stderr = f"Traceback\n{RUN_REFUSED_MARKER}the training split is empty"
    trainer.write_model = False

    result = run_tune(request_for())

    check = check_named(result, TRAINING_CHECK)
    assert check.outcome is Outcome.FAILED
    assert "exited 1" in check.detail and "the training split is empty" in check.detail
    assert result.returncode == 1
    assert result.model_dir is None


def test_a_failed_run_that_reported_no_metrics_exits_failed_without_a_masking_check(
    trainer, request_for
):
    """A run that failed with nothing written has nothing to mask: the check is left
    out, not recorded as could-not-check about a checkpoint that does not exist."""
    trainer.returncode = 1
    trainer.stderr = f"{RUN_REFUSED_MARKER}row on source line ? is 21 tokens, over max_seq_length 8"
    trainer.write_model = False
    trainer.write_metrics = False
    # Refused while building its examples: before the first checkpoint.
    trainer.checkpoint_step = None

    result = run_tune(request_for())

    assert check_named(result, TRAINING_CHECK).outcome is Outcome.FAILED
    assert MASKING_CHECK not in [c.name for c in result.checks.checks]
    assert not [c for c in result.checks.checks if c.outcome is Outcome.UNCHECKED]
    assert result.outcome is Outcome.FAILED


def test_a_failed_lora_run_that_kept_its_adapter_still_says_the_mask_was_not_observed(
    trainer, request_for, tmp_path
):
    """The adapter is announced as an artifact, and `convert --for-base` takes one:
    whether its loss was masked is still a question, so the check stays."""
    trainer.returncode = 1
    trainer.stderr = f"{RUN_REFUSED_MARKER}the merge failed"
    trainer.write_model = False
    trainer.write_adapter = True
    trainer.write_metrics = False
    trainer.checkpoint_step = None

    result = run_tune(request_for(method="lora", output_dir=tmp_path / "lora"))

    assert result.adapter_dir is not None
    assert check_named(result, MASKING_CHECK).outcome is Outcome.UNCHECKED
    assert result.outcome is Outcome.FAILED


def test_a_failed_run_that_left_a_checkpoint_still_says_the_mask_was_not_observed(
    trainer, request_for
):
    """A later `--resume` continues the checkpoint: whether its loss was masked is
    still a question, so the check stays."""
    trainer.returncode = 1
    trainer.stderr = f"{RUN_REFUSED_MARKER}an optimiser batch has no supervised shifted tokens"
    trainer.write_model = False
    trainer.write_metrics = False
    trainer.checkpoint_step = 5

    result = run_tune(request_for())

    assert check_named(result, MASKING_CHECK).outcome is Outcome.UNCHECKED
    assert result.outcome is Outcome.FAILED


def test_a_failed_run_still_records_a_mask_it_observed(trainer, request_for):
    """Only an unobserved mask is left out of a failed run: a fraction the run did
    report is an observation, and is kept."""
    trainer.returncode = 1
    trainer.stderr = f"{RUN_REFUSED_MARKER}something after the first step"
    trainer.write_model = False

    result = run_tune(request_for())

    assert check_named(result, MASKING_CHECK).outcome is Outcome.PASSED
    assert result.outcome is Outcome.FAILED


# ---------------------------------------------------------------------------
# ... but an accelerator or host-capacity failure is not a verdict about the run
# ---------------------------------------------------------------------------
#
# This stderr used to be the fixture for the test above, and the outcome it
# pinned was `failed`: "training exited 1: torch.OutOfMemoryError: CUDA out of
# memory" recorded as a statement about the method and the data. `-9` was
# already handled -- the killed branch reads it through `litetune.exits` -- but
# an allocation that fails inside torch raises, and an uncaught exception exits
# 1 like any other. Unreachable while the run was pinned to the CPU; reachable
# now that it is not.
#
# CPU training is a first-class destination here, not an edge case, and the
# host's own allocator raises the identical shape of exception -- `RuntimeError:
# DefaultCPUAllocator: not enough memory` -- for the identical reason. Judging
# it as a failed run while a GPU allocation failure on the same box gets a
# shrug was an asymmetry this list creates, not the toolchain.


@pytest.mark.parametrize(
    "stderr",
    [
        "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB",
        "torch.cuda.OutOfMemoryError: CUDA out of memory",
        # Each alternative in `_GPU_FAILURE_RE` on its own, so that deleting
        # one is a failing test rather than a case another alternative happens
        # to catch: the exception class without the message, and the message
        # without the class.
        "torch.OutOfMemoryError: out of memory",
        "RuntimeError: CUDA out of memory. Tried to allocate 20.00 MiB",
        "RuntimeError: CUDA error: no kernel image is available for execution on the device",
        "RuntimeError: CUDA error: invalid device ordinal",
        "RuntimeError: CUDA error: no CUDA-capable device is detected",
        "RuntimeError: CUDA error: out of memory",
        "RuntimeError: CUDA driver version is insufficient for the CUDA runtime version",
        "RuntimeError: HIP out of memory. Tried to allocate 2.00 GiB",
        # The host allocator, not the device: exact wording, not a bare "not
        # enough memory" that would also match a message this list was never
        # meant to speak for.
        "RuntimeError: DefaultCPUAllocator: not enough memory: you tried to allocate "
        "402653184 bytes.",
        "RuntimeError: CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling "
        "`cublasCreate(handle)`",
        "RuntimeError: cuDNN error: CUDNN_STATUS_ALLOC_FAILED",
    ],
)
def test_an_accelerator_failure_is_could_not_check_not_a_failed_method(
    trainer, request_for, stderr
):
    trainer.returncode = 1
    trainer.stderr = stderr
    trainer.write_model = False

    result = run_tune(request_for())

    check = check_named(result, TRAINING_CHECK)
    assert check.outcome is Outcome.UNCHECKED, check.detail
    # The verdict is withheld *and* the reason travels: a `could_not_check`
    # with no stderr in it is unactionable, and the matched shape is what
    # says which of these it was.
    assert "says nothing about the method or the data" in check.detail
    assert stderr[-40:] in check.detail
    assert check.observed["matched"] in stderr
    assert result.outcome is Outcome.UNCHECKED
    assert result.model_dir is None


def test_an_accelerator_failure_records_which_device_failed(trainer, request_for):
    """The device in `observed` is read by a human deciding what to do next,
    and until this test nothing pinned it: replacing it with `None` passed
    every other test in the suite.

    It matters because the advice differs. An accelerator failure on a box the
    probe resolved to `cuda` means the GPU could not carry this run -- fewer
    tokens, a smaller batch, or more VRAM. The same message with no device
    behind it means something else happened, and a reader who cannot tell them
    apart cannot act on either.
    """
    trainer.probe_device = "cuda"
    trainer.returncode = 1
    trainer.stderr = "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB"
    trainer.write_model = False

    result = run_tune(request_for())

    check = check_named(result, TRAINING_CHECK)
    assert check.outcome is Outcome.UNCHECKED, check.detail
    assert check.observed["device"] == "cuda"


@pytest.mark.parametrize("method", ["full", "lora"])
def test_an_accelerator_failure_produces_the_same_report_for_either_method(
    trainer, request_for, method, tmp_path
):
    """It returns where the killed branch returns, and for the same reason.

    Falling through instead reaches `_merge_check`, which on a LoRA run with
    no adapter records a *failed* merge -- "the learned delta is
    unrecoverable" -- while a full fine-tune's merge check short-circuits to
    passed. One machine event, two different reports, chosen by `--method`.
    """
    trainer.returncode = 1
    trainer.stderr = "torch.OutOfMemoryError: CUDA out of memory"
    trainer.write_model = False
    trainer.write_adapter = False

    result = run_tune(request_for(method=method, output_dir=tmp_path / method))

    assert [c.name for c in result.checks.checks] == [
        PROMPT_MODE_CHECK,
        ENV_CHECK,
        TRAINING_CHECK,
        MASKING_CHECK,
    ]
    assert not [c for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert result.outcome is Outcome.UNCHECKED


@pytest.mark.parametrize(
    "stderr",
    [
        "RuntimeError: expected scalar type Float but found BFloat16",
        # The one that decides the shape of `_GPU_FAILURE_RE`. A device-side
        # assert is the GPU face of an out-of-range index -- a token id past
        # the embedding table -- and the identical defect on the CPU raises
        # `IndexError`. Matching the `CUDA error:` prefix would call the same
        # bug a machine failure on a GPU box and not on a laptop.
        "RuntimeError: CUDA error: device-side assert triggered",
        "RuntimeError: CUDA error: an illegal memory access was encountered",
        # A file the script could not read or write, a Hub it could not reach,
        # a package missing from its environment.
        "PermissionError: [Errno 13] Permission denied: '/out/model/config.json'",
        "OSError: We couldn't connect to 'https://huggingface.co' to load the files",
        "ModuleNotFoundError: No module named 'peft'",
    ],
)
@pytest.mark.parametrize("method", ["full", "lora"])
def test_an_error_the_script_did_not_name_is_unperformed_and_not_a_machine_failure(
    trainer, request_for, tmp_path, stderr, method
):
    """Only a fault the script names (`RUN_REFUSED_MARKER`) is a verdict on the run.

    Anything else is not established to be about the method or the data, so it is
    could-not-check -- but not by `_GPU_FAILURE_RE`, which widened to match it
    would call every crash a machine failure. Nothing failed is recorded beside
    it: a LoRA run with no adapter has no merge to have lost.
    """
    trainer.returncode = 1
    trainer.stderr = stderr
    trainer.write_model = False
    trainer.write_adapter = False
    trainer.write_metrics = False

    result = run_tune(request_for(method=method, output_dir=tmp_path / method))

    check = check_named(result, TRAINING_CHECK)
    assert check.outcome is Outcome.UNCHECKED
    assert "machine failure" not in check.detail and "matched" not in check.observed
    assert stderr[-30:] in check.detail
    assert not [c for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert result.outcome is Outcome.UNCHECKED


def test_the_script_ends_a_refusal_of_its_run_on_the_marker_the_parent_reads(tmp_path):
    """The script's own `RunRefused` reaches the parent as one marked line and exit 1."""
    source = _TRAIN_SCRIPT.replace(
        "def main() -> int:\n",
        "def main() -> int:\n    raise RunRefused('the training split\\n  is empty')\n\n\n"
        "def _replaced() -> int:\n",
        1,
    )
    assert source != _TRAIN_SCRIPT
    script = tmp_path / "train_script.py"
    script.write_text(source, encoding="utf-8")

    done = subprocess.run(
        [sys.executable, str(script), str(tmp_path / "unused.json")],
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert done.returncode == 1
    assert done.stderr == f"{RUN_REFUSED_MARKER}the training split is empty\n"


def test_every_error_the_script_raises_on_purpose_is_a_run_refusal():
    """A bare `ValueError` raised by the script itself would read as unperformed.

    Not the audio sources it shares with `verify`: the clip reader's errors are
    re-raised as refusals where training reads a clip, and the audio tower's
    checks are about the model's code path, which a run's data cannot fix. Nor the
    video manifest reader every stage shares (`llm_video.VIDEO_TURN_SOURCE`), whose
    errors are re-raised as refusals where training reads a video.
    """
    from litetune.llm_video import VIDEO_TURN_SOURCE
    from litetune.tune import AUDIO_ATTENTION_SOURCE, AUDIO_CLIP_SOURCE

    own = (
        _TRAIN_SCRIPT.replace(AUDIO_ATTENTION_SOURCE, "")
        .replace(AUDIO_CLIP_SOURCE, "")
        .replace(VIDEO_TURN_SOURCE, "")
    )
    assert own != _TRAIN_SCRIPT
    assert "raise ValueError(" not in own
    assert own.count("raise RunRefused(") >= 20


def test_a_lora_run_that_kept_its_adapter_and_then_failed_unnamed_records_no_failure(
    trainer, request_for, tmp_path
):
    """The adapter is saved, then writing the merged model fails on the machine.

    Training is could-not-check, and the empty model directory is not a merge
    that failed: the merge was never established either way. The adapter it
    kept is still reported.
    """
    trainer.returncode = 1
    trainer.stderr = "PermissionError: [Errno 13] Permission denied: 'model/config.json'"
    trainer.write_model = False
    trainer.write_adapter = True
    trainer.write_metrics = False
    trainer.checkpoint_step = None

    result = run_tune(request_for(method="lora", output_dir=tmp_path / "lora"))

    assert check_named(result, TRAINING_CHECK).outcome is Outcome.UNCHECKED
    merge = check_named(result, MERGE_CHECK)
    assert merge.outcome is Outcome.UNCHECKED
    assert "did not finish" in merge.detail
    assert result.adapter_dir is not None
    assert not [c for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert result.outcome is Outcome.UNCHECKED


def test_a_named_fault_whose_reason_reads_like_a_machine_failure_is_still_failed(
    trainer, request_for
):
    """The machine-failure patterns are not read in the script's own reason."""
    trainer.returncode = 1
    trainer.stderr = (
        f"{RUN_REFUSED_MARKER}the audio clip clips/No space left on device.wav hashes to "
        "abc, not the def the split names; it changed after prepare wrote the split\n"
    )
    trainer.write_model = False
    trainer.write_metrics = False

    result = run_tune(request_for())

    check = check_named(result, TRAINING_CHECK)
    assert check.outcome is Outcome.FAILED, check.detail
    assert result.outcome is Outcome.FAILED


def test_a_checkpoint_the_run_trained_past_is_not_the_reason_it_stopped(trainer, request_for):
    """A full disk at a checkpoint is logged and trained past; the run then stopped on its
    own loss, which the script named."""
    from litetune.tune import CHECKPOINTS_STOPPED_MARKER

    trainer.returncode = 1
    trainer.stderr = (
        f"{CHECKPOINTS_STOPPED_MARKER}checkpoint not written at step 4: OSError: [Errno 28] "
        "No space left on device\n"
        f"{RUN_REFUSED_MARKER}the training loss is nan at step 9 of 10 (epoch 1): "
        f"{NON_FINITE_STOP}\n"
    )
    trainer.write_model = False
    trainer.write_metrics = False

    result = run_tune(request_for())

    check = check_named(result, TRAINING_CHECK)
    assert check.outcome is Outcome.FAILED, check.detail
    assert NON_FINITE_STOP in check.detail
    assert OUTCOME_EXIT_CODES[result.outcome] == 1


def test_a_machine_failure_beside_the_marker_is_still_read(trainer, request_for):
    """Only the marker line is left out of the machine-failure scan."""
    trainer.returncode = 1
    trainer.stderr = (
        "RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB\n"
        f"{RUN_REFUSED_MARKER}something after it\n"
    )
    trainer.write_model = False
    trainer.write_metrics = False

    result = run_tune(request_for())

    assert check_named(result, TRAINING_CHECK).outcome is Outcome.UNCHECKED


def test_only_a_line_that_starts_with_the_marker_is_left_out_of_the_scan(trainer, request_for):
    trainer.returncode = 1
    trainer.stderr = f"RuntimeError: CUDA out of memory (logged after {RUN_REFUSED_MARKER}x)"
    trainer.write_model = False
    trainer.write_metrics = False

    result = run_tune(request_for())

    check = check_named(result, TRAINING_CHECK)
    assert check.outcome is Outcome.UNCHECKED
    assert check.observed["matched"] == "CUDA out of memory"


def test_a_merge_is_never_passed_when_training_did_not_finish(trainer, request_for, tmp_path):
    """A populated model directory may be a save that crashed part-way."""
    trainer.returncode = 1
    trainer.stderr = "RuntimeError: something while saving the merged model"
    trainer.write_model = True
    trainer.write_adapter = True

    result = run_tune(request_for(method="lora", output_dir=tmp_path / "lora"))

    merge = check_named(result, MERGE_CHECK)
    assert merge.outcome is Outcome.UNCHECKED
    assert "was not established" in merge.detail
    assert result.adapter_dir is not None


class _TemplateRaises:
    """A tokenizer whose chat template raises what it is given."""

    def __init__(self, exc):
        self.exc = exc

    def apply_chat_template(self, *args, **kwargs):
        raise self.exc


def test_a_template_that_cannot_render_a_call_refuses_the_run(script_namespace):
    import jinja2

    call_terminator = script_namespace["call_terminator"]
    refused = script_namespace["RunRefused"]
    probe = {"name": "f", "text": "call:f{}"}

    for exc in (jinja2.exceptions.TemplateError("no tools here"), ValueError("no template")):
        with pytest.raises(refused, match="could not render a tool call"):
            call_terminator(_TemplateRaises(exc), True, probe)


def test_any_other_error_from_the_template_is_not_a_refusal(script_namespace):
    """Out of memory or a defect in the tokenizer says nothing about the run's data."""
    call_terminator = script_namespace["call_terminator"]
    refused = script_namespace["RunRefused"]
    probe = {"name": "f", "text": "call:f{}"}

    for exc in (MemoryError(), RuntimeError("tokenizer broke"), OSError("read failed")):
        with pytest.raises(type(exc)) as raised:
            call_terminator(_TemplateRaises(exc), True, probe)
        assert not isinstance(raised.value, refused)


def test_a_fault_the_script_named_is_a_failed_run_without_a_merge_check(
    trainer, request_for, tmp_path
):
    trainer.returncode = 1
    trainer.stderr = f"Traceback ...\n{RUN_REFUSED_MARKER}the training split is empty\n"
    trainer.write_model = False
    trainer.write_adapter = False
    trainer.write_metrics = False

    result = run_tune(request_for(method="lora", output_dir=tmp_path / "lora"))

    check = check_named(result, TRAINING_CHECK)
    assert check.outcome is Outcome.FAILED
    assert check.detail == "training exited 1: the training split is empty"
    assert MERGE_CHECK not in [c.name for c in result.checks.checks]
    assert result.outcome is Outcome.FAILED


def test_an_accelerator_message_on_a_clean_exit_changes_nothing(trainer, request_for):
    """Consulted only on a non-zero exit. A run that recovered from an OOM,
    retried at a smaller batch and exited zero with the message still in its
    stderr is a run that finished -- reading stderr first would turn it into
    a non-result.
    """
    trainer.returncode = 0
    trainer.stderr = "torch.OutOfMemoryError: CUDA out of memory (caught, retried)"

    result = run_tune(request_for())

    assert check_named(result, TRAINING_CHECK).outcome is Outcome.PASSED
    assert result.model_dir is not None


def test_exit_zero_with_no_checkpoint_is_a_failure(trainer, request_for):
    trainer.write_model = False

    result = run_tune(request_for())

    check = check_named(result, TRAINING_CHECK)
    assert check.outcome is Outcome.FAILED
    assert "exited zero but wrote no checkpoint" in check.detail


def test_a_timeout_is_could_not_check_not_a_failure(trainer, request_for):
    trainer.raises = subprocess.TimeoutExpired(cmd="python", timeout=10)

    result = run_tune(request_for())

    check = check_named(result, TRAINING_CHECK)
    assert check.outcome is Outcome.UNCHECKED
    assert "timeout" in check.detail
    assert result.outcome is Outcome.UNCHECKED


def test_an_unprovisioned_environment_is_could_not_check(monkeypatch, request_for, tmp_path):
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))
    monkeypatch.setattr(
        envs.StageEnv, "provision", lambda self, events=None, force=False: self.path
    )

    def never_called(*args, **kwargs):
        raise AssertionError("the training script must not run without an environment")

    monkeypatch.setattr(envs.StageEnv, "run", never_called)

    result = run_tune(request_for())

    check = check_named(result, ENV_CHECK)
    assert check.outcome is Outcome.UNCHECKED
    assert result.outcome is Outcome.UNCHECKED
    assert any("not attempted" in text for text in result.limitations)


def test_the_environment_check_records_its_pins_without_a_credential(trainer, request_for):
    """A direct URL is an accepted pin; the check's record shows it as every report does."""
    private = envs.StageEnv(
        name="train",
        requirements=(
            "https://u:s3cret@packages.invalid/pkg-1-py3-none-any.whl?sig=T0KEN#sha256=ab",
        ),
    )

    result = run_tune(request_for(env=private))

    check = check_named(result, ENV_CHECK)
    assert check.outcome is Outcome.PASSED
    assert check.observed["requirements"] == [
        "https://***@packages.invalid/pkg-1-py3-none-any.whl?***#sha256=ab"
    ]


def test_a_missing_training_split_is_a_failure_not_a_crash(trainer, request_for, tmp_path):
    result = run_tune(request_for(data=tmp_path / "absent.jsonl"))

    check = check_named(result, TRAINING_CHECK)
    assert check.outcome is Outcome.FAILED
    assert "does not exist" in check.detail
    assert trainer.calls == []


# ---------------------------------------------------------------------------
# Events, dtype, and the refusal to claim verification
# ---------------------------------------------------------------------------


def test_per_epoch_metrics_reach_the_event_stream(trainer, request_for, capsys):
    trainer.epoch_losses = (1.45, 0.98, 0.71)
    seen: list = []
    events = EventStream(echo_json=False)
    events.subscribe(seen.append)

    run_tune(request_for(epochs=3), events=events)

    assert capsys.readouterr().out == ""
    losses = [e.data for e in seen if e.kind == "metric" and e.data.get("name") == "train.loss"]
    assert [d["value"] for d in losses] == [1.45, 0.98, 0.71]
    assert [d["epoch"] for d in losses] == [1, 2, 3]
    fraction = next(e.data for e in seen if e.data.get("name") == "supervised_token_fraction")
    assert fraction["expected"] == EXPECTED_SUPERVISED_FRACTION


def test_progress_records_reach_the_event_stream_before_the_epoch_losses(trainer, request_for):
    trainer.epoch_losses = (1.45, 0.98)
    seen: list = []
    events = EventStream(echo_json=False)
    events.subscribe(seen.append)
    # A previous attempt's record, which this run must not report as its own.
    stale = claim(request_for().output_dir) / "progress.jsonl"
    stale.write_text(
        '{"epoch": 9, "epochs": 9, "step": 1, "steps": 1, "loss": 0.0, "seconds": 1.0}\n',
        encoding="utf-8",
    )

    record(request_for().output_dir)
    result = run_tune(request_for(epochs=2), events=events)

    assert result.ok
    config = trainer.configs[0]
    assert config["progress_out"] == str(stale)
    kinds = [e.kind for e in seen]
    progress = [e.data for e in seen if e.kind == "progress"]
    # `conftest.progress_records`: two epochs of five steps, a record inside
    # each and one at each end, one second a step.
    assert [(d["epoch"], d["step"], d["epoch_end"]) for d in progress] == [
        (1, 3, False),
        (1, 5, True),
        (2, 8, False),
        (2, 10, True),
    ]
    # No estimate before step 5 (`progress.ESTIMATE_AFTER_STEPS`); from then
    # on, eight steps in 8 s with two to go.
    assert progress[0]["eta_seconds"] is None
    assert progress[0]["message"] == "epoch 1/2  step 3/10  loss 1.2500"
    assert progress[2]["eta_seconds"] == 2.0
    first_loss = next(
        i for i, e in enumerate(seen) if e.kind == "metric" and e.data["name"] == "train.loss"
    )
    assert max(i for i, kind in enumerate(kinds) if kind == "progress") < first_loss


def test_a_stale_progress_file_that_cannot_be_removed_turns_progress_off(
    trainer, request_for, caplog
):
    stale = claim(request_for().output_dir) / "progress.jsonl"
    stale.mkdir(parents=True)
    seen: list = []
    events = EventStream(echo_json=False)
    events.subscribe(seen.append)

    with caplog.at_level("WARNING", logger="litetune.progress"):
        record(request_for().output_dir)
        result = run_tune(request_for(), events=events)

    assert result.ok
    assert trainer.configs[0]["progress_out"] is None
    assert [e for e in seen if e.kind == "progress"] == []
    assert "no progress this run" in caplog.text


def test_a_renderer_that_fails_on_progress_does_not_fail_the_run(trainer, request_for, caplog):
    events = EventStream(echo_json=False)

    def closed_stderr(event) -> None:
        if event.kind.startswith("progress"):
            raise ValueError("I/O operation on closed file")

    events.subscribe(closed_stderr)
    with caplog.at_level("WARNING", logger="litetune.progress"):
        result = run_tune(request_for(), events=events)

    assert result.ok
    assert "progress reporting stopped" in caplog.text


def test_cli_main_puts_the_line_closing_filter_on_every_root_handler(monkeypatch):
    import logging

    from litetune import cli
    from litetune.events import CloseProgressLine

    monkeypatch.setattr(cli, "_dispatch", lambda args: 0)
    handlers = [logging.StreamHandler(), logging.StreamHandler()]
    root = logging.getLogger()
    for handler in handlers:
        root.addHandler(handler)
    try:
        assert cli.main(["env"]) == 0
        installed = {
            id(handler): [f for f in handler.filters if isinstance(f, CloseProgressLine)]
            for handler in root.handlers
        }
    finally:
        for handler in handlers:
            root.removeHandler(handler)
        for handler in root.handlers:
            for f in [f for f in handler.filters if isinstance(f, CloseProgressLine)]:
                handler.removeFilter(f)
    assert all(len(found) == 1 for found in installed.values())
    assert {id(h) for h in handlers} <= set(installed)


def test_cli_log_records_and_messages_end_an_open_progress_line(capsys):
    import logging

    from litetune import cli
    from litetune.events import CloseProgressLine, TerminalRenderer

    handler = logging.StreamHandler()
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        cli._close_progress_line_before_logs()
        cli._close_progress_line_before_logs()
        assert sum(isinstance(f, CloseProgressLine) for f in handler.filters) == 1
    finally:
        root.removeHandler(handler)
    render = TerminalRenderer(sys.stderr, tty=True)
    render(EventStream(echo_json=False).emit("progress", message="step 1"))
    cli._say("interrupted")
    assert capsys.readouterr().err == "\r  step 1\ninterrupted\n"


def test_a_run_whose_script_writes_no_progress_finishes_as_before(trainer, request_for):
    trainer.progress_text = ""
    seen: list = []
    events = EventStream(echo_json=False)
    events.subscribe(seen.append)

    result = run_tune(request_for(), events=events)

    assert result.ok
    assert [e for e in seen if e.kind == "progress"] == []
    assert [e for e in seen if e.kind == "metric" and e.data["name"] == "train.loss"]


def test_malformed_progress_is_skipped_and_the_run_finishes(trainer, request_for, caplog):
    good = {
        "epoch": 1,
        "epochs": 1,
        "step": 5,
        "steps": 5,
        "loss": 1.0,
        "seconds": 5.0,
        "epoch_end": True,
    }
    trainer.progress_text = (
        "not json\n" + json.dumps({**good, "step": 9}) + "\n" + json.dumps(good) + "\n" + '{"ep'
    )
    seen: list = []
    events = EventStream(echo_json=False)
    events.subscribe(seen.append)

    with caplog.at_level("WARNING", logger="litetune.progress"):
        result = run_tune(request_for(), events=events)

    assert result.ok
    assert [e.data["step"] for e in seen if e.kind == "progress"] == [5]
    assert caplog.text.count("skipping a progress record") == 1
    assert "2 progress records in all did not parse" in caplog.text
    assert "an unfinished progress record" in caplog.text


def test_tune_json_keeps_stdout_one_document_and_progress_on_stderr(
    trainer, train_data, tmp_path, capsys
):
    from litetune.cli import main

    trainer.epoch_losses = (1.45, 0.98)
    code = main(
        [
            "tune",
            "--model",
            "google/functiongemma-270m-it",
            "--data",
            str(train_data),
            "--output-dir",
            str(tmp_path / "tuned"),
            "--prompt-mode",
            "prerendered",
            "--epochs",
            "2",
            "--json",
        ]
    )

    captured = capsys.readouterr()
    assert code == 0
    assert isinstance(json.loads(captured.out), dict)
    # Not a terminal under capsys: plain lines, the first record and each
    # epoch end, no carriage returns.
    assert "\r" not in captured.err
    lines = [line for line in captured.err.splitlines() if "  step " in line]
    assert [line.split("  loss")[0].strip() for line in lines] == [
        "epoch 1/2  step 3/10",
        "epoch 1/2  step 5/10",
        "epoch 2/2  step 10/10",
    ]


def test_the_dtype_and_attention_the_export_path_uses_are_passed_through(trainer, request_for):
    run_tune(request_for())

    config = trainer.configs[0]
    assert config["dtype"] == DEFAULT_DTYPE == "bfloat16"
    assert config["attn_implementation"] == DEFAULT_ATTN_IMPLEMENTATION == "eager"


def test_a_different_dtype_is_allowed_and_named_as_a_limitation(trainer, request_for):
    """A departure from the default is recorded -- and nothing more.

    `--dtype float32` must not be told it is "not the pair the export and
    evaluation paths use": evaluate.py's float reference always loads at
    float32 regardless of training dtype, so it is the one value that already
    matches it. It must not be told which dtype the published numbers were
    taken at either, in either direction: MEASUREMENTS.md gives a dtype for
    exactly one run -- the second-family banking77 one, trained in float32 --
    and says nothing about the headline table's. Attention still defaults to
    eager here, so its own, separate limitation must not fire.
    """
    result = run_tune(request_for(dtype="float32"))

    assert trainer.configs[0]["dtype"] == "float32"
    departure = [text for text in result.limitations if "trains with dtype 'float32'" in text]
    assert len(departure) == 1, result.limitations
    assert "MEASUREMENTS.md" in departure[0]
    assert "every published number" not in departure[0]
    assert not any("trains with attention" in text for text in result.limitations)


def test_scoping_lora_to_a_container_is_named_as_a_limitation(trainer, request_for):
    """Said out loud, because the artifact looks identical either way.

    The difference between adapting a text tower and adapting a whole
    multimodal checkpoint is invisible in the output: both train, both save,
    both pass every check. A reader comparing this run with another family's
    has to be told which one happened.
    """
    result = run_tune(request_for(model="google/gemma-4-E2B-it", method="lora"))

    scoped = [t for t in result.limitations if "restricted to modules under `language_model`" in t]
    assert len(scoped) == 1, result.limitations
    assert "same projection names" in scoped[0], "the limitation carries the reason it rests on"
    assert "comparable with the other families" in scoped[0]


def test_a_text_only_family_is_not_told_its_lora_was_scoped(trainer, request_for):
    """No container, no limitation -- `functiongemma` has one tower."""
    result = run_tune(request_for(method="lora"))

    assert not any("restricted to modules under" in t for t in result.limitations)


def test_a_full_run_on_a_scoped_family_carries_no_scope_limitation(trainer, request_for):
    """Scoping describes an adapter. A full fine-tune has none, so saying its
    LoRA was restricted would describe something that did not happen."""
    result = run_tune(request_for(model="google/gemma-4-E2B-it", method="full"))

    assert not any("restricted to modules under" in t for t in result.limitations)


def test_the_container_reaches_the_script_that_uses_it(trainer, request_for):
    """The one link between the family rule and the training script.

    Found by mutation: replacing `lora_container=lora_container` in `run_tune`'s
    `config(...)` call with `None` left all 1529 tests green. Nothing went
    through `run_tune` into `train_config.json`, so the link that decides
    whether peft is handed a regex or a bare name list was held by no test at
    all -- and the failure it allows is silent, because the report would still
    carry "LoRA was restricted to modules under `language_model`".
    """
    run_tune(request_for(model="google/gemma-4-E2B-it", method="lora"))

    assert trainer.configs[0]["lora_container"] == "language_model"


def test_an_lfm_run_hands_the_script_its_own_names_and_says_so(trainer, request_for):
    """LFM2's layers project through other names than the seven (`models.ModelRules.
    lora_targets`): the script is handed the family's, and the report says why."""
    names = ["q_proj", "k_proj", "v_proj", "out_proj", "in_proj", "w1", "w2", "w3"]
    result = run_tune(request_for(model="LiquidAI/LFM2.5-350M", method="lora"))

    assert trainer.configs[0]["lora_targets"] == names
    (said,) = [t for t in result.limitations if "this family's own names" in t]
    assert "all-linear" in said


def test_a_family_with_the_seven_names_is_not_told_otherwise(trainer, request_for):
    result = run_tune(request_for(method="lora"))

    from litetune.tune import DEFAULT_LORA_TARGETS

    assert trainer.configs[0]["lora_targets"] == list(DEFAULT_LORA_TARGETS)
    assert not any("this family's own names" in t for t in result.limitations)


def test_a_text_only_family_hands_the_script_no_container(trainer, request_for):
    run_tune(request_for(method="lora"))

    assert trainer.configs[0]["lora_container"] is None


def test_the_report_does_not_claim_an_unscoped_run_when_the_run_was_scoped(trainer, request_for):
    """`request` never held this, and `null` there reads as "not scoped".

    The same defect has been fixed in this method three times -- for
    `prompt_mode_decision`, `declarations_sha256` and `call_probe`. Those were
    removed, where absent reads as "not recorded here". This one was present
    and wrong.
    """
    record = run_tune(request_for(model="google/gemma-4-E2B-it", method="lora")).as_dict()

    assert "lora_container" not in record["request"]
    assert record["lora_container"] == "language_model"


def test_a_checkpoint_with_no_rules_is_told_its_lora_was_not_scoped(trainer, request_for):
    """`identify` returning None is "no entry for this", not "no rules apply".

    A mirror of a multimodal checkpoint under a name the patterns miss takes
    the plain projection list, peft matches it by suffix, and every tower is
    adapted -- while the report reads exactly like a scoped run's, because
    neither the scope limitation nor any other mentions the difference.
    """
    result = run_tune(request_for(model="myorg/g4-e2b-it", method="lora"))

    assert result.lora_container is None
    assert any("no per-model rules for this checkpoint" in t for t in result.limitations)


def test_a_refused_run_on_a_scoped_family_still_says_which_container(
    trainer, request_for, tmp_path
):
    """Six returns in `run_tune` write a report before the run reaches peft.

    Found by reviewing the commit that fixed the same defect elsewhere: the
    container was resolved a hundred lines below those returns, so a refused
    Gemma 4 run reported `lora_container: null`. That does not read as "the run
    stopped before this mattered" -- `null` in that field reads as "every tower
    was adapted".
    """
    result = run_tune(
        request_for(model="google/gemma-4-E2B-it", method="lora", data=tmp_path / "absent.jsonl")
    )

    assert result.outcome is not Outcome.PASSED
    assert result.as_dict()["lora_container"] == "language_model"


def test_a_readback_that_fails_says_so_instead_of_reporting_nothing_matched(request_for, stub_env):
    """Zero is the one value that could only mean the readback broke.

    `base_model` on a transformers model is a property that falls back to
    `self`, and peft's tuner forwards missing attributes to the model it wraps,
    so a renamed `targeted_module_names` arrives as None rather than raising.
    `or []` turned that into "matched nothing" -- and peft raises on a real
    zero match, so "matched nothing" is a state that cannot occur. The run
    stayed green and the record said 0.
    """
    request = request_for(method="lora")
    proc = run_real_script(request, stub_env, hide_matched=True)
    assert proc.returncode == 0, proc.stderr

    recorded = json.loads((request.output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert recorded["lora_modules_matched"] is None
    assert recorded["lora_modules"] is None
    assert "was not recorded" in recorded["lora_match_note"]
    # And the request is still there, so the record says what it does know.
    assert recorded["lora_target_modules"] == list(request.lora_targets)


def test_a_full_run_on_a_scoped_family_records_no_container(trainer, request_for):
    """A full fine-tune adapts everything, so it was restricted to nothing."""
    result = run_tune(request_for(model="google/gemma-4-E2B-it", method="full"))

    assert result.lora_container is None
    assert result.as_dict()["lora_container"] is None


def test_a_full_fine_tune_records_no_match_rather_than_an_empty_one(request_for, stub_env):
    """A full run has no adapter, so it has no matched set.

    `0` and `[]` would make "no adapter was used" indistinguishable from "the
    target matched nothing", and would disagree with `lora_target_modules:
    null` in the same record -- two fields in one record saying different
    things about one fact, which is what this file forbids.
    """
    request = request_for(method="full")
    proc = run_real_script(request, stub_env)
    assert proc.returncode == 0, proc.stderr

    recorded = json.loads((request.output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert recorded["lora_target_modules"] is None
    assert recorded["lora_modules_matched"] is None
    assert recorded["lora_modules"] is None
    assert recorded["lora_match_note"] is None


def test_a_full_run_on_an_unknown_checkpoint_is_not_told_about_lora_scoping(trainer, request_for):
    result = run_tune(request_for(model="myorg/g4-e2b-it", method="full"))

    assert not any("not scoped to any container" in t for t in result.limitations)


def test_a_different_attention_implementation_is_named_as_a_limitation(trainer, request_for):
    result = run_tune(request_for(attn_implementation="sdpa"))

    assert trainer.configs[0]["attn_implementation"] == "sdpa"
    (departure,) = [t for t in result.limitations if "trains with attention 'sdpa'" in t]
    assert "verify's float reference loads eager" in departure
    # The old wording described a mechanism that does not exist: nothing past
    # training reads the attention a run trained with.
    assert "fluent" not in departure


def test_training_at_the_default_dtype_states_what_is_and_is_not_established(trainer, request_for):
    """The two corrections to the limitation this branch shipped: the reason
    bfloat16 beats float16 *is* in the repo (spec.py's overflow, cli.py's
    NaN), so "not established" must be scoped to bfloat16 versus float32
    only; and export.py passing no dtype is not the same claim as export not
    loading in bfloat16, which nothing here establishes.
    """
    result = run_tune(request_for())

    text = next(t for t in result.limitations if "optimiser's moments are bfloat16" in t)
    assert "float16 overflows" in text
    assert "NaN in float16" in text
    assert "bfloat16 versus float32" in text
    assert "export passes no dtype" in text
    assert "the export and evaluation paths do not load in it" not in text


def test_the_default_dtype_comment_does_not_claim_export_loads_in_bfloat16():
    """A pure comment, not a runtime value -- pinned by reading the module's
    own source, the way `test_manifest.py` pins `pyproject.toml`'s text.
    `DEFAULT_DTYPE`'s comment used to claim the export and evaluation paths
    use bfloat16 the same way they use eager attention. Neither half was true:
    evaluate.py's reference is an unconditional `torch_dtype=torch.float32`,
    and `verify` never threads the training attention to it either -- the
    reference loads eager whatever training used.
    """
    import inspect

    import litetune.tune as tune_module

    source = inspect.getsource(tune_module)
    assert "bfloat16 and eager attention, because the export and evaluation paths use" not in source
    assert "Eager attention, because the export and evaluation paths use it too" not in source
    assert "Eager attention, because every generative fine-tune in the README used it" in source


def test_the_tune_request_docstring_does_not_claim_dtype_has_a_pair():
    """R6's sixth copy of the claim: `help(TuneRequest)` used to say `dtype`
    and `attn_implementation` "default to the pair the export and evaluation
    paths use". Neither has one: evaluate.py loads the float reference at an
    unconditional `float32` and eager attention whatever training used, and
    export.py passes neither to the exporter.
    """
    import inspect

    from litetune.tune import TuneRequest

    doc = inspect.getdoc(TuneRequest) or ""
    assert "default to the pair the export and evaluation paths use" not in doc
    assert "pair to default to either" in doc
    assert "passes the training attention" not in doc


def test_a_completed_run_is_never_reported_as_verified(trainer, request_for):
    result = run_tune(request_for())

    assert result.outcome is Outcome.PASSED
    assert result.verified is False
    record = result.as_dict()
    assert record["verified"] is False
    assert "0.0625" in record["unverified_reason"]
    # Structural: `verified` is a property, so no code path can set it True.
    with pytest.raises(AttributeError):
        result.verified = True


def test_the_recorded_mode_is_what_a_bundle_contract_takes(trainer, request_for):
    from litetune.bundle import Contract, versions_from

    result = run_tune(request_for())

    # The handoff `bundle.Contract` exists to force: the stage that decided the
    # convention hands it over, rather than a human retyping it into a config.
    contract = Contract(
        prompt_mode=result.prompt_mode,
        established_against=versions_from(envs.TRAIN, envs.RUNTIME),
        base_model=result.request.model,
        base_model_revision="0123456789abcdef0123456789abcdef01234567",
    )
    assert contract.prompt_mode is result.prompt_mode
    assert contract.as_dict()["established_against"]["transformers"] == "5.27.1"


def test_a_report_is_written_for_a_failed_run(trainer, request_for):
    trainer.returncode = 1
    trainer.stderr = f"{RUN_REFUSED_MARKER}the training split is empty"
    trainer.write_model = False

    result = run_tune(request_for())
    path = write_report(result)

    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["outcome"] == "failed"
    assert record["returncode"] == 1
    assert record["verified"] is False


# ---------------------------------------------------------------------------
# The whole script, against stub modules -- still no torch in this process
# ---------------------------------------------------------------------------
#
# `FakeTrainer` writes the metrics payload it thinks the script writes. Nothing
# above checks those two agree, and a field renamed on one side would leave
# `read_metrics` silently reporting no supervised-token fraction -- which this
# module treats as `could not check` rather than as a failure. So the real
# script is executed once, end to end, against stubs that satisfy only the
# handful of calls it makes.

_STUB_TORCH = """
import json
import os
import pickle
import random as _random

bfloat16 = "bfloat16"
float32 = "float32"
long = "long"


def _log(record):
    path = os.environ["LITETUNE_STUB_LOG"]
    with open(path, "a", encoding="utf-8") as sink:
        sink.write(json.dumps(record) + "\\n")


# torch's CPU generator. The stub model draws from it on every forward, the
# way dropout does, and the draw goes into the gradient: a resume that did not
# restore it trains different weights, as a real one would.
_generator = _random.Random(0)


def manual_seed(seed):
    _generator.seed(seed)
    return seed


def _draw():
    return _generator.randrange(1_000_000)


def get_rng_state():
    return _generator.getstate()


def set_rng_state(state):
    _generator.setstate(state)


# Kills between the steps of writing a checkpoint, which the script does with
# `os.replace` and `open`: LITETUNE_STUB_CRASH_AT_REPLACE ends the process in
# place of its n-th `os.replace`, LITETUNE_STUB_CRASH_AT_POINTER as it makes
# the pointer's new file for the n-th time, before a byte of it is written.
_os_replace = os.replace
_counts = {"replace": 0, "pointer": 0}


def _replace(src, dst):
    _counts["replace"] += 1
    crash = os.environ.get("LITETUNE_STUB_CRASH_AT_REPLACE")
    if crash and _counts["replace"] == int(crash):
        os._exit(9)
    return _os_replace(src, dst)


os.replace = _replace

import tempfile as _tempfile

_mkstemp = _tempfile.mkstemp


def _making(*args, **kwargs):
    # The pointer is written into a new file in the checkpoint directory
    # (`write_owned`), the only file made there that way.
    if str(kwargs.get("dir", "")).endswith("checkpoint"):
        _counts["pointer"] += 1
        crash = os.environ.get("LITETUNE_STUB_CRASH_AT_POINTER")
        if crash and _counts["pointer"] == int(crash):
            os._exit(9)
    return _mkstemp(*args, **kwargs)


_tempfile.mkstemp = _making


# What `backward` leaves for the next optimiser step: the gradient, as numbers.
_pending = []


# torch.save and torch.load are pickle underneath too; this stub only ever
# reads back the files the same test's script wrote a moment before.
_saves_here = 0


def save(obj, handle):
    global _saves_here
    _saves_here += 1
    _log({"event": "torch_save"})
    crash = os.environ.get("LITETUNE_STUB_CRASH_IN_SAVE")
    if crash and _saves_here == int(crash):
        # Killed in the middle of writing a checkpoint, half a file written.
        handle.write(b"half")
        handle.flush()
        os._exit(9)
    full = os.environ.get("LITETUNE_STUB_DISK_FULL_AT_SAVE")
    if full and _saves_here >= int(full):
        # ENOSPC, as the operating system words it.
        handle.write(b"half")
        raise OSError(28, "No space left on device")
    pickle.dump(obj, handle)


class OutOfMemoryError(RuntimeError):
    pass


def load(path, map_location=None, weights_only=False):
    _log({"event": "torch_load", "map_location": map_location, "weights_only": weights_only})
    if os.environ.get("LITETUNE_STUB_OOM_ON_TORCH_LOAD"):
        # What torch raises when the host cannot hold what it reads.
        raise RuntimeError("DefaultCPUAllocator: not enough memory: you tried to allocate 8 GB")
    errno = os.environ.get("LITETUNE_STUB_LOAD_ERRNO")
    if errno:
        # An operating-system error reading the file, by its number alone.
        raise OSError(int(errno), "stub error " + errno)
    with open(path, "rb") as handle:
        return pickle.load(handle)


class no_grad:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _Tensor(list):
    # A list that tracks its own device and answers `.to(device)` the way a
    # tensor does: with itself when the device is unchanged, with a new
    # object when it is not. Returning `self` unconditionally made a dropped
    # `.to()` call in the training script indistinguishable from one that ran.
    def __init__(self, values, device="cpu"):
        super().__init__(values)
        self.device = device

    def to(self, device):
        if device == self.device:
            return self
        return _Tensor(list(self), device=device)

    def tolist(self):
        return [list(row) if isinstance(row, list) else row for row in self]

    def reshape(self, *shape):
        return self


def tensor(values, dtype=None):
    return _Tensor(values)


class _Loss:
    def __init__(self, value, gradient=0):
        self.value = value
        # Stands in for what backward would put into the weights' gradients:
        # a number made from the batch's targets and the forward's draw.
        self.gradient = gradient

    def backward(self):
        _log({"event": "backward"})
        _pending.append(self.gradient)

    def __mul__(self, weight):
        _log({"event": "loss_weight", "weight": weight})
        return _Loss(self.value * weight, self.gradient)

    def detach(self):
        return self

    def __float__(self):
        return self.value


def _flat(values):
    for value in values:
        if isinstance(value, list):
            yield from _flat(value)
        else:
            yield value


class _Functional:
    @staticmethod
    def cross_entropy(logits, targets, ignore_index=None):
        # What the loss was taken over: the targets at the kept positions, and
        # where they were when it was.
        _log({
            "event": "cross_entropy",
            "targets": list(targets),
            "targets_device": getattr(targets, "device", None),
            "logits_rows": logits.rows,
            "logits_positions": logits.positions,
            "ignore_index": ignore_index,
        })
        gradient = sum((i + 1) * int(t) for i, t in enumerate(_flat(list(targets))))
        gradient += getattr(logits, "draw", 0)
        # A loss that follows the batch and the draw, for tests that compare
        # two runs' losses; 1.45 everywhere else.
        varying = os.environ.get("LITETUNE_STUB_VARYING_LOSS")
        # A fixed loss from the n-th forward on, for a run whose loss diverges.
        fixed = os.environ.get("LITETUNE_STUB_LOSS")
        if fixed is not None:
            _counts["loss"] = _counts.get("loss", 0) + 1
            if _counts["loss"] >= int(os.environ.get("LITETUNE_STUB_LOSS_FROM", "1")):
                return _Loss(float(fixed), gradient)
        return _Loss(1 + (gradient % 97) / 100 if varying else 1.45, gradient)


class nn:
    functional = _Functional


class _Cuda:
    @staticmethod
    def is_available():
        # A flag read from the environment, not a hardcoded `False`: this
        # stub runs in its own subprocess and cannot share `conftest.py`'s
        # `fake_torch`, but it answers the same question the same way -- a
        # boolean that can say "there is a GPU", which `run_real_script`'s
        # `cuda` parameter sets before the subprocess starts.
        return os.environ.get("LITETUNE_STUB_CUDA") == "1"

    # Two different numbers, so a script that records one under the other's
    # name is visible.
    @staticmethod
    def max_memory_allocated(device=None):
        return 7_000

    @staticmethod
    def max_memory_reserved(device=None):
        return 9_000

    # The training device's generator: its state is the CPU generator's next
    # draw at the time, so each checkpoint's differs.
    @staticmethod
    def get_rng_state(device=None):
        return {"cuda": device, "at": hash(_generator.getstate()) % 1_000_000_007}

    @staticmethod
    def set_rng_state(state, device=None):
        _log({"event": "cuda_set_rng_state", "state": state, "device": device})


cuda = _Cuda()


class _Mps:
    # torch.mps's three calls the training script makes on mps. The two
    # counters answer a sequence that peaks in the middle, so a script that
    # recorded the last sample instead of the largest is visible -- over the
    # five steps `train_data` makes, the last samples are 300 and 1000, the
    # largest 900 and 2000. Each call is logged, so a script that sampled them
    # off mps is visible too.
    CURRENT = (300, 900, 100, 200)
    DRIVER = (1000, 2000, 1500, 1200)

    def __init__(self):
        self.samples = 0

    def current_allocated_memory(self):
        _log({"event": "mps_current_allocated"})
        self.samples += 1
        return self.CURRENT[(self.samples - 1) % len(self.CURRENT)]

    def driver_allocated_memory(self):
        _log({"event": "mps_driver_allocated"})
        return self.DRIVER[(self.samples - 1) % len(self.DRIVER)]

    def empty_cache(self):
        _log({"event": "mps_empty_cache"})

    def get_rng_state(self):
        return {"mps": True, "at": hash(_generator.getstate()) % 1_000_000_007}

    def set_rng_state(self, state):
        _log({"event": "mps_set_rng_state", "state": state})


mps = _Mps()

# Optimiser steps taken in this process, for LITETUNE_STUB_CRASH_AT_STEP.
_steps_here = 0


class _AdamW:
    def __init__(self, params, lr):
        self.params = list(params)
        self.lr = lr
        self.steps = 0
        # Stands in for AdamW's moments: state a resume has to restore, or
        # the weights it trains next differ from an uninterrupted run's.
        self.moment = 0
        # Logged so a test can assert the model moved to its device *before*
        # this ran: parameters an optimiser is built against, then moved
        # afterwards, silently end up split across two devices.
        _log({"event": "optimiser_init", "n_params": len(self.params)})

    def step(self):
        global _steps_here
        _steps_here += 1
        crash = os.environ.get("LITETUNE_STUB_CRASH_AT_STEP")
        if crash and _steps_here == int(crash):
            # A kill in the middle of a step: its gradient is computed and
            # never applied, and nothing gets to clean up.
            os._exit(9)
        self.steps += 1
        gradient = sum(_pending)
        _pending.clear()
        self.moment = (self.moment * 7 + gradient) % 1_000_003
        for parameter in self.params:
            parameter.value = (parameter.value * 31 + self.moment + self.steps) % 1_000_000_007
        _log({"event": "optimiser_step"})

    def zero_grad(self, set_to_none=False):
        _pending.clear()

    # torch's shape: per-parameter state, and groups that name parameters by
    # index.
    @property
    def param_groups(self):
        return [{"params": self.params, "lr": self.lr}]

    def state_dict(self):
        return {
            "state": {"steps": self.steps, "moment": self.moment},
            "param_groups": [{"params": list(range(len(self.params))), "lr": self.lr}],
        }

    def load_state_dict(self, saved):
        state = saved["state"]
        _log({"event": "optimiser_load", "steps": state["steps"]})
        if os.environ.get("LITETUNE_STUB_OOM_ON_OPTIMISER_LOAD"):
            # AdamW's moments moving to the device, which has no room for them.
            raise OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
        self.steps = state["steps"]
        self.moment = state["moment"]


class optim:
    AdamW = _AdamW
"""

_STUB_TRANSFORMERS = """
import json
import os
from pathlib import Path

import torch


def _log(record):
    path = os.environ["LITETUNE_STUB_LOG"]
    with open(path, "a", encoding="utf-8") as sink:
        sink.write(json.dumps(record) + "\\n")


class _Tokenizer:
    eos_token_id = 99
    pad_token_id = 0

    def __call__(self, text, add_special_tokens=True):
        # One id per word, from the word: rows that differ get different
        # targets, so the batch order reaches the stub optimiser's gradient.
        ids = [1000 + sum(map(ord, word)) % 1000 for word in text.split()]
        return {"input_ids": ([2] if add_special_tokens else []) + ids}

    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=False, tools=None, **context
    ):
        # Logged, not just rendered: the question these tests answer is whether
        # the declarations reached the template at all, and a rendered string
        # cannot distinguish "none were passed" from "an empty list was".
        _log({"event": "chat_template", "tools": tools, **context})
        declarations = "".join("decl:" + t["function"]["name"] + " " for t in (tools or []))
        return declarations + "user " + messages[0]["content"]

    def decode(self, ids):
        return " ".join(f"<{i}>" for i in ids)

    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "tokenizer.json").write_text("{}", encoding="utf-8")


class AutoTokenizer:
    @staticmethod
    def from_pretrained(model, **kwargs):
        return _Tokenizer()


class _Loss:
    def __init__(self, value):
        self.value = value

    def backward(self):
        _log({"event": "backward"})

    def __mul__(self, weight):
        _log({"event": "loss_weight", "weight": weight})
        return _Loss(self.value * weight)

    def detach(self):
        return self

    def __float__(self):
        return self.value


class _Logits:
    def __init__(self, rows, positions):
        self.rows = rows
        self.positions = positions
        self.shape = (rows, positions, 7)

    def float(self):
        return self

    def reshape(self, *shape):
        return self


class _Output:
    def __init__(self, logits, step):
        self.logits = logits
        self.step = step

    def __del__(self):
        # When the script lets go of a step's outputs, against the next
        # step's forward call in the same log.
        _log({"event": "released", "step": self.step})


class _Config:
    use_cache = True

    def __init__(self):
        # The Hub commit transformers resolved the base to: a branch that moves
        # between a stop and a resume is a test setting this differently.
        self._commit_hash = os.environ.get("LITETUNE_STUB_COMMIT", "c0ffee")


class _Parameter:
    def __init__(self, count, value=1):
        self._count = count
        self.requires_grad = True
        # The weight, as one number the stub optimiser updates.
        self.value = value

    def numel(self):
        return self._count

    def detach(self):
        return _Parameter(self._count, self.value)

    def to(self, device):
        return self

    def copy_(self, other):
        self.value = other.value
        return self


class _Model:
    def __init__(self, tag, parameters=None):
        self.tag = tag
        self.config = _Config()
        self.forwards = 0
        count = int(os.environ.get("LITETUNE_STUB_PARAMETERS", "1000"))
        self._parameters = parameters or [("layers.0.weight", _Parameter(count))]

    def parameters(self):
        return [parameter for _, parameter in self._parameters]

    def named_parameters(self):
        return list(self._parameters)

    def train(self):
        return self

    def to(self, device):
        _log({"event": "to", "device": device})
        return self

    def gradient_checkpointing_enable(self):
        _log({"event": "gradient_checkpointing"})

    def __call__(self, input_ids=None, attention_mask=None, logits_to_keep=None, labels=None):
        _log({
            "event": "forward",
            "rows": len(input_ids),
            "width": len(input_ids[0]),
            "kept": None if logits_to_keep is None else list(logits_to_keep),
            "labels_given": labels is not None,
            # Where each actually arrived, not just that `.to()` was called on
            # it -- the doubles hand back a new object only when the device
            # changed, so a dropped `.to()` call shows up here as "cpu" while
            # the model sits on something else.
            "input_ids_device": getattr(input_ids, "device", None),
            "attention_mask_device": getattr(attention_mask, "device", None),
            "kept_device": getattr(logits_to_keep, "device", None),
        })
        self.forwards += 1
        logits = _Logits(len(input_ids), len(logits_to_keep or []))
        # What dropout would draw from torch's generator on this forward.
        logits.draw = torch._draw()
        return _Output(logits, self.forwards)

    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        # The weights as trained, so two runs' outputs can be compared.
        (Path(path) / (self.tag + ".json")).write_text(
            json.dumps({name: p.value for name, p in self._parameters}), encoding="utf-8"
        )
        if self.tag == "adapter":
            # What peft writes; the script digests it for an adapter delivery.
            (Path(path) / "adapter_model.safetensors").write_bytes(b"stub adapter weights")
        _log({"event": "save", "tag": self.tag, "path": str(path)})

    def merge_and_unload(self):
        _log({"event": "merge", "from": self.tag})
        if os.environ.get("LITETUNE_STUB_CRASH_IN_MERGE"):
            os._exit(9)
        return _Model("merged", self._parameters)

    def float(self):
        _log({"event": "float", "tag": self.tag})
        return self


class AutoModelForCausalLM:
    @staticmethod
    def from_pretrained(model, **kwargs):
        _log({"event": "load", "model": model, "kwargs": {k: str(v) for k, v in kwargs.items()}})
        return _Model("full")
"""

# The stub matches `target_modules` against a module list the way peft does --
# `re.fullmatch` for a string, name-suffix for a list -- and raises on an empty
# match, as peft 0.20.0 does. It ignored the argument entirely before, which
# meant no test in this file could tell a regex that matched the whole text
# tower from one that matched nothing: the fourth `FakeToolchain`-shaped trap.
# `LITETUNE_STUB_MODULES` is how a test supplies the graph; the default is the
# three-tower shape of `google/gemma-4-E2B-it`, one leaf per tower.
_STUB_PEFT = """
import os
import re

DEFAULT_MODULES = [
    "model.language_model.layers.0.self_attn.q_proj",
    "model.language_model.layers.0.mlp.down_proj",
    "model.vision_tower.encoder.layers.0.self_attn.q_proj",
    "model.audio_tower.encoder.layers.0.self_attn.q_proj",
]


class LoraConfig:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class _Tuner:
    def __init__(self, names):
        self.targeted_module_names = names


def _matches(name, targets):
    if isinstance(targets, str):
        return re.fullmatch(targets, name) is not None
    return any(name.split(".")[-1] == t for t in targets)


class PeftModel:
    @staticmethod
    def from_pretrained(model, path):
        model.tag = "reloaded"
        with open(os.environ["LITETUNE_STUB_LOG"], "a", encoding="utf-8") as log:
            log.write(__import__("json").dumps({"event": "peft_load", "path": path}) + chr(10))
        return model


def get_peft_model(model, config):
    names = os.environ.get("LITETUNE_STUB_MODULES")
    modules = names.split(",") if names else DEFAULT_MODULES
    targets = config.kwargs.get("target_modules")
    matched = [m for m in modules if _matches(m, targets)]
    if not matched:
        raise ValueError(
            f"Target modules {targets} not found in the base model. "
            "Please check the target modules and try again."
        )
    model.tag = "adapter"
    model.lora = config
    if not os.environ.get("LITETUNE_STUB_HIDE_MATCHED"):
        model.base_model = _Tuner(matched)
    return model
"""


@pytest.fixture
def stub_env(tmp_path):
    """A directory of stub torch/transformers/peft modules, and a call log."""
    stubs = tmp_path / "stubs"
    stubs.mkdir()
    (stubs / "torch.py").write_text(_STUB_TORCH, encoding="utf-8")
    (stubs / "transformers.py").write_text(_STUB_TRANSFORMERS, encoding="utf-8")
    (stubs / "peft.py").write_text(_STUB_PEFT, encoding="utf-8")
    log = tmp_path / "stub.log"
    return stubs, log


# What the interpreter itself needs from the environment the tests build for
# the training script, which is otherwise only the stubs and their switches.
# On Windows that is `SystemRoot`: "On Windows, in order to run a side-by-side
# assembly the specified env **must** include a valid SystemRoot" (the
# `subprocess` documentation, `Popen`'s `env`). Without it CPython 3.10 dies
# before running a line -- "Fatal Python error: _Py_HashRandomization_Init:
# failed to get random numbers to initialize Python", measured on
# windows-latest. The random numbers come from CryptoAPI there
# (`win32_urandom_init` calls `CryptAcquireContextW`, `Python/bootstrap_hash.c`
# in 3.10); 3.11 replaced that with `BCryptGenRandom` (bpo-44611), and 3.12 and
# 3.13 started without `SystemRoot` in the same run. `os.environ` upper-cases
# its keys on Windows (`encodekey`, `Lib/os.py`), so `SystemRoot` is found as
# `SYSTEMROOT`.
_INTERPRETER_NEEDS = ("SYSTEMROOT",) if sys.platform == "win32" else ()


def run_real_script(
    request: TuneRequest,
    stub_env,
    cuda: bool = False,
    decision: PromptModeDecision | None = None,
    declarations_sha256: str | None = None,
    declarations: list | None = None,
    lora_container: str | None = None,
    stub_modules: list[str] | None = None,
    hide_matched: bool = False,
    device: str | None = None,
    extra_env: dict[str, str] | None = None,
    progress_out: Path | None = None,
    script_source: str = _TRAIN_SCRIPT,
    no_checkpoint: bool = False,
    checkpoint_every: int | None = None,
    **config_kwargs,
) -> subprocess.CompletedProcess:
    """Runs `_TRAIN_SCRIPT` for real, against the stub modules `stub_env` wrote.

    `cuda` sets the one flag the stub `torch.cuda.is_available()` reads. The
    stub lives in its own subprocess and cannot share `conftest.py`'s
    `fake_torch`, but this is the same shape: a boolean parameter, not a
    hardcoded `False` unable to express "there is a GPU". `progress_out` is
    the config key `run_tune` adds beside `request.config`'s. `script_source`
    replaces the script, for a test that changes one of its constants.
    """
    stubs, log = stub_env
    request.output_dir.mkdir(parents=True, exist_ok=True)
    script = request.output_dir / "train_script.py"
    script.write_text(script_source, encoding="utf-8")
    config = request.output_dir / "train_config.json"
    spec = request.config(
        request.output_dir / "metrics.json",
        decision=decision,
        declarations_sha256=declarations_sha256,
        declarations=declarations,
        lora_container=lora_container,
        device=device,
        **config_kwargs,
    )
    if progress_out is not None:
        spec["progress_out"] = str(progress_out)
    # The manifest `run_tune` adds, which the script writes into its checkpoint;
    # `no_checkpoint` is a config from before checkpoints, which keeps none.
    spec["checkpoint"]["manifest"] = checkpoint_manifest(spec, hash_file(request.data))
    if checkpoint_every is not None:
        # CHECKPOINT_EVERY is fixed at 200; a few steps here stand in for it.
        spec["checkpoint"]["every"] = checkpoint_every
    if no_checkpoint:
        spec["checkpoint"] = None
    config.write_text(json.dumps(spec), encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(script), str(config)],
        capture_output=True,
        text=True,
        env={
            **{name: os.environ[name] for name in _INTERPRETER_NEEDS if name in os.environ},
            "PATH": "",
            "PYTHONPATH": str(stubs),
            "LITETUNE_STUB_LOG": str(log),
            "LITETUNE_STUB_CUDA": "1" if cuda else "0",
            **({"LITETUNE_STUB_MODULES": ",".join(stub_modules)} if stub_modules else {}),
            **({"LITETUNE_STUB_HIDE_MATCHED": "1"} if hide_matched else {}),
            **(extra_env or {}),
        },
    )


def stub_log(stub_env) -> list[dict]:
    _, log = stub_env
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]


def test_the_real_script_writes_metrics_this_module_can_read(request_for, stub_env):
    from litetune.tune import read_metrics

    request = request_for(epochs=2, batch_size=8)
    proc = run_real_script(request, stub_env)
    assert proc.returncode == 0, proc.stderr

    # The contract that `FakeTrainer` cannot check: the script's own output,
    # parsed by the parser this module ships.
    metrics = read_metrics(request.output_dir / "metrics.json")
    assert metrics.n_examples == 40
    assert metrics.total_tokens == metrics.supervised_tokens + metrics.masked_tokens
    assert metrics.supervised_token_fraction == pytest.approx(
        metrics.supervised_tokens / metrics.total_tokens
    )
    # Prompts are eight words as a rendered turn, completions one -- masked, and visibly so.
    assert metrics.supervised_token_fraction < 0.4
    assert [e.epoch for e in metrics.epochs] == [1, 2]
    assert metrics.final_loss == pytest.approx(1.45)
    assert metrics.batch_size == 8
    assert metrics.micro_batch_size == 8
    assert metrics.gradient_accumulation_steps == 1
    log = stub_log(stub_env)
    assert sum(e["event"] == "forward" for e in log) == 10
    assert sum(e["event"] == "optimiser_step" for e in log) == 10


def test_the_real_script_appends_progress_the_parent_can_read(request_for, stub_env):
    from litetune.progress import ProgressRecord

    request = request_for(epochs=2, batch_size=8)
    progress = request.output_dir / "progress.jsonl"
    proc = run_real_script(request, stub_env, progress_out=progress)
    assert proc.returncode == 0, proc.stderr

    records = [ProgressRecord.parse(line) for line in progress.read_text().splitlines()]
    # 40 examples in batches of 8: five steps an epoch, ten in all. The first
    # step and every epoch end are always written; anything between depends
    # on the clock, so it is only held to order.
    assert (records[0].epoch, records[0].step, records[0].epoch_end) == (1, 1, False)
    assert [(r.epoch, r.step) for r in records if r.epoch_end] == [(1, 5), (2, 10)]
    assert [r.step for r in records] == sorted(r.step for r in records)
    assert {(r.epochs, r.steps) for r in records} == {(2, 10)}
    metrics = json.loads((request.output_dir / "metrics.json").read_text())
    assert [r.loss for r in records if r.epoch_end] == [e["loss"] for e in metrics["epochs"]]


def test_the_real_script_reports_fractional_epochs_as_requested(request_for, stub_env):
    from litetune.progress import ProgressRecord, describe

    request = request_for(epochs=1.5, batch_size=8)
    progress = request.output_dir / "progress.jsonl"
    proc = run_real_script(request, stub_env, progress_out=progress)
    assert proc.returncode == 0, proc.stderr

    records = [ProgressRecord.parse(line) for line in progress.read_text().splitlines()]
    # Five steps, then 0.5 * 5 = 2.5 of the second epoch, rounded up to 3.
    assert [(r.epoch, r.step) for r in records if r.epoch_end] == [(1, 5), (2, 8)]
    assert describe(records[-1], None).startswith("epoch 2/1.5  step 8/8")


def test_the_real_script_writes_every_step_with_the_epochs_mean_loss(request_for, stub_env):
    from litetune.progress import PROGRESS_EVERY_S, ProgressRecord

    every_step = _TRAIN_SCRIPT.replace(
        f"PROGRESS_EVERY_S = {PROGRESS_EVERY_S!r}", "PROGRESS_EVERY_S = 0.0"
    )
    assert every_step != _TRAIN_SCRIPT
    request = request_for(epochs=2, batch_size=8)
    progress = request.output_dir / "progress.jsonl"
    proc = run_real_script(request, stub_env, progress_out=progress, script_source=every_step)
    assert proc.returncode == 0, proc.stderr

    records = [ProgressRecord.parse(line) for line in progress.read_text().splitlines()]
    steps = [r for r in records if not r.epoch_end]
    assert [(r.epoch, r.step) for r in steps] == [(1 + (s - 1) // 5, s) for s in range(1, 11)]
    metrics = json.loads((request.output_dir / "metrics.json").read_text())
    # The record at each epoch's last step carries the mean its metrics end on.
    assert [r.loss for r in steps if r.step % 5 == 0] == [e["loss"] for e in metrics["epochs"]]


def test_the_real_script_trains_on_when_progress_cannot_be_written(request_for, stub_env):
    request = request_for(epochs=1, batch_size=8)
    # A directory where the file should be: every append fails.
    blocked = request.output_dir / "progress.jsonl"
    blocked.mkdir(parents=True)
    proc = run_real_script(request, stub_env, progress_out=blocked)
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr.count("progress records stopped") == 1
    assert (request.output_dir / "metrics.json").is_file()


def test_the_real_mps_script_accumulates_without_changing_the_optimiser_batch(
    request_for, stub_env
):
    request = request_for(batch_size=8)
    proc = run_real_script(request, stub_env, device="mps")
    assert proc.returncode == 0, proc.stderr

    log = stub_log(stub_env)
    assert [e["rows"] for e in log if e["event"] == "forward"] == [1] * 40
    assert sum(e["event"] == "optimiser_step" for e in log) == 5
    weights = [e["weight"] for e in log if e["event"] == "loss_weight"]
    assert len(weights) == 40
    assert all(weight == pytest.approx(1 / 8) for weight in weights)
    recorded = json.loads((request.output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert recorded["batch_size"] == 8
    assert recorded["micro_batch_size"] == 1
    assert recorded["micro_batch_size_source"] == MPS_MICRO_BATCH_SOURCE
    assert recorded["gradient_accumulation_steps"] == 8
    assert recorded["epochs"][0]["steps"] == 5
    assert recorded["epochs"][0]["loss"] == pytest.approx(1.45)


def test_a_scoped_lora_run_reaches_the_text_tower_and_nothing_beside_it(request_for, stub_env):
    """The regex the script hands peft, tried against the real module graph.

    The three names below are leaf modules of `google/gemma-4-E2B-it`, read off
    its module graph: one per tower, all called `q_proj`. peft matches a plain
    list by name suffix, so all three would be adapted by the projection list
    alone -- which is the defect the container exists to prevent.

    The fourth name is the one a right-anchor alone would let through:
    `.*language_model\\.` matches a sibling called `xlanguage_model`, because
    `.*` absorbs everything before it. The container has to be a whole path
    segment, and this is where that is enforced.
    """
    request = request_for(method="lora")
    proc = run_real_script(request, stub_env, lora_container="language_model")
    assert proc.returncode == 0, proc.stderr

    recorded = json.loads((request.output_dir / "metrics.json").read_text(encoding="utf-8"))
    pattern = recorded["lora_target_modules"]
    assert isinstance(pattern, str), "a scoped run has to hand peft a regex, not a list"

    assert re.fullmatch(pattern, "model.language_model.layers.0.self_attn.q_proj")
    assert not re.fullmatch(pattern, "model.vision_tower.encoder.layers.0.self_attn.q_proj")
    assert not re.fullmatch(pattern, "model.audio_tower.layers.0.self_attn.q_proj")
    assert not re.fullmatch(pattern, "model.xlanguage_model.layers.0.self_attn.q_proj")
    # And the mirror of it: the separator after the container is what stops
    # `language_model` matching a sibling that merely starts with the word.
    assert not re.fullmatch(pattern, "model.language_model_v2.layers.0.self_attn.q_proj")

    # The projection set is untouched: scoping decides where, never which.
    assert re.fullmatch(pattern, "model.language_model.layers.0.mlp.down_proj")
    assert not re.fullmatch(pattern, "model.language_model.layers.0.self_attn.qkv_proj")
    # The mirror of the `xlanguage_model` case, on the other side: the prefix
    # group is optional, so a graph rooted at the container matches too. Only
    # the mandatory half was asserted, and making the group mandatory survived
    # the whole suite.
    assert re.fullmatch(pattern, "language_model.layers.0.self_attn.q_proj")

    # And what peft was actually handed, rather than what the record says it
    # was: the stub matches the way peft does, so a run given the plain name
    # list instead of this regex matches the towers by suffix and reports four
    # modules where the scoped run reports two. Passing the list while
    # recording the regex survived the suite before this.
    assert recorded["lora_modules_matched"] == 2
    assert recorded["lora_match_note"] is None
    # The paths, not the leaf names: an unscoped run over this same graph
    # matches four modules whose leaf set is identical to these two. Only the
    # prefix says which tower a module sat in.
    assert all("language_model." in m for m in recorded["lora_modules"])
    assert not any("vision_tower" in m or "audio_tower" in m for m in recorded["lora_modules"])


def test_a_container_with_a_dot_in_it_is_a_dot_and_not_a_wildcard(request_for, stub_env):
    """`re.escape` on the container, which no test could previously hold.

    This holds the container half. Both `re.escape` calls could be deleted with
    the suite green, because the only container in the table is
    `language_model` and the seven projections are all `*_proj` -- no
    metacharacter anywhere. The projection half is the test below. The
    container is a hand-edited table entry, and a future one carrying a dot is
    the same defect the branch is about: unescaped, the dot matches any
    character and the scope silently widens to a sibling tower.
    """
    request = request_for(method="lora")
    proc = run_real_script(
        request,
        stub_env,
        lora_container="text_model.decoder",
        stub_modules=["model.text_model.decoder.layers.0.self_attn.q_proj"],
    )
    assert proc.returncode == 0, proc.stderr

    recorded = json.loads((request.output_dir / "metrics.json").read_text(encoding="utf-8"))
    pattern = recorded["lora_target_modules"]
    assert re.fullmatch(pattern, "model.text_model.decoder.layers.0.self_attn.q_proj")
    assert not re.fullmatch(pattern, "model.text_modelXdecoder.layers.0.self_attn.q_proj")


def test_a_projection_name_with_a_dot_in_it_is_a_dot_too(request_for, stub_env):
    """The projection half of `re.escape`, which the container test cannot reach.

    Deleting `re.escape` from the projection names survived the whole suite:
    every name in `DEFAULT_LORA_TARGETS` is `*_proj`, so escaped and unescaped
    are the same string and nothing could tell them apart.
    """
    request = request_for(method="lora", lora_targets=("q.proj",))
    proc = run_real_script(
        request,
        stub_env,
        lora_container="language_model",
        stub_modules=["model.language_model.layers.0.self_attn.q.proj"],
    )
    assert proc.returncode == 0, proc.stderr

    recorded = json.loads((request.output_dir / "metrics.json").read_text(encoding="utf-8"))
    pattern = recorded["lora_target_modules"]
    assert re.fullmatch(pattern, "model.language_model.layers.0.self_attn.q.proj")
    assert not re.fullmatch(pattern, "model.language_model.layers.0.self_attn.qXproj")


def test_a_container_that_matches_nothing_stops_the_run(request_for, stub_env):
    """The premise the rest of this rests on: a zero match is loud.

    peft raises when a target matches nothing, which is why `None` and not `0`
    is what an unreadable match records -- zero is a state peft does not let
    through. Nothing held that premise, in peft or in the stub that stands in
    for it, so the stub could drift back to silence unnoticed.
    """
    request = request_for(method="lora")
    proc = run_real_script(
        request,
        stub_env,
        lora_container="not_a_tower",
        stub_modules=["model.language_model.layers.0.self_attn.q_proj"],
    )

    assert proc.returncode != 0
    assert "not found in the base model" in proc.stderr
    assert not (request.output_dir / "metrics.json").exists()


def test_the_metrics_carry_what_the_lora_run_matched():
    """`from_dict` and `as_dict` round-trip, which is the whole contract here.

    Nothing in `src/` reads these three fields: they are parsed out of
    `metrics.json` and re-serialised into `tune.json`, so dropping any one of
    them from either method changed no behaviour any test could see. Six such
    mutants survived the suite.
    """
    payload = {
        "n_examples": 1,
        "supervised_tokens": 1,
        "total_tokens": 2,
        "masked_tokens": 1,
        "supervised_token_fraction": 0.5,
        "epochs": [],
        "lora_target_modules": r"(?:.*\.)?language_model\..*\.(q_proj)",
        "lora_modules_matched": 2,
        "lora_modules": ["model.language_model.layers.0.self_attn.q_proj"],
        "lora_match_note": None,
    }
    metrics = TrainingMetrics.from_dict(payload)

    assert metrics.lora_target_modules == payload["lora_target_modules"]
    assert metrics.lora_modules_matched == 2
    assert metrics.lora_modules == ("model.language_model.layers.0.self_attn.q_proj",)
    record = metrics.as_dict()
    assert record["lora_modules_matched"] == 2
    assert record["lora_modules"] == payload["lora_modules"]
    assert record["lora_target_modules"] == payload["lora_target_modules"]

    # A script that predates the fields leaves them absent, not zero.
    for key in ("lora_target_modules", "lora_modules_matched", "lora_modules", "lora_match_note"):
        del payload[key]
    older = TrainingMetrics.from_dict(payload)
    assert older.lora_modules is None
    assert older.lora_modules_matched is None


def test_a_family_litetune_knows_is_not_told_it_is_unknown(trainer, request_for):
    """The mirror of the unknown-checkpoint limitation.

    Widening its condition to also fire on a known family with no container
    survived the suite, and would tell every text-only run that litetune has no
    rules for it.
    """
    result = run_tune(request_for(method="lora"))

    assert not any("no per-model rules for this checkpoint" in t for t in result.limitations)


def test_the_projection_set_is_the_one_the_measurement_was_taken_with():
    """Seven names, pinned as a set.

    MEASUREMENTS.md rests a number on "seven projections, as shipped" against
    peft's two, so the set is load-bearing prose now. Deleting `k_proj` from it
    changed nothing any test could see.
    """
    from litetune.tune import DEFAULT_LORA_TARGETS

    assert DEFAULT_LORA_TARGETS == (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )


def test_an_unscoped_run_hands_peft_the_projection_list_itself(request_for, stub_env):
    """No container means no regex -- every other family is text-only, and a
    scope there would be a claim about a structure that does not exist."""
    request = request_for(method="lora")
    proc = run_real_script(request, stub_env)
    assert proc.returncode == 0, proc.stderr

    recorded = json.loads((request.output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert recorded["lora_target_modules"] == list(request.lora_targets)
    # The other half of the pair. Over the same three-tower graph the scoped
    # run matches two modules and this one matches four -- with an identical
    # leaf set, which is why the paths and not the leaves are what get
    # recorded.
    assert recorded["lora_modules_matched"] == 4
    assert any("vision_tower" in m for m in recorded["lora_modules"])


def test_a_full_fine_tune_records_no_target_modules(request_for, stub_env):
    """`lora_target_modules` describes an adapter. A full run has none, and
    recording one would read as a LoRA run in the manifest."""
    request = request_for(method="full")
    proc = run_real_script(request, stub_env)
    assert proc.returncode == 0, proc.stderr

    recorded = json.loads((request.output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert recorded["lora_target_modules"] is None


def test_the_real_script_records_the_declarations_in_both_files(request_for, stub_env, tmp_path):
    """Both files, and the digest a bundle's contract is compared against.

    `verify` reads this back rather than being told which declarations a
    checkpoint knows, and `bundle` compares the same string against its
    contract. A digest computed a second way -- over the parsed value, or over
    the text rather than the bytes -- would be a different string for the same
    file, and would turn that comparison into a refusal of a matching set.
    """
    from litetune.storage import hash_file

    decls = tmp_path / "declarations.json"
    decls.write_text(
        '[{"type": "function", "function": {"name": "send_email", "description": "d"}}]',
        encoding="utf-8",
    )
    digest = hash_file(decls)

    request = request_for(declarations=decls)
    proc = run_real_script(request, stub_env, declarations_sha256=digest)
    assert proc.returncode == 0, proc.stderr

    sidecar = json.loads((request.model_dir / "litetune.json").read_text(encoding="utf-8"))
    metrics = json.loads((request.output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert sidecar["declarations_sha256"] == digest
    assert metrics["declarations_sha256"] == digest
    # The prefix is part of it: `bundle` splits on it before comparing.
    assert digest.startswith("sha256:")


def test_the_spec_records_the_training_split_by_its_absolute_path(
    request_for, train_data, tmp_path, monkeypatch
):
    """`convert`'s GPTQ step reads the split back from this record (`int4_gptq`), from
    whatever directory it runs in."""
    monkeypatch.chdir(train_data.parent)
    request = request_for(data=Path(train_data.name))
    spec = request.config(tmp_path / "metrics.json")
    assert Path(spec["data"]).is_absolute() and Path(spec["data"]) == train_data.absolute()


def test_the_spec_carries_the_declarations_the_script_renders_with(request_for, tmp_path):
    """The boundary the training script reads. `tools`, not `declarations`: the
    file is the declarations and this is what the template's `tools=` receives,
    and one report must not use one word for two things."""
    request = request_for(declarations=tmp_path / "declarations.json")
    tools = [{"type": "function", "function": {"name": "open_app", "description": "d"}}]

    spec = request.config(tmp_path / "metrics.json", declarations=tools)

    assert spec["tools"] == tools
    assert request.config(tmp_path / "metrics.json")["tools"] is None


def test_the_real_script_trains_on_a_prompt_carrying_the_declarations(
    request_for, bare_train_data, stub_env
):
    """The training prompt is the whole point of passing declarations at all.

    Every other test of this script runs `prerendered`, where the prompt is used
    verbatim and no template is called -- so until this one, a script that
    dropped the declarations on the way to `render_prompt` would have left the
    suite green while training the model on a prompt no serving caller sends.
    """
    tools = [{"type": "function", "function": {"name": "open_app", "description": "d"}}]
    request = request_for(data=bare_train_data, prompt_mode=PromptMode.RUNTIME_RENDERED)

    proc = run_real_script(request, stub_env, declarations=tools)
    assert proc.returncode == 0, proc.stderr

    rendered = [e for e in stub_log(stub_env) if e["event"] == "chat_template"]
    assert rendered, "the template was never called: the run did not render a turn at all"
    # The first render is `turn_terminator`, asking how a turn ends before any
    # row is built. It passes no tools and should not: it is not a prompt. Every
    # render after it is a prompt the model trains on, and those carry the
    # declarations. Pinned in that order rather than as "some call had them", so
    # a change in either the probe or the loop is visible here.
    assert rendered[0]["tools"] is None
    assert len(rendered) > 1
    assert all(e["tools"] == tools for e in rendered[1:])


def test_the_real_script_loads_the_dtype_and_attention_it_was_given(request_for, stub_env):
    request = request_for()
    assert run_real_script(request, stub_env).returncode == 0

    load = next(entry for entry in stub_log(stub_env) if entry["event"] == "load")
    assert load["kwargs"]["dtype"] == DEFAULT_DTYPE
    assert load["kwargs"]["attn_implementation"] == DEFAULT_ATTN_IMPLEMENTATION


def test_the_real_script_saves_the_adapter_before_merging(request_for, stub_env):
    request = request_for(method="lora")
    assert run_real_script(request, stub_env).returncode == 0

    events = [e["event"] for e in stub_log(stub_env)]
    saves = [e for e in stub_log(stub_env) if e["event"] == "save"]
    # Order matters: a merged checkpoint cannot be un-merged, so the adapter has
    # to be written first and kept.
    assert events.index("merge") > events.index("save")
    assert [s["tag"] for s in saves] == ["adapter", "merged"]
    assert (request.adapter_dir / "adapter.json").is_file()
    assert (request.model_dir / "merged.json").is_file()
    assert (request.model_dir / "tokenizer.json").is_file()


def test_the_real_script_puts_the_model_on_a_device_and_records_it(request_for, stub_env):
    from litetune.tune import read_metrics

    request = request_for()
    assert run_real_script(request, stub_env).returncode == 0

    moved = [e for e in stub_log(stub_env) if e["event"] == "to"]
    assert [m["device"] for m in moved] == ["cpu"]
    assert read_metrics(request.output_dir / "metrics.json").device == "cpu"


def test_the_real_script_trains_on_cuda_when_the_stub_says_there_is_one(request_for, stub_env):
    """Kills four mutants at once, all invisible against the cuda-less stub
    above: the hardcoded `"cpu"` `training_device` could fall back to,
    `model.to(device)` dropped or aimed at `"meta"`, `.to(device)` dropped off
    `input_ids`, `attention_mask` or `labels` before the forward pass, and the
    metrics payload's `"device"` key replaced with a literal `"cpu"`. Every
    one of them happens to still say "cpu" against a cuda-less fixture --
    only one that can say "there is a GPU" tells them apart.
    """
    from litetune.tune import read_metrics

    request = request_for()
    assert run_real_script(request, stub_env, cuda=True).returncode == 0

    log = stub_log(stub_env)
    moved = [e for e in log if e["event"] == "to"]
    assert [m["device"] for m in moved] == ["cuda"]

    forward = next(e for e in log if e["event"] == "forward")
    assert forward["input_ids_device"] == "cuda"
    assert forward["attention_mask_device"] == "cuda"
    assert forward["kept_device"] == "cuda"
    loss = next(e for e in log if e["event"] == "cross_entropy")
    assert loss["targets_device"] == "cuda"

    assert read_metrics(request.output_dir / "metrics.json").device == "cuda"


def test_the_real_script_moves_the_model_before_building_the_optimiser(request_for, stub_env):
    """An optimiser built before the model is moved is constructed against
    parameters that then move out from under it -- silently, since nothing
    about the run fails. `test_..._puts_the_model_on_a_device...` already
    kills a move that is dropped outright; this is the one mutant that
    survives even then, by moving the model back to front.
    """
    request = request_for()
    assert run_real_script(request, stub_env).returncode == 0

    events = [e["event"] for e in stub_log(stub_env)]
    assert events.index("to") < events.index("optimiser_init")


def test_the_real_script_refuses_an_over_length_row(request_for, stub_env, tmp_path):
    long_row = tmp_path / "long.jsonl"
    long_row.write_text(
        json.dumps({"prompt": " ".join(["w"] * 200), "completion": "answer", "source_line": 9})
        + "\n",
        encoding="utf-8",
    )
    request = request_for(data=long_row, max_seq_length=32)

    proc = run_real_script(request, stub_env)

    assert proc.returncode != 0
    assert "source line 9" in proc.stderr
    assert not (request.output_dir / "metrics.json").exists()


def test_the_recorded_terminator_reaches_bundles_stop_tokens(request_for, stub_env, tmp_path):
    """The path README publishes: "`tune` records it at `turn_terminator.text`
    in `metrics.json`, and `bundle` carries it into `contract.json`'s
    `stop_tokens`". Every other test of either end feeds a hand-written
    `metrics.json` fixture, so the two ends have only ever been shown to
    agree with each other, not with what `tune` actually writes. This test
    joins the hops: the real training script (via `run_real_script`, not
    `FakeTrainer`'s canned payload) writes the real `metrics.json`, and that
    exact file is handed to `bundle` through `--train-metrics`.
    """
    from litetune.cli import main

    request = request_for()
    proc = run_real_script(request, stub_env)
    assert proc.returncode == 0, proc.stderr

    metrics_path = request.output_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    terminator_text = metrics["turn_terminator"]["text"]
    # A real, computed decode -- not a placeholder a mutant renaming the key
    # could still satisfy by accident.
    assert terminator_text == "<99>"

    model_file = tmp_path / "m.litertlm"
    model_file.write_text("{}", encoding="utf-8")
    declarations = tmp_path / "d.json"
    declarations.write_text("[]", encoding="utf-8")
    bundle_dir = tmp_path / "bundle"

    main(
        [
            "bundle",
            "--output-dir",
            str(bundle_dir),
            "--model",
            str(model_file),
            "--declarations",
            str(declarations),
            "--prompt-mode",
            "prerendered",
            # A family with no extra stop tokens of its own, so the assertion
            # below is exactly the recorded terminator and nothing added.
            "--base-model",
            "google/gemma-3-270m-it",
            "--base-model-revision",
            "0123456789abcdef0123456789abcdef01234567",
            "--train-metrics",
            str(metrics_path),
        ]
    )

    contract = json.loads((bundle_dir / "contract.json").read_text(encoding="utf-8"))
    assert contract["stop_tokens"] == [terminator_text]


# ---------------------------------------------------------------------------
# The three stages compose
# ---------------------------------------------------------------------------


def test_prepare_feeds_tune_feeds_bundle(trainer, tmp_path):
    """The handoffs, end to end: split -> checkpoint -> deliverable."""
    from litetune.bundle import BundleRequest, Contract, build_bundle, versions_from
    from litetune.manifest import RunStatus
    from litetune.prepare import PrepareRequest, prepare

    data = tmp_path / "raw.jsonl"
    data.write_text(
        "".join(
            json.dumps(
                {
                    "prompt": _rendered(f"set the background to colour swatch{i}"),
                    "target": {
                        "name": "change_background_color",
                        "args": {"color": f"swatch{i}"},
                    },
                }
            )
            + "\n"
            for i in range(400)
        ),
        encoding="utf-8",
    )

    class WordCounter:
        name = "fake"

        def describe(self):
            return {"tokenizer": "fake"}

        def count(self, texts):
            return [len(text.split()) for text in texts]

        def first_special(self, texts):
            return [None for _ in texts]

    declarations = tmp_path / "tools.json"
    declarations.write_text(
        json.dumps(
            [
                {
                    "type": "function",
                    "function": {"name": "change_background_color", "description": "d"},
                }
            ]
        ),
        encoding="utf-8",
    )

    prepared = prepare(
        PrepareRequest(
            data=data,
            output_dir=tmp_path / "prepared",
            context_length=1024,
            tokens=WordCounter(),
        )
    )
    assert prepared.outcome is Outcome.PASSED

    tuned = run_tune(
        TuneRequest(
            model="google/functiongemma-270m-it",
            data=prepared.train.path,
            output_dir=tmp_path / "tuned",
            method="lora",
            prompt_mode=PromptMode.PRERENDERED,
        )
    )
    # No --declarations, as in the README: these prompts were rendered by the
    # application and carry the declarations already. An earlier version of the
    # declarations refusal failed here, and this test was briefly changed to pass
    # them instead of the refusal being fixed.
    assert tuned.outcome is Outcome.PASSED
    assert tuned.model_dir is not None

    bundled = build_bundle(
        BundleRequest(
            output_dir=tmp_path / "bundle",
            model=tuned.model_dir,
            declarations=declarations,
            # The mode is carried from the stage that decided it, never retyped.
            contract=Contract(
                prompt_mode=tuned.prompt_mode,
                established_against=versions_from(envs.TRAIN, envs.RUNTIME),
                base_model=tuned.request.model,
                base_model_revision="0123456789abcdef0123456789abcdef01234567",
            ),
            status=RunStatus.UNMEASURED,
            limitations=list(prepared.limitations) + list(tuned.limitations),
        )
    )

    assert bundled.complete is True
    assert (bundled.request.output_dir / "model" / "model.safetensors").is_file()
    # Nothing was measured, and the bundle says so in three places rather than
    # reporting a pass.
    assert bundled.status is RunStatus.UNMEASURED
    assert bundled.missing_measurements == ["base_float", "tuned_float", "tuned_converted"]
    assert bundled.verified is False
    # The upstream limitations travel with the deliverable: a small held-out
    # split and an untrained-is-not-verified warning are properties of the
    # artifact, not of the run that has already finished.
    assert any("below" in text for text in bundled.limitations)
    assert any("0.0625" in text for text in bundled.limitations)


def test_fractional_epochs_are_scheduled_rather_than_rounded_away(script_namespace):
    # `spec.TrainSpec.epochs` is a float. Rounding 1.5 down to 1 would train for
    # two thirds of what the spec says while the manifest records the spec's
    # figure -- a run nobody could reproduce from its own record.
    epoch_schedule = script_namespace["epoch_schedule"]

    assert epoch_schedule(2.0, 40, 8) == [(1, 1.0, 5), (2, 1.0, 5)]
    # 40 examples in batches of 8 is 5 steps an epoch, so the 0.6 tail is 3.
    assert epoch_schedule(1.6, 40, 8) == [(1, 1.0, 5), (2, pytest.approx(0.6), 3)]
    assert epoch_schedule(0.4, 40, 8) == [(1, pytest.approx(0.4), 2)]
    # A schedule with no steps in it is refused rather than reported as a
    # training run that happened.
    with pytest.raises(ValueError):
        epoch_schedule(0.0, 40, 8)


def test_omitting_the_prompt_mode_leaves_it_to_the_prompts_not_to_a_default(
    trainer, request_for, bare_train_data
):
    """`None` is "not declared". Reverting it to `= PromptMode.PRERENDERED` would
    train these bare prompts prerendered; the run reads the split instead."""
    result = run_tune(request_for(prompt_mode=None, data=bare_train_data))

    assert result.outcome is Outcome.PASSED
    assert result.prompt_mode is PromptMode.RUNTIME_RENDERED
    assert trainer.configs[0]["prompt_mode_decision"]["source"] == "inferred"


def test_the_prompt_mode_is_keyword_only():
    """Positionally it would land where `timeout_s` reads in the class body."""
    by_name = {f.name: f for f in fields(TuneRequest)}
    assert by_name["prompt_mode"].kw_only
    assert by_name["force_prompt_mode"].kw_only


def test_the_sentencepiece_model_is_carried_back_beside_the_checkpoint(tmp_path, script_namespace):
    """transformers 5.x stopped writing `tokenizer.model`, and nothing failed.

    The exporter's SentencePiece branch tests for that file and for a
    `vocab_file` the tokenizer classes no longer expose, so without the
    carry-back every bundle gets an HF tokenizer section instead of
    `SP_Tokenizer`. Through LiteRT-LM 0.20.0 its FST-constrained decoding was
    SentencePiece-only, so the artifact still ran, still scored the same, and still
    passed every liveness check -- it just could not do constrained tool-calling.
    This is the
    "a capability is missing while every check passes" shape, and the only way
    to catch it is to assert on the file.
    """
    import types

    carry_back_sentencepiece = script_namespace["carry_back_sentencepiece"]

    base = tmp_path / "base"
    base.mkdir()
    (base / "tokenizer.model").write_bytes(b"sp model bytes")
    out = tmp_path / "checkpoint"
    out.mkdir()
    (out / "tokenizer_config.json").write_text('{"model_max_length": 8192}', encoding="utf-8")

    tok = types.SimpleNamespace(name_or_path=str(base))
    outcome = carry_back_sentencepiece(tok, out, "google/functiongemma-270m-it", None)

    assert outcome == "carried back"
    assert (out / "tokenizer.model").read_bytes() == b"sp model bytes"
    config = json.loads((out / "tokenizer_config.json").read_text(encoding="utf-8"))
    # An absolute path: the exporter does not resolve a bare filename from here.
    assert config["vocab_file"] == str((out / "tokenizer.model").resolve())
    assert config["model_max_length"] == 8192, "the rest of the config must survive"


def test_a_model_without_a_sentencepiece_tokenizer_is_reported_not_failed(
    tmp_path, script_namespace
):
    """Qwen's tokenizer is BPE. Absent is a fact about the model, not an error."""
    import types

    carry_back_sentencepiece = script_namespace["carry_back_sentencepiece"]

    base = tmp_path / "base"
    base.mkdir()
    out = tmp_path / "checkpoint"
    out.mkdir()

    tok = types.SimpleNamespace(name_or_path=str(base))
    outcome = carry_back_sentencepiece(tok, out, "Qwen/Qwen3-0.6B", "deadbeef")

    assert not (out / "tokenizer.model").exists()
    assert outcome.startswith("unavailable:"), outcome


# ---------------------------------------------------------------------------
# Where the run happens, and that it says so
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# What the probe answered, and where the answer goes
# ---------------------------------------------------------------------------
#
# Three destinations, all from one call: the config the training script is
# handed, the report the run writes, and the pre-run note. Each of them used to
# be unpinned -- `device = None` in `run_tune`, a literal `"device": "cpu"` in
# `TuneRequest.config`, and deleting the probe outright all survived the whole
# suite, because the fake could not answer the probe at all and every test ran
# against a failure.


def notes(seen) -> list[str]:
    return [e.data.get("message", "") for e in seen if e.kind == "note"]


def run_with_events(request):
    seen: list = []
    events = EventStream(echo_json=False)
    events.subscribe(seen.append)
    return run_tune(request, events=events), seen


def test_the_probes_answer_reaches_the_script_and_the_report(trainer, request_for, tmp_path):
    """`cuda`, so that every hardcoded `"cpu"` on the way is visible.

    The script is *told* the device rather than left to decide: that is the
    whole point of asking before the run instead of reading `metrics.device`
    after it.
    """
    trainer.probe_device = "cuda"
    request = request_for()

    result = run_tune(request)

    assert result.device == "cuda"
    assert trainer.configs[0]["device"] == "cuda"
    assert result.as_dict()["request"]["device"] == "cuda"
    written = json.loads((request.output_dir / "train_config.json").read_text(encoding="utf-8"))
    assert written["device"] == "cuda"


def test_a_cpu_answer_reaches_the_script_too(trainer, request_for):
    """The other value, so that `"device": "cuda"` hardcoded anywhere on the
    path is as visible as `"cpu"` is."""
    trainer.probe_device = "cpu"
    run_tune(request_for())
    assert trainer.configs[0]["device"] == "cpu"


def test_the_digest_is_the_results_and_the_file_is_the_requests(trainer, request_for, tmp_path):
    """One report must not answer one question twice.

    `TuneRequest.as_dict` builds its record from `config()`, and calls it without
    the run's digest -- `config()` is also the script's spec, where the digest
    arrives as an argument. Leaving it in that record would write `None` inside
    `request` beside the real value at the top level. So the request records the
    file the caller named, and the digest of what was in it belongs to the
    result, which is the division `prompt_mode_decision` already follows.
    """
    from litetune.declarations import read_declarations

    decls = tmp_path / "declarations.json"
    decls.write_text(
        '[{"type": "function", "function": {"name": "set_timer", "description": "d"}}]',
        encoding="utf-8",
    )
    parsed, _ = read_declarations(decls)
    # `request_for` trains `prerendered`, where the file's bytes are what is
    # recorded: there the order in the file is the application's convention.
    digest = hash_file(decls)

    record = run_tune(request_for(declarations=decls)).as_dict()

    assert record["declarations_sha256"] == digest
    assert record["request"]["declarations"] == str(decls)
    assert "declarations_sha256" not in record["request"]
    # And the script is handed both: the digest it writes beside the checkpoint
    # for `verify` and `bundle`, and the declarations it renders into every
    # training prompt. Dropping either survived this whole file in review.
    assert trainer.configs[0]["declarations_sha256"] == digest
    assert trainer.configs[0]["tools"] == parsed


def test_declarations_that_do_not_parse_are_refused_before_the_environment(
    trainer, request_for, tmp_path
):
    """The mode above is settled before anything is provisioned, and this is the
    same kind of fact about the request. Finding it out after provisioning costs
    a download and minutes to say what the file said all along."""
    decls = tmp_path / "declarations.json"
    decls.write_text("{not json", encoding="utf-8")

    result = run_tune(request_for(declarations=decls))

    assert result.outcome is Outcome.FAILED
    refusal = next(c for c in result.checks.checks if c.name == DECLARATIONS_CHECK)
    assert "not valid JSON" in refusal.detail
    assert trainer.calls == []


def test_a_probe_that_cannot_answer_is_a_limitation_not_a_device(trainer, request_for):
    """`None` is not "cpu", and it must not be silent either. `logging` alone
    reaches nothing the report carries, so a run whose device was never
    established says so where the rest of the run's caveats are."""
    trainer.probe_returncode = 1
    trainer.probe_stderr = "ModuleNotFoundError: No module named 'torch'"

    result = run_tune(request_for())

    assert result.device is None
    assert trainer.configs[0]["device"] is None
    assert any(
        "device probe" in text and "was not established" in text for text in result.limitations
    ), result.limitations
    assert any("No module named" in text for text in result.limitations), result.limitations


def test_a_killed_probe_is_not_reported_as_an_exit_status(trainer, request_for):
    """`-9` is a signal, not a status the probe chose. See `litetune.exits`."""
    trainer.probe_returncode = -9

    result = run_tune(request_for())

    assert result.device is None
    limitation = next(text for text in result.limitations if "device probe" in text)
    assert "exited -9" not in limitation
    assert "SIGKILL" in limitation


def test_a_probe_that_times_out_is_not_a_device(trainer, request_for):
    trainer.probe_raises = subprocess.TimeoutExpired(cmd="python", timeout=30)

    result = run_tune(request_for())

    assert result.device is None
    assert any("TimeoutExpired" in text for text in result.limitations), result.limitations


def test_a_banner_before_the_answer_does_not_destroy_it(trainer, request_for):
    """A stage environment is free to print on startup. The answer is the last
    line the probe writes, and reading the whole of stdout threw away a good
    answer because something else spoke first."""
    trainer.probe_stdout = (
        "warning: overriding a pinned dependency\n"
        '{"device": "cuda", "cuda_build": "12.4", "device_count": 1}\n'
    )

    result = run_tune(request_for())

    assert result.device == "cuda"
    assert not any("device probe" in text for text in result.limitations)


def test_a_torch_that_cannot_reach_its_gpu_is_not_the_same_as_no_gpu(trainer, request_for):
    """`is_available()` answers False for a CPU-only wheel, a container with no
    `--gpus`, and a driver too old -- all of which are "torch cannot reach a
    GPU here", not "this machine has none". The run still happens on the CPU;
    what changes is that the report says which observation it was.
    """
    trainer.probe_device = "cpu"
    trainer.probe_cuda_build = "12.4"
    trainer.probe_device_count = 0

    result = run_tune(request_for())

    assert result.device == "cpu"
    assert any(
        "CUDA 12.4 build" in text and "not the same observation" in text
        for text in result.limitations
    ), result.limitations


def test_a_cpu_only_wheel_reporting_cpu_carries_no_such_limitation(trainer, request_for):
    """The other half: a wheel built without CUDA answering "cpu" is an
    ordinary CPU machine and has nothing to explain."""
    trainer.probe_device = "cpu"
    trainer.probe_cuda_build = None

    result = run_tune(request_for())

    assert not any("not the same observation" in text for text in result.limitations)


def test_the_probe_runs_even_without_provisioning(trainer, request_for, tmp_path):
    """`litetune tune --no-provision` over an environment that is already there
    is a run whose device is knowable. The probe provisions nothing -- gating it
    on `auto_provision` made such a run report no device at all.
    """
    mark_provisioned(envs.TRAIN)
    trainer.probe_device = "cuda"

    result = run_tune(request_for(auto_provision=False))

    assert result.device == "cuda"
    assert check_named(result, TRAINING_CHECK).outcome is Outcome.PASSED


# ---------------------------------------------------------------------------
# The pre-run note, and the two details that quote the same hint
# ---------------------------------------------------------------------------


def test_a_cpu_probe_warns_before_the_wait_not_after_it(trainer, request_for):
    trainer.probe_device = "cpu"

    _, seen = run_with_events(request_for(dtype="bfloat16"))

    warnings = [m for m in notes(seen) if "bfloat16 on the CPU" in m]
    assert len(warnings) == 1
    assert warnings[0].startswith("training will run bfloat16 on the CPU")
    assert "--dtype float32" in warnings[0]


def test_an_unanswered_probe_still_warns_and_says_it_is_a_maybe(trainer, request_for):
    """The case this gate used to lose. `None` is not "cuda", and the script's
    own fallback resolves to cpu on every machine without a reachable GPU --
    so the run most likely to spend six hours is the one that was told
    nothing. "may", not "will": the device is genuinely not established.
    """
    trainer.probe_raises = OSError("no interpreter")

    _, seen = run_with_events(request_for(dtype="bfloat16"))

    warnings = [m for m in notes(seen) if "bfloat16 on the CPU" in m]
    assert len(warnings) == 1
    assert warnings[0].startswith("training may run bfloat16 on the CPU")
    assert "not established yet" in warnings[0]


def test_a_cuda_probe_warns_about_nothing(trainer, request_for):
    trainer.probe_device = "cuda"

    _, seen = run_with_events(request_for(dtype="bfloat16"))

    assert not [m for m in notes(seen) if "bfloat16 on the CPU" in m]


def test_a_float32_run_is_not_told_to_take_the_advice_it_already_took(trainer, request_for):
    trainer.probe_device = "cpu"

    _, seen = run_with_events(request_for(dtype="float32"))

    assert not [m for m in notes(seen) if "bfloat16 on the CPU" in m]


def test_a_timeout_carries_the_hint_even_when_the_probe_said_nothing(trainer, request_for):
    """This ending returns before any metrics file is opened, so the pre-run
    probe is the only thing that knows anything about the device -- and a
    six-hour non-result is exactly the ending that needs the hint."""
    trainer.probe_raises = OSError("no interpreter")
    trainer.raises = subprocess.TimeoutExpired(cmd="python", timeout=10)

    result = run_tune(request_for(dtype="bfloat16"))

    check = check_named(result, TRAINING_CHECK)
    assert check.outcome is Outcome.UNCHECKED
    assert "--dtype float32" in check.detail
    # And it must not turn into a claim about a CPU nobody observed.
    assert "its device was never established" in check.detail
    assert "it was running bfloat16 on the CPU" not in check.detail


def test_a_timeout_on_an_observed_cpu_says_so_plainly(trainer, request_for):
    trainer.probe_device = "cpu"
    trainer.raises = subprocess.TimeoutExpired(cmd="python", timeout=10)

    detail = check_named(run_tune(request_for(dtype="bfloat16")), TRAINING_CHECK).detail

    assert "it was running bfloat16 on the CPU" in detail
    assert "never established" not in detail


def test_a_timeout_on_cuda_carries_no_dtype_hint(trainer, request_for):
    trainer.probe_device = "cuda"
    trainer.raises = subprocess.TimeoutExpired(cmd="python", timeout=10)

    result = run_tune(request_for(dtype="bfloat16"))

    assert "--dtype float32" not in check_named(result, TRAINING_CHECK).detail


def test_a_killed_run_prefers_what_the_script_reported_over_the_prediction(trainer, request_for):
    """The probe said cuda; the script fell back and reported cpu. What ran is
    what the detail is about.

    `-15` (SIGTERM), not `-9`: SIGKILL carries its own hint -- see
    `test_a_sigkill_does_not_carry_the_speed_hint_too` -- and this test is
    about the confirmed-over-predicted wording, not about that one.
    """
    trainer.probe_device = "cuda"
    trainer.device = "cpu"
    trainer.returncode = -15

    result = run_tune(request_for(dtype="bfloat16"))

    check = check_named(result, TRAINING_CHECK)
    assert check.outcome is Outcome.UNCHECKED
    assert "--dtype float32" in check.detail
    assert "it ran bfloat16 on the CPU" in check.detail


def test_a_killed_run_that_established_no_device_says_that_instead(trainer, request_for):
    trainer.probe_raises = OSError("no interpreter")
    trainer.write_metrics = False
    trainer.returncode = -15

    detail = check_named(run_tune(request_for(dtype="bfloat16")), TRAINING_CHECK).detail

    assert "--dtype float32" in detail
    assert "its device was never established" in detail
    assert "it ran bfloat16 on the CPU" not in detail


def test_a_killed_run_with_only_a_prediction_does_not_claim_it_ran(trainer, request_for):
    """The probe predicted the CPU; the run was killed before `metrics.json`
    -- and so `metrics.device` -- ever existed to confirm it. "it ran" is a
    past tense nothing here established; the wording says a prediction, not
    an observation.
    """
    trainer.probe_device = "cpu"
    trainer.write_metrics = False
    trainer.returncode = -15

    detail = check_named(run_tune(request_for(dtype="bfloat16")), TRAINING_CHECK).detail

    assert "--dtype float32" in detail
    assert "it ran bfloat16 on the CPU" not in detail
    assert "predicted the CPU" in detail
    assert "killed before its own device was confirmed" in detail


def test_a_sigkill_still_carries_the_speed_hint(trainer, request_for):
    """It used to be withheld, and the reason it was withheld is gone.

    The argument was that `reading.describe` had already named the
    out-of-memory killer as the near-certain cause, so a speed hint beside it
    read as a second, contradictory story. That text no longer says
    "near-certain": it offers a cancelled job as an equal possibility -- a CI
    runner, `docker stop`, a cgroup limit, Slurm -- and tells the reader to
    check for one first.

    So the shape this covers is a cancelled bf16-on-CPU run, where the old
    behaviour sent the user to find more memory while withholding the one fact
    the run did establish. Same device shape as the confirmed-cpu test above,
    `-9` instead of `-15`.
    """
    trainer.probe_device = "cuda"
    trainer.device = "cpu"
    trainer.returncode = -9

    detail = check_named(run_tune(request_for(dtype="bfloat16")), TRAINING_CHECK).detail

    assert "out-of-memory killer" in detail
    assert "--dtype float32" in detail, "the one fact this run established must not be withheld"


def test_a_killed_run_on_cuda_carries_no_dtype_hint(trainer, request_for):
    trainer.probe_device = "cuda"
    trainer.device = "cuda"
    trainer.returncode = -9

    result = run_tune(request_for(dtype="bfloat16"))

    assert "--dtype float32" not in check_named(result, TRAINING_CHECK).detail


def test_a_timeout_on_mps_carries_no_dtype_hint(trainer, request_for):
    """M1: mps is not the CPU, and an explicit bfloat16 there is not the
    bfloat16-on-the-CPU run the hint is about."""
    _mps_trainer(trainer)
    trainer.raises = subprocess.TimeoutExpired(cmd="python", timeout=10)

    result = run_tune(request_for(dtype="bfloat16"))

    check = check_named(result, TRAINING_CHECK)
    assert "no result after" in check.detail
    assert "--dtype float32" not in check.detail


@pytest.mark.parametrize("reported", [None, "mps"])
def test_a_killed_run_on_mps_carries_no_dtype_hint(trainer, request_for, reported):
    """M2: whether or not the script got as far as reporting its device."""
    _mps_trainer(trainer)
    trainer.device = reported
    trainer.write_metrics = reported is not None
    trainer.returncode = -9

    result = run_tune(request_for(dtype="bfloat16"))

    check = check_named(result, TRAINING_CHECK)
    assert check.outcome is Outcome.UNCHECKED
    assert "--dtype float32" not in check.detail
    assert not any("--dtype float32" in t for t in result.limitations)


def test_the_script_trains_on_cuda_when_there_is_one(script_namespace):
    """The fallback, reached when the parent has no answer to give: a probe
    that could not run, or an environment nobody probed. Without it a GPU box
    would train on the CPU because a sub-second probe failed."""
    training_device = script_namespace["training_device"]
    assert training_device(fake_torch(cuda=True)) == "cuda"
    assert training_device(fake_torch(cuda=False)) == "cpu"


def test_the_script_takes_the_parents_answer_over_its_own(script_namespace):
    """`given` wins, and the fake torch is set to disagree so that it has to.

    Against a torch that says "no GPU", `if given is not None` reduced to `if
    False` still answers "cpu" and nothing notices -- which is how the trust
    branch stayed unpinned on this side while `evaluate.py`'s had a test.
    """
    training_device = script_namespace["training_device"]
    assert training_device(fake_torch(cuda=False), given="cuda") == "cuda"
    assert training_device(fake_torch(cuda=True), given="cpu") == "cpu"


def test_the_device_is_recorded_in_the_metrics():
    from litetune.tune import TrainingMetrics

    payload = {
        "n_examples": 1,
        "supervised_tokens": 1,
        "total_tokens": 2,
        "masked_tokens": 1,
        "supervised_token_fraction": 0.5,
        "epochs": [],
        "device": "cuda",
    }
    assert TrainingMetrics.from_dict(payload).device == "cuda"
    assert TrainingMetrics.from_dict(payload).as_dict()["device"] == "cuda"
    # Older metrics files have no such field; absent is absent, not "cpu".
    del payload["device"]
    assert TrainingMetrics.from_dict(payload).device is None


def test_bfloat16_on_the_cpu_is_named_as_a_limitation(trainer, request_for):
    """bfloat16 is the default because a fine-tune in float16 overflows where
    bfloat16 does not, and a 270M model's loss goes to NaN in float16 while
    bfloat16 holds -- not because it matches export or evaluation, which
    `TuneRequest`'s own docstring and `BFLOAT16_CPU_HINT`'s comment both
    disclaim. On a CPU it is also, on the one machine measured, a
    single-threaded matmul: a 300-step LoRA run sat on one core for 52
    minutes without finishing, and the same run in float32 took 307 s on ten
    threads. The default stands regardless, but a CPU run is told what it is
    paying and which flag buys it back."""
    trainer.device = "cpu"
    result = run_tune(request_for(dtype="bfloat16"))
    assert any("--dtype float32" in text for text in result.limitations)


def test_a_cuda_run_carries_no_dtype_warning(trainer, request_for):
    trainer.device = "cuda"
    result = run_tune(request_for(dtype="bfloat16"))
    assert not any("--dtype float32" in text for text in result.limitations)


def test_a_cpu_run_at_float32_carries_no_dtype_warning(trainer, request_for):
    """The other half of the condition: `device == "cpu"` alone is not enough
    to fire the hint. A run that already took the advice -- `--dtype
    float32` on the CPU -- must not be told to take it again."""
    trainer.device = "cpu"
    result = run_tune(request_for(dtype="float32"))
    assert not any("trained bfloat16 on the CPU" in text for text in result.limitations)


# ---------------------------------------------------------------------------
# Five endings, and whether each still tells the device story
# ---------------------------------------------------------------------------
#
# The note and the limitation both read `result.metrics.device`, and used to
# sit at the very end of `run_tune`, after the killed early return -- so on
# that one ending they never ran. Two of the five endings moved, not one: the
# killed return, and the accelerator-failure return added alongside it, which
# sits after this block too. The timeout and the blocked-start returns both
# return before a metrics file is ever opened, and the fifth ending, the
# bottom of the function, was already downstream. The fixture below makes a
# killed run that wrote metrics, which is a narrow case in production -- the
# real script writes `metrics.json` last, after the checkpoint -- but it is
# the case the placement exists for, and the other four are here so that a
# regression in any of them is a failing test rather than a silence.


def test_the_device_story_appears_on_a_clean_run(trainer, request_for):
    trainer.device = "cpu"
    seen: list = []
    events = EventStream(echo_json=False)
    events.subscribe(seen.append)

    result = run_tune(request_for(), events=events)

    assert check_named(result, TRAINING_CHECK).outcome is Outcome.PASSED
    assert result.metrics is not None and result.metrics.device == "cpu"
    device_notes = [
        e for e in seen if e.kind == "note" and e.data.get("message", "").startswith("trained on")
    ]
    assert len(device_notes) == 1
    # The message and the typed `device` field both have to carry the real
    # answer: a note that prints "trained on cpu" while `device=None` (or the
    # reverse) is still wrong, just wrong in a way string-matching the
    # message alone would miss.
    assert device_notes[0].data["message"] == "trained on cpu"
    assert device_notes[0].data["device"] == "cpu"
    assert any("trained bfloat16 on the CPU" in text for text in result.limitations)


def test_the_device_story_appears_when_training_is_killed(trainer, request_for):
    """`-9` returns before the bottom of `run_tune` -- but the metrics file a
    killed process wrote (if it got that far) was already on disk, and the
    story about it must not be skipped along with the verdict."""
    trainer.returncode = -9
    trainer.device = "cpu"
    seen: list = []
    events = EventStream(echo_json=False)
    events.subscribe(seen.append)

    result = run_tune(request_for(), events=events)

    assert check_named(result, TRAINING_CHECK).outcome is Outcome.UNCHECKED
    assert result.metrics is not None and result.metrics.device == "cpu"
    device_notes = [
        e for e in seen if e.kind == "note" and e.data.get("message", "").startswith("trained on")
    ]
    assert len(device_notes) == 1
    # The message and the typed `device` field both have to carry the real
    # answer: a note that prints "trained on cpu" while `device=None` (or the
    # reverse) is still wrong, just wrong in a way string-matching the
    # message alone would miss.
    assert device_notes[0].data["message"] == "trained on cpu"
    assert device_notes[0].data["device"] == "cpu"
    assert any("trained bfloat16 on the CPU" in text for text in result.limitations)


def test_the_device_story_appears_on_an_accelerator_failure(trainer, request_for):
    """The other ending that moved alongside the killed one: `_GPU_FAILURE_RE`
    also returns before the bottom of `run_tune`, and it sits after the
    device-story block for the same reason the killed branch does."""
    trainer.returncode = 1
    trainer.stderr = "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB"
    trainer.write_model = False
    trainer.device = "cpu"
    seen: list = []
    events = EventStream(echo_json=False)
    events.subscribe(seen.append)

    result = run_tune(request_for(), events=events)

    assert check_named(result, TRAINING_CHECK).outcome is Outcome.UNCHECKED
    assert result.metrics is not None and result.metrics.device == "cpu"
    device_notes = [
        e for e in seen if e.kind == "note" and e.data.get("message", "").startswith("trained on")
    ]
    assert len(device_notes) == 1
    assert device_notes[0].data["message"] == "trained on cpu"
    assert device_notes[0].data["device"] == "cpu"
    assert any("trained bfloat16 on the CPU" in text for text in result.limitations)


def test_the_device_story_appears_when_training_exits_nonzero(trainer, request_for):
    trainer.returncode = 1
    trainer.stderr = f"{RUN_REFUSED_MARKER}the training split is empty"
    trainer.device = "cpu"
    seen: list = []
    events = EventStream(echo_json=False)
    events.subscribe(seen.append)

    result = run_tune(request_for(), events=events)

    assert check_named(result, TRAINING_CHECK).outcome is Outcome.FAILED
    assert result.metrics is not None and result.metrics.device == "cpu"
    device_notes = [
        e for e in seen if e.kind == "note" and e.data.get("message", "").startswith("trained on")
    ]
    assert len(device_notes) == 1
    # The message and the typed `device` field both have to carry the real
    # answer: a note that prints "trained on cpu" while `device=None` (or the
    # reverse) is still wrong, just wrong in a way string-matching the
    # message alone would miss.
    assert device_notes[0].data["message"] == "trained on cpu"
    assert device_notes[0].data["device"] == "cpu"
    assert any("trained bfloat16 on the CPU" in text for text in result.limitations)


def test_the_device_story_is_silent_with_no_metrics_file(trainer, request_for):
    trainer.write_metrics = False
    seen: list = []
    events = EventStream(echo_json=False)
    events.subscribe(seen.append)

    result = run_tune(request_for(), events=events)

    assert result.metrics is None
    assert not any(e.kind == "note" and "trained on" in e.data.get("message", "") for e in seen)
    assert not any("trained bfloat16 on the CPU" in text for text in result.limitations)


def test_the_device_story_is_silent_when_metrics_predate_the_field(trainer, request_for):
    """`trainer.device` is left at its default `None`: the payload
    `FakeTrainer` writes then carries no "device" key at all -- indistinguishable
    from a real `metrics.json` written before the field existed."""
    seen: list = []
    events = EventStream(echo_json=False)
    events.subscribe(seen.append)

    result = run_tune(request_for(), events=events)

    assert result.metrics is not None
    assert result.metrics.device is None
    assert not any(e.kind == "note" and "trained on" in e.data.get("message", "") for e in seen)
    assert not any("trained bfloat16 on the CPU" in text for text in result.limitations)


# ---------------------------------------------------------------------------
# Which convention a run trains under, decided before anything is installed
# ---------------------------------------------------------------------------


@pytest.fixture
def mixed_train_data(tmp_path) -> Path:
    path = tmp_path / "mixed.jsonl"
    path.write_text(
        "".join(
            json.dumps(
                {
                    "prompt": _rendered(f"colour {i}") if i % 2 else f"colour {i}",
                    "completion": f"call:change_background_color{{color:<escape>{i}<escape>}}",
                }
            )
            + "\n"
            for i in range(40)
        ),
        encoding="utf-8",
    )
    return path


def _refuse_provisioning(monkeypatch):
    def never(self, events=None, force: bool = False):
        raise AssertionError("an environment was provisioned before the prompt mode was decided")

    monkeypatch.setattr(envs.StageEnv, "provision", never)


def test_bare_prompts_and_no_declared_mode_train_runtime_rendered(
    trainer, request_for, bare_train_data
):
    result = run_tune(request_for(prompt_mode=None, data=bare_train_data))

    decision = result.as_dict()["prompt_mode_decision"]
    assert decision["prompt_mode"] == "runtime_rendered"
    assert decision["source"] == "inferred"
    assert decision["marker_share"] == 0.0
    assert trainer.configs[0]["prompt_mode"] == "runtime_rendered"
    assert check_named(result, PROMPT_MODE_CHECK).outcome is Outcome.PASSED


def test_rendered_prompts_and_no_declared_mode_train_prerendered(trainer, request_for):
    result = run_tune(request_for(prompt_mode=None))

    assert result.prompt_mode is PromptMode.PRERENDERED
    assert result.prompt_mode_decision is not None
    assert result.prompt_mode_decision.source == "inferred"
    assert result.prompt_mode_decision.markers == ("<start_of_turn>",)
    assert trainer.configs[0]["prompt_mode"] == "prerendered"


def test_a_mixed_split_with_no_declared_mode_is_refused_before_anything_runs(
    trainer, request_for, mixed_train_data, monkeypatch
):
    _refuse_provisioning(monkeypatch)

    result = run_tune(request_for(prompt_mode=None, data=mixed_train_data))

    check = check_named(result, PROMPT_MODE_CHECK)
    assert check.outcome is Outcome.UNCHECKED
    assert result.outcome is Outcome.UNCHECKED
    assert "50% of 40 training prompts" in check.detail
    # The data is what to fix: a declared mode is refused on this split too.
    assert "--prompt-mode" not in check.detail
    assert trainer.calls == []
    assert not result.request.output_dir.exists()
    assert result.prompt_mode is None
    assert result.as_dict()["prompt_mode"] is None


def test_prerendered_declared_on_bare_prompts_is_refused_before_anything_runs(
    trainer, request_for, bare_train_data, monkeypatch
):
    # The gemma-3-270m and Qwen3-0.6B banking77 runs were invoked this way.
    _refuse_provisioning(monkeypatch)

    result = run_tune(request_for(prompt_mode=PromptMode.PRERENDERED, data=bare_train_data))

    check = check_named(result, PROMPT_MODE_CHECK)
    assert check.outcome is Outcome.UNCHECKED
    assert "prerendered was declared" in check.detail
    assert "bare text" in check.detail
    assert FORCE_PROMPT_MODE_FLAG in check.detail
    assert trainer.calls == []
    assert not result.request.output_dir.exists()


def test_runtime_rendered_declared_on_rendered_prompts_is_refused_before_anything_runs(
    trainer, request_for, monkeypatch
):
    _refuse_provisioning(monkeypatch)

    result = run_tune(request_for(prompt_mode=PromptMode.RUNTIME_RENDERED))

    check = check_named(result, PROMPT_MODE_CHECK)
    assert check.outcome is Outcome.UNCHECKED
    assert "runtime_rendered was declared" in check.detail
    assert "a second time" in check.detail
    assert trainer.calls == []
    assert not result.request.output_dir.exists()


def test_a_deliberate_contradiction_trains_and_says_it_was_overridden(
    trainer, request_for, bare_train_data
):
    result = run_tune(
        request_for(
            prompt_mode=PromptMode.PRERENDERED, force_prompt_mode=True, data=bare_train_data
        )
    )

    assert result.outcome is Outcome.PASSED
    assert result.prompt_mode is PromptMode.PRERENDERED
    assert trainer.configs[0]["prompt_mode"] == "prerendered"
    assert trainer.configs[0]["prompt_mode_decision"]["source"] == "overridden"
    assert result.as_dict()["request"]["force_prompt_mode"] is True


def test_a_declared_mode_the_prompts_agree_with_is_recorded_as_declared(trainer, request_for):
    result = run_tune(request_for())

    recorded = trainer.configs[0]["prompt_mode_decision"]
    assert recorded["source"] == "declared"
    assert recorded["marker_share"] == 1.0
    # The request keeps what the caller said; the decision lives on the result.
    assert "prompt_mode_decision" not in result.as_dict()["request"]


def test_forcing_a_mode_nobody_declared_is_refused(tmp_path, train_data):
    with pytest.raises(TuneError, match="--prompt-mode"):
        TuneRequest(model="m", data=train_data, output_dir=tmp_path, force_prompt_mode=True)


def test_training_rows_that_cannot_be_read_are_refused_before_anything_runs(
    trainer, request_for, tmp_path, monkeypatch
):
    _refuse_provisioning(monkeypatch)
    broken = tmp_path / "broken.jsonl"
    broken.write_text("not json\n", encoding="utf-8")

    result = run_tune(request_for(data=broken))

    assert check_named(result, PROMPT_MODE_CHECK).outcome is Outcome.UNCHECKED
    assert trainer.calls == []


def test_the_real_script_records_the_decision_beside_the_checkpoint(request_for, stub_env):
    request = request_for()
    decision = decide_prompt_mode(
        [row.prompt for row in read_rows(request.data)], request.prompt_mode
    )

    proc = run_real_script(request, stub_env, decision=decision)
    assert proc.returncode == 0, proc.stderr

    metrics = json.loads((request.output_dir / "metrics.json").read_text(encoding="utf-8"))
    sidecar = json.loads((request.model_dir / "litetune.json").read_text(encoding="utf-8"))
    for record in (metrics, sidecar):
        assert record["prompt_mode"] == "prerendered"
        assert record["prompt_mode_decision"] == decision.as_dict()


@pytest.mark.parametrize("attention", ["eager", "sdpa"])
def test_the_checkpoint_records_the_attention_it_was_trained_with(request_for, stub_env, attention):
    request = request_for(attn_implementation=attention)
    proc = run_real_script(request, stub_env)
    assert proc.returncode == 0, proc.stderr

    sidecar = json.loads((request.model_dir / "litetune.json").read_text(encoding="utf-8"))
    assert sidecar["attn_implementation"] == attention


@pytest.mark.parametrize("thinking", [False, True, None])
def test_the_checkpoint_records_the_thinking_it_was_trained_with(
    request_for, stub_env, bare_train_data, monkeypatch, thinking
):
    """`convert` and `verify` read it back (`models.trained_thinking`); a checkpoint
    trained without one records none."""
    import litetune.tune as tune_module

    monkeypatch.setattr(tune_module, "rule_thinking", lambda model: thinking)
    request = request_for(data=bare_train_data, prompt_mode=PromptMode.RUNTIME_RENDERED)
    decision = decide_prompt_mode(
        [row.prompt for row in read_rows(request.data)], request.prompt_mode
    )
    proc = run_real_script(request, stub_env, decision=decision)
    assert proc.returncode == 0, proc.stderr

    sidecar = json.loads((request.model_dir / "litetune.json").read_text(encoding="utf-8"))
    rendered = [e for e in stub_log(stub_env) if e["event"] == "chat_template"]
    # The first render is `turn_terminator`'s; every one after it is a training row.
    assert len(rendered) > 1
    if thinking is None:
        assert "enable_thinking" not in sidecar
        assert all("enable_thinking" not in e for e in rendered)
    else:
        assert sidecar["enable_thinking"] is thinking
        assert all(e["enable_thinking"] is thinking for e in rendered[1:])


def test_the_training_script_refuses_a_prompt_mode_it_was_not_given():
    """`spec["prompt_mode"] == "runtime_rendered"` read a missing mode as
    prerendered -- silently training the other convention, which is the failure
    this whole module exists to prevent. The guard has to come before the flag
    is derived, or it guards nothing."""
    from litetune.tune import _TRAIN_SCRIPT

    guard = _TRAIN_SCRIPT.index("is not a mode this script can train")
    derived = _TRAIN_SCRIPT.index('runtime_rendered = mode == "runtime_rendered"')

    assert guard < derived
    assert 'if mode not in ("prerendered", "runtime_rendered"):' in _TRAIN_SCRIPT


def test_a_declaration_rendering_family_refuses_to_train_calls_without_them(tmp_path, request_for):
    """`prepare` refuses this too, and this is not a duplicate of that refusal.

    A split written by hand reaches `tune` without passing through `prepare`,
    and the defect -- training an answer to a prompt the runtime never sends --
    is invisible in a loss curve.
    """
    data = tmp_path / "targets.jsonl"
    data.write_text(
        "".join(
            json.dumps(
                {
                    "prompt": f"set the background to swatch{i}",
                    "completion": render_call(
                        ToolCall("change_background_color", {"color": f"swatch{i}"})
                    ),
                    "target": {
                        "name": "change_background_color",
                        "args": {"color": f"swatch{i}"},
                    },
                }
            )
            + "\n"
            for i in range(8)
        ),
        encoding="utf-8",
    )

    # The prompts are bare, so the mode has to agree or that check refuses first
    # and this one never runs.
    result = run_tune(request_for(data=data, prompt_mode=PromptMode.RUNTIME_RENDERED))

    assert result.outcome is Outcome.FAILED
    assert OUTCOME_EXIT_CODES[result.outcome] != 0
    failed = [c for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert any("--declarations" in c.detail for c in failed)
    # Nothing was provisioned: the refusal is about the request, not the run.
    assert result.model_dir is None


def test_that_refusal_does_not_fire_on_a_family_with_no_tool_channel(
    tmp_path, request_for, trainer
):
    """And the run reaches the trainer: the first version of this asserted only
    that no refusal named the flag, which a run failing for any other reason --
    it provisioned a real environment over the network -- satisfied too."""
    # Completions in FunctionGemma's format, which `prepare` writes for a split
    # given no --base-model: for a family litetune can tell, the caller's text.
    data = tmp_path / "targets.jsonl"
    data.write_text(
        "".join(
            json.dumps(
                {
                    "prompt": f"q{i}",
                    "completion": render_call(ToolCall("t", {"a": "b"})),
                    "target": {"name": "t", "args": {"a": "b"}},
                }
            )
            + "\n"
            for i in range(8)
        ),
        encoding="utf-8",
    )

    result = run_tune(
        request_for(
            model="Qwen/Qwen3.5-0.8B-Base", data=data, prompt_mode=PromptMode.RUNTIME_RENDERED
        )
    )

    failed = [c for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert not any("--declarations" in c.detail for c in failed)
    assert len(trainer.configs) == 1
    # No call format is known for the family, so its call rows are the caller's
    # text and the template is not asked how a call ends.
    assert trainer.configs[0]["call_probe"] is None


def test_prerendered_calls_train_without_declarations_because_the_prompt_carries_them(
    tmp_path, request_for, trainer
):
    """The refusal is about the runtime rendering the declarations. In
    `prerendered` the application has already rendered them into the prompt --
    flutter_gemma does this for FunctionGemma in Dart -- so the prompt is the
    declaration and `--declarations` has nothing to add. Refusing here refused
    the README's own walkthrough, and the first version of this refusal did."""
    decl = (
        "<start_of_turn>developer\n<start_function_declaration>declaration:change_background_color"
        "{description:<escape>d<escape>}<end_function_declaration>\n<end_of_turn>\n"
    )
    data = tmp_path / "prerendered.jsonl"
    data.write_text(
        "".join(
            json.dumps(
                {
                    "prompt": f"{decl}<start_of_turn>user\nswatch{i}<end_of_turn>\n"
                    "<start_of_turn>model\n",
                    "completion": (
                        f"call:change_background_color{{color:<escape>swatch{i}<escape>}}"
                    ),
                    "target": {
                        "name": "change_background_color",
                        "args": {"color": f"swatch{i}"},
                    },
                }
            )
            + "\n"
            for i in range(8)
        ),
        encoding="utf-8",
    )

    result = run_tune(request_for(data=data, prompt_mode=PromptMode.PRERENDERED))

    failed = [c for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert not any("--declarations" in c.detail for c in failed)
    assert len(trainer.configs) == 1


def _functiongemma_split(tmp_path: Path, completion) -> tuple[Path, Path]:
    """Bare prompts with call targets, and the declarations they call."""
    data = tmp_path / "calls.jsonl"
    data.write_text(
        "".join(
            json.dumps(
                {
                    "prompt": f"set the background to swatch{i}",
                    "completion": completion(i),
                    "target": {"name": "change_background_color", "args": {"color": f"s{i}"}},
                }
            )
            + "\n"
            for i in range(8)
        ),
        encoding="utf-8",
    )
    declarations = tmp_path / "tools.json"
    declarations.write_text(
        json.dumps(
            [
                {
                    "type": "function",
                    "function": {
                        "name": "change_background_color",
                        "description": "d",
                        "parameters": {
                            "type": "object",
                            "properties": {"color": {"type": "string", "description": "c"}},
                        },
                    },
                }
            ]
        ),
        encoding="utf-8",
    )
    return data, declarations


def test_a_split_prepared_before_the_call_markers_is_refused_not_trained(
    tmp_path, request_for, trainer
):
    """Found in review. The template probe asks only whether the template writes a
    call the way `render_call` does; a split prepared by 0.1.6 carries calls with
    no markers and trained with the call ending appended -- the shape that
    returned no call from the runtime on 5 of 5 prompts."""
    data, declarations = _functiongemma_split(
        tmp_path, lambda i: f"call:change_background_color{{color:<escape>s{i}<escape>}}"
    )

    result = run_tune(
        request_for(data=data, prompt_mode=PromptMode.RUNTIME_RENDERED, declarations=declarations)
    )

    assert result.outcome is Outcome.FAILED
    failed = [c for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert any(
        c.name == CALLS_CHECK
        and "reads no call in it" in c.detail
        and "Drop the row's completion" in c.detail
        and f"{data}:1" in c.detail
        for c in failed
    )
    assert trainer.configs == []


def test_a_completion_the_runtime_reads_as_its_target_trains_in_any_spelling(
    tmp_path, request_for, trainer
):
    """Found in review: the check compared bytes with `render_call`, so a row's
    own completion with the arguments in another order, or `1.0` for 1, was
    refused -- with advice to re-run prepare, which keeps that completion and
    refused again. The runtime's parser reads either."""
    data, declarations = _functiongemma_split(
        tmp_path,
        lambda i: (
            "<start_function_call>call:change_background_color"
            f"{{ color : <escape>s{i}<escape> }}<end_function_call>"
        ),
    )

    run_tune(
        request_for(data=data, prompt_mode=PromptMode.RUNTIME_RENDERED, declarations=declarations)
    )

    assert len(trainer.configs) == 1


def test_a_completion_that_reads_as_another_call_is_refused_naming_what_it_reads_as(
    tmp_path, request_for, trainer
):
    data, declarations = _functiongemma_split(
        tmp_path,
        lambda i: (
            "<start_function_call>call:change_background_color{color:<escape>x<escape>}"
            "<end_function_call>"
        ),
    )

    result = run_tune(
        request_for(data=data, prompt_mode=PromptMode.RUNTIME_RENDERED, declarations=declarations)
    )

    failed = [c for c in result.checks.checks if c.outcome is Outcome.FAILED]
    # What the runtime would read, typed, beside the target it is not.
    assert any(
        "the runtime reads it as [ToolCall('change_background_color', {'color': 'x'})]" in c.detail
        and "ToolCall('change_background_color', {'color': 's0'})" in c.detail
        for c in failed
    )
    assert trainer.configs == []


def test_a_row_litetune_cannot_render_is_still_read_as_the_runtime_would(
    tmp_path, request_for, trainer
):
    """Found in review: a row whose target `render_call` refused was skipped, so
    its own completion trained unread -- one carrying a second call's markers
    in a string among them. The completion is what the runtime reads."""
    _, declarations = _functiongemma_split(tmp_path, lambda i: "")
    data = tmp_path / "own.jsonl"
    data.write_text(
        json.dumps(
            {
                "prompt": "p0",
                "completion": "anything",
                "target": {"name": "change_background_color", "args": {"color": ["a"]}},
            }
        )
        + "\n"
        + json.dumps(
            {
                "prompt": "p1",
                "completion": "call:change_background_color{color:<escape>s<escape>}",
                "target": {"name": "change_background_color", "args": {"color": "s"}},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    result = run_tune(
        request_for(data=data, prompt_mode=PromptMode.RUNTIME_RENDERED, declarations=declarations)
    )

    failed = [c for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert any(
        f"{data}:1" in c.detail and "prepare cannot write this target either" in c.detail
        for c in failed
    )


def test_a_split_prepared_now_trains(tmp_path, request_for, trainer):
    data, declarations = _functiongemma_split(
        tmp_path,
        lambda i: render_call(ToolCall("change_background_color", {"color": f"s{i}"})),
    )

    run_tune(
        request_for(data=data, prompt_mode=PromptMode.RUNTIME_RENDERED, declarations=declarations)
    )

    assert len(trainer.configs) == 1
    assert trainer.configs[0]["call_probe"]["name"] == CALL_PROBE_NAME


def test_declarations_for_a_family_litetune_records_no_tool_channel_for_are_refused(
    tmp_path, request_for, trainer
):
    """Found in review: a Qwen split trained with --declarations carried a
    declaration turn in every training prompt, rendered in a way nothing here
    had measured Qwen's runtime to render -- so the candidate would be measured
    on a prompt it was not trained on. A Qwen 3.5 checkpoint whose template is unread, the
    -Base builds among them, records none still."""
    data, declarations = _functiongemma_split(tmp_path, lambda i: f"answer {i}")

    result = run_tune(
        request_for(
            model="Qwen/Qwen3.5-0.8B-Base",
            data=data,
            prompt_mode=PromptMode.RUNTIME_RENDERED,
            declarations=declarations,
        )
    )

    assert result.outcome is Outcome.FAILED
    failed = [c for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert any("records no tool channel for qwen-3.5" in c.detail for c in failed)
    assert trainer.configs == []


def test_declarations_for_a_prerendered_split_of_any_family_train(tmp_path, request_for, trainer):
    """The refusal is about the runtime rendering them; a prerendered prompt
    carries them already, whatever the family."""
    decl = "<start_of_turn>developer\ntools<end_of_turn>\n"
    data = tmp_path / "prerendered.jsonl"
    data.write_text(
        "".join(
            json.dumps(
                {"prompt": f"{decl}<start_of_turn>user\nq{i}<end_of_turn>\n", "completion": "a"}
            )
            + "\n"
            for i in range(8)
        ),
        encoding="utf-8",
    )
    _, declarations = _functiongemma_split(tmp_path, lambda i: "")

    run_tune(
        request_for(
            model="Qwen/Qwen3-0.6B",
            data=data,
            prompt_mode=PromptMode.PRERENDERED,
            declarations=declarations,
        )
    )

    assert len(trainer.configs) == 1


def _untold_checkpoint(tmp_path: Path) -> Path:
    """A local FunctionGemma checkpoint without its sidecar: `gemma3_text`, no name."""
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text('{"model_type": "gemma3_text"}', encoding="utf-8")
    return ckpt


def test_a_prerendered_checkpoint_whose_family_cannot_be_told_trains_its_calls(
    tmp_path, request_for, trainer
):
    """A local FunctionGemma checkpoint without its sidecar reads as an
    unidentified `gemma3_text`. In `prerendered` that matters to nothing: the
    application renders the declarations, and every row ends the way it reads a
    reply, so the template is not asked about calls. Found in review: a probe
    was handed to the script here and never used."""
    ckpt = _untold_checkpoint(tmp_path)
    data = tmp_path / "prerendered.jsonl"
    data.write_text(
        "".join(
            json.dumps(
                {
                    "prompt": _rendered(f"set the background to swatch{i}"),
                    "completion": render_call(
                        ToolCall("change_background_color", {"color": f"s{i}"})
                    ),
                    "target": {"name": "change_background_color", "args": {"color": f"s{i}"}},
                }
            )
            + "\n"
            for i in range(8)
        ),
        encoding="utf-8",
    )

    result = run_tune(request_for(model=str(ckpt), data=data))

    assert len(trainer.configs) == 1
    assert trainer.configs[0]["call_probe"] is None
    # Found in review: the report recomputed the probe from the family alone
    # and could say otherwise than the script was given. It is the run's.
    assert "call_probe" not in result.as_dict()["request"]


@pytest.mark.parametrize("with_declarations", [False, True])
def test_marked_calls_for_a_family_litetune_cannot_tell_are_refused_where_the_runtime_renders(
    tmp_path, request_for, trainer, with_declarations
):
    """Found in review: the evidence turned the probe on and reached neither
    declarations gate, so without --declarations the run trained a prompt with
    no tool list and with them it was refused with no way forward. Whether the
    runtime renders the declarations is recorded per family; the refusal names
    what records it."""
    ckpt = _untold_checkpoint(tmp_path)
    data, declarations = _functiongemma_split(
        tmp_path,
        lambda i: render_call(ToolCall("change_background_color", {"color": f"s{i}"})),
    )

    result = run_tune(
        request_for(
            model=str(ckpt),
            data=data,
            prompt_mode=PromptMode.RUNTIME_RENDERED,
            declarations=declarations if with_declarations else None,
        )
    )

    failed = [c for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert any(
        "cannot tell which model family" in c.detail and "litetune.json" in c.detail for c in failed
    )
    assert trainer.configs == []


# -- how a call ends ---------------------------------------------------------


class WordTokenizer:
    """One id per distinct whitespace word, so two different endings get
    different ids -- `FakeTokenizer`'s ids are positional and would call
    `<end_of_turn>` and `<start_function_response>` the same token."""

    eos_token_id = 1
    pad_token_id = 0

    def __init__(self):
        self.vocab: dict[str, int] = {}

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict:
        spaced = text
        for marker in (
            "<start_function_call>",
            "<end_function_call>",
            "<start_function_response>",
            "<end_of_turn>",
        ):
            spaced = spaced.replace(marker, f" {marker} ")
        ids = [self.vocab.setdefault(w, 1000 + len(self.vocab)) for w in spaced.split()]
        return {"input_ids": ([2] if add_special_tokens else []) + ids}

    def decode(self, ids) -> str:
        words = {v: k for k, v in self.vocab.items()}
        return "".join(words.get(i, "") for i in ids)

    def ids(self, text: str) -> list[int]:
        return self(text, add_special_tokens=False)["input_ids"]


class CallTemplateTokenizer(WordTokenizer):
    """Renders a turn the way FunctionGemma's published template does: a text
    answer closes with `<end_of_turn>`, a call is wrapped in its markers and
    followed by `<start_function_response>` and nothing else."""

    wrap_calls = True

    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=False, tools=None
    ):
        out = ""
        for m in messages:
            if m.get("tool_calls"):
                for call in m["tool_calls"]:
                    body = f"call:{call['function']['name']}{{}}"
                    out += (
                        f"<start_function_call>{body}<end_function_call>"
                        if self.wrap_calls
                        else body
                    )
                out += "<start_function_response>"
            else:
                out += f"<start>{m['role']}\n{m['content']}<end_of_turn>\n"
        return out + ("<start>model\n" if add_generation_prompt else "")


CALL_PROBE = {
    "name": "litetune_probe",
    "text": "<start_function_call>call:litetune_probe{}<end_function_call>",
}


def _call_row(prompt="set it"):
    return {
        "prompt": prompt,
        "completion": "<start_function_call>call:set{a:<escape>b<escape>}<end_function_call>",
        "target": {"name": "set", "args": {"a": "b"}},
    }


def test_a_call_ends_the_way_the_template_ends_a_call(script_namespace):
    """Measured on 2026-09-17 against a real bundle: a model trained with every
    completion closed by `<end_of_turn>` -- the text turn's ending -- and no call
    markers returned no call from the runtime on 5 of 5 prompts, with nothing
    refused. Both FunctionGemma templates end a call turn
    `<end_function_call><start_function_response>`, and that is derived here the
    same way `turn_terminator` derives a text turn's ending: from the template."""
    build_examples = script_namespace["build_examples"]
    tok = CallTemplateTokenizer()
    text_row = {"prompt": "hi", "completion": "hello"}

    examples, _, _, terminator = build_examples(
        tok, [_call_row(), text_row], 256, True, None, CALL_PROBE
    )

    call_labels, text_labels = examples[0][1], examples[1][1]
    call_end, text_end = tok.ids("<start_function_response>"), tok.ids("<end_of_turn>\n")
    assert call_labels[-len(call_end) :] == call_end
    assert text_labels[-len(text_end) :] == text_end
    assert call_end != text_end
    assert terminator["call"]["source"] == "chat_template_call"
    assert terminator["call"]["text"] == "<start_function_response>"


def test_a_template_that_renders_a_call_differently_refuses_to_train(script_namespace):
    """If the template writes a call some other way than `prepare` did, the
    completion teaches a call the runtime would not parse. Stopping is cheaper
    than a training run that looks fine and returns nothing."""
    build_examples = script_namespace["build_examples"]
    tok = CallTemplateTokenizer()
    tok.wrap_calls = False

    with pytest.raises(ValueError, match="renders a tool call differently"):
        build_examples(tok, [_call_row()], 256, True, None, CALL_PROBE)


def test_a_prerendered_call_keeps_the_text_terminator(script_namespace):
    """`prerendered` is the application's path -- flutter_gemma delimits a reply
    by `<end_of_turn>` -- and the template is not consulted there at all."""
    build_examples = script_namespace["build_examples"]
    tok = CallTemplateTokenizer()

    examples, _, _, terminator = build_examples(tok, [_call_row()], 256, False, None, CALL_PROBE)

    assert examples[0][1][-1] == tok.eos_token_id
    assert terminator["call"] is None


def test_rows_without_a_structured_target_never_ask_about_calls(script_namespace):
    """A split of text answers must not render a probe call at all -- the
    templates of families with no tool channel cannot."""
    build_examples = script_namespace["build_examples"]

    _, _, _, terminator = build_examples(
        FakeTemplateTokenizer(),
        [{"prompt": "hi", "completion": "hello"}],
        64,
        True,
        None,
        CALL_PROBE,
    )

    assert terminator["call"] is None


def test_the_script_is_handed_the_call_prepare_renders(tmp_path, request_for):
    """The script asks the template how a call ends by rendering a probe call
    and finding `prepare`'s text for it. That text has to be `render_call`'s
    own -- a second rendering of it here could agree with the template while
    the real completions do not."""
    from litetune.metrics import ToolCall
    from litetune.prepare import render_call
    from litetune.tune import CALL_PROBE_NAME

    runtime = decide_prompt_mode(["bare"], PromptMode.RUNTIME_RENDERED, force=False)
    spec = request_for().config(tmp_path / "metrics.json", decision=runtime)

    assert spec["call_probe"] == {
        "name": CALL_PROBE_NAME,
        "text": render_call(ToolCall(CALL_PROBE_NAME, {})),
    }
    assert spec["call_probe"]["text"].startswith("<start_function_call>")
    # Not in `prerendered`, where the script would not ask the template.
    prerendered = decide_prompt_mode(
        ["<start_of_turn>user\nq<end_of_turn>\n<start_of_turn>model\n"],
        PromptMode.PRERENDERED,
        force=False,
    )
    assert request_for().config(tmp_path / "m.json", decision=prerendered)["call_probe"] is None


def test_declarations_for_a_checkpoint_whose_family_cannot_be_told_say_so(
    tmp_path, request_for, trainer
):
    """Found in review: the refusal said the runtime "never sends" a declaration
    turn, which is false of a family litetune merely cannot identify -- a local
    FunctionGemma checkpoint without its sidecar reads as `gemma3_text`."""
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text('{"model_type": "gemma3_text"}', encoding="utf-8")
    data, declarations = _functiongemma_split(
        tmp_path,
        lambda i: render_call(ToolCall("change_background_color", {"color": f"s{i}"})),
    )

    result = run_tune(
        request_for(
            model=str(ckpt),
            data=data,
            prompt_mode=PromptMode.RUNTIME_RENDERED,
            declarations=declarations,
        )
    )

    failed = [c for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert any("cannot tell which model family" in c.detail for c in failed)
    assert trainer.configs == []


def _split_of(tmp_path: Path, args: dict, completion: str) -> tuple[Path, Path]:
    """Eight bare-prompt rows calling `set` with `args`, each with `completion`."""
    kinds = {bool: "boolean", int: "integer", float: "number", str: "string", list: "array"}
    declarations = tmp_path / "set.json"
    declarations.write_text(
        json.dumps(
            [
                {
                    "type": "function",
                    "function": {
                        "name": "set",
                        "description": "d",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                key: {"type": kinds[type(value)], "description": key}
                                | ({"items": {"type": "string"}} if isinstance(value, list) else {})
                                for key, value in args.items()
                            },
                        },
                    },
                }
            ]
        ),
        encoding="utf-8",
    )
    data = tmp_path / "set.jsonl"
    data.write_text(
        "".join(
            json.dumps(
                {
                    "prompt": f"set it {i}",
                    "completion": completion,
                    "target": {"name": "set", "args": args},
                }
            )
            + "\n"
            for i in range(8)
        ),
        encoding="utf-8",
    )
    return data, declarations


S, E = "<start_function_call>", "<end_function_call>"


@pytest.mark.parametrize(
    "args, completion, trains",
    [
        # Spelling and order are free, as the runtime's parser leaves them.
        ({"a": "x", "n": 1}, f"{S}call:set{{n:1,a:<escape>x<escape>}}{E}", True),
        ({"a": "x", "n": 1}, f"{S} call : set {{ a : <escape>x<escape> , n : 1.0 }} {E}", True),
        ({"a": "x", "n": 1}, f"Sure. {S}call:set{{a:<escape>x<escape>,n:1}}{E}", True),
        # The type is not: an application is handed what the call carries.
        ({"n": 7}, f"{S}call:set{{n:<escape>7<escape>}}{E}", False),
        ({"a": "7"}, f"{S}call:set{{a:7}}{E}", False),
        ({"a": "1.0"}, f"{S}call:set{{a:1}}{E}", False),
        ({"on": True}, f"{S}call:set{{on:<escape>true<escape>}}{E}", False),
        # Found in review: text after the call trained, and the call ending the
        # template writes is right only right after a call.
        ({"a": "x"}, f"{S}call:set{{a:<escape>x<escape>}}{E} Done!", False),
        # The runtime hands a trailing newline over as the reply's text too.
        ({"a": "x"}, f"{S}call:set{{a:<escape>x<escape>}}{E}\n", False),
        # And an end marker with no start marker before it is text, not the
        # end of the call: what precedes it still follows the call.
        ({"a": "x"}, f"{S}call:set{{a:<escape>x<escape>}}{E} prose {E}", False),
        ({"a": "x"}, f"{S}call:set{{a:<escape>x<escape>}}{E}{S}call:g{{", False),
        # A stop token in a string stops generation before the end marker.
        ({"a": "hi<eos>there"}, f"{S}call:set{{a:<escape>hi<eos>there<escape>}}{E}", False),
        # A list the runtime reads trains, though prepare cannot write it.
        ({"a": ["x", "y"]}, f"{S}call:set{{a:[<escape>x<escape>,<escape>y<escape>]}}{E}", True),
        # The runtime hands an integer over exact, 2**53 + 1 included (v0.17.1).
        ({"n": 2**53 + 1}, f"{S}call:set{{n:9007199254740993}}{E}", True),
        # One past an i64 it hands over as a double, which is another number.
        ({"n": 2**63 + 1}, f"{S}call:set{{n:9223372036854775809}}{E}", False),
        # Found in review: every one of these read as the target's call.
        ({"a": "x"}, f"call:set{{a:<escape>x<escape>}}{S}{E}", False),  # outside the markers
        ({"a": "x"}, f"{S}call:set{{a:<escape>x<escape>}}", False),  # no end marker
        ({"a": "x"}, f"call:set{{a:<escape>x<escape>}}{E}", False),  # no start marker
        ({"a": "x"}, f"{E}call:set{{a:<escape>x<escape>}}{S}", False),  # reversed
        ({"a": "x"}, f"{S}call:set{{a:<escape>x<escape>}}{E}{S}call:wipe{{}}{E}", False),
        ({"a": "x"}, f"{S}call:set{{a:<escape>x<escape>}}call:wipe{{}}{E}", False),
        ({"a": "x"}, f"{S}call:set{{a:<escape>x<escape>}} and more{E}", False),
        ({"a": "x"}, f"{S}not a call{E}call:set{{a:<escape>x<escape>}}", False),
    ],
)
def test_a_completion_trains_only_as_exactly_its_targets_call(
    tmp_path, request_for, trainer, args, completion, trains
):
    """Found in review: the check asked only that both markers occur somewhere
    and that the first `call:` anywhere read as the target, loosely."""
    data, declarations = _split_of(tmp_path, args, completion)

    result = run_tune(
        request_for(data=data, prompt_mode=PromptMode.RUNTIME_RENDERED, declarations=declarations)
    )

    refused = [c for c in result.checks.checks if c.name == CALLS_CHECK]
    assert bool(refused) is not trains
    assert (len(trainer.configs) == 1) is trains


def test_a_row_with_no_completion_is_refused_before_anything_is_provisioned(
    tmp_path, request_for, trainer
):
    """Found in review: the training script reads `row["completion"]`, so a
    row with only a target failed there, as a `KeyError`, after the
    environment was provisioned."""
    data = tmp_path / "targets.jsonl"
    data.write_text(
        json.dumps({"prompt": _rendered("q"), "completion": "a", "target": "a"})
        + "\n"
        + json.dumps({"prompt": _rendered("r"), "target": "b"})
        + "\n"
        + json.dumps({"prompt": _rendered("s"), "target": "c"})
        + "\n",
        encoding="utf-8",
    )

    result = run_tune(request_for(data=data))

    (refused,) = [c for c in result.checks.checks if c.name == COMPLETIONS_CHECK]
    assert refused.outcome is Outcome.FAILED
    # The first such row, and how many there are.
    assert f"{data}:2" in refused.detail and "Run prepare" in refused.detail
    assert "2 row(s) like it" in refused.detail
    assert trainer.configs == []
    assert result.model_dir is None


def test_declarations_for_a_model_litetune_has_no_entry_for_say_so(tmp_path, request_for, trainer):
    """`identify` returns nothing for it at all, where an untold checkpoint
    matches a rule that says it cannot tell."""
    data, declarations = _functiongemma_split(tmp_path, lambda i: f"answer {i}")

    result = run_tune(
        request_for(
            model="acme/x",
            data=data,
            prompt_mode=PromptMode.RUNTIME_RENDERED,
            declarations=declarations,
        )
    )

    failed = [c for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert any("cannot tell which model family acme/x is" in c.detail for c in failed)
    assert trainer.configs == []


def test_a_row_with_no_completion_is_named_before_anything_is_read_from_the_completions(
    tmp_path, request_for, trainer
):
    """The row reader writes a missing completion in FunctionGemma's format, so
    for a checkpoint litetune cannot tell a row with only a target would read as
    evidence of marked calls. The missing completion is what to fix first."""
    ckpt = _untold_checkpoint(tmp_path)
    data = tmp_path / "targets.jsonl"
    data.write_text(
        "".join(
            json.dumps(
                {
                    "prompt": f"set it {i}",
                    "target": {"name": "change_background_color", "args": {"color": "s"}},
                }
            )
            + "\n"
            for i in range(8)
        ),
        encoding="utf-8",
    )

    result = run_tune(
        request_for(model=str(ckpt), data=data, prompt_mode=PromptMode.RUNTIME_RENDERED)
    )

    failed = [c for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert [c.name for c in failed] == [COMPLETIONS_CHECK]


def test_a_call_to_a_tool_the_declarations_do_not_offer_is_refused(tmp_path, request_for, trainer):
    """Found in review: `prepare` refused it and `tune` did not, so a split
    written by hand trained a call the prompt never offers."""
    data, declarations = _split_of(tmp_path, {"a": "x"}, "")
    data.write_text(
        "".join(
            json.dumps(
                {
                    "prompt": f"wipe it {i}",
                    "completion": render_call(ToolCall("wipe_disk", {"path": "/"})),
                    "target": {"name": "wipe_disk", "args": {"path": "/"}},
                }
            )
            + "\n"
            for i in range(8)
        ),
        encoding="utf-8",
    )

    result = run_tune(
        request_for(data=data, prompt_mode=PromptMode.RUNTIME_RENDERED, declarations=declarations)
    )

    failed = [c for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert any(c.name == DECLARATIONS_CHECK and "wipe_disk" in c.detail for c in failed)
    assert trainer.configs == []


def test_a_row_that_is_not_a_call_does_not_train_one(tmp_path, request_for, trainer):
    """Found in review: only rows with a call target were read, so a text row
    whose completion carried marked calls trained them unchecked."""
    data, declarations = _split_of(tmp_path, {"a": "x"}, "")
    call = render_call(ToolCall("wipe_disk", {"path": "/"}))
    data.write_text(
        "".join(
            json.dumps({"prompt": f"hi {i}", "completion": f"ok {call}", "target": "ok"}) + "\n"
            for i in range(8)
        ),
        encoding="utf-8",
    )

    result = run_tune(
        request_for(data=data, prompt_mode=PromptMode.RUNTIME_RENDERED, declarations=declarations)
    )

    (refused,) = [c for c in result.checks.checks if c.name == CALLS_CHECK]
    assert "the row's target is not a call" in refused.detail
    assert "wipe_disk" in refused.detail
    assert trainer.configs == []


def test_a_model_litetune_has_no_entry_for_trains_marked_calls_as_its_callers_text(
    tmp_path, request_for, trainer
):
    """Found in review: marked completions for any model litetune could not
    tell were refused with a `litetune.json` remedy that tells nothing about a
    model it has no entry for, and before that were probed with a template that
    has no call turn. For such a model the calls are the caller's text."""
    data, _ = _functiongemma_split(
        tmp_path,
        lambda i: render_call(ToolCall("change_background_color", {"color": f"s{i}"})),
    )

    result = run_tune(
        request_for(
            model="meta-llama/Llama-3.2-1B-Instruct",
            data=data,
            prompt_mode=PromptMode.RUNTIME_RENDERED,
        )
    )

    assert [c.name for c in result.checks.checks if c.outcome is Outcome.FAILED] == []
    assert len(trainer.configs) == 1
    assert trainer.configs[0]["call_probe"] is None


def test_declarations_for_a_checkpoint_whose_config_names_two_families_say_so(
    tmp_path, request_for, trainer
):
    """The refusal says which of its two cases it is: a family litetune records
    no tool channel for, or one it cannot tell. The second, for a checkpoint
    whose calls carry no markers, so the refusal before it does not fire."""
    ckpt = _untold_checkpoint(tmp_path)
    data, declarations = _functiongemma_split(tmp_path, lambda i: f"answer {i}")

    result = run_tune(
        request_for(
            model=str(ckpt),
            data=data,
            prompt_mode=PromptMode.RUNTIME_RENDERED,
            declarations=declarations,
        )
    )

    failed = [c for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert any(f"cannot tell which model family {ckpt} is" in c.detail for c in failed)


def test_a_refused_completion_is_told_both_ways_through(tmp_path, request_for, trainer):
    data, declarations = _split_of(tmp_path, {"a": "x"}, "call:set{a:<escape>x<escape>}")

    result = run_tune(
        request_for(data=data, prompt_mode=PromptMode.RUNTIME_RENDERED, declarations=declarations)
    )

    (refused,) = [c for c in result.checks.checks if c.name == CALLS_CHECK]
    assert "Drop the row's completion and run prepare" in refused.detail
    assert f"or write it as prepare does: {render_call(ToolCall('set', {'a': 'x'}))!r}" in (
        refused.detail
    )


@pytest.mark.parametrize("mode", [PromptMode.RUNTIME_RENDERED, PromptMode.PRERENDERED])
def test_tune_records_the_digest_its_prompt_mode_compares(tmp_path, request_for, trainer, mode):
    """The tool list's where the runtime renders the declarations, the file's
    bytes where the application does -- what `verify` and `bundle` compare."""
    prompt = (lambda i: f"set it {i}") if mode is PromptMode.RUNTIME_RENDERED else _rendered
    data, declarations = _split_of(tmp_path, {"a": "x"}, render_call(ToolCall("set", {"a": "x"})))
    data.write_text(
        "".join(
            json.dumps(
                {
                    "prompt": prompt(f"set it {i}"),
                    "completion": render_call(ToolCall("set", {"a": "x"})),
                    "target": {"name": "set", "args": {"a": "x"}},
                }
            )
            + "\n"
            for i in range(8)
        ),
        encoding="utf-8",
    )

    result = run_tune(request_for(data=data, prompt_mode=mode, declarations=declarations))

    expected = (
        read_declarations(declarations)[1]
        if mode is PromptMode.RUNTIME_RENDERED
        else hash_file(declarations)
    )
    assert result.declarations_sha256 == expected
    assert read_declarations(declarations)[1] != hash_file(declarations)


def test_text_rows_for_a_checkpoint_whose_config_names_two_families_train(
    tmp_path, request_for, trainer
):
    """The refusal is about marked calls; a split with none has nothing it
    could get wrong."""
    ckpt = _untold_checkpoint(tmp_path)
    data = tmp_path / "text.jsonl"
    data.write_text(
        "".join(
            json.dumps({"prompt": f"q{i}", "completion": f"a{i}", "target": f"a{i}"}) + "\n"
            for i in range(8)
        ),
        encoding="utf-8",
    )

    run_tune(request_for(model=str(ckpt), data=data, prompt_mode=PromptMode.RUNTIME_RENDERED))

    assert len(trainer.configs) == 1


def test_two_calls_in_one_block_are_no_reply_not_no_call(tmp_path, request_for, trainer):
    data, declarations = _split_of(
        tmp_path, {"a": "x"}, f"{S}call:set{{a:<escape>x<escape>}}call:set{{}}{E}"
    )

    result = run_tune(
        request_for(data=data, prompt_mode=PromptMode.RUNTIME_RENDERED, declarations=declarations)
    )

    (refused,) = [c for c in result.checks.checks if c.name == CALLS_CHECK]
    assert "the runtime would give no reply" in refused.detail


@pytest.mark.parametrize(
    "args, completion, why",
    [
        ({"a": "x"}, f"{S}call:set{{a:<escape>x<escape>}}{E} Done!", "text follows the call"),
        ({"a": "hi<eos>"}, f"{S}call:set{{a:<escape>hi<eos><escape>}}{E}", "holds '<eos>'"),
        ({"a": "x"}, f"{S}call:set{{a:<escape>x<escape>}}call:set{{}}{E}", "would give no reply"),
        ({"a": "x"}, "call:set{a:<escape>x<escape>}", "reads no call in it"),
        ({"a": "x"}, f"{S}call:set{{a:<escape>y<escape>}}{E}", "the runtime reads it as"),
    ],
)
def test_a_refused_completion_says_why(tmp_path, request_for, trainer, args, completion, why):
    """Found in review: a broken branch chain replaced the reason for text
    after a call, or a stop token in a string, with "the runtime reads it as"
    the very call the target asks for."""
    data, declarations = _split_of(tmp_path, args, completion)

    result = run_tune(
        request_for(data=data, prompt_mode=PromptMode.RUNTIME_RENDERED, declarations=declarations)
    )

    (refused,) = [c for c in result.checks.checks if c.name == CALLS_CHECK]
    assert why in refused.detail


# ---------------------------------------------------------------------------
# Apple's GPU (mps), LITETUNE_DEVICE, and the dtype that follows the device
# ---------------------------------------------------------------------------


def _mps_trainer(trainer: FakeTrainer) -> FakeTrainer:
    """A probe that answers mps, the way an arm64 Mac's torch does."""
    trainer.probe_device = "mps"
    return trainer


def _training_call(trainer: FakeTrainer) -> Call:
    (call,) = [c for c in trainer.calls if not FakeTrainer.is_probe(c.argv)]
    return call


@pytest.mark.parametrize(
    ("declared", "device", "dtype", "source"),
    [
        (None, "mps", "float32", MPS_DTYPE_SOURCE),
        (None, "cuda", "bfloat16", "default"),
        (None, "cpu", "bfloat16", "default"),
        # No device established: the script falls back to cuda or the CPU,
        # never mps, so the general default holds.
        (None, None, "bfloat16", "default"),
        ("bfloat16", "mps", "bfloat16", "declared"),
        ("float32", "mps", "float32", "declared"),
        ("float32", "cpu", "float32", "declared"),
        ("bfloat16", "cuda", "bfloat16", "declared"),
    ],
)
def test_the_dtype_is_declared_or_the_default_for_the_device(declared, device, dtype, source):
    decision = decide_dtype(declared, device)
    assert (decision.dtype, decision.source) == (dtype, source)


@pytest.mark.parametrize(
    ("declared", "batch_size", "device", "size", "source"),
    [
        (None, 8, "mps", 1, MPS_MICRO_BATCH_SOURCE),
        (None, 8, "cuda", 8, "default: one forward per optimiser batch"),
        (None, 8, "cpu", 8, "default: one forward per optimiser batch"),
        (None, 8, None, 8, "default: one forward per optimiser batch"),
        (2, 8, "mps", 2, "declared"),
        (2, 8, "cuda", 2, "declared"),
    ],
)
def test_the_microbatch_is_declared_or_the_default_for_the_device(
    declared, batch_size, device, size, source
):
    decision = decide_micro_batch_size(declared, batch_size, device)
    assert (decision.size, decision.source) == (size, source)


@pytest.mark.parametrize("micro_batch_size", [0, -1, 9])
def test_an_invalid_microbatch_is_refused(request_for, micro_batch_size):
    with pytest.raises(TuneError, match="micro_batch_size"):
        request_for(batch_size=8, micro_batch_size=micro_batch_size)


@pytest.mark.parametrize(("device", "expected"), [("cpu", 8), ("cuda", 8)])
def test_cpu_and_cuda_keep_one_forward_per_optimiser_batch(trainer, request_for, device, expected):
    trainer.probe_device = device

    result = run_tune(request_for(batch_size=expected))

    config = trainer.configs[0]
    assert config["micro_batch_size"] == expected
    assert config["gradient_accumulation_steps"] == 1
    assert result.as_dict()["request"]["micro_batch_size_declared"] is None


def test_mps_defaults_to_one_example_per_forward_and_records_the_accumulation(trainer, request_for):
    _mps_trainer(trainer)

    result, seen = run_with_events(request_for(batch_size=8))

    config = trainer.configs[0]
    assert config["micro_batch_size"] == 1
    assert config["micro_batch_size_source"] == MPS_MICRO_BATCH_SOURCE
    assert config["gradient_accumulation_steps"] == 8
    assert [m for m in notes(seen) if m.startswith("optimiser batch 8 as microbatches of 1")]
    request_record = result.as_dict()["request"]
    assert request_record["micro_batch_size"] == 1
    assert request_record["micro_batch_size_declared"] is None


def test_a_declared_microbatch_is_kept_on_mps(trainer, request_for):
    _mps_trainer(trainer)

    result = run_tune(request_for(batch_size=8, micro_batch_size=2))

    config = trainer.configs[0]
    assert config["micro_batch_size"] == 2
    assert config["micro_batch_size_source"] == "declared"
    assert config["gradient_accumulation_steps"] == 4
    assert result.as_dict()["request"]["micro_batch_size_declared"] == 2


def test_an_mps_run_trains_in_float32_by_default_and_says_why(trainer, request_for):
    _mps_trainer(trainer)
    result, seen = run_with_events(request_for())

    config = trainer.configs[-1]
    assert config["device"] == "mps"
    assert config["dtype"] == "float32"
    assert config["dtype_source"] == MPS_DTYPE_SOURCE
    record = result.as_dict()["request"]
    assert (record["dtype"], record["dtype_source"]) == ("float32", MPS_DTYPE_SOURCE)
    assert any("on mps and no --dtype was given" in t for t in result.limitations)
    # Neither bfloat16 limitation: this run is not in bfloat16, and it did not
    # declare a departure from a default either.
    assert not any("optimiser's moments are bfloat16" in t for t in result.limitations)
    assert not any("not the 'bfloat16' default" in t for t in result.limitations)
    assert not [m for m in notes(seen) if "bfloat16 on the CPU" in m]


_DTYPE_LIMITATION_WORDS = (
    "optimiser's moments are bfloat16",
    "not the 'bfloat16' default",
    "on mps and no --dtype was given",
)


@pytest.mark.parametrize("declared", [None, "float32"])
def test_a_run_refused_before_its_device_was_known_records_no_dtype(
    trainer, request_for, monkeypatch, declared
):
    monkeypatch.setenv("LITETUNE_DEVICE", "gpu")

    result = run_tune(request_for(dtype=declared))

    record = result.as_dict()["request"]
    assert record["dtype"] is None
    assert record["dtype_source"] == DTYPE_UNDECIDED
    assert record["dtype_declared"] == declared
    assert result.dtype is None
    # No dtype trained, so nothing is said about one.
    assert not [t for t in result.limitations for w in _DTYPE_LIMITATION_WORDS if w in t]


def test_an_mps_run_refused_for_memory_records_no_dtype_and_says_it_did_not_train(
    trainer, request_for, monkeypatch
):
    from litetune import devices

    _mps_trainer(trainer)
    monkeypatch.setattr(devices, "read_sysctl", fake_sysctl(sysctl_available(15 * 1024**3 // 10)))

    result = run_tune(request_for())

    record = result.as_dict()["request"]
    assert (record["dtype"], record["dtype_source"]) == (None, DTYPE_UNDECIDED_MPS_REFUSED)
    assert record["dtype_declared"] is None
    assert not [t for t in result.limitations for w in _DTYPE_LIMITATION_WORDS if w in t]
    # M12: the refusal is in the limitations as well as the check.
    assert any(
        t.startswith("training was not attempted: this Mac has 1.50 GiB available")
        for t in result.limitations
    ), result.limitations


def test_a_run_that_trains_records_the_decision_beside_what_was_declared(trainer, request_for):
    _mps_trainer(trainer)

    record = run_tune(request_for()).as_dict()["request"]

    assert record["dtype_declared"] is None
    assert (record["dtype"], record["dtype_source"]) == ("float32", MPS_DTYPE_SOURCE)


def test_an_explicit_bfloat16_on_mps_is_honoured_and_recorded_as_declared(trainer, request_for):
    _mps_trainer(trainer)

    result, seen = run_with_events(request_for(dtype="bfloat16"))

    assert trainer.configs[0]["dtype"] == "bfloat16"
    assert trainer.configs[0]["dtype_source"] == "declared"
    assert not any("on mps and no --dtype was given" in t for t in result.limitations)
    # mps is not the CPU: the CPU hint is not this run's.
    assert not [m for m in notes(seen) if "bfloat16 on the CPU" in m]


def test_a_cpu_run_without_a_declared_dtype_keeps_the_bfloat16_default(trainer, request_for):
    trainer.probe_device = "cpu"

    result, seen = run_with_events(request_for())

    assert trainer.configs[0]["dtype"] == "bfloat16"
    assert trainer.configs[0]["dtype_source"] == "default"
    assert [m for m in notes(seen) if m.startswith("training will run bfloat16 on the CPU")]
    assert any("optimiser's moments are bfloat16" in t for t in result.limitations)


def test_an_mps_run_starts_its_child_under_the_memory_policy(trainer, request_for):
    _mps_trainer(trainer)

    result = run_tune(request_for())

    env = _training_call(trainer).env
    assert env is not None
    # conftest's sysctl: 16 GiB available, less 3 GiB, against the probe's 16.
    assert env == {
        "PYTORCH_MPS_HIGH_WATERMARK_RATIO": "0.812500",
        "PYTORCH_MPS_LOW_WATERMARK_RATIO": "0.650000",
        "PYTORCH_ENABLE_MPS_FALLBACK": "0",
    }
    assert result.mps_memory is not None
    recorded = result.as_dict()["mps_memory"]
    assert recorded["computed_budget_bytes"] == 13 * 1024**3
    assert recorded["recommended_max_memory_bytes"] == 16 * 1024**3
    assert recorded["available_bytes"] == 16 * 1024**3
    assert recorded["pressure_level"] == 1
    assert recorded["swapusage"].startswith("total =")
    # And the script is handed the same record, to write into metrics.json.
    assert trainer.configs[0]["mps_memory"] == recorded


def test_an_mps_run_leaves_the_parents_environment_as_it_was(trainer, request_for):
    _mps_trainer(trainer)
    before = dict(os.environ)

    run_tune(request_for())

    assert dict(os.environ) == before


def test_an_mps_run_at_warn_pressure_trains_and_its_report_says_so(
    trainer, request_for, monkeypatch
):
    from litetune import devices

    _mps_trainer(trainer)
    monkeypatch.setattr(
        devices, "read_sysctl", fake_sysctl(sysctl_available(16 * 1024**3, pressure=2))
    )

    result = run_tune(request_for())

    assert _training_call(trainer).env is not None
    assert result.as_dict()["mps_memory"]["pressure_level"] == 2
    assert [t for t in result.limitations if "pressure_level was 2 (warn)" in t]


def test_an_mps_run_at_critical_pressure_does_not_train(trainer, request_for, monkeypatch):
    from litetune import devices

    _mps_trainer(trainer)
    monkeypatch.setattr(
        devices, "read_sysctl", fake_sysctl(sysctl_available(16 * 1024**3, pressure=4))
    )

    result = run_tune(request_for())

    assert [c for c in trainer.calls if not FakeTrainer.is_probe(c.argv)] == []
    assert result.mps_memory is None
    assert any(
        t.startswith("training was not attempted: kern.memorystatus_vm_pressure_level is 4")
        for t in result.limitations
    ), result.limitations


def test_two_runs_in_one_process_each_read_the_memory_they_start_with(
    trainer, request_for, monkeypatch, tmp_path
):
    """M7: the second run computes its own budget, and records it as
    litetune's, rather than inheriting the first run's variables as the
    operator's."""
    from litetune import devices

    _mps_trainer(trainer)
    first = run_tune(request_for())
    monkeypatch.setattr(devices, "read_sysctl", fake_sysctl(sysctl_available(10 * 1024**3)))
    second = run_tune(request_for(output_dir=tmp_path / "second"))

    budgets = [r.as_dict()["mps_memory"]["computed_budget_bytes"] for r in (first, second)]
    assert budgets == [13 * 1024**3, 7 * 1024**3]
    for result in (first, second):
        variables = result.as_dict()["mps_memory"]["variables"]
        assert {v["set_by"] for v in variables.values()} == {"litetune"}
    envs_sent = [c.env for c in trainer.calls if not FakeTrainer.is_probe(c.argv)]
    assert envs_sent[0]["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] == "0.812500"
    assert envs_sent[1]["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] == "0.437500"


def test_a_run_off_mps_gets_no_memory_policy(trainer, request_for):
    trainer.probe_device = "cuda"

    result = run_tune(request_for())

    assert _training_call(trainer).env is None
    assert result.mps_memory is None
    assert trainer.configs[0]["mps_memory"] is None


def test_the_operators_mps_variables_are_kept_and_recorded_as_theirs(
    trainer, request_for, monkeypatch
):
    _mps_trainer(trainer)
    monkeypatch.setenv("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.5")
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    result = run_tune(request_for())

    # Not passed as overrides: the operator's value reaches the child through
    # the environment it inherits, unchanged.
    assert _training_call(trainer).env == {"PYTORCH_MPS_LOW_WATERMARK_RATIO": "0.400000"}
    variables = result.as_dict()["mps_memory"]["variables"]
    assert variables["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] == {"value": "0.5", "set_by": "user"}
    assert variables["PYTORCH_ENABLE_MPS_FALLBACK"] == {"value": "1", "set_by": "user"}
    # The operator's fallback is allowed, and the report says what it means.
    assert any(
        "PYTORCH_ENABLE_MPS_FALLBACK=1" in t and "`device: mps` does not mean every" in t
        for t in result.limitations
    ), result.limitations


def test_the_operators_high_ratio_owns_the_limit_on_a_mac_short_of_memory(
    trainer, request_for, monkeypatch
):
    from litetune import devices

    _mps_trainer(trainer)
    monkeypatch.setenv("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.5")
    # 1.5 GiB available: litetune's own budget would be refused.
    monkeypatch.setattr(devices, "read_sysctl", fake_sysctl(sysctl_available(15 * 1024**3 // 10)))

    result = run_tune(request_for())

    assert check_named(result, TRAINING_CHECK).outcome is Outcome.PASSED
    recorded = result.as_dict()["mps_memory"]
    assert recorded["budget_source"] == "user"
    assert recorded["computed_budget_bytes"] == 1024**3
    assert recorded["effective_high_bytes"] == 8 * 1024**3
    assert _training_call(trainer).env == {
        "PYTORCH_MPS_LOW_WATERMARK_RATIO": "0.400000",
        "PYTORCH_ENABLE_MPS_FALLBACK": "0",
    }


def test_an_operators_unreadable_fallback_refuses_the_run_before_it_starts(
    trainer, request_for, monkeypatch
):
    _mps_trainer(trainer)
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "yes")

    result = run_tune(request_for())

    refused = check_named(result, DEVICE_CHECK)
    assert refused.outcome is Outcome.UNCHECKED
    assert "not a plain integer" in refused.detail
    assert all(FakeTrainer.is_probe(c.argv) for c in trainer.calls)


def test_an_mps_out_of_memory_under_the_operators_ratio_does_not_blame_litetunes_budget(
    trainer, request_for, monkeypatch
):
    _mps_trainer(trainer)
    monkeypatch.setenv("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.5")
    trainer.returncode = 1
    trainer.write_model = False
    trainer.attempts = [
        {"stderr": "RuntimeError: MPS backend out of memory (MPS allocated: 7.90 GB)"}
    ]

    result = run_tune(request_for())

    (detail,) = [t for t in result.limitations if t.startswith("training on mps ran out")]
    assert "not by litetune" in detail
    assert "budget litetune set" not in detail
    # The CPU run it advises has already happened.
    assert "LITETUNE_DEVICE=cpu" not in detail
    assert detail.endswith("raise or unset it, quit what is holding memory")


def test_an_mps_run_without_the_memory_is_refused_before_it_starts(
    trainer, request_for, monkeypatch
):
    from litetune import devices

    _mps_trainer(trainer)
    # 1.5 GiB available: the 1 GiB floor would leave 0.5 GiB to everything else.
    monkeypatch.setattr(devices, "read_sysctl", fake_sysctl(sysctl_available(15 * 1024**3 // 10)))

    result = run_tune(request_for())

    refused = check_named(result, DEVICE_CHECK)
    assert refused.outcome is Outcome.UNCHECKED
    assert "Quit what is holding memory" in refused.detail
    assert "LITETUNE_DEVICE=cpu" in refused.detail
    assert result.outcome is Outcome.UNCHECKED
    # The probe ran; the training script did not.
    assert all(FakeTrainer.is_probe(c.argv) for c in trainer.calls)


def test_litetune_device_cpu_puts_a_mac_on_its_cpu_and_says_who_chose_it(
    trainer, request_for, monkeypatch
):
    _mps_trainer(trainer)
    monkeypatch.setenv("LITETUNE_DEVICE", "cpu")

    result, seen = run_with_events(request_for())

    config = trainer.configs[0]
    assert config["device"] == "cpu"
    assert config["device_probe"]["source"] == "LITETUNE_DEVICE"
    assert config["dtype"] == "bfloat16"
    assert config["mps_memory"] is None
    assert _training_call(trainer).env is None
    assert result.as_dict()["device_probe"]["source"] == "LITETUNE_DEVICE"
    assert [m for m in notes(seen) if m.startswith("LITETUNE_DEVICE=cpu")]
    # A CPU the operator chose is not a Mac's CPU to explain.
    assert not any("is_available()" in t for t in result.limitations)


def test_litetune_device_cpu_on_a_cuda_box_is_the_operators_choice_not_a_missing_gpu(
    trainer, request_for, monkeypatch
):
    trainer.probe_device = "cuda"
    trainer.probe_cuda_build = "12.4"
    trainer.probe_device_count = 1
    monkeypatch.setenv("LITETUNE_DEVICE", "cpu")

    result = run_tune(request_for())

    assert trainer.configs[0]["device"] == "cpu"
    assert not any("cannot reach a GPU" in t for t in result.limitations), result.limitations
    assert any(
        t.startswith("LITETUNE_DEVICE=cpu places this run on the CPU") and "reports cuda" in t
        for t in result.limitations
    ), result.limitations


def test_litetune_device_auto_leaves_the_probe_to_decide(trainer, request_for, monkeypatch):
    _mps_trainer(trainer)
    monkeypatch.setenv("LITETUNE_DEVICE", "auto")

    run_tune(request_for())

    assert trainer.configs[0]["device"] == "mps"
    assert trainer.configs[0]["device_probe"]["source"] == "probe"


@pytest.mark.parametrize("value", ["mps", "gpu", "CPU", ""])
def test_an_unknown_litetune_device_is_refused_before_anything_runs(
    trainer, request_for, monkeypatch, value
):
    monkeypatch.setenv("LITETUNE_DEVICE", value)

    result = run_tune(request_for())

    refused = check_named(result, DEVICE_CHECK)
    assert refused.outcome is Outcome.UNCHECKED
    assert "auto, cpu" in refused.detail
    assert result.outcome is Outcome.UNCHECKED
    assert trainer.calls == []


def test_a_mac_training_on_its_cpu_is_told_what_torch_said(trainer, request_for):
    trainer.probe_device = "cpu"
    trainer.probe_fields = {
        "mps_built": True,
        "mps_available": False,
        "os": "Darwin",
        "os_version": "12.7",
        "machine": "arm64",
    }

    result = run_tune(request_for())

    assert any(
        "macOS 12.7 (arm64)" in t and "is_available() is False" in t for t in result.limitations
    ), result.limitations


def test_the_report_and_the_script_carry_the_host(trainer, request_for):
    _mps_trainer(trainer)

    result = run_tune(request_for())

    host = {
        "os": "Darwin",
        "os_version": "15.0",
        "os_version_source": "platform.mac_ver()",
        "machine": "arm64",
        # Read in the parent, on macOS only; conftest's sysctl answers this.
        "chip": "Apple M-test" if sys.platform == "darwin" else None,
    }
    assert result.as_dict()["host"] == host
    assert trainer.configs[0]["host"] == host
    assert trainer.configs[0]["device_probe"]["mps_recommended_max_memory"] == 16 * 1024**3


@pytest.fixture
def no_cpu_retry(monkeypatch):
    """The one way an MPS out-of-memory ending stays the run's: what the attempt
    wrote cannot be removed, so the CPU run is not started over it."""
    from litetune import tune

    def refuse(roots, before, removed):
        raise PermissionError("not yours")

    monkeypatch.setattr(tune, "_remove_attempt_outputs", refuse)


def test_an_mps_out_of_memory_is_the_machine_and_says_what_to_do(
    trainer, request_for, no_cpu_retry
):
    _mps_trainer(trainer)
    trainer.returncode = 1
    trainer.write_model = False
    trainer.stderr = (
        "Traceback (most recent call last):\n"
        "RuntimeError: MPS backend out of memory (MPS allocated: 9.10 GB, other allocations: "
        "1.20 GB, max allowed: 10.40 GB). Tried to allocate 256.00 MB on private pool."
    )

    result = run_tune(request_for())

    check = check_named(result, TRAINING_CHECK)
    assert check.outcome is Outcome.UNCHECKED
    assert check.observed["matched"] == "MPS backend out of memory"
    assert "LITETUNE_DEVICE=cpu" in check.detail
    assert "quit what is holding memory" in check.detail


def test_an_mps_out_of_memory_behind_the_error_class_still_gets_its_advice(
    trainer, request_for, no_cpu_retry
):
    """The classifier matches `OutOfMemoryError` first on this line; the
    advice is found by its own search, not read off that match."""
    _mps_trainer(trainer)
    trainer.returncode = 1
    trainer.write_model = False
    trainer.stderr = (
        "torch.OutOfMemoryError: MPS backend out of memory (MPS allocated: 9.10 GB, other "
        "allocations: 1.20 GB, max allowed: 10.40 GB). Tried to allocate 256.00 MB on private pool."
    )

    check = check_named(run_tune(request_for()), TRAINING_CHECK)

    assert check.outcome is Outcome.UNCHECKED
    assert check.observed["matched"] == "OutOfMemoryError"
    assert "budget litetune set from the memory this Mac had available" in check.detail
    assert "LITETUNE_DEVICE=cpu" in check.detail


@pytest.mark.parametrize(
    "line",
    [
        # Assembled the way torch raises it from two adjacent pieces.
        "NotImplementedError: The operator 'aten::_some_op' is not currently implemented for "
        "the MPS device. If you want this op to be added in priority during the prototype phase "
        "of this feature, please comment on https://github.com/pytorch/pytorch/issues/77764. As "
        "a temporary fix, you can set the environment variable `PYTORCH_ENABLE_MPS_FALLBACK=1` "
        "to use the CPU as a fallback for this op.",
        "RuntimeError: invalid high watermark ratio 2.5",
        "RuntimeError: invalid low watermark ratio 1.4",
    ],
    ids=["unsupported-operator", "high-watermark", "low-watermark"],
)
def test_an_mps_device_fact_is_the_machines_and_points_at_the_cpu(trainer, request_for, line):
    _mps_trainer(trainer)
    trainer.returncode = 1
    trainer.write_model = False
    trainer.stderr = f"Traceback (most recent call last):\n{line}"

    result = run_tune(request_for())

    check = check_named(result, TRAINING_CHECK)
    assert check.outcome is Outcome.UNCHECKED, check.detail
    assert "says nothing about the method or the data (set LITETUNE_DEVICE=cpu" in check.detail
    # The advice is litetune's; torch's own suggestion stays only in the
    # stderr tail it quotes.
    advice = check.detail.split("to train on the CPU): ")[0]
    assert advice != check.detail
    assert "PYTORCH_ENABLE_MPS_FALLBACK" not in advice
    assert "budget" not in advice


def test_a_cuda_out_of_memory_carries_no_mps_advice(trainer, request_for):
    trainer.probe_device = "cuda"
    trainer.returncode = 1
    trainer.write_model = False
    trainer.stderr = "torch.OutOfMemoryError: CUDA out of memory."

    result = run_tune(request_for())

    check = check_named(result, TRAINING_CHECK)
    assert check.outcome is Outcome.UNCHECKED
    assert "LITETUNE_DEVICE" not in check.detail


# -- an MPS out-of-memory ending is run again on the CPU (#132) ---------------

_MPS_OOM = (
    "Traceback (most recent call last):\n"
    "RuntimeError: MPS backend out of memory (MPS allocated: 1.55 GB, other allocations: "
    "0.00 B, max allowed: 1024.00 MB). Tried to allocate 64.00 MB on private pool."
)
# The attempt on mps: out of memory part-way, nothing written but its progress
# -- no checkpoint either, as before its first.
_OOM_ATTEMPT = {
    "returncode": 1,
    "stderr": _MPS_OOM,
    "write_model": False,
    "write_adapter": False,
    "write_metrics": False,
    "checkpoint_step": None,
    "progress_text": progress_records(1, 3, loss=9.0),
}


def _training_calls(trainer: FakeTrainer) -> list[Call]:
    return [c for c in trainer.calls if not FakeTrainer.is_probe(c.argv)]


def test_an_mps_out_of_memory_is_run_again_on_the_cpu(trainer, request_for):
    _mps_trainer(trainer)
    trainer.device = "cpu"
    trainer.attempts = [_OOM_ATTEMPT]

    result, seen = run_with_events(request_for())

    assert result.outcome is Outcome.PASSED, result.checks.as_dict()
    first, second = _training_calls(trainer)
    # The attempt on mps ran under the memory policy; the CPU run under none.
    assert first.env is not None and "PYTORCH_MPS_HIGH_WATERMARK_RATIO" in first.env
    assert second.env is None
    assert [c["device"] for c in trainer.configs] == ["mps", "cpu"]
    # The CPU run keeps the attempt's numerics and memory per forward, not
    # the CPU's bfloat16 and whole-batch defaults.
    assert [c["dtype"] for c in trainer.configs] == ["float32", "float32"]
    assert [c["micro_batch_size"] for c in trainer.configs] == [1, 1]
    kept = "kept from the attempt on mps that ran out of memory: "
    assert trainer.configs[1]["dtype_source"] == kept + MPS_DTYPE_SOURCE
    assert trainer.configs[1]["micro_batch_size_source"] == kept + MPS_MICRO_BATCH_SOURCE
    assert trainer.configs[1]["mps_out_of_memory"]["matched"] == "MPS backend out of memory"
    assert trainer.configs[0]["mps_out_of_memory"] is None
    assert result.device == "cpu"
    assert result.device_probe.device == "mps"
    assert result.mps_memory is None
    assert result.dtype.dtype == "float32"
    report = result.as_dict()
    assert report["request"]["micro_batch_size"] == 1
    assert report["request"]["dtype_source"] == kept + MPS_DTYPE_SOURCE
    record = report["mps_out_of_memory"]
    assert record["retried_on"] == "cpu"
    assert record["returncode"] == 1
    assert record["dtype"] == {"dtype": "float32", "source": MPS_DTYPE_SOURCE}
    assert record["micro_batch_size"] == 1
    assert "max allowed: 1024.00 MB" in record["stderr_tail"]
    assert record["mps_memory"]["computed_budget_bytes"] == 13 * 1024**3
    assert record["advice"].startswith("torch's MPS allocator ran out of memory under the")
    assert "LITETUNE_DEVICE" not in record["advice"]
    assert any(
        t.startswith("training on mps ran out of memory after") and "on the CPU" in t
        for t in result.limitations
    ), result.limitations
    # Nothing in the report is the attempt on mps's: no check from it, and
    # none of the mps-only dtype limitation.
    assert not any(c.observed.get("matched") for c in result.checks.checks)
    on_mps = "this run trains in float32 because it is on mps"
    assert not any(t.startswith(on_mps) for t in result.limitations)
    said = notes(seen)
    retry = next(i for i, m in enumerate(said) if m.startswith("MPS ran out of memory"))
    assert said[retry] == (
        "MPS ran out of memory (MPS backend out of memory); starting again on the CPU from the "
        "beginning, in float32 with micro-batch 1 as on mps"
    )
    assert not [m for m in said if "bfloat16 on the CPU" in m]
    assert [m for m in said[retry:] if m.startswith("training full on")]


def test_a_declared_bfloat16_is_kept_on_the_cpu_and_its_note_given(trainer, request_for):
    _mps_trainer(trainer)
    trainer.attempts = [_OOM_ATTEMPT]

    result, seen = run_with_events(request_for(dtype="bfloat16"))

    assert [c["dtype"] for c in trainer.configs] == ["bfloat16", "bfloat16"]
    assert trainer.configs[1]["dtype_source"] == "declared"
    said = notes(seen)
    retry = next(i for i, m in enumerate(said) if m.startswith("MPS ran out of memory"))
    assert [m for m in said[retry:] if m.startswith("training will run bfloat16 on the CPU")]


def test_the_cpu_retry_shows_its_own_progress_under_its_own_label(trainer, request_for, tmp_path):
    _mps_trainer(trainer)
    trainer.attempts = [_OOM_ATTEMPT]

    result, seen = run_with_events(request_for())

    assert result.outcome is Outcome.PASSED
    progress = [e for e in seen if e.kind == "progress"]
    mps_lines = [e for e in progress if "label" not in e.data]
    cpu_lines = [e for e in progress if e.data.get("label") == "CPU retry"]
    assert [e.data["loss"] for e in mps_lines] == [9.0, 9.0]
    assert cpu_lines and all(e.data["message"].startswith("CPU retry: epoch") for e in cpu_lines)
    assert len(mps_lines) + len(cpu_lines) == len(progress)
    # The file holds the CPU run's records only: the attempt's were removed first.
    kept = (tmp_path / "tuned" / "progress.jsonl").read_text(encoding="utf-8")
    assert kept == progress_records(1, 5)


def test_what_the_mps_attempt_wrote_goes_and_what_was_there_stays(trainer, request_for, tmp_path):
    _mps_trainer(trainer)
    model_dir = claim(tmp_path / "tuned") / "model"
    # Another run's files are refused before the run (`_outputs_refusal`), so
    # an empty directory made ready for it is what can be there; files kept
    # through the cleanup are `_remove_attempt_outputs`'s tests below.
    model_dir.mkdir(parents=True)
    # Out of memory in the merge: the adapter and part of the checkpoint are on disk.
    trainer.attempts = [{**_OOM_ATTEMPT, "write_model": True, "write_adapter": True}]
    # The CPU run fails before it writes anything.
    trainer.returncode = 1
    trainer.stderr = "ValueError: something else entirely"
    trainer.write_model = False
    trainer.write_adapter = False
    trainer.write_metrics = False

    record(request_for().output_dir)
    result = run_tune(request_for(method="lora"))

    assert model_dir.is_dir()
    assert not (model_dir / "model.safetensors").exists()
    assert not (model_dir / "config.json").exists()
    assert not (tmp_path / "tuned" / "adapter").exists()
    removed = set(result.mps_out_of_memory.removed)
    assert removed == {
        str(model_dir / "model.safetensors"),
        str(model_dir / "config.json"),
        str(tmp_path / "tuned" / "adapter" / "adapter_model.safetensors"),
        str(tmp_path / "tuned" / "adapter"),
    }


def test_a_cpu_retry_that_fails_too_reports_both_endings(trainer, request_for):
    _mps_trainer(trainer)
    trainer.attempts = [_OOM_ATTEMPT]
    trainer.returncode = 1
    trainer.stderr = f"{RUN_REFUSED_MARKER}the CPU run failed on its own"
    trainer.write_model = False
    trainer.write_metrics = False

    result = run_tune(request_for())

    check = check_named(result, TRAINING_CHECK)
    assert check.outcome is Outcome.FAILED
    assert [c.name for c in result.checks.checks].count(TRAINING_CHECK) == 1
    assert "the CPU run failed on its own" in check.detail
    assert "MPS backend out of memory" not in check.detail
    assert result.stderr == f"{RUN_REFUSED_MARKER}the CPU run failed on its own"
    assert "MPS backend out of memory" in result.mps_out_of_memory.stderr_tail
    assert any(t.startswith("training on mps ran out of memory") for t in result.limitations)
    assert len(_training_calls(trainer)) == 2


def test_a_cpu_retry_runs_once(trainer, request_for):
    """A CPU run whose stderr also carries the MPS message is not retried again."""
    _mps_trainer(trainer)
    trainer.returncode = 1
    trainer.stderr = _MPS_OOM
    trainer.write_model = False
    trainer.write_metrics = False

    result = run_tune(request_for())

    assert len(_training_calls(trainer)) == 2
    assert result.outcome is Outcome.UNCHECKED
    assert result.mps_out_of_memory is not None


@pytest.mark.parametrize(
    "kwargs",
    [{}, {"method": "lora"}, {"dtype": "float32"}, {"micro_batch_size": 2}],
    ids=["defaults", "lora", "declared-dtype", "declared-microbatch"],
)
def test_the_cpu_retry_always_happens(trainer, request_for, kwargs):
    """No request field or flag turns it off; declared settings are kept on the CPU."""
    _mps_trainer(trainer)
    trainer.attempts = [_OOM_ATTEMPT]

    result, seen = run_with_events(request_for(**kwargs))

    assert len(_training_calls(trainer)) == 2
    assert result.mps_out_of_memory is not None
    assert result.outcome is Outcome.PASSED, result.checks.as_dict()
    assert [m for m in notes(seen) if m.startswith("MPS ran out of memory")]
    assert "cpu_fallback" not in result.as_dict()["request"]
    for name in ("dtype", "micro_batch_size"):
        if name in kwargs:
            assert trainer.configs[1][name] == kwargs[name]


def test_a_cuda_out_of_memory_is_not_run_again_on_the_cpu(trainer, request_for):
    trainer.probe_device = "cuda"
    trainer.attempts = [{**_OOM_ATTEMPT, "stderr": "torch.OutOfMemoryError: CUDA out of memory."}]

    result = run_tune(request_for())

    assert len(_training_calls(trainer)) == 1
    assert check_named(result, TRAINING_CHECK).outcome is Outcome.UNCHECKED
    assert result.mps_out_of_memory is None


@pytest.mark.parametrize(
    "stderr",
    [
        "ValueError: a bug in the data",
        # Killed, not out of memory as torch reports it.
        "",
    ],
    ids=["not-a-machine-failure", "no-stderr"],
)
def test_other_mps_endings_are_not_run_again_on_the_cpu(trainer, request_for, stderr):
    _mps_trainer(trainer)
    trainer.attempts = [{**_OOM_ATTEMPT, "stderr": stderr}]

    result = run_tune(request_for())

    assert len(_training_calls(trainer)) == 1
    assert result.mps_out_of_memory is None
    assert result.device == "mps"


def test_an_mps_out_of_memory_killed_by_a_signal_is_not_run_again(trainer, request_for):
    _mps_trainer(trainer)
    trainer.attempts = [{**_OOM_ATTEMPT, "returncode": -9}]

    result = run_tune(request_for())

    assert len(_training_calls(trainer)) == 1
    assert result.mps_out_of_memory is None


def test_an_mps_out_of_memory_that_cannot_be_cleaned_up_is_not_run_again(
    trainer, request_for, no_cpu_retry
):
    _mps_trainer(trainer)
    trainer.attempts = [_OOM_ATTEMPT]

    result = run_tune(request_for())

    assert len(_training_calls(trainer)) == 1
    assert check_named(result, TRAINING_CHECK).observed["matched"] == "MPS backend out of memory"
    assert any(
        "was not run again on the CPU" in t and "PermissionError: not yours" in t
        for t in result.limitations
    ), result.limitations


def test_a_cleanup_that_stops_part_way_names_what_it_removed(
    trainer, request_for, monkeypatch, tmp_path
):
    _mps_trainer(trainer)
    trainer.attempts = [{**_OOM_ATTEMPT, "write_adapter": True}]
    real_rmdir = Path.rmdir

    def refuse(self):
        if self.name == "adapter":
            raise PermissionError("held open")
        real_rmdir(self)

    monkeypatch.setattr(Path, "rmdir", refuse)

    result = run_tune(request_for(method="lora"))

    assert len(_training_calls(trainer)) == 1
    gone = str(tmp_path / "tuned" / "adapter" / "adapter_model.safetensors")
    assert not Path(gone).exists()
    check = check_named(result, TRAINING_CHECK)
    assert check.observed["removed_before_cleanup_failed"] == [gone]
    assert any(
        "PermissionError: held open" in t and f"removed before that: {gone}" in t
        for t in result.limitations
    ), result.limitations


def test_a_symlinked_model_directory_is_refused_before_the_run(trainer, request_for, tmp_path):
    # Empty, and still refused: a run writes nothing through a link, and an
    # MPS out-of-memory retry could not tell what it wrote through one.
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    claim(tmp_path / "tuned")
    (tmp_path / "tuned" / "model").symlink_to(elsewhere, target_is_directory=True)
    _mps_trainer(trainer)

    result = run_tune(request_for())

    assert _training_calls(trainer) == []
    assert check_named(result, OUTPUT_DIR_CHECK).outcome is Outcome.UNCHECKED
    assert "symlink" in check_named(result, OUTPUT_DIR_CHECK).detail
    assert list(elsewhere.iterdir()) == []


def test_a_symlink_inside_the_adapter_directory_is_refused_before_the_run(
    trainer, request_for, tmp_path
):
    """A write through it leaves the link's own listing unchanged, so an MPS
    attempt's artifact could not be found to remove, and a retry would write
    through the link again. An adapter directory holding anything is another
    run's (`_outputs_refusal`), so nothing runs and the link stays."""
    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(b"before")
    adapter = claim(tmp_path / "tuned") / "adapter"
    adapter.mkdir(parents=True)
    link = adapter / "adapter_model.safetensors"
    link.symlink_to(outside)
    _mps_trainer(trainer)
    trainer.attempts = [{**_OOM_ATTEMPT, "write_adapter": True}]

    result = run_tune(request_for(method="lora"))

    assert _training_calls(trainer) == []
    assert os.path.islink(link)
    assert outside.read_bytes() == b"before"
    assert str(adapter) in check_named(result, OUTPUT_DIR_CHECK).detail


def test_a_cpu_retry_that_times_out_keeps_nothing_of_the_mps_attempt(trainer, request_for):
    _mps_trainer(trainer)
    # The attempt's dict resets `raises`, which it would otherwise copy.
    trainer.attempts = [{**_OOM_ATTEMPT, "stdout": "mps stdout", "raises": None}]
    trainer.raises = subprocess.TimeoutExpired(["python"], 5)

    result = run_tune(request_for())

    assert len(_training_calls(trainer)) == 2
    assert result.mps_out_of_memory is not None
    assert check_named(result, TRAINING_CHECK).outcome is Outcome.UNCHECKED
    assert result.returncode is None
    assert result.stderr == ""
    assert result.stdout_tail == ""


def test_the_mps_attempts_metrics_do_not_survive_into_the_cpu_run(trainer, request_for):
    _mps_trainer(trainer)
    trainer.attempts = [{**_OOM_ATTEMPT, "write_metrics": True}]
    trainer.returncode = 1
    trainer.stderr = "ValueError: cpu failed"
    trainer.write_model = False
    trainer.write_metrics = False

    result = run_tune(request_for())

    assert result.mps_out_of_memory is not None
    assert result.metrics is None
    assert result.as_dict()["metrics"] is None


def test_the_reports_record_carries_what_was_removed_and_the_policys_limitations(
    trainer, request_for, monkeypatch, tmp_path
):
    from litetune import devices

    _mps_trainer(trainer)
    monkeypatch.setattr(
        devices, "read_sysctl", fake_sysctl(sysctl_available(16 * 1024**3, pressure=2))
    )
    trainer.attempts = [{**_OOM_ATTEMPT, "write_adapter": True}]

    result = run_tune(request_for(method="lora"))

    record = result.as_dict()["mps_out_of_memory"]
    adapter = tmp_path / "tuned" / "adapter"
    assert record["removed"] == [str(adapter / "adapter_model.safetensors"), str(adapter)]
    assert record["seconds"] == round(result.mps_out_of_memory.seconds, 3)
    assert any("pressure_level was 2" in t for t in record["mps_limitations"])


def test_the_retry_note_says_where_it_goes_and_where_from(trainer, request_for):
    _mps_trainer(trainer)
    trainer.attempts = [_OOM_ATTEMPT]

    _, seen = run_with_events(request_for())

    (note,) = [e for e in seen if e.kind == "note" and e.data["message"].startswith("MPS ran out")]
    assert note.data["device"] == "cpu"
    assert note.data["retried_from"] == "mps"


# -- what a failed attempt wrote, listed and removed --------------------------


def test_new_nested_directories_go_deepest_first(tmp_path):
    from litetune import tune

    root = tmp_path / "r"
    root.mkdir()
    before = tune._list_outputs([root])
    (root / "a" / "b").mkdir(parents=True)
    (root / "a" / "b" / "f").write_text("x", encoding="utf-8")
    removed: list = []

    tune._remove_attempt_outputs([root], before, removed)

    assert list(root.iterdir()) == []
    assert removed == [root / "a" / "b" / "f", root / "a" / "b", root / "a"]


def test_a_file_replaced_by_a_directory_goes(tmp_path):
    from litetune import tune

    root = tmp_path / "r"
    root.mkdir()
    (root / "x").write_text("old", encoding="utf-8")
    before = tune._list_outputs([root])
    (root / "x").unlink()
    (root / "x").mkdir()

    tune._remove_attempt_outputs([root], before, [])

    assert not (root / "x").exists()


def test_a_symlink_the_attempt_left_refuses_the_cleanup(tmp_path):
    from litetune import tune

    root = tmp_path / "r"
    root.mkdir()
    target = tmp_path / "elsewhere"
    target.mkdir()
    (target / "theirs").write_text("x", encoding="utf-8")
    before = tune._list_outputs([root])
    (root / "new.bin").write_bytes(b"attempt")
    (root / "link").symlink_to(target, target_is_directory=True)
    removed: list = []

    with pytest.raises(tune.SymlinkInOutputs, match="is a symlink"):
        tune._remove_attempt_outputs([root], before, removed)

    # Nothing removed, through the link or beside it.
    assert removed == []
    assert os.path.islink(root / "link")
    assert (root / "new.bin").exists()
    assert (target / "theirs").read_text(encoding="utf-8") == "x"


@pytest.mark.posix
def test_an_unreadable_subdirectory_refuses_the_listing(tmp_path):
    from litetune import tune

    root = tmp_path / "r"
    (root / "locked").mkdir(parents=True)
    os.chmod(root / "locked", 0)
    try:
        with pytest.raises(OSError):
            tune._list_outputs([root])
    finally:
        os.chmod(root / "locked", 0o755)


def test_outputs_that_cannot_be_listed_before_the_run_rule_out_the_retry(
    trainer, request_for, monkeypatch
):
    from litetune import tune

    def refuse(roots):
        raise PermissionError("not listable")

    monkeypatch.setattr(tune, "_list_outputs", refuse)
    _mps_trainer(trainer)
    trainer.attempts = [_OOM_ATTEMPT]

    result = run_tune(request_for())

    assert len(_training_calls(trainer)) == 1
    assert check_named(result, TRAINING_CHECK).observed["matched"] == "MPS backend out of memory"
    assert any(
        "would not have been run again on the CPU" in t and "not listable" in t
        for t in result.limitations
    ), result.limitations
    # Nothing was attempted to clean up: there was no list to clean up against.
    assert not any("could not be removed first" in t for t in result.limitations)


def test_outputs_are_listed_for_a_run_on_mps_only(trainer, request_for, monkeypatch):
    from litetune import tune

    def refuse(roots):
        raise PermissionError("not listable")

    monkeypatch.setattr(tune, "_list_outputs", refuse)
    trainer.probe_device = "cuda"

    result = run_tune(request_for())

    assert result.outcome is Outcome.PASSED
    assert not any("not listable" in t for t in result.limitations)


def test_the_memory_policys_limitations_go_with_the_mps_attempt(trainer, request_for, monkeypatch):
    from litetune import devices

    _mps_trainer(trainer)
    monkeypatch.setattr(
        devices, "read_sysctl", fake_sysctl(sysctl_available(16 * 1024**3, pressure=2))
    )
    trainer.attempts = [_OOM_ATTEMPT]

    result = run_tune(request_for())

    warn = [t for t in result.mps_out_of_memory.mps_limitations if "pressure_level was 2" in t]
    assert warn
    assert not any("pressure_level was 2" in t for t in result.limitations)


def test_litetune_device_cpu_has_nothing_to_fall_back_from(trainer, request_for, monkeypatch):
    _mps_trainer(trainer)
    monkeypatch.setenv("LITETUNE_DEVICE", "cpu")
    trainer.returncode = 1
    trainer.stderr = "ValueError: boom"
    trainer.write_model = False

    result = run_tune(request_for())

    assert len(_training_calls(trainer)) == 1
    assert result.mps_out_of_memory is None


def test_the_mps_out_of_memory_record_reaches_the_metrics_file_script(trainer, request_for):
    """The script copies the parent's record into metrics.json."""
    assert '"mps_out_of_memory": spec.get("mps_out_of_memory")' in _TRAIN_SCRIPT


def _cuda_oom_detail(trainer, request_for, **kwargs):
    trainer.probe_device = "cuda"
    trainer.returncode = 1
    trainer.write_model = False
    trainer.stderr = (
        "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.63 GiB. GPU 0 has a "
        "total capacity of 39.49 GiB of which 1.10 GiB is free."
    )
    check = check_named(run_tune(request_for(**kwargs)), TRAINING_CHECK)
    assert check.outcome is Outcome.UNCHECKED
    # The advice sits before the quoted stderr, not inside it.
    return check.detail.split(": torch.OutOfMemoryError")[0]


def test_a_cuda_out_of_memory_says_what_the_run_used_and_what_lowers_it(trainer, request_for):
    advice = _cuda_oom_detail(trainer, request_for, micro_batch_size=1, max_seq_length=4096)

    assert "micro-batch 1, max_seq_length 4096" in advice
    assert "shorter rows" in advice
    # Already at one row a step: there is no smaller micro-batch to offer.
    assert "--micro-batch-size" not in advice
    # Nothing to configure in torch: litetune's defaults are the levers.
    assert "PYTORCH_" not in advice
    assert "--attn-implementation" not in advice


def test_a_cuda_out_of_memory_offers_a_smaller_micro_batch_when_there_is_one(trainer, request_for):
    advice = _cuda_oom_detail(trainer, request_for, micro_batch_size=2, batch_size=4)

    assert "micro-batch 2" in advice
    assert "a smaller --micro-batch-size" in advice


def test_a_machine_failure_that_is_not_out_of_memory_gets_no_memory_advice(trainer, request_for):
    trainer.probe_device = "cuda"
    trainer.returncode = 1
    trainer.write_model = False
    trainer.stderr = "RuntimeError: no CUDA-capable device is detected"

    check = check_named(run_tune(request_for()), TRAINING_CHECK)

    assert check.outcome is Outcome.UNCHECKED
    assert "what lowers the memory" not in check.detail


def test_the_metrics_carry_the_new_fields_through_to_the_report():
    metrics = TrainingMetrics.from_dict(
        {
            "n_examples": 1,
            "supervised_tokens": 1,
            "total_tokens": 10,
            "masked_tokens": 9,
            "supervised_token_fraction": 0.1,
            "epochs": [],
            "device": "mps",
            "dtype": "float32",
            "dtype_source": MPS_DTYPE_SOURCE,
            "pad_to_multiple_of": 32,
            "mps_memory_sampled_max": {"current_allocated_bytes": 1, "samples": 3},
            "cuda_max_memory_allocated": 7_000,
            "cuda_max_memory_reserved": 9_000,
            "mps_environment": {"PYTORCH_ENABLE_MPS_FALLBACK": "0"},
        }
    )
    record = metrics.as_dict()
    assert record["cuda_max_memory_allocated"] == 7_000
    assert record["cuda_max_memory_reserved"] == 9_000
    assert record["dtype"] == "float32"
    assert record["dtype_source"] == MPS_DTYPE_SOURCE
    assert record["pad_to_multiple_of"] == 32
    assert record["mps_memory_sampled_max"] == {"current_allocated_bytes": 1, "samples": 3}
    assert record["mps_environment"] == {"PYTORCH_ENABLE_MPS_FALLBACK": "0"}


# -- the script on mps --------------------------------------------------------


def _forward_widths(stub_env) -> list[int]:
    return [e["width"] for e in stub_log(stub_env) if e["event"] == "forward"]


def test_the_real_script_pads_batches_to_a_multiple_of_32_on_mps(request_for, stub_env):
    request = request_for()
    proc = run_real_script(request, stub_env, device="mps")
    assert proc.returncode == 0, proc.stderr

    widths = _forward_widths(stub_env)
    assert widths
    assert all(width % 32 == 0 for width in widths), widths
    recorded = json.loads((request.output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert recorded["pad_to_multiple_of"] == 32


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_the_real_script_pads_to_the_longest_row_off_mps(request_for, stub_env, device):
    request = request_for()
    proc = run_real_script(request, stub_env, device=device)
    assert proc.returncode == 0, proc.stderr

    widths = _forward_widths(stub_env)
    # The rows in `train_data` are well under 32 tokens long, so any rounding
    # at all would show as a width of 32.
    assert widths and all(width < 32 for width in widths), widths
    recorded = json.loads((request.output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert recorded["pad_to_multiple_of"] is None
    assert recorded["mps_memory_sampled_max"] is None
    on_cuda = device == "cuda"
    assert recorded["cuda_max_memory_allocated"] == (7_000 if on_cuda else None)
    assert recorded["cuda_max_memory_reserved"] == (9_000 if on_cuda else None)
    events = {e["event"] for e in stub_log(stub_env)}
    assert not events & {"mps_current_allocated", "mps_driver_allocated", "mps_empty_cache"}


class _ListTorch:
    """`torch`, reduced to what `batches` calls: a tensor that is its list."""

    long = "long"

    @staticmethod
    def tensor(values, dtype=None):
        return values


def test_batches_round_the_width_up_and_mask_the_padding(script_namespace):
    examples = [([1, 2, 3], [-100, 2, 3]), ([4] * 33, [4] * 33)]
    batches = script_namespace["batches"]

    ((ids, attention, labels),) = list(batches(examples, 2, 0, _ListTorch, 32))

    assert len(ids[0]) == len(ids[1]) == 64
    assert ids[0][3:] == [0] * 61
    assert attention[0] == [1, 1, 1] + [0] * 61
    assert labels[0][3:] == [-100] * 61
    # Exactly a multiple stays where it is.
    ((ids, _, _),) = list(batches([([1] * 32, [1] * 32)], 1, 0, _ListTorch, 32))
    assert len(ids[0]) == 32
    # And without a multiple, the longest row decides, as it always has.
    ((ids, _, _),) = list(batches(examples, 2, 0, _ListTorch))
    assert len(ids[0]) == 33


@pytest.mark.parametrize(
    ("max_length", "longest", "width"),
    [
        # Not a multiple of 32: rounding 70 up to 96 would pass 70.
        (70, 70, 70),
        (70, 69, 70),
        (70, 64, 64),
        (70, 65, 70),
        # A multiple of 32: the cap and the rounding agree.
        (64, 64, 64),
        (64, 63, 64),
        (64, 33, 64),
    ],
)
def test_the_rounded_width_never_passes_max_seq_length(
    script_namespace, max_length, longest, width
):
    batches = script_namespace["batches"]
    examples = [([1] * longest, [1] * longest), ([2] * 3, [2] * 3)]

    ((ids, attention, labels),) = list(batches(examples, 2, 0, _ListTorch, 32, max_length))

    assert len(ids[0]) == len(ids[1]) == width
    assert attention[1] == [1] * 3 + [0] * (width - 3)
    assert labels[1][3:] == [-100] * (width - 3)


def test_the_real_script_caps_the_mps_width_at_max_seq_length(request_for, stub_env):
    # Every batch of `train_data` is 11 stub tokens at its longest off mps, so
    # 11 is the tightest legal limit -- and not a multiple of 32.
    request = request_for(max_seq_length=11)
    proc = run_real_script(request, stub_env, device="mps")
    assert proc.returncode == 0, proc.stderr

    widths = _forward_widths(stub_env)
    assert widths and all(width <= 11 for width in widths), widths


def test_the_real_script_records_the_largest_mps_samples_and_where_they_were_taken(
    request_for, stub_env
):
    request = request_for()
    proc = run_real_script(request, stub_env, device="mps")
    assert proc.returncode == 0, proc.stderr

    recorded = json.loads((request.output_dir / "metrics.json").read_text(encoding="utf-8"))
    log = [e["event"] for e in stub_log(stub_env)]
    forwards = log.count("forward")
    optimiser_steps = log.count("optimiser_step")
    # Forty examples run one at a time, but the effective batch is still eight:
    # five optimiser steps, exactly as before accumulation.
    assert (forwards, optimiser_steps) == (40, 5)
    # Forward and backward are sampled per microbatch; optimiser state is
    # sampled once per effective batch.
    sample = ["mps_current_allocated", "mps_driver_allocated"]
    first = log.index("forward")
    # The loss is taken from the kept logits before the forward sample: the
    # logits it reads are the forward pass's memory.
    assert log[first : first + 9] == [
        "forward",
        "cross_entropy",
        *sample,
        "loss_weight",
        "backward",
        *sample,
        "released",
    ], log[first : first + 9]
    assert log.count("mps_current_allocated") == 2 * forwards + optimiser_steps
    # The stub's sequences peak in the middle, so the last sample is not the
    # largest: the record is the maximum over the samples.
    assert recorded["mps_memory_sampled_max"] == {
        "current_allocated_bytes": 900,
        "driver_allocated_bytes": 2000,
        "samples": 85,
        "sampled_at": ["after forward", "after backward", "after optimiser step"],
    }


def test_the_real_script_records_no_samples_when_no_step_ran(script_namespace):
    record = script_namespace["new_mps_samples"](["after forward"])
    assert script_namespace["finished_mps_samples"](record) is None
    assert script_namespace["finished_mps_samples"](None) is None


def test_the_real_script_reports_the_mps_variables_it_saw(request_for, stub_env):
    request = request_for()
    proc = run_real_script(
        request,
        stub_env,
        device="mps",
        extra_env={
            "PYTORCH_MPS_HIGH_WATERMARK_RATIO": "0.5",
            "PYTORCH_ENABLE_MPS_FALLBACK": "0",
        },
    )
    assert proc.returncode == 0, proc.stderr

    recorded = json.loads((request.output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert recorded["mps_environment"] == {
        "PYTORCH_MPS_HIGH_WATERMARK_RATIO": "0.5",
        "PYTORCH_MPS_LOW_WATERMARK_RATIO": None,
        "PYTORCH_ENABLE_MPS_FALLBACK": "0",
    }


def test_a_child_that_saw_what_was_sent_adds_no_limitation(trainer, request_for):
    _mps_trainer(trainer)
    trainer.metrics_extra["mps_environment"] = {
        "PYTORCH_MPS_HIGH_WATERMARK_RATIO": "0.812500",
        "PYTORCH_MPS_LOW_WATERMARK_RATIO": "0.650000",
        "PYTORCH_ENABLE_MPS_FALLBACK": "0",
    }

    result = run_tune(request_for())

    assert not any("did not see the MPS variables" in t for t in result.limitations)


@pytest.mark.parametrize(
    "seen",
    [
        {
            "PYTORCH_MPS_HIGH_WATERMARK_RATIO": None,
            "PYTORCH_MPS_LOW_WATERMARK_RATIO": None,
            "PYTORCH_ENABLE_MPS_FALLBACK": None,
        },
        {
            "PYTORCH_MPS_HIGH_WATERMARK_RATIO": "1.7",
            "PYTORCH_MPS_LOW_WATERMARK_RATIO": "0.650000",
            "PYTORCH_ENABLE_MPS_FALLBACK": "0",
        },
        "not a mapping",
    ],
)
def test_a_child_that_saw_something_else_is_a_limitation(trainer, request_for, seen):
    _mps_trainer(trainer)
    trainer.metrics_extra["mps_environment"] = seen

    result = run_tune(request_for())

    (said,) = [t for t in result.limitations if "did not see the MPS variables" in t]
    assert "training script" in said
    assert "0.812500" in said


def test_a_child_that_reported_nothing_is_no_observation(trainer, request_for):
    _mps_trainer(trainer)

    result = run_tune(request_for())

    assert not any("did not see the MPS variables" in t for t in result.limitations)


def test_the_real_script_empties_the_mps_cache_before_it_saves(request_for, stub_env):
    request = request_for(method="lora")
    proc = run_real_script(request, stub_env, device="mps")
    assert proc.returncode == 0, proc.stderr

    order = [e["event"] for e in stub_log(stub_env)]
    assert order.count("mps_empty_cache") == 1
    last_forward = max(i for i, e in enumerate(order) if e == "forward")
    first_save = order.index("save")
    assert last_forward < order.index("mps_empty_cache") < first_save


def test_the_real_script_lets_go_of_each_steps_outputs_before_the_next(request_for, stub_env):
    """`del out` after the loss is read: the step's outputs are released
    before the next forward call, not when the name is rebound after it."""
    request = request_for()
    proc = run_real_script(request, stub_env, device="cpu")
    assert proc.returncode == 0, proc.stderr

    log = [e for e in stub_log(stub_env) if e["event"] in ("forward", "released")]
    forwards = [i for i, e in enumerate(log) if e["event"] == "forward"]
    assert len(forwards) > 1
    for step, (at, following) in enumerate(zip(forwards, forwards[1:], strict=False), start=1):
        between = log[at + 1 : following]
        assert {"event": "released", "step": step} in between, log


def test_the_real_script_writes_what_the_parent_found_into_the_metrics(request_for, stub_env):
    request = request_for()
    probe = {"device": "mps", "source": "probe"}
    host = {"os": "Darwin", "os_version": "15.0", "machine": "arm64", "chip": "Apple M-test"}
    memory = {"budget_bytes": 1}
    proc = run_real_script(
        request, stub_env, device="mps", device_probe=probe, host=host, mps_memory=memory
    )
    assert proc.returncode == 0, proc.stderr

    recorded = json.loads((request.output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert recorded["device"] == "mps"
    assert recorded["device_probe"] == probe
    assert recorded["host"] == host
    assert recorded["mps_memory"] == memory
    assert recorded["dtype"] == "float32"
    assert recorded["dtype_source"] == MPS_DTYPE_SOURCE


# ---------------------------------------------------------------------------
# Decisions
# ---------------------------------------------------------------------------

GEMMA_270M = "google/gemma-3-270m-it"


def _decision_split(tmp_path: Path, mutate=None) -> tuple[Path, Path]:
    """A split as `prepare --questions` writes one, and its `decision.json`."""
    from litetune.decisions import decision_from

    asked = decision_from(
        {"question": "Which emotion?", "options": [{"id": "joy"}, {"id": "anger"}]}, "q"
    )
    decision = tmp_path / "decision.json"
    decision.write_text(asked.canonical_text(), encoding="utf-8")
    rows = [
        {
            "prompt": asked.render(f"text {i}"),
            "completion": ("joy", "anger")[i % 2],
            "target": ("joy", "anger")[i % 2],
            "source_line": i + 1,
        }
        for i in range(20)
    ]
    if mutate is not None:
        mutate(rows)
    data = tmp_path / "decisions.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return data, decision


def test_a_decision_split_is_checked_and_its_decision_handed_to_the_script(
    tmp_path, request_for, trainer
):
    data, decision = _decision_split(tmp_path)

    result = run_tune(
        request_for(
            model=GEMMA_270M,
            data=data,
            decision=decision,
            prompt_mode=PromptMode.RUNTIME_RENDERED,
        )
    )

    from litetune.decisions import read_questions

    asked, _ = read_questions(decision)
    check = next(c for c in result.checks.checks if c.name == "decision")
    assert check.outcome is Outcome.PASSED
    config = trainer.configs[-1]
    assert config["decision"] == asked.as_dict()
    assert config["decision_sha256"] == asked.digest()
    report = result.as_dict()
    assert report["decision_sha256"] == asked.digest()
    assert report["request"]["decision"] == str(decision)
    assert "decision_sha256" not in report["request"]


def test_a_decision_with_a_mirror_is_refused_by_an_llm_tune(tmp_path, request_for, trainer):
    data, decision = _decision_split(tmp_path)
    written = json.loads(decision.read_text(encoding="utf-8"))
    decision.write_text(json.dumps({**written, "mirror": [["joy", "anger"]]}), encoding="utf-8")

    result = run_tune(
        request_for(
            model=GEMMA_270M, data=data, decision=decision, prompt_mode=PromptMode.RUNTIME_RENDERED
        )
    )

    check = next(c for c in result.checks.checks if c.name == "decision")
    assert check.outcome is Outcome.FAILED and "declares 'mirror'" in check.detail
    assert trainer.configs == []


def test_without_a_decision_the_script_is_handed_none(request_for, trainer):
    run_tune(request_for())

    assert trainer.configs[-1]["decision"] is None
    assert trainer.configs[-1]["decision_sha256"] is None


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda rows: rows[3].update(prompt="text 3"), r"decisions.jsonl:4: the prompt is not"),
        (
            lambda rows: rows[2].update(prompt="x<|eot_id|>" + rows[2]["prompt"][len("text 2") :]),
            r"decisions.jsonl:3: the prompt contains '<\|eot_id\|>', a control token",
        ),
        (
            lambda rows: rows[5].update(completion="fear", target="fear"),
            r"decisions.jsonl:6: the completion 'fear' is not one",
        ),
    ],
)
def test_a_row_the_decision_did_not_render_is_refused_by_line(
    tmp_path, request_for, trainer, mutate, message
):
    data, decision = _decision_split(tmp_path, mutate)

    result = run_tune(
        request_for(
            model=GEMMA_270M, data=data, decision=decision, prompt_mode=PromptMode.RUNTIME_RENDERED
        )
    )

    assert result.outcome is Outcome.FAILED
    failed = [c for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert any(re.search(message, c.detail) for c in failed)
    assert result.model_dir is None


# Every family `models.RULES` has a rule for, by a model it claims.
DECISION_FAMILIES = (
    ("google/functiongemma-270m-it", "functiongemma"),
    ("google/gemma-3-1b-it", "gemma-3-text"),
    ("google/gemma-4-E2B-it", "gemma-4-e2b"),
    ("Qwen/Qwen3-0.6B", "qwen-3"),
    ("Qwen/Qwen2.5-0.5B-Instruct", "qwen-2.5"),
    ("Qwen/Qwen3.5-0.8B", "qwen-3.5"),
    ("openbmb/MiniCPM5-1B", "minicpm5"),
    ("ibm-granite/granite-4.1-3b", "granite-4.1"),
    ("LiquidAI/LFM2.5-VL-450M", "lfm2.5-vl"),
    ("HuggingFaceTB/SmolVLM2-500M-Video-Instruct", "smolvlm2"),
    ("OpenGVLab/InternVL3-1B-hf", "internvl3"),
)


@pytest.mark.parametrize(("model", "family"), DECISION_FAMILIES)
def test_a_decision_for_every_family_with_a_rule_trains_and_says_what_is_unmeasured(
    tmp_path, request_for, trainer, model, family
):
    from litetune.models import identify
    from litetune.prepare import DECISION_MEASURED_ONCE

    assert identify(model).family == family
    data, decision = _decision_split(tmp_path)

    result = run_tune(
        request_for(
            model=model, data=data, decision=decision, prompt_mode=PromptMode.RUNTIME_RENDERED
        )
    )

    check = next(c for c in result.checks.checks if c.name == "decision")
    assert check.outcome is Outcome.PASSED, check.detail
    assert trainer.configs[-1]["decision"] is not None
    said = [text for text in result.limitations if model in text]
    assert len(said) == 1
    if family == "gemma-3-text":
        assert "is a Gemma 3 text model, the family decisions were measured on" in said[0]
    elif family in DECISION_MEASURED_ONCE:
        assert f"is {family}, a family decisions by option scoring were trained and" in said[0]
        assert 'MEASUREMENTS.md, "Every family on emotion"' in said[0]
    else:
        assert f"is {family}, a family decisions by option scoring have not been" in said[0]
        assert "--float-twin" in said[0]


def test_a_decision_for_the_measured_model_says_nothing_about_its_family(
    tmp_path, request_for, trainer
):
    data, decision = _decision_split(tmp_path)

    result = run_tune(
        request_for(
            model=GEMMA_270M, data=data, decision=decision, prompt_mode=PromptMode.RUNTIME_RENDERED
        )
    )

    assert not any(GEMMA_270M in text for text in result.limitations)


def test_a_decision_beside_declarations_is_refused(tmp_path, request_for, trainer):
    data, decision = _decision_split(tmp_path)
    decls = tmp_path / "declarations.json"
    decls.write_text(
        '[{"type": "function", "function": {"name": "t", "description": "d"}}]', encoding="utf-8"
    )

    result = run_tune(
        request_for(
            model=GEMMA_270M,
            data=data,
            decision=decision,
            declarations=decls,
            prompt_mode=PromptMode.RUNTIME_RENDERED,
        )
    )

    failed = [c for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert any("never with a tool call" in c.detail for c in failed)


def test_an_unreadable_decision_is_refused(tmp_path, request_for, trainer):
    data, decision = _decision_split(tmp_path)
    decision.write_text("{", encoding="utf-8")

    result = run_tune(
        request_for(
            model=GEMMA_270M, data=data, decision=decision, prompt_mode=PromptMode.RUNTIME_RENDERED
        )
    )

    failed = [c for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert any(c.name == "decision" and "not valid JSON" in c.detail for c in failed)


def test_the_real_script_records_the_option_decision_beside_the_checkpoint(
    request_for, stub_env, tmp_path
):
    from litetune.decisions import decision_from

    asked = decision_from(
        {"question": "Which?", "options": [{"id": "a", "description": "first"}, {"id": "b"}]}, "q"
    )
    request = request_for()

    proc = run_real_script(request, stub_env, trained_decision=asked)
    assert proc.returncode == 0, proc.stderr

    sidecar = json.loads((request.model_dir / "litetune.json").read_text(encoding="utf-8"))
    metrics = json.loads((request.output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert sidecar["decision"] == asked.as_dict()
    assert sidecar["decision_sha256"] == asked.digest() == metrics["decision_sha256"]


def test_a_decision_split_declared_prerendered_is_refused(tmp_path, request_for, trainer):
    data, decision = _decision_split(tmp_path)

    result = run_tune(
        request_for(
            model=GEMMA_270M,
            data=data,
            decision=decision,
            prompt_mode=PromptMode.PRERENDERED,
            force_prompt_mode=True,
        )
    )

    failed = [c for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert any("trained runtime_rendered" in c.detail for c in failed)


def test_a_decision_for_a_model_with_no_known_rules_is_refused(tmp_path, request_for, trainer):
    data, decision = _decision_split(tmp_path)

    result = run_tune(
        request_for(
            model="meta-llama/Llama-3.2-1B",
            data=data,
            decision=decision,
            prompt_mode=PromptMode.RUNTIME_RENDERED,
        )
    )

    assert result.outcome is Outcome.FAILED
    assert any("has no family rule for" in c.detail for c in result.checks.checks)
    assert trainer.configs == []


def test_a_row_that_is_only_the_suffix_has_no_state_and_is_refused(tmp_path, request_for, trainer):
    def no_state(rows):
        prompt = rows[2]["prompt"]
        rows[2].update(prompt=prompt[prompt.index("\n\nQuestion:") :])

    data, decision = _decision_split(tmp_path, no_state)
    assert json.loads(data.read_text().splitlines()[2])["prompt"].startswith("\n\nQuestion:")

    result = run_tune(
        request_for(
            model=GEMMA_270M, data=data, decision=decision, prompt_mode=PromptMode.RUNTIME_RENDERED
        )
    )

    assert result.outcome is Outcome.FAILED
    assert any("decisions.jsonl:3: the prompt is not" in c.detail for c in result.checks.checks)


def test_another_gemma_3_model_trains_a_decision_with_the_unmeasured_limitation(
    tmp_path, request_for, trainer
):
    data, decision = _decision_split(tmp_path)

    other = run_tune(
        request_for(
            model="google/gemma-3-1b-it",
            data=data,
            decision=decision,
            prompt_mode=PromptMode.RUNTIME_RENDERED,
        )
    )
    measured = run_tune(
        request_for(
            model=GEMMA_270M, data=data, decision=decision, prompt_mode=PromptMode.RUNTIME_RENDERED
        )
    )

    assert not any(c.outcome is Outcome.FAILED for c in other.checks.checks)
    assert any(
        "google/gemma-3-1b-it is a Gemma 3 text model" in text and "not measured" in text
        for text in other.limitations
    )
    assert not any("Gemma 3 text model, the family" in text for text in measured.limitations)


def test_tune_reads_decision_json_once(tmp_path, request_for, trainer, monkeypatch):
    import litetune.tune as tune_module

    data, decision = _decision_split(tmp_path)
    reads = []
    real = tune_module.read_questions

    def counting(path):
        reads.append(path)
        return real(path)

    monkeypatch.setattr(tune_module, "read_questions", counting)

    result = run_tune(
        request_for(
            model=GEMMA_270M, data=data, decision=decision, prompt_mode=PromptMode.RUNTIME_RENDERED
        )
    )

    assert result.trained_decision is not None
    assert reads == [decision]


def test_scored_targets_keeps_the_positions_whose_next_token_is_supervised(script_namespace):
    """Worked by hand: position p is kept when any row's label at p + 1 is a
    target. Row one supervises tokens 3 and 4, row two token 2; padding and
    the prompt are IGNORE_INDEX."""
    ignore = script_namespace["IGNORE_INDEX"]
    rows = [
        [ignore, ignore, ignore, 30, 40, ignore],
        [ignore, ignore, 20, ignore, ignore, ignore],
    ]

    keep, targets = script_namespace["scored_targets"](rows)

    assert keep == [1, 2, 3]
    assert targets == [[ignore, 30, 40], [20, ignore, ignore]]


def test_scored_targets_never_keeps_the_last_position(script_namespace):
    """The last position has no next token: a target there would shift past
    the row, so it is never kept, even when everything else is."""
    rows = [[5, 6, 7]]

    keep, targets = script_namespace["scored_targets"](rows)

    assert keep == [0, 1]
    assert targets == [[6, 7]]


@pytest.mark.parametrize(
    ("parameters", "checkpointed"),
    [(270_000_000, False), (399_999_999, False), (400_000_000, True), (5_000_000_000, True)],
)
def test_the_real_script_checkpoints_a_model_of_400_million_parameters_or_more(
    request_for, stub_env, parameters, checkpointed
):
    request = request_for()
    proc = run_real_script(
        request, stub_env, extra_env={"LITETUNE_STUB_PARAMETERS": str(parameters)}
    )
    assert proc.returncode == 0, proc.stderr

    events = [e["event"] for e in stub_log(stub_env)]
    assert events.count("gradient_checkpointing") == (1 if checkpointed else 0)
    if checkpointed:
        # On the loaded model, before LoRA wraps it.
        assert events.index("gradient_checkpointing") < events.index("forward")
    recorded = json.loads((request.output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert recorded["gradient_checkpointing"] is checkpointed
    assert recorded["model_parameters"] == parameters
    metrics = TrainingMetrics.from_dict(recorded).as_dict()
    assert metrics["gradient_checkpointing"] is checkpointed
    assert metrics["model_parameters"] == parameters


def test_the_real_script_scores_only_the_supervised_positions(request_for, stub_env):
    request = request_for()
    proc = run_real_script(request, stub_env)
    assert proc.returncode == 0, proc.stderr

    log = stub_log(stub_env)
    forwards = [e for e in log if e["event"] == "forward"]
    losses = [e for e in log if e["event"] == "cross_entropy"]
    assert forwards and len(forwards) == len(losses)
    for forward, loss in zip(forwards, losses, strict=True):
        # The model computes no loss of its own and no logit row past the kept
        # positions; the loss is taken over exactly those.
        assert forward["labels_given"] is False
        assert forward["kept"], forward
        assert max(forward["kept"]) < forward["width"] - 1
        assert loss["logits_positions"] == len(forward["kept"])
        assert loss["logits_rows"] == forward["rows"]
        assert len(loss["targets"]) == forward["rows"]
        assert all(len(row) == len(forward["kept"]) for row in loss["targets"])
        assert loss["ignore_index"] == -100


# ---------------------------------------------------------------------------
# --delivery adapter: the seven projections by default, and a float32 reference
# ---------------------------------------------------------------------------

SEVEN = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def test_adapter_delivery_adapts_the_seven_projections_by_default(request_for):
    request = request_for(method="lora", delivery="adapter")
    assert request.adapter_targets is None
    assert request.resolved_adapter_targets == "all"
    assert request.lora_targets == SEVEN
    assert request.config(Path("m.json"))["delivery"] == "adapter"
    assert request.config(Path("m.json"))["lora_targets"] == list(SEVEN)


def test_adapter_targets_attention_adapts_q_k_v_o_and_nothing_else(request_for):
    request = request_for(method="lora", delivery="adapter", adapter_targets="attention")
    assert request.lora_targets == ("q_proj", "k_proj", "v_proj", "o_proj")


@pytest.mark.parametrize(
    "model",
    [
        "google/functiongemma-270m-it",
        "google/gemma-3-270m-it",
        "google/gemma-3-1b-it",
        "Qwen/Qwen3-0.6B",
        "Qwen/Qwen2.5-0.5B-Instruct",
        "openbmb/MiniCPM5-1B",
        "Qwen/Qwen3.5-0.8B",
    ],
)
def test_every_family_whose_base_takes_mlp_slots_defaults_to_the_seven(request_for, model):
    request = request_for(model=model, method="lora", delivery="adapter")
    assert request.resolved_adapter_targets == "all"
    assert request.lora_targets == SEVEN


def test_gemma_4_e2b_defaults_to_attention_without_a_refusal(trainer, request_for):
    """Its base gets attention slots only, so its default is the set that base takes."""
    request = request_for(model="google/gemma-4-E2B-it", method="lora", delivery="adapter")
    assert request.resolved_adapter_targets == "attention"
    assert request.lora_targets == ("q_proj", "k_proj", "v_proj", "o_proj")

    result = run_tune(request)

    names = [c.name for c in result.checks.checks]
    assert "the adapter can be delivered at session level" not in names
    assert trainer.calls != []


def test_an_lfm_adapter_is_scoped_to_self_attn_as_the_converter_reads_it(request_for):
    """LFM2's attention output is `out_proj`, which its short convolutions also have:
    the script is told to scope the adapter to `self_attn`, with the regex
    `lora.ATTENTION_SCOPED_TARGETS_RE` reads back when the adapter is converted."""
    import re

    from litetune import lora, tune

    request = request_for(model="LiquidAI/LFM2.5-350M", method="lora", delivery="adapter")
    config = request.config(Path("m.json"))
    assert config["lora_targets"] == ["q_proj", "k_proj", "v_proj", "out_proj"]
    assert config["lora_attention_scoped"] is True
    assert "lora_attention_scoped" not in request_for(method="lora", delivery="adapter").config(
        Path("m.json")
    )
    line = 'target_modules = r"(?:.*\\.)?self_attn\\.(%s)" % "|".join('
    assert line in tune._TRAIN_SCRIPT
    names = config["lora_targets"]
    regex = r"(?:.*\.)?self_attn\.({})".format("|".join(re.escape(n) for n in names))
    assert regex == lora.attention_scoped_targets(names)
    assert lora.ATTENTION_SCOPED_TARGETS_RE.fullmatch(regex)
    assert re.fullmatch(regex, "base_model.model.model.layers.2.self_attn.out_proj")
    assert not re.fullmatch(regex, "base_model.model.model.layers.0.conv.out_proj")


def test_a_merged_run_still_takes_an_explicit_attention(request_for):
    """`attention` was the default before; a merged run's command line may carry it."""
    request = request_for(method="lora", adapter_targets="attention")
    assert request.delivery == "merged"
    with pytest.raises(TuneError, match="--adapter-targets is read only with --delivery adapter"):
        request_for(method="lora", adapter_targets="all")


def _target_notes(run, **request) -> list[dict]:
    seen: list = []
    events = EventStream(echo_json=False)
    events.subscribe(seen.append)
    run(request, events)
    return [e.data for e in seen if e.kind == "note" and "adapter_targets" in e.data]


@pytest.mark.parametrize(
    ("model", "delivery", "asked", "said"),
    [
        ("google/functiongemma-270m-it", "adapter", None, "all"),
        ("google/gemma-4-E2B-it", "adapter", None, "attention"),
        ("google/functiongemma-270m-it", "adapter", "attention", None),
        ("google/functiongemma-270m-it", "adapter", "all", None),
        ("google/functiongemma-270m-it", "merged", None, None),
    ],
)
def test_a_defaulted_target_set_is_reported(trainer, request_for, model, delivery, asked, said):
    notes = _target_notes(
        lambda r, ev: run_tune(request_for(**r), events=ev),
        model=model,
        method="lora",
        delivery=delivery,
        adapter_targets=asked,
    )

    if said is None:
        assert notes == []
    else:
        assert len(notes) == 1
        assert notes[0]["message"].startswith(f"adapter targets {said}")
        assert notes[0]["adapter_targets"] == said


@pytest.mark.parametrize("model", ["ibm-granite/granite-4.1-3b", "google/gemma-4-E4B-it"])
def test_no_target_set_is_reported_for_a_run_adapter_delivery_refuses(trainer, request_for, model):
    """The note describes a base the run could use; a refused run has none."""
    notes = _target_notes(
        lambda r, ev: run_tune(request_for(**r), events=ev),
        model=model,
        method="lora",
        delivery="adapter",
    )

    assert notes == []
    assert trainer.calls == []


@pytest.mark.parametrize(("asked", "declared"), [(None, None), ("attention", "attention")])
def test_the_record_says_whether_the_target_set_was_asked(request_for, trainer, asked, declared):
    result = run_tune(request_for(method="lora", delivery="adapter", adapter_targets=asked))

    record = result.as_dict()["request"]
    assert record["adapter_targets_declared"] == declared
    assert record["lora_targets"] == list(SEVEN if asked is None else SEVEN[:4])


def test_the_two_defaults_agree_for_every_family_with_slots():
    """tune's adapter and convert's base must cover the same projections by default."""
    from litetune import models
    from litetune.lora_export import default_mlp_slots
    from litetune.tune import default_adapter_targets

    families = [r for r in models.RULES if r.lora_slots_exporter is not None]
    assert families
    for rules in families:
        assert rules.lora_mlp_default == default_mlp_slots(rules, 16), rules.family
        assert default_mlp_slots(rules, 0) is False
    for model, expected in [
        ("google/gemma-3-270m-it", "all"),
        ("google/functiongemma-270m-it", "all"),
        ("Qwen/Qwen3.5-0.8B", "all"),
        ("google/gemma-4-E2B-it", "attention"),
    ]:
        rules = models.identify(model)
        assert rules is not None
        assert default_adapter_targets(model) == ("all" if rules.lora_mlp_default else "attention")
        assert default_adapter_targets(model) == expected
    # A model without rules is refused by adapter delivery whichever set it gets; the
    # default does not decide that refusal.
    assert models.identify("ibm-granite/granite-4.1-3b").lora_slots_exporter is None
    assert default_adapter_targets("not-a-family/at-all") == "all"


def test_adapter_delivery_refuses_a_full_fine_tune_and_other_projections(request_for):
    with pytest.raises(TuneError, match="--method lora"):
        request_for(method="full", delivery="adapter")
    with pytest.raises(TuneError, match="the two sets a base exported with LoRA slots"):
        request_for(method="lora", delivery="adapter", lora_targets=("q_proj", "gate_proj"))
    with pytest.raises(TuneError, match="delivery must be one of"):
        request_for(method="lora", delivery="sideloaded")


def test_adapter_delivery_is_refused_for_a_family_without_a_slotted_export(trainer, request_for):
    """Refused before provisioning: litetune exports no base with slots for granite."""
    result = run_tune(
        request_for(model="ibm-granite/granite-4.1-3b", method="lora", delivery="adapter")
    )

    check = check_named(result, "the adapter can be delivered at session level")
    assert check.outcome is Outcome.FAILED
    assert "--delivery merged" in check.detail
    assert (
        "gemma-4-e2b, functiongemma, gemma-3-text, qwen-3.5, qwen-3, qwen-2.5, minicpm5"
        in check.detail
    )
    assert trainer.calls == []


EXPORT_HF_FAMILIES = [
    "Qwen/Qwen3-0.6B",
    "Qwen/Qwen2.5-0.5B-Instruct",
    "openbmb/MiniCPM5-1B",
    "Qwen/Qwen3.5-0.8B",
]


@pytest.mark.parametrize("targets", ["attention", "all"])
@pytest.mark.parametrize("model", EXPORT_HF_FAMILIES)
def test_adapter_delivery_trains_a_family_exported_through_export_hf(
    trainer, request_for, model, targets
):
    """Their bases get attention slots, and the MLP's with --lora-slot-targets all, through
    export_hf, so both target sets train."""
    result = run_tune(
        request_for(model=model, method="lora", delivery="adapter", adapter_targets=targets)
    )

    names = [c.name for c in result.checks.checks]
    assert "the adapter can be delivered at session level" not in names
    assert trainer.calls != []


def test_adapter_delivery_trains_gemma_4_e2b_s_attention(trainer, request_for):
    result = run_tune(request_for(model="google/gemma-4-E2B-it", method="lora", delivery="adapter"))

    names = [c.name for c in result.checks.checks]
    assert "the adapter can be delivered at session level" not in names
    assert trainer.calls != []


def test_gemma_4_e2b_s_mlp_adapter_is_refused_before_training(trainer, request_for):
    """Its base gets attention slots only: the KV-shared layers' MLP is twice as wide."""
    result = run_tune(
        request_for(
            model="google/gemma-4-E2B-it", method="lora", delivery="adapter", adapter_targets="all"
        )
    )

    check = check_named(result, "the adapter can be delivered at session level")
    assert check.outcome is Outcome.FAILED
    assert "use_double_wide_mlp" in check.detail
    assert "--adapter-targets attention" in check.detail
    assert trainer.calls == []


@pytest.mark.parametrize("model", ["google/gemma-4-E4B-it", "google/gemma-4-26b-a4b-it"])
def test_gemma_4_variants_never_exported_with_slots_are_refused(trainer, request_for, model):
    result = run_tune(request_for(model=model, method="lora", delivery="adapter"))

    assert check_named(result, "the adapter can be delivered at session level").outcome is (
        Outcome.FAILED
    )
    assert trainer.calls == []


def test_the_adapter_reference_is_the_base_reloaded_in_float32_with_the_adapter(
    request_for, stub_env
):
    """Merging the bf16-trained model would round W + BA to bf16; the slotted
    base computes the checkpoint's own W plus a float32 BA, so that is what the
    reference has to be."""
    request = request_for(method="lora", delivery="adapter")
    proc = run_real_script(
        request,
        stub_env,
        stub_modules=[
            "model.layers.0.self_attn.q_proj",
            "model.layers.0.self_attn.o_proj",
        ],
    )
    assert proc.returncode == 0, proc.stderr

    log = stub_log(stub_env)
    loads = [e for e in log if e["event"] == "load"]
    assert loads[-1]["kwargs"]["dtype"] == "float32"
    assert any(e["event"] == "peft_load" for e in log)
    assert [e["from"] for e in log if e["event"] == "merge"] == ["reloaded"]
    record = json.loads((request.output_dir / "model" / "litetune.json").read_text("utf-8"))
    assert record["delivery"] == "adapter"
    assert record["merge_dtype"] == "float32"
    # Which adapter the reference merged: what a LoRA file's source_sha256 is checked against.
    adapter_file = request.output_dir / "adapter" / "adapter_model.safetensors"
    assert record["adapter_sha256"] == hash_file(adapter_file)


def test_an_adapter_records_the_revision_it_was_trained_on_without_revision(request_for, stub_env):
    """No --revision: the record names the commit the base resolved to (audit 2), in the
    model's record and in the one the adapter carries, which `convert --for-base` reads."""
    from litetune.lora_export import ADAPTER_RECORD

    request = request_for(method="lora", delivery="adapter")
    proc = run_real_script(request, stub_env, stub_modules=["model.layers.0.self_attn.q_proj"])
    assert proc.returncode == 0, proc.stderr

    record = json.loads((request.output_dir / "model" / "litetune.json").read_text("utf-8"))
    assert record["base_model_revision"] == "c0ffee"
    carried = json.loads((request.output_dir / "adapter" / ADAPTER_RECORD).read_text("utf-8"))
    assert carried == {
        "base_model": request.model,
        "base_model_revision": "c0ffee",
        "delivery": "adapter",
        "merge_dtype": "float32",
        "adapter_sha256": record["adapter_sha256"],
    }
    metrics = json.loads((request.output_dir / "metrics.json").read_text("utf-8"))
    assert metrics["base_model_revision"] == "c0ffee"
    # The float32 reference is merged onto the commit the records name, not `main` again.
    loads = [e for e in stub_log(stub_env) if e["event"] == "load"]
    assert loads[-1]["kwargs"]["dtype"] == "float32"
    assert loads[-1]["kwargs"]["revision"] == "c0ffee"


def test_an_adapter_whose_base_resolved_to_no_revision_is_refused(request_for, stub_env):
    request = request_for(method="lora", delivery="adapter")
    proc = run_real_script(
        request,
        stub_env,
        stub_modules=["model.layers.0.self_attn.q_proj"],
        extra_env={"LITETUNE_STUB_COMMIT": ""},
    )

    assert proc.returncode != 0
    assert RUN_REFUSED_MARKER in proc.stderr and "no revision" in proc.stderr
    assert not (request.output_dir / "adapter").exists()


@pytest.mark.parametrize("revision", [None, "a" * 40])
def test_adapter_delivery_from_a_directory_that_names_no_revision_is_refused_up_front(
    trainer, request_for, tmp_path, revision
):
    """A local directory carries no Hub revision, and transformers ignores --revision for one:
    the record would name none, or one the weights were not loaded at."""
    local = tmp_path / "my-gemma"
    local.mkdir()
    (local / "config.json").write_text('{"model_type": "gemma3_text"}', encoding="utf-8")

    result = run_tune(
        request_for(model=str(local), method="lora", delivery="adapter", revision=revision)
    )

    check = check_named(result, "the adapter can be delivered at session level")
    assert check.outcome is Outcome.FAILED
    assert "names no revision" in check.detail and "snapshots" in check.detail
    assert trainer.calls == []


def test_a_merged_delivery_merges_the_trained_model_as_before(request_for, stub_env):
    request = request_for(method="lora")
    proc = run_real_script(request, stub_env, stub_modules=["model.layers.0.self_attn.q_proj"])
    assert proc.returncode == 0, proc.stderr

    log = stub_log(stub_env)
    assert [e["from"] for e in log if e["event"] == "merge"] == ["adapter"]
    record = json.loads((request.output_dir / "model" / "litetune.json").read_text("utf-8"))
    assert record["delivery"] == "merged"
    assert record["merge_dtype"] == record_dtype(request)
    assert record["adapter_sha256"] is None


def record_dtype(request):
    return request.config(Path("m.json"))["dtype"]


# ---------------------------------------------------------------------------
# Resuming a stopped run (issue #133)
# ---------------------------------------------------------------------------
#
# The stub optimiser folds every step's gradient -- made from the batch's
# targets and a draw from the stub torch generator -- into a moment and the
# weights, so a resume that restored the wrong order, the wrong generator, the
# wrong optimiser state or the wrong position trains different weights, and
# `trained_weights` differs.

_VARYING_LOSS = {"LITETUNE_STUB_VARYING_LOSS": "1"}


def trained_weights(request: TuneRequest) -> dict:
    """The stub weights `save_pretrained` wrote, by file: what a run trained."""
    out = {}
    for directory in (request.model_dir, request.adapter_dir):
        if directory is None:
            continue
        for name in ("full.json", "adapter.json", "merged.json"):
            if (directory / name).is_file():
                out[f"{directory.name}/{name}"] = json.loads((directory / name).read_text("utf-8"))
    assert out, "the run wrote no weights"
    return out


def run_metrics(request: TuneRequest) -> dict:
    return json.loads((request.output_dir / "metrics.json").read_text(encoding="utf-8"))


def stop_at(request: TuneRequest, stub_env, crash_at: int, every: int = 2, **kwargs) -> None:
    """Run the script and kill it during its `crash_at`-th optimiser step."""
    env = {**_VARYING_LOSS, "LITETUNE_STUB_CRASH_AT_STEP": str(crash_at)}
    proc = run_real_script(request, stub_env, extra_env=env, checkpoint_every=every, **kwargs)
    assert proc.returncode == 9, proc.stderr
    assert not (request.output_dir / "metrics.json").exists()


@pytest.mark.parametrize(
    ("method", "every", "crash_at", "resumed_from"),
    [
        # Two epochs of five steps. A step checkpoint every two: 2, 4, then
        # the epoch end at 5, then 6. Killed during step 8, it resumes after
        # 6, part way into the second epoch.
        pytest.param("lora", 2, 8, 6, id="lora-mid-epoch-2"),
        pytest.param("lora", 2, 3, 2, id="lora-mid-epoch-1"),
        # Epoch ends only: after 5, before the second epoch shuffles.
        pytest.param("lora", 0, 7, 5, id="lora-epoch-end"),
        pytest.param("full", 3, 5, 3, id="full-mid-epoch-1"),
    ],
)
def test_a_resumed_run_trains_the_weights_an_uninterrupted_run_trains(
    request_for, stub_env, tmp_path, method, every, crash_at, resumed_from
):
    common = {"method": method, "epochs": 2, "batch_size": 8}
    whole = request_for(output_dir=tmp_path / "whole", **common)
    proc = run_real_script(whole, stub_env, extra_env=_VARYING_LOSS, checkpoint_every=every)
    assert proc.returncode == 0, proc.stderr

    stopped = request_for(output_dir=tmp_path / "stopped", **common)
    stop_at(stopped, stub_env, crash_at, every)
    saved = read_checkpoint(stopped.checkpoint_dir)
    assert saved is not None
    assert saved.step == resumed_from
    # Only the latest is kept.
    assert sorted(p.name for p in stopped.checkpoint_dir.iterdir()) == [
        "LATEST",
        f"step-{resumed_from:08d}",
    ]

    resumed = replace(stopped, resume=True)
    proc = run_real_script(resumed, stub_env, extra_env=_VARYING_LOSS, checkpoint_every=every)
    assert proc.returncode == 0, proc.stderr

    assert trained_weights(resumed) == trained_weights(whole)
    whole_metrics, resumed_metrics = run_metrics(whole), run_metrics(resumed)
    # Every epoch's loss, those trained before the stop included, to the bit.
    assert resumed_metrics["epochs"] == whole_metrics["epochs"]
    assert [e["epoch"] for e in resumed_metrics["epochs"]] == [1, 2]
    assert resumed_metrics["resumed_at_steps"] == [resumed_from]
    assert whole_metrics["resumed_at_steps"] == []
    # The loss does follow the batches: the comparison above is not of constants.
    assert len({e["loss"] for e in whole_metrics["epochs"]}) == 2


@pytest.mark.parametrize(
    ("epochs", "every", "checkpoints"),
    [
        # Five steps an epoch, two epochs: the two epoch ends.
        (2, 0, 2),
        # Step 2, 4, the epoch end at 5, then 6, 8 and the end at 10 -- and
        # not a second one at 10, where the epoch end saves anyway.
        (2, 2, 6),
        # Every fifth step is an epoch's last: epoch ends only.
        (2, 5, 2),
        # 2.5 epochs: five steps, five, then three of the third (2.5 rounded
        # up), which ends on its step limit rather than its last batch. Every
        # step but the three epoch ends gets one, and each epoch end one more:
        # 10 + 3.
        (2.5, 1, 13),
    ],
)
def test_checkpoints_are_taken_at_epoch_ends_and_every_few_steps(
    request_for, stub_env, epochs, every, checkpoints
):
    request = request_for(method="lora", epochs=epochs, batch_size=8)
    proc = run_real_script(request, stub_env, checkpoint_every=every)
    assert proc.returncode == 0, proc.stderr
    # Each checkpoint makes three torch.save calls: weights, optimiser, generators.
    saves = sum(e["event"] == "torch_save" for e in stub_log(stub_env))
    assert saves == 3 * checkpoints


def test_the_comparison_tells_a_different_run_apart(request_for, stub_env, tmp_path):
    # The control for the test above: another seed, the same everything else,
    # trains other weights in this stub.
    first = request_for(output_dir=tmp_path / "a", method="lora", epochs=2)
    other = request_for(output_dir=tmp_path / "b", method="lora", epochs=2, seed=1)
    for request in (first, other):
        assert run_real_script(request, stub_env).returncode == 0
    assert trained_weights(first) != trained_weights(other)


def test_keeping_checkpoints_changes_nothing_the_run_trains(request_for, stub_env, tmp_path):
    kept = request_for(output_dir=tmp_path / "kept", method="lora", epochs=2)
    none = request_for(output_dir=tmp_path / "none", method="lora", epochs=2)
    proc = run_real_script(kept, stub_env, extra_env=_VARYING_LOSS, checkpoint_every=1)
    assert proc.returncode == 0, proc.stderr
    # A config from before checkpoints, which shuffled `examples` itself.
    proc = run_real_script(none, stub_env, extra_env=_VARYING_LOSS, no_checkpoint=True)
    assert proc.returncode == 0, proc.stderr
    assert trained_weights(kept) == trained_weights(none)
    assert run_metrics(kept)["epochs"] == run_metrics(none)["epochs"]
    assert run_metrics(none)["resumed_at_steps"] is None
    assert not none.checkpoint_dir.exists()


def test_a_run_stopped_twice_resumes_twice(request_for, stub_env, tmp_path):
    common = {"method": "lora", "epochs": 2, "batch_size": 8}
    whole = request_for(output_dir=tmp_path / "whole", **common)
    assert run_real_script(whole, stub_env, extra_env=_VARYING_LOSS).returncode == 0

    stopped = request_for(output_dir=tmp_path / "stopped", **common)
    stop_at(stopped, stub_env, 3)
    resumed = replace(stopped, resume=True)
    # The second process starts after step 2; its third step is step 5.
    stop_at(resumed, stub_env, 3)
    assert read_checkpoint(stopped.checkpoint_dir).step == 4
    proc = run_real_script(resumed, stub_env, extra_env=_VARYING_LOSS, checkpoint_every=2)
    assert proc.returncode == 0, proc.stderr

    assert trained_weights(resumed) == trained_weights(whole)
    assert run_metrics(resumed)["epochs"] == run_metrics(whole)["epochs"]
    assert run_metrics(resumed)["resumed_at_steps"] == [2, 4]


def test_a_run_killed_while_writing_a_checkpoint_resumes_from_the_one_before(
    request_for, stub_env, tmp_path
):
    common = {"method": "lora", "epochs": 2, "batch_size": 8}
    whole = request_for(output_dir=tmp_path / "whole", **common)
    assert run_real_script(whole, stub_env, extra_env=_VARYING_LOSS).returncode == 0

    stopped = request_for(output_dir=tmp_path / "stopped", **common)
    # Each checkpoint makes three torch.save calls (weights, optimiser,
    # generators): the fifth is the second file of step 4's, half written
    # when the process dies.
    proc = run_real_script(
        stopped,
        stub_env,
        extra_env={**_VARYING_LOSS, "LITETUNE_STUB_CRASH_IN_SAVE": "5"},
        checkpoint_every=2,
    )
    assert proc.returncode == 9, proc.stderr
    root = stopped.checkpoint_dir
    assert (root / "LATEST").read_text(encoding="utf-8") == "step-00000002"
    (partial,) = root.glob("step-00000004.partial-*")
    assert (partial / "optimiser.pt").read_bytes() == b"half"
    assert read_checkpoint(root).step == 2

    resumed = replace(stopped, resume=True)
    proc = run_real_script(resumed, stub_env, extra_env=_VARYING_LOSS, checkpoint_every=2)
    assert proc.returncode == 0, proc.stderr
    assert trained_weights(resumed) == trained_weights(whole)
    # The half-written snapshot is incomplete, so never the run's to remove:
    # it stays. Of the run's own, the last, the run's end, is left for
    # `run_tune` to remove.
    assert partial.is_dir()
    assert sorted(p.name for p in root.iterdir() if p != partial) == ["LATEST", "step-00000010"]


def test_the_checkpoint_holds_the_position_and_the_state_to_resume(request_for, stub_env, tmp_path):
    request = request_for(method="lora", epochs=2, batch_size=8)
    stop_at(request, stub_env, 8)
    snapshot = read_checkpoint(request.checkpoint_dir).snapshot
    state = json.loads((snapshot / "state.json").read_text(encoding="utf-8"))
    assert (state["step"], state["steps"], state["epoch_index"], state["epoch_steps"]) == (
        6,
        10,
        1,
        1,
    )
    assert state["shuffled"] is True
    assert sorted(state["order"]) == list(range(40))
    assert [e["epoch"] for e in state["epochs"]] == [1]
    assert state["device"] == "cpu"
    assert state["python_random"][0] == 3
    assert {p.name for p in snapshot.iterdir()} == {
        "weights.pt",
        "optimiser.pt",
        "rng.pt",
        "state.json",
        "manifest.json",
    }
    manifest = json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["data_sha256"] == hash_file(request.data)
    assert manifest["method"] == "lora"
    assert manifest["spec"]["learning_rate"] == request.rate
    # Read back with torch.load's weights_only, onto the CPU.
    resumed = replace(request, resume=True)
    assert run_real_script(resumed, stub_env).returncode == 0
    loads = [e for e in stub_log(stub_env) if e["event"] == "torch_load"]
    assert len(loads) == 3
    assert all(e["weights_only"] is True and e["map_location"] == "cpu" for e in loads)
    assert [e["steps"] for e in stub_log(stub_env) if e["event"] == "optimiser_load"] == [6]


def test_a_resumed_run_continues_the_progress_count(request_for, stub_env, tmp_path):
    from litetune.progress import ProgressRecord

    request = request_for(method="lora", epochs=2, batch_size=8)
    stop_at(request, stub_env, 8)
    progress = request.output_dir / "progress.jsonl"
    proc = run_real_script(
        replace(request, resume=True), stub_env, extra_env=_VARYING_LOSS, progress_out=progress
    )
    assert proc.returncode == 0, proc.stderr

    records = [ProgressRecord.parse(line) for line in progress.read_text().splitlines()]
    # The first step this process took is step 7 of 10, in epoch 2, and
    # every record says the run started this process after step 6.
    assert (records[0].epoch, records[0].step, records[0].steps) == (2, 7, 10)
    assert {r.from_step for r in records} == {6}
    assert [(r.epoch, r.step) for r in records if r.epoch_end] == [(2, 10)]
    assert records[-1].loss == run_metrics(request)["epochs"][-1]["loss"]


def test_the_script_refuses_a_checkpoint_written_with_other_settings(
    request_for, stub_env, tmp_path
):
    request = request_for(method="lora", epochs=2)
    stop_at(request, stub_env, 3)
    proc = run_real_script(replace(request, resume=True, learning_rate=1e-3), stub_env)
    assert script_refusal(proc).startswith("the checkpoint in ")
    assert "with other settings than this one" in proc.stderr
    assert not (request.output_dir / "metrics.json").exists()


def test_the_script_refuses_to_resume_without_a_checkpoint(request_for, stub_env):
    proc = run_real_script(request_for(resume=True), stub_env)
    assert "there is no checkpoint to resume from" in script_refusal(proc)


def script_refusal(proc: subprocess.CompletedProcess) -> str:
    """The reason the script refused its checkpoint, asserting that it did."""
    from litetune.tune import REFUSED_EXIT, _script_refusal

    assert proc.returncode == REFUSED_EXIT, proc.stderr
    reason = _script_refusal(proc.stderr)
    assert reason is not None, proc.stderr
    return reason


# -- the parent ---------------------------------------------------------------


def test_the_config_carries_the_checkpoint_and_its_manifest(trainer, request_for, train_data):
    from litetune import __version__

    result = run_tune(request_for())

    assert result.ok
    checkpoint = trainer.configs[0]["checkpoint"]
    assert checkpoint["dir"] == str(result.request.output_dir / CHECKPOINT_DIR_NAME)
    assert (checkpoint["every"], checkpoint["resume"]) == (CHECKPOINT_EVERY, False)
    assert CHECKPOINT_EVERY == 200
    manifest = checkpoint["manifest"]
    assert manifest["data_sha256"] == hash_file(train_data)
    assert manifest["litetune_version"] == __version__
    assert manifest["script_sha256"].startswith("sha256:")
    assert manifest["spec"]["learning_rate"] == result.request.rate
    # Paths and observations of the machine are not what a run is.
    for key in ("data", "checkpoint", "metrics_out", "model_dir", "host", "device_probe"):
        assert key not in manifest["spec"]
    assert result.as_dict()["request"]["checkpoint"]["every"] == CHECKPOINT_EVERY


def test_a_finished_run_removes_its_checkpoint_and_nothing_else(trainer, request_for):
    request = request_for()
    claim(request.output_dir)
    beside = request.output_dir / "checkpoint-notes.txt"
    kept = request.output_dir / "keep" / "file.txt"
    kept.parent.mkdir(parents=True)
    beside.write_text("mine", encoding="utf-8")
    kept.write_text("mine", encoding="utf-8")

    result = run_tune(request)

    assert result.ok
    assert not request.checkpoint_dir.exists()
    assert beside.read_text(encoding="utf-8") == "mine"
    assert kept.read_text(encoding="utf-8") == "mine"
    assert (request.model_dir / "model.safetensors").is_file()


def test_a_checkpoint_that_cannot_be_removed_is_said(trainer, request_for, monkeypatch, caplog):
    from litetune import tune

    def refuse(path):
        raise OSError("busy")

    monkeypatch.setitem(tune._OWNED, "remove_snapshot", refuse)
    with caplog.at_level("WARNING", logger="litetune.tune"):
        result = run_tune(request_for())

    assert result.ok
    (said,) = [text for text in result.limitations if "could not be removed" in text]
    # Where, and why, and what happens until it is gone.
    assert f"{result.request.checkpoint_dir} (OSError: busy)" in said
    assert "until it is gone, the next run into this directory is refused" in said
    assert "could not remove" in caplog.text


def _foreign_entries(root: Path, tmp_path: Path) -> list[Path]:
    """What a checkpoint directory may hold that no run wrote: a directory of
    the user's, one under a snapshot's name with other files, and a link."""
    (root / "notes").mkdir(parents=True, exist_ok=True)
    (root / "notes" / "mine.txt").write_text("keep", encoding="utf-8")
    (root / "step-00000099").mkdir()
    (root / "step-00000099" / "results.csv").write_text("keep", encoding="utf-8")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "weights.pt").write_bytes(b"x")
    (root / "step-00000098").symlink_to(elsewhere, target_is_directory=True)
    return [
        root / "notes" / "mine.txt",
        root / "step-00000099" / "results.csv",
        elsewhere / "weights.pt",
    ]


def test_a_resume_beside_entries_no_run_wrote_is_refused_and_leaves_them(
    trainer, request_for, tmp_path
):
    # A pointer and a manifest that match do not make the rest of the
    # directory the run's: what the record does not list refuses the resume.
    trainer.returncode = -9
    trainer.checkpoint_step = 3
    stopped = run_tune(request_for())
    root = stopped.request.checkpoint_dir
    kept = _foreign_entries(root, tmp_path)
    trainer.returncode = 0

    resumed = run_tune(request_for(resume=True))

    refused = check_named(resumed, OUTPUT_DIR_CHECK)
    assert refused.outcome is Outcome.UNCHECKED
    assert str(root / "notes") in refused.detail
    assert all(path.exists() for path in kept)
    assert (root / "LATEST").exists()


def test_the_script_replaces_only_its_own_snapshots(request_for, stub_env, tmp_path):
    request = request_for(method="lora", epochs=2)
    kept = _foreign_entries(request.checkpoint_dir, tmp_path)

    proc = run_real_script(request, stub_env, checkpoint_every=1)

    assert proc.returncode == 0, proc.stderr
    assert all(path.exists() for path in kept)
    own = sorted(p.name for p in request.checkpoint_dir.glob("step-*") if p.name < "step-00000098")
    assert own == ["step-00000010"]


def test_an_existing_checkpoint_is_refused_without_resume(trainer, request_for):
    request = request_for()
    leave_checkpoint(request.checkpoint_dir, 3, {"model": "x"})

    result = run_tune(request)

    assert result.outcome is Outcome.FAILED
    check = check_named(result, RESUME_CHECK)
    assert check.outcome is Outcome.FAILED
    assert RESUME_FLAG in check.detail
    assert "step 3 of 10" in check.detail
    assert trainer.configs == []
    assert (request.checkpoint_dir / "LATEST").is_file()


def test_resume_without_a_checkpoint_is_refused(trainer, request_for):
    result = run_tune(request_for(resume=True))

    assert result.outcome is Outcome.FAILED
    check = check_named(result, RESUME_CHECK)
    assert RESUME_FLAG in check.detail
    assert "there is none" in check.detail
    assert trainer.calls == []


@pytest.mark.parametrize("partial", [True, False])
def test_a_checkpoint_directory_without_a_pointer_is_refused_and_left_alone(
    trainer, request_for, partial
):
    request = request_for(resume=partial)
    claim(request.output_dir)
    stray = request.checkpoint_dir / "step-00000002.partial" / "weights.pt"
    stray.parent.mkdir(parents=True)
    stray.write_bytes(b"half")

    record(request.output_dir)
    result = run_tune(request)

    check = check_named(result, RESUME_CHECK)
    assert check.outcome is Outcome.FAILED
    assert "no complete checkpoint" in check.detail
    assert stray.read_bytes() == b"half"
    assert trainer.configs == []


def test_an_empty_checkpoint_directory_is_no_checkpoint(trainer, request_for):
    request = request_for()
    claim(request.output_dir)
    request.checkpoint_dir.mkdir(parents=True)
    record(request.output_dir)
    assert run_tune(request).ok


def test_an_unreadable_checkpoint_is_refused(trainer, request_for):
    request = request_for(resume=True)
    snapshot = leave_checkpoint(request.checkpoint_dir, 3, {})
    (snapshot / "state.json").write_text("{", encoding="utf-8")

    record(request.output_dir)
    result = run_tune(request)

    check = check_named(result, RESUME_CHECK)
    assert "could not be read" in check.detail
    assert trainer.configs == []


def test_a_stopped_run_names_its_checkpoint_and_resume_continues_it(trainer, request_for):
    trainer.returncode = -9
    trainer.write_model = False
    trainer.write_metrics = False
    trainer.checkpoint_step = 3
    seen: list = []
    events = EventStream(echo_json=False)
    events.subscribe(seen.append)

    stopped = run_tune(request_for(), events=events)

    assert stopped.outcome is Outcome.UNCHECKED
    (note,) = [t for t in stopped.limitations if RESUME_FLAG in t]
    assert "step 3 of 5" in note
    assert any(e.kind == "note" and RESUME_FLAG in e.data["message"] for e in seen)
    assert (stopped.request.checkpoint_dir / "LATEST").is_file()

    trainer.returncode = 0
    trainer.write_model = True
    trainer.write_metrics = True
    trainer.metrics_extra = {"resumed_at_steps": [3]}
    resumed = run_tune(request_for(resume=True))

    assert resumed.ok
    passed = check_named(resumed, RESUME_CHECK)
    assert passed.outcome is Outcome.PASSED
    assert "step 3 of 5" in passed.detail
    assert trainer.configs[-1]["checkpoint"]["resume"] is True
    assert resumed.metrics.resumed_at_steps == (3,)
    assert resumed.as_dict()["metrics"]["resumed_at_steps"] == [3]
    assert not resumed.request.checkpoint_dir.exists()


@pytest.mark.parametrize("ending", ["failed", "timeout"])
def test_a_failed_or_timed_out_run_keeps_its_checkpoint(trainer, request_for, monkeypatch, ending):
    if ending == "failed":
        trainer.returncode = 1
        trainer.stderr = "ValueError: something"
    else:
        # The script leaves a checkpoint, then the timeout kills it.
        def leave_then_time_out(args, timeout=3600, **kwargs):
            if FakeTrainer.is_probe(args):
                return trainer.probe_result(args)
            config = json.loads(Path(args[2]).read_text(encoding="utf-8"))
            leave_checkpoint(Path(config["checkpoint"]["dir"]), 4, config["checkpoint"]["manifest"])
            raise subprocess.TimeoutExpired(args, timeout)

        monkeypatch.setattr(envs.StageEnv, "run", staticmethod(leave_then_time_out))
    request = request_for()

    result = run_tune(request)

    assert not result.ok
    assert any(RESUME_FLAG in t for t in result.limitations)
    assert read_checkpoint(request.checkpoint_dir) is not None


@pytest.mark.parametrize(
    ("change", "named"),
    [
        ({"learning_rate": 1e-3}, "learning_rate"),
        ({"epochs": 2.0}, "epochs"),
        ({"seed": 7}, "seed"),
        ({"method": "lora"}, "method"),
        ({"batch_size": 4}, "batch_size"),
        ({"max_seq_length": 512}, "max_seq_length"),
    ],
)
def test_resume_refuses_a_checkpoint_from_other_arguments(trainer, request_for, change, named):
    trainer.returncode = -9
    run_tune(request_for())
    trainer.returncode = 0

    result = run_tune(request_for(resume=True, **change))

    check = check_named(result, RESUME_CHECK)
    assert check.outcome is Outcome.FAILED
    assert named in [d.split(":")[0] for d in check.observed["differences"]]
    assert f"{named}: " in check.detail
    assert len(trainer.configs) == 1
    assert (result.request.checkpoint_dir / "LATEST").is_file()


def test_resume_refuses_a_checkpoint_of_other_data(trainer, request_for, train_data):
    trainer.returncode = -9
    run_tune(request_for())
    trainer.returncode = 0
    with train_data.open("a", encoding="utf-8") as handle:
        handle.write(train_data.read_text(encoding="utf-8").splitlines()[0] + "\n")

    result = run_tune(request_for(resume=True))

    check = check_named(result, RESUME_CHECK)
    assert check.outcome is Outcome.FAILED
    # The digest, and here the prompt-mode evidence, which counts the rows.
    assert "data_sha256" in [d.split(":")[0] for d in check.observed["differences"]]
    assert len(trainer.configs) == 1


def test_resume_refuses_a_checkpoint_of_another_litetune(trainer, request_for, monkeypatch):
    from litetune import tune as tune_module

    trainer.returncode = -9
    run_tune(request_for())
    trainer.returncode = 0
    monkeypatch.setattr(tune_module, "__version__", "99.0.0")

    result = run_tune(request_for(resume=True))

    differences = check_named(result, RESUME_CHECK).observed["differences"]
    assert [d.split(":")[0] for d in differences] == ["litetune_version"]


def test_manifest_differences_name_each_field_once():
    saved = {"model": "a", "method": "lora", "spec": {"model": "a", "seed": 0, "epochs": 1}}
    current = {"model": "b", "method": "lora", "spec": {"model": "b", "seed": 1, "epochs": 1}}
    assert manifest_differences(saved, current) == [
        'model: "a" in the checkpoint, "b" now',
        "seed: 0 in the checkpoint, 1 now",
    ]
    assert manifest_differences(saved, saved) == []


def test_the_cli_refuses_a_checkpoint_then_resumes_it(trainer, train_data, tmp_path, capsys):
    from litetune.cli import main

    out = tmp_path / "tuned"
    argv = [
        "tune",
        "--model",
        "google/functiongemma-270m-it",
        "--data",
        str(train_data),
        "--output-dir",
        str(out),
        "--prompt-mode",
        "prerendered",
    ]
    trainer.returncode = -9
    assert main(argv) != 0
    trainer.returncode = 0
    # Run again without the flag: refused, naming it, and nothing trained.
    assert main(argv) == OUTCOME_EXIT_CODES[Outcome.FAILED]
    assert len(trainer.configs) == 1
    capsys.readouterr()
    trainer.metrics_extra = {"resumed_at_steps": [5]}
    assert main([*argv, "--resume"]) == 0
    captured = capsys.readouterr()
    shown = captured.out + captured.err
    assert "resuming from step 5 of 5" in shown
    assert "resumed from a checkpoint after step 5" in shown
    assert [c["checkpoint"]["resume"] for c in trainer.configs] == [False, True]
    assert not (out / CHECKPOINT_DIR_NAME).exists()


# -- what the base resolved to, and the script's own refusals -------------------


def test_a_base_whose_commit_moved_is_refused_by_the_script(request_for, stub_env):
    request = request_for(method="lora", epochs=2)
    stop_at(request, stub_env, 3)
    snapshot = read_checkpoint(request.checkpoint_dir).snapshot
    state = json.loads((snapshot / "state.json").read_text(encoding="utf-8"))
    assert state["base"] == {"commit": "c0ffee"}

    proc = run_real_script(
        replace(request, resume=True), stub_env, extra_env={"LITETUNE_STUB_COMMIT": "beef"}
    )

    reason = script_refusal(proc)
    assert '/commit was "c0ffee" and is "beef" now' in reason
    assert f"remove {request.checkpoint_dir}" in reason
    assert not (request.output_dir / "metrics.json").exists()


def test_a_local_base_whose_files_changed_is_refused_by_the_script(request_for, stub_env, tmp_path):
    base = tmp_path / "base"
    (base / "sub").mkdir(parents=True)
    (base / "config.json").write_text("{}", encoding="utf-8")
    (base / "sub" / "weights.bin").write_bytes(b"one")
    request = request_for(model=str(base), method="lora", epochs=2)
    stop_at(request, stub_env, 3)
    (base / "sub" / "weights.bin").write_bytes(b"two")

    reason = script_refusal(run_real_script(replace(request, resume=True), stub_env))

    assert "/local_files_sha256/sub/weights.bin was " in reason
    # The same files resume.
    (base / "sub" / "weights.bin").write_bytes(b"one")
    proc = run_real_script(replace(request, resume=True), stub_env)
    assert proc.returncode == 0, proc.stderr


def test_a_device_the_probe_could_not_name_is_compared_by_the_script(request_for, stub_env):
    # No device from the parent: the script falls back to cuda while there is
    # one, and to the CPU once there is not. Both manifests say `null`.
    request = request_for(method="lora", epochs=2)
    stop_at(request, stub_env, 3, cuda=True)
    assert read_checkpoint(request.checkpoint_dir).manifest["device"] is None

    reason = script_refusal(run_real_script(replace(request, resume=True), stub_env))

    assert "was taken on cuda and this run is on cpu" in reason


def test_a_checkpoint_the_script_cannot_load_is_refused_with_removal_advice(request_for, stub_env):
    request = request_for(method="lora", epochs=2)
    stop_at(request, stub_env, 3)
    snapshot = read_checkpoint(request.checkpoint_dir).snapshot
    (snapshot / "weights.pt").write_bytes(b"not a pickle")

    reason = script_refusal(run_real_script(replace(request, resume=True), stub_env))

    assert "weights.pt could not be read (UnpicklingError" in reason
    assert f"remove {request.checkpoint_dir} to start from the beginning" in reason
    assert RESUME_FLAG not in reason


@pytest.mark.parametrize(
    ("where", "said"),
    [
        # The optimiser's state moving to the device runs out of memory.
        ("LITETUNE_STUB_OOM_ON_OPTIMISER_LOAD", "OutOfMemoryError: CUDA out of memory"),
        # Reading a file onto the host does.
        ("LITETUNE_STUB_OOM_ON_TORCH_LOAD", "DefaultCPUAllocator: not enough memory"),
    ],
)
def test_running_out_of_memory_while_resuming_is_not_a_refusal(request_for, stub_env, where, said):
    from litetune.tune import REFUSED_EXIT, _script_refusal

    request = request_for(method="lora", epochs=2)
    stop_at(request, stub_env, 3)

    proc = run_real_script(replace(request, resume=True), stub_env, extra_env={where: "1"})

    # Raised as in training, for the parent's out-of-memory handling; the
    # checkpoint is fine and is not to be removed.
    assert proc.returncode not in (0, REFUSED_EXIT), proc.stderr
    assert _script_refusal(proc.stderr) is None
    assert said in proc.stderr


def test_an_output_directory_inside_a_local_base_does_not_change_its_identity(
    request_for, stub_env, tmp_path
):
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text("{}", encoding="utf-8")
    request = request_for(model=str(base), method="lora", epochs=2, output_dir=base / "tuned")
    stop_at(request, stub_env, 3)
    saved = read_checkpoint(request.checkpoint_dir)
    assert saved is not None
    state = json.loads((saved.snapshot / "state.json").read_text(encoding="utf-8"))
    assert list(state["base"]["local_files_sha256"]) == ["config.json"]

    proc = run_real_script(replace(request, resume=True), stub_env)

    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize("ending", ["timeout", "killed"])
def test_checkpointing_that_stopped_is_said_when_the_run_then_stops(
    trainer, request_for, monkeypatch, ending
):
    from litetune.tune import CHECKPOINTS_STOPPED_MARKER

    said = (
        f"{CHECKPOINTS_STOPPED_MARKER}checkpoint not written at step 400: OSError: [Errno 28] "
        "No space left on device; training goes on without checkpoints\n"
    )
    if ending == "killed":
        trainer.returncode = -9
        trainer.stderr = said
        trainer.checkpoint_step = 200
        trainer.write_metrics = False
    else:

        def leave_then_time_out(args, timeout=3600, **kwargs):
            if FakeTrainer.is_probe(args):
                return trainer.probe_result(args)
            config = json.loads(Path(args[2]).read_text(encoding="utf-8"))
            leave_checkpoint(
                Path(config["checkpoint"]["dir"]), 200, config["checkpoint"]["manifest"], 1000
            )
            # What `StageEnv.run` salvages from the pipes on a timeout.
            raise subprocess.TimeoutExpired(args, timeout, output="", stderr=said)

        monkeypatch.setattr(envs.StageEnv, "run", staticmethod(leave_then_time_out))

    result = run_tune(request_for())

    (stopped,) = [t for t in result.limitations if t.startswith("checkpointing stopped")]
    assert "checkpoint not written at step 400: OSError: [Errno 28]" in stopped
    assert any("a checkpoint at step 200 of" in t for t in result.limitations)


def test_a_snapshot_missing_a_file_is_refused_by_the_script(request_for, stub_env):
    request = request_for(method="lora", epochs=2)
    stop_at(request, stub_env, 3)
    (read_checkpoint(request.checkpoint_dir).snapshot / "rng.pt").unlink()

    reason = script_refusal(run_real_script(replace(request, resume=True), stub_env))

    assert "is missing rng.pt" in reason


def test_the_parent_reports_a_script_refusal_as_a_refusal(trainer, request_for):
    from litetune.tune import REFUSED_EXIT, REFUSED_MARKER

    trainer.returncode = -9
    run_tune(request_for())
    trainer.returncode = REFUSED_EXIT
    trainer.stderr = f"some log line\n{REFUSED_MARKER}the base model has changed since then\n"
    trainer.write_model = False
    trainer.write_metrics = False

    result = run_tune(request_for(resume=True))

    assert result.outcome is Outcome.FAILED
    resumed = [c for c in result.checks.checks if c.name == RESUME_CHECK]
    assert [c.outcome for c in resumed] == [Outcome.PASSED, Outcome.FAILED]
    assert resumed[-1].detail == "the base model has changed since then"
    assert not [c for c in result.checks.checks if c.name == TRAINING_CHECK]
    # No advice to run --resume again: it would only be refused again.
    assert not [t for t in result.limitations if RESUME_FLAG in t]


def test_the_marker_without_the_refusal_exit_code_is_not_a_refusal(trainer, request_for):
    from litetune.tune import REFUSED_MARKER

    trainer.returncode = 1
    trainer.stderr = f"{REFUSED_MARKER}printed by something else\n"

    result = run_tune(request_for())

    # Not the checkpoint refusal, and not a fault the script named either.
    assert RESUME_CHECK not in [c.name for c in result.checks.checks]
    assert check_named(result, TRAINING_CHECK).outcome is Outcome.UNCHECKED


# -- the parent's own reading of a checkpoint ---------------------------------


def test_a_snapshot_with_an_empty_file_is_refused_before_anything_runs(trainer, request_for):
    request = request_for(resume=True)
    snapshot = leave_checkpoint(request.checkpoint_dir, 3, {"spec": {}})
    (snapshot / "optimiser.pt").write_bytes(b"")

    record(request.output_dir)
    result = run_tune(request)

    check = check_named(result, RESUME_CHECK)
    assert "missing optimiser.pt or has them empty" in check.detail
    assert trainer.configs == []


@pytest.mark.parametrize("manifest", ["[1, 2]", '{"spec": [1]}'])
def test_a_manifest_that_is_not_one_is_refused_not_a_crash(trainer, request_for, manifest):
    request = request_for(resume=True)
    snapshot = leave_checkpoint(request.checkpoint_dir, 3, {})
    (snapshot / "manifest.json").write_text(manifest, encoding="utf-8")

    record(request.output_dir)
    result = run_tune(request)

    assert "is not a checkpoint manifest" in check_named(result, RESUME_CHECK).detail
    assert trainer.configs == []


@pytest.mark.parametrize("name", ["../elsewhere", "..", "a/b"])
def test_a_pointer_that_leaves_the_directory_is_refused(trainer, request_for, name):
    request = request_for(resume=True)
    leave_checkpoint(request.output_dir / "elsewhere", 3, {})
    request.checkpoint_dir.mkdir(parents=True)
    (request.checkpoint_dir / "a" / "b").mkdir(parents=True)
    (request.checkpoint_dir / "LATEST").write_text(name, encoding="utf-8")

    record(request.output_dir)
    result = run_tune(request)

    assert "which is not a snapshot" in check_named(result, RESUME_CHECK).detail
    assert trainer.configs == []


@pytest.mark.parametrize(
    ("epoch_index", "step", "described"),
    [
        (1, 6, "epoch 2 step 6 of 10"),
        # Taken at the first epoch's end: the second epoch is next.
        (1, 5, "epoch 2 step 5 of 10"),
        (2, 10, "step 10 of 10, after the last epoch"),
        (None, 6, "step 6 of 10"),
    ],
)
def test_a_checkpoint_is_described_by_the_epoch_it_continues(
    tmp_path, epoch_index, step, described
):
    leave_checkpoint(tmp_path / "c", step, {}, steps=10, epoch_index=epoch_index)
    assert read_checkpoint(tmp_path / "c").describe() == described


def test_a_run_stopped_before_its_first_checkpoint_says_there_is_none(trainer, request_for):
    trainer.returncode = -9
    trainer.checkpoint_step = None

    result = run_tune(request_for())

    assert any("no checkpoint was written" in t for t in result.limitations)
    assert not any("to continue from it" in t for t in result.limitations)


def test_a_finished_run_with_no_checkpoint_directory_says_nothing_about_one(trainer, request_for):
    trainer.checkpoint_step = None

    result = run_tune(request_for())

    assert result.ok
    assert not [
        t
        for t in result.limitations
        if str(result.request.checkpoint_dir) in t or "no checkpoint was written" in t
    ]


def test_a_full_disk_is_a_machine_failure_not_a_training_one(trainer, request_for):
    trainer.returncode = 1
    trainer.stderr = "OSError: [Errno 28] No space left on device"

    result = run_tune(request_for())

    assert check_named(result, TRAINING_CHECK).outcome is Outcome.UNCHECKED


def test_a_checkpoint_the_script_could_not_write_is_said(trainer, request_for):
    trainer.metrics_extra = {"checkpoint_error": "OSError: [Errno 28] No space left on device"}

    result = run_tune(request_for())

    assert result.ok
    (said,) = [t for t in result.limitations if t.startswith("checkpoint not written")]
    assert "No space left on device" in said


def test_a_full_disk_while_checkpointing_does_not_fail_the_run(request_for, stub_env):
    request = request_for(method="lora", epochs=2, batch_size=8)
    # The fourth torch.save is the first file of the second checkpoint, step 4.
    proc = run_real_script(
        request,
        stub_env,
        checkpoint_every=2,
        extra_env={"LITETUNE_STUB_DISK_FULL_AT_SAVE": "4"},
    )

    assert proc.returncode == 0, proc.stderr
    metrics = run_metrics(request)
    assert "No space left on device" in metrics["checkpoint_error"]
    assert proc.stderr.count("checkpoint not written at step 4") == 1
    # The half-written snapshot went; the one before it is whole and named.
    root = request.checkpoint_dir
    assert sorted(p.name for p in root.iterdir()) == ["LATEST", "step-00000002"]
    # Nothing was tried again after the first failure.
    assert sum(e["event"] == "torch_save" for e in stub_log(stub_env)) == 4
    assert [e["epoch"] for e in metrics["epochs"]] == [1, 2]


# -- the manifest and its messages ------------------------------------------------


def test_a_differing_list_or_dict_is_shown_where_it_differs():
    tools = [{"function": {"name": "set_colour", "description": "x" * 200}}]
    other = [{"function": {"name": "set_color", "description": "x" * 200}}]
    (difference,) = manifest_differences({"spec": {"tools": tools}}, {"spec": {"tools": other}})
    assert difference == ('tools/0/function/name: "set_colour" in the checkpoint, "set_color" now')


@pytest.mark.parametrize("key", ["litetune_version", "script_sha256", "data_sha256"])
def test_a_field_no_argument_changes_says_so(key):
    (difference,) = manifest_differences({key: "a", "spec": {}}, {key: "b", "spec": {}})
    assert "no argument changes this: the checkpoint can only be removed" in difference
    (other,) = manifest_differences({"spec": {"seed": 0}}, {"spec": {"seed": 1}})
    assert "no argument" not in other


def test_the_explaining_sources_are_not_compared(trainer, request_for):
    run_tune(request_for())
    spec = trainer.configs[0]["checkpoint"]["manifest"]["spec"]
    assert "dtype_source" not in spec
    assert "micro_batch_size_source" not in spec
    assert {"dtype", "micro_batch_size"} <= set(spec)


def test_out_of_memory_advice_says_a_smaller_run_cannot_continue_the_checkpoint(request_for):
    from litetune.tune import _cuda_oom_advice

    request = request_for()
    advice = _cuda_oom_advice("torch.OutOfMemoryError: CUDA out of memory", request, 4)
    assert "or a smaller --micro-batch-size make a different run" in advice
    assert f"remove {request.checkpoint_dir}" in advice


def test_a_changed_training_script_is_refused_naming_only_that(trainer, request_for, monkeypatch):
    from litetune import tune as tune_module

    trainer.returncode = -9
    run_tune(request_for())
    trainer.returncode = 0
    monkeypatch.setattr(tune_module, "_TRAIN_SCRIPT", _TRAIN_SCRIPT + "\n# changed\n")

    result = run_tune(request_for(resume=True))

    check = check_named(result, RESUME_CHECK)
    differences = check.observed["differences"]
    assert [d.split(":")[0] for d in differences] == ["script_sha256"]
    # Only a field no argument changes: the advice is to remove it.
    advice = f"Remove {result.request.checkpoint_dir} to start from the beginning"
    assert check.detail.endswith(advice)
    assert "Pass the stopped run's arguments" not in check.detail


@pytest.mark.parametrize("ask", ["resume with other arguments", "run without --resume"])
def test_a_refused_run_leaves_the_stopped_runs_files_as_they_were(trainer, request_for, ask):
    trainer.returncode = -9
    stopped = run_tune(request_for())
    out = stopped.request.output_dir
    names = ("progress.jsonl", "train_script.py", "train_config.json", "metrics.json")
    before = {name: (out / name).read_bytes() for name in names}
    trainer.returncode = 0

    if ask == "run without --resume":
        result = run_tune(request_for())
    else:
        result = run_tune(request_for(resume=True, learning_rate=1e-3))

    assert check_named(result, RESUME_CHECK).outcome is Outcome.FAILED
    assert {name: (out / name).read_bytes() for name in names} == before


def test_a_resume_on_mps_is_not_refused_for_another_memory_reading(
    trainer, request_for, monkeypatch
):
    from litetune import devices

    _mps_trainer(trainer)
    monkeypatch.setattr(devices, "read_sysctl", fake_sysctl(sysctl_available(16 * 1024**3)))
    trainer.returncode = -9
    run_tune(request_for())
    trainer.returncode = 0
    monkeypatch.setattr(devices, "read_sysctl", fake_sysctl(sysctl_available(10 * 1024**3)))

    result = run_tune(request_for(resume=True))

    assert check_named(result, RESUME_CHECK).outcome is Outcome.PASSED
    first, second = trainer.configs
    assert first["mps_memory"] != second["mps_memory"]
    assert first["checkpoint"]["manifest"] == second["checkpoint"]["manifest"]


# -- the stub script on the accelerators, and at awkward moments ------------------


def _saved_generators(request: TuneRequest) -> dict:
    import pickle

    saved = read_checkpoint(request.checkpoint_dir)
    assert saved is not None
    return pickle.loads((saved.snapshot / "rng.pt").read_bytes())  # noqa: S301 - the test's own file


@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_the_training_devices_generator_is_saved_and_restored(
    request_for, stub_env, tmp_path, device
):
    common = {"method": "lora", "epochs": 2, "batch_size": 8}
    on = {"device": device, "cuda": device == "cuda"}
    whole = request_for(output_dir=tmp_path / "whole", **common)
    proc = run_real_script(whole, stub_env, extra_env=_VARYING_LOSS, checkpoint_every=2, **on)
    assert proc.returncode == 0, proc.stderr

    stopped = request_for(output_dir=tmp_path / "stopped", **common)
    stop_at(stopped, stub_env, 3, **on)
    saved = _saved_generators(stopped)
    other = "mps" if device == "cuda" else "cuda"
    assert saved[device] is not None
    assert saved[other] is None
    proc = run_real_script(
        replace(stopped, resume=True), stub_env, extra_env=_VARYING_LOSS, checkpoint_every=2, **on
    )
    assert proc.returncode == 0, proc.stderr

    log = stub_log(stub_env)
    (restored,) = [e for e in log if e["event"] == f"{device}_set_rng_state"]
    assert restored["state"] == saved[device]
    if device == "cuda":
        # The training device's own generator, not every device's.
        assert restored["device"] == "cuda"
    assert not [e for e in log if e["event"] == f"{other}_set_rng_state"]
    assert trained_weights(replace(stopped, resume=True)) == trained_weights(whole)


def test_mps_memory_samples_continue_across_a_resume(request_for, stub_env, tmp_path):
    common = {"method": "lora", "epochs": 2, "batch_size": 8}
    whole = request_for(output_dir=tmp_path / "whole", **common)
    assert run_real_script(whole, stub_env, device="mps", checkpoint_every=2).returncode == 0
    stopped = request_for(output_dir=tmp_path / "stopped", **common)
    stop_at(stopped, stub_env, 3, device="mps")

    proc = run_real_script(
        replace(stopped, resume=True), stub_env, device="mps", checkpoint_every=2
    )

    assert proc.returncode == 0, proc.stderr
    whole_samples = run_metrics(whole)["mps_memory_sampled_max"]["samples"]
    assert run_metrics(stopped)["mps_memory_sampled_max"]["samples"] == whole_samples


@pytest.mark.parametrize(
    ("crash", "left_over"),
    [
        # Killed as it opens the pointer for the second checkpoint: step 4's
        # snapshot is renamed into place and nothing names it.
        ({"LITETUNE_STUB_CRASH_AT_POINTER": "2"}, "step-00000004"),
        # Killed in place of the fourth rename, the second checkpoint's
        # pointer: written in full into a new file, never moved over LATEST.
        ({"LITETUNE_STUB_CRASH_AT_REPLACE": "4"}, ".litetune-*"),
    ],
)
def test_a_kill_while_naming_a_checkpoint_leaves_the_one_before_named(
    request_for, stub_env, tmp_path, crash, left_over
):
    common = {"method": "lora", "epochs": 2, "batch_size": 8}
    whole = request_for(output_dir=tmp_path / "whole", **common)
    assert run_real_script(whole, stub_env, extra_env=_VARYING_LOSS).returncode == 0

    stopped = request_for(output_dir=tmp_path / "stopped", **common)
    proc = run_real_script(
        stopped, stub_env, extra_env={**_VARYING_LOSS, **crash}, checkpoint_every=2
    )
    assert proc.returncode == 9, proc.stderr
    root = stopped.checkpoint_dir
    assert (root / "LATEST").read_text(encoding="utf-8") == "step-00000002"
    assert list(root.glob(left_over))
    assert read_checkpoint(root).step == 2

    resumed = replace(stopped, resume=True)
    proc = run_real_script(resumed, stub_env, extra_env=_VARYING_LOSS, checkpoint_every=2)
    assert proc.returncode == 0, proc.stderr
    assert trained_weights(resumed) == trained_weights(whole)
    assert run_metrics(resumed)["epochs"] == run_metrics(whole)["epochs"]
    # And the resumed run kept its own checkpoints over what was left behind.
    assert run_metrics(resumed)["checkpoint_error"] is None
    # What the kill left is no snapshot of the run's, so it stays.
    own = sorted(p.name for p in root.iterdir() if not p.name.startswith(".litetune-"))
    assert own == ["LATEST", "step-00000010"]


@pytest.mark.parametrize(
    ("every", "crash_at", "resumed_from"),
    [
        # 2.5 epochs of 40 rows in batches of 8: five steps, five, then
        # 0.5 * 5 = 2.5 rounded up to 3. Every step kept: killed in step 12, it
        # resumes after 11, inside the half epoch.
        (1, 12, 11),
        # Every second: killed in step 7, it resumes after 6, in epoch 2.
        (2, 7, 6),
    ],
)
def test_a_fractional_run_resumes_to_the_same_weights(
    request_for, stub_env, tmp_path, every, crash_at, resumed_from
):
    common = {"method": "lora", "epochs": 2.5, "batch_size": 8}
    whole = request_for(output_dir=tmp_path / "whole", **common)
    proc = run_real_script(whole, stub_env, extra_env=_VARYING_LOSS, checkpoint_every=every)
    assert proc.returncode == 0, proc.stderr
    assert [e["steps"] for e in run_metrics(whole)["epochs"]] == [5, 5, 3]

    stopped = request_for(output_dir=tmp_path / "stopped", **common)
    stop_at(stopped, stub_env, crash_at, every)
    assert read_checkpoint(stopped.checkpoint_dir).step == resumed_from
    resumed = replace(stopped, resume=True)
    proc = run_real_script(resumed, stub_env, extra_env=_VARYING_LOSS, checkpoint_every=every)
    assert proc.returncode == 0, proc.stderr

    assert trained_weights(resumed) == trained_weights(whole)
    assert run_metrics(resumed)["epochs"] == run_metrics(whole)["epochs"]


# -- third review round ------------------------------------------------------


def test_an_output_directory_holding_the_local_base_still_digests_the_base(
    request_for, stub_env, tmp_path
):
    # `--model /runs/job/base --output-dir /runs/job`: the output directory
    # contains the base, and only what the run writes is left out.
    job = tmp_path / "job"
    base = job / "base"
    base.mkdir(parents=True)
    (base / "config.json").write_text("{}", encoding="utf-8")
    request = request_for(model=str(base), method="lora", epochs=2, output_dir=job)
    stop_at(request, stub_env, 3)
    saved = read_checkpoint(request.checkpoint_dir)
    assert saved is not None
    state = json.loads((saved.snapshot / "state.json").read_text(encoding="utf-8"))
    assert list(state["base"]["local_files_sha256"]) == ["config.json"]

    (base / "config.json").write_text('{"changed": true}', encoding="utf-8")
    reason = script_refusal(run_real_script(replace(request, resume=True), stub_env))
    assert "/local_files_sha256/config.json was " in reason


def test_a_local_base_with_nothing_to_digest_is_refused(request_for, stub_env, tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    request = request_for(model=str(base), method="lora", epochs=2)
    stop_at(request, stub_env, 3)

    reason = script_refusal(run_real_script(replace(request, resume=True), stub_env))

    assert "the local base has no files to compare" in reason


@pytest.mark.parametrize(
    ("number", "refused"),
    [
        # The machine: raised as they are, for the parent's machine handling.
        (errno.ENOMEM, False),
        (errno.ENOSPC, False),
        (errno.EIO, False),
        (errno.EMFILE, False),
        # The file: refused.
        (errno.EACCES, True),
    ],
)
def test_an_operating_system_error_is_read_by_its_errno(request_for, stub_env, number, refused):
    from litetune.tune import REFUSED_EXIT, _script_refusal

    request = request_for(method="lora", epochs=2)
    stop_at(request, stub_env, 3)

    proc = run_real_script(
        replace(request, resume=True),
        stub_env,
        extra_env={"LITETUNE_STUB_LOAD_ERRNO": str(number)},
    )

    if refused:
        assert f"could not be read (PermissionError: [Errno {number}]" in script_refusal(proc)
    else:
        assert proc.returncode not in (0, REFUSED_EXIT), proc.stderr
        assert _script_refusal(proc.stderr) is None
        assert f"[Errno {number}] stub error {number}" in proc.stderr


def _rewrite_state(snapshot: Path, change) -> None:
    state = json.loads((snapshot / "state.json").read_text(encoding="utf-8"))
    change(state)
    (snapshot / "state.json").write_text(json.dumps(state), encoding="utf-8")


def _pickle(path: Path, value) -> None:
    # The stub torch.load reads pickle; these are the test's own values.
    import pickle

    path.write_bytes(pickle.dumps(value))


@pytest.mark.parametrize(
    ("damage", "said"),
    [
        (lambda s: _rewrite_state(s, lambda d: d.pop("order")), "it has no 'order'"),
        (lambda s: _rewrite_state(s, lambda d: d.update(order=[0, 0])), "its 'order'"),
        (lambda s: _rewrite_state(s, lambda d: d.update(step="6")), "its 'step'"),
        (lambda s: _rewrite_state(s, lambda d: d.update(epoch_index=9)), "its 'epoch_index'"),
        (lambda s: _rewrite_state(s, lambda d: d.update(epochs=[{}])), "its 'epochs'"),
        (
            lambda s: _rewrite_state(s, lambda d: d["python_random"][1].pop()),
            "its 'python_random'",
        ),
        (lambda s: _pickle(s / "rng.pt", [1]), "rng.pt is not a checkpoint"),
        (lambda s: _pickle(s / "rng.pt", {"cpu": None, "cuda": None, "mps": None}), "no CPU"),
        (lambda s: _pickle(s / "optimiser.pt", {"moment": 1}), "not an optimiser's state"),
        (
            lambda s: _pickle(
                s / "optimiser.pt", {"state": {}, "param_groups": [{"params": [0, 1]}]}
            ),
            "parameter groups are not this optimiser's",
        ),
    ],
)
def test_a_readable_but_malformed_snapshot_file_is_refused(request_for, stub_env, damage, said):
    request = request_for(method="lora", epochs=2)
    stop_at(request, stub_env, 3)
    saved = read_checkpoint(request.checkpoint_dir)
    assert saved is not None
    damage(saved.snapshot)

    reason = script_refusal(run_real_script(replace(request, resume=True), stub_env))

    assert said in reason
    assert f"remove {request.checkpoint_dir} to start from the beginning" in reason


# -- resuming and the CPU retry after an MPS out-of-memory (#143) -------------


def _snapshot_bytes(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()
    }


def test_the_cpu_retry_removes_the_checkpoints_the_mps_attempt_wrote(trainer, request_for):
    _mps_trainer(trainer)
    trainer.device = "cpu"
    # Out of memory after two checkpoints' worth of steps on mps.
    trainer.attempts = [{**_OOM_ATTEMPT, "checkpoint_step": 2}]
    request = request_for()

    result = run_tune(request)

    assert result.outcome is Outcome.PASSED, result.checks.as_dict()
    removed = result.mps_out_of_memory.removed
    root = request.checkpoint_dir
    for path in (root / "LATEST", root / "step-00000002" / "weights.pt", root):
        assert str(path) in removed
    # The CPU run was not refused for a checkpoint, and kept its own on the CPU.
    assert not [c for c in result.checks.checks if c.name == RESUME_CHECK]
    first, second = trainer.configs
    assert second["checkpoint"]["resume"] is False
    assert second["checkpoint"]["manifest"]["device"] == "cpu"
    assert second["checkpoint"]["manifest"]["spec"]["device"] == "cpu"
    assert "mps_out_of_memory" not in second["checkpoint"]["manifest"]["spec"]
    # Finished: its checkpoint went too.
    assert not root.exists()


def test_a_resume_on_mps_that_runs_out_of_memory_is_not_retried_on_the_cpu(trainer, request_for):
    _mps_trainer(trainer)
    trainer.returncode = -9
    trainer.write_metrics = False
    run_tune(request_for())
    request = request_for(resume=True)
    before = _snapshot_bytes(request.checkpoint_dir)
    assert read_checkpoint(request.checkpoint_dir).manifest["device"] == "mps"
    for name, value in {**_OOM_ATTEMPT, "returncode": 1}.items():
        setattr(trainer, name, value)

    result = run_tune(request)

    # One more run, on mps, and no retry: the checkpoint was taken on mps.
    assert [c["device"] for c in trainer.configs] == ["mps", "mps"]
    assert result.mps_out_of_memory is None
    training = check_named(result, TRAINING_CHECK)
    assert training.outcome is Outcome.UNCHECKED
    assert "MPS backend out of memory" in training.detail
    (said,) = [t for t in result.limitations if "was not run again on the CPU" in t]
    assert "was taken on mps, and a run on the CPU cannot continue it" in said
    assert _snapshot_bytes(request.checkpoint_dir) == before


def test_a_resume_on_mps_never_removes_the_checkpoint_it_started_from(trainer, request_for):
    _mps_trainer(trainer)
    trainer.returncode = -9
    trainer.write_metrics = False
    trainer.checkpoint_step = 3
    run_tune(request_for())
    request = request_for(resume=True)
    old = _snapshot_bytes(request.checkpoint_dir / "step-00000003")
    # The resumed run writes a newer checkpoint, then runs out of memory.
    for name, value in {**_OOM_ATTEMPT, "checkpoint_step": 7}.items():
        setattr(trainer, name, value)

    result = run_tune(request)

    assert len(trainer.configs) == 2
    assert result.mps_out_of_memory is None
    assert _snapshot_bytes(request.checkpoint_dir / "step-00000003") == old
    assert (request.checkpoint_dir / "step-00000007" / "weights.pt").is_file()
    assert (request.checkpoint_dir / "LATEST").is_file()


def test_a_cpu_retrys_checkpoint_resumes_with_litetune_device_cpu(
    trainer, request_for, monkeypatch
):
    from litetune.tune import CPU_RESUME_KEPT_SOURCE

    _mps_trainer(trainer)
    # Out of memory on mps, then the CPU run is killed after step 3.
    trainer.attempts = [
        _OOM_ATTEMPT,
        {"returncode": -9, "write_model": False, "write_metrics": False, "checkpoint_step": 3},
    ]
    stopped = run_tune(request_for())
    assert stopped.mps_out_of_memory is not None
    saved = read_checkpoint(request_for().checkpoint_dir)
    assert saved.cpu_after_mps_oom
    assert saved.manifest["device"] == "cpu"
    assert (saved.manifest["dtype"], saved.manifest["spec"]["micro_batch_size"]) == ("float32", 1)

    # On the Mac again, the probe says mps: refused, with the way to continue.
    refused = run_tune(request_for(resume=True))
    check = check_named(refused, RESUME_CHECK)
    assert check.outcome is Outcome.FAILED
    assert 'device: "cpu" in the checkpoint, "mps" now' in check.detail
    assert "taken on the CPU, where the run started again after mps ran out of memory" in (
        check.detail
    )
    assert f"LITETUNE_DEVICE=cpu and {RESUME_FLAG}" in check.detail
    assert len(trainer.configs) == 2

    monkeypatch.setenv("LITETUNE_DEVICE", "cpu")
    resumed = run_tune(request_for(resume=True))

    assert check_named(resumed, RESUME_CHECK).outcome is Outcome.PASSED
    assert resumed.ok, resumed.checks.as_dict()
    last = trainer.configs[-1]
    assert (last["device"], last["dtype"], last["micro_batch_size"]) == ("cpu", "float32", 1)
    assert last["dtype_source"] == CPU_RESUME_KEPT_SOURCE
    assert last["micro_batch_size_source"] == CPU_RESUME_KEPT_SOURCE


def test_a_plain_cpu_checkpoint_keeps_the_cpus_own_defaults_on_resume(
    trainer, request_for, monkeypatch
):
    monkeypatch.setenv("LITETUNE_DEVICE", "cpu")
    trainer.returncode = -9
    trainer.write_metrics = False
    run_tune(request_for())
    trainer.returncode = 0
    trainer.write_metrics = True

    result = run_tune(request_for(resume=True))

    assert result.ok
    assert trainer.configs[-1]["dtype"] == "bfloat16"
    assert trainer.configs[-1]["dtype_source"] != "declared"


def test_the_script_records_checkpoints_taken_after_an_mps_out_of_memory(request_for, stub_env):
    request = request_for(method="lora", epochs=2)
    after = {"matched": "MPS backend out of memory"}
    stop_at(request, stub_env, 3, mps_out_of_memory=after)
    saved = read_checkpoint(request.checkpoint_dir)
    assert saved is not None and saved.cpu_after_mps_oom
    # A resume of it, with no attempt on mps of its own, keeps saying so.
    stop_at(replace(request, resume=True), stub_env, 3)
    resaved = read_checkpoint(request.checkpoint_dir)
    assert resaved is not None
    assert resaved.step == 4 and resaved.cpu_after_mps_oom
    # And a run that followed no attempt on mps says it did not.
    plain = request_for(method="lora", epochs=2, output_dir=request.output_dir.parent / "plain")
    stop_at(plain, stub_env, 3)
    assert not read_checkpoint(plain.checkpoint_dir).cpu_after_mps_oom


# ---------------------------------------------------------------------------
# structured output: the schema's digest beside the checkpoint
# ---------------------------------------------------------------------------

_SCHEMA = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
    "required": ["name"],
    "additionalProperties": False,
}


def _schema_rows(tmp_path):
    from litetune import structured

    path = tmp_path / "schema-train.jsonl"
    rows = [
        {
            "prompt": f"who is N{i}?",
            "schema": _SCHEMA,
            "target": {"name": f"N{i}", "age": i},
            "completion": structured.render({"name": f"N{i}", "age": i}, _SCHEMA),
        }
        for i in range(8)
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path, structured.schema_digest(_SCHEMA)


@pytest.mark.parametrize("kind", ["string", ["string", "null"]])
def test_tune_says_once_before_training_what_type_an_app_takes(
    trainer, request_for, tmp_path, kind
):
    from litetune import structured

    schema = {"type": "object", "properties": {"name": {"type": kind}}}
    path = tmp_path / "schema.jsonl"
    rows = [
        {"prompt": f"p{i}", "schema": schema, "target": {"name": f"N{i}"}}
        | {"completion": structured.render({"name": f"N{i}"}, schema)}
        for i in range(8)
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    # Each note, with how many trainings had started when it was said.
    seen: list[tuple[str, int]] = []
    events = EventStream(echo_json=False)
    events.subscribe(
        lambda e: seen.append((e.data["message"], len(trainer.configs)))
        if e.kind == "note"
        else None
    )
    run_tune(
        request_for(
            model="google/gemma-3-270m-it", data=path, prompt_mode=PromptMode.RUNTIME_RENDERED
        ),
        events=events,
    )

    assert len(trainer.configs) == 1, "LiteRT-LM takes the schema, so the run goes on"
    said = [(m, started) for m, started in seen if "jsonSchema takes one name" in m]
    assert len(said) == (0 if kind == "string" else 1)
    assert all("'type' at $.properties.name" in m and started == 0 for m, started in said)


def test_a_structured_split_records_its_schema_digest(trainer, request_for, tmp_path):
    """`verify` compares the held-out rows' schema with this record."""
    data, digest = _schema_rows(tmp_path)
    record = run_tune(
        request_for(
            model="google/gemma-3-270m-it", data=data, prompt_mode=PromptMode.RUNTIME_RENDERED
        )
    ).as_dict()
    assert record["structured_output_sha256"] == digest
    assert record["structured_output_spelling"] == "compact"
    assert "structured_output_sha256" not in record["request"]
    assert "structured_output_spelling" not in record["request"]
    assert trainer.configs[0]["structured_output_spelling"] == "compact"
    assert trainer.configs[0]["structured_output_sha256"] == digest


def test_a_structured_split_0_13_3_prepared_is_refused(trainer, request_for, tmp_path):
    """#233: its completions have spaces the constraint cannot write on a ByteLevel tokenizer."""
    data, _ = _schema_rows(tmp_path)
    rows = [json.loads(line) for line in data.read_text(encoding="utf-8").splitlines()]
    for r in rows:
        r["completion"] = json.dumps(r["target"], ensure_ascii=False)
    data.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    result = run_tune(
        request_for(
            model="google/gemma-3-270m-it", data=data, prompt_mode=PromptMode.RUNTIME_RENDERED
        )
    )
    assert not trainer.configs
    refused = [c for c in result.checks.checks if c.outcome is not Outcome.PASSED]
    assert refused and "Prepare again" in refused[0].detail and ":1:" in refused[0].detail


def test_a_text_split_records_no_schema(trainer, request_for):
    record = run_tune(request_for()).as_dict()
    assert "structured_output_sha256" not in record
    assert trainer.configs[0]["structured_output_sha256"] is None


def test_the_real_script_writes_the_schema_digest_beside_the_checkpoint(
    request_for, stub_env, tmp_path
):
    request = request_for()
    proc = run_real_script(
        request,
        stub_env,
        structured_output_sha256="sha256:" + "a" * 64,
        structured_output_spelling="compact",
    )
    assert proc.returncode == 0, proc.stderr
    sidecar = json.loads((request.model_dir / "litetune.json").read_text(encoding="utf-8"))
    metrics = json.loads((request.output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert sidecar["structured_output_sha256"] == "sha256:" + "a" * 64
    assert metrics["structured_output_sha256"] == "sha256:" + "a" * 64
    assert sidecar["structured_output_spelling"] == "compact"
    assert metrics["structured_output_spelling"] == "compact"


@pytest.mark.parametrize("extra", ["declarations", "decision"])
def test_a_structured_split_is_refused_beside_a_tool_list_or_a_decision(
    trainer, request_for, tmp_path, extra
):
    data, _ = _schema_rows(tmp_path)
    given = tmp_path / f"{extra}.json"
    given.write_text("[]", encoding="utf-8")
    result = run_tune(
        request_for(
            model="google/gemma-3-270m-it",
            data=data,
            prompt_mode=PromptMode.RUNTIME_RENDERED,
            **{extra: given},
        )
    )
    refused = [c for c in result.checks.checks if c.name == "structured-output rows"]
    assert refused and refused[0].outcome.value == "failed"
    assert "these rows give a 'schema'" in refused[0].detail
    assert trainer.configs == []


def test_a_structured_split_with_pictures_is_refused(trainer, request_for, tmp_path, monkeypatch):
    from litetune import tune as tune_module

    data, _ = _schema_rows(tmp_path)
    monkeypatch.setattr(
        tune_module,
        "split_media",
        lambda path, media=None: (types.SimpleNamespace(kind="image"),),
    )
    result = run_tune(
        request_for(
            model="google/gemma-4-E2B-it", data=data, prompt_mode=PromptMode.RUNTIME_RENDERED
        )
    )
    refused = [c for c in result.checks.checks if c.name == "structured-output rows"]
    assert refused and "'schema' and media" in refused[0].detail


# ---------------------------------------------------------------------------
# The CLI audit of 2026-12-17
# ---------------------------------------------------------------------------


def _strict_json(text: str):
    """`json.loads` that refuses `NaN` and `Infinity`, which are not JSON (RFC 8259, 6)."""

    def refuse(name):
        raise ValueError(f"{name} is not JSON")

    return json.loads(text, parse_constant=refuse)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), 0.0, -1.0])
@pytest.mark.parametrize("name", ["learning_rate", "epochs"])
def test_a_rate_or_epochs_that_is_not_a_finite_positive_number_is_refused(
    tmp_path, train_data, name, value
):
    with pytest.raises(TuneError, match=name):
        TuneRequest(
            model="m",
            data=train_data,
            output_dir=tmp_path,
            prompt_mode=PromptMode.PRERENDERED,
            **{name: value},
        )


def test_a_loss_that_is_not_finite_stops_the_script_before_it_saves_a_model(request_for, stub_env):
    request = request_for(epochs=2)
    proc = run_real_script(
        request, stub_env, extra_env={"LITETUNE_STUB_LOSS": "nan", "LITETUNE_STUB_LOSS_FROM": "3"}
    )

    assert proc.returncode != 0
    assert NON_FINITE_STOP in proc.stderr
    assert "step 3" in proc.stderr
    assert not (request.model_dir / "config.json").exists()
    assert not (request.output_dir / "metrics.json").exists()


@pytest.mark.parametrize("loss", [float("nan"), float("inf")])
def test_a_run_whose_metrics_carry_a_non_finite_loss_fails(trainer, request_for, loss):
    trainer.epoch_losses = (1.2, loss)

    result = run_tune(request_for())

    training = check_named(result, TRAINING_CHECK)
    assert training.outcome is Outcome.FAILED
    assert "not finite" in training.detail
    assert result.outcome is Outcome.FAILED
    assert result.model_dir is None
    assert NOT_VERIFIED not in result.limitations


def test_the_report_is_json_even_when_a_number_in_it_is_not_finite(trainer, request_for):
    trainer.epoch_losses = (float("nan"),)
    result = run_tune(request_for())

    report = _strict_json(write_report(result).read_text(encoding="utf-8"))

    assert report["metrics"]["epochs"][0]["loss"] == "nan"
    assert report["metrics"]["final_loss"] == "nan"


def test_a_split_that_mixes_conventions_is_refused_with_a_declared_mode_too(
    trainer, request_for, mixed_train_data, monkeypatch
):
    _refuse_provisioning(monkeypatch)
    for mode in PromptMode:
        result = run_tune(request_for(prompt_mode=mode, data=mixed_train_data))

        check = check_named(result, PROMPT_MODE_CHECK)
        assert check.outcome is Outcome.UNCHECKED
        assert f"{mode.value} was declared" in check.detail
        # How to fix the data: which rows are which, by line.
        assert f"{mixed_train_data}:2" in check.detail
        assert f"{mixed_train_data}:1" in check.detail
        assert FORCE_PROMPT_MODE_FLAG in check.detail
    assert trainer.calls == []


def test_a_mixed_split_trains_in_a_forced_mode_and_says_it_was_overridden(
    trainer, request_for, mixed_train_data
):
    result = run_tune(
        request_for(
            prompt_mode=PromptMode.PRERENDERED, force_prompt_mode=True, data=mixed_train_data
        )
    )

    assert result.outcome is Outcome.PASSED
    assert result.prompt_mode_decision is not None
    assert result.prompt_mode_decision.source == "overridden"


def test_an_undeclared_mixed_split_is_told_to_fix_the_data_not_to_pick_a_mode(
    trainer, request_for, mixed_train_data
):
    result = run_tune(request_for(prompt_mode=None, data=mixed_train_data))

    check = check_named(result, PROMPT_MODE_CHECK)
    assert check.outcome is Outcome.UNCHECKED
    assert "--prompt-mode" not in check.detail
    assert f"{mixed_train_data}:2" in check.detail
    assert f"{mixed_train_data}:1" in check.detail


@pytest.mark.parametrize(
    ("epochs", "n", "batch", "schedule"),
    [
        # 1.5 epochs of one step each: the half epoch is one step, not none.
        (1.5, 4, 4, [(1, 1.0, 1), (2, 0.5, 1)]),
        (0.1, 4, 4, [(1, 0.1, 1)]),
        # 1.1 - 1 is 0.10000000000000009 in floating point: one step of ten, not two.
        (1.1, 10, 1, [(1, 1.0, 10), (2, 0.1, 1)]),
        # However small the part, it is a step.
        (1e-12, 4, 4, [(1, 1e-12, 1)]),
        (2.5, 40, 8, [(1, 1.0, 5), (2, 1.0, 5), (3, 0.5, 3)]),
        (2.0, 40, 8, [(1, 1.0, 5), (2, 1.0, 5)]),
    ],
)
def test_a_part_of_an_epoch_is_rounded_up_to_whole_steps(
    script_namespace, epochs, n, batch, schedule
):
    planned = script_namespace["epoch_schedule"](epochs, n, batch)
    assert [(number, steps) for number, _, steps in planned] == [
        (number, steps) for number, _, steps in schedule
    ]
    assert [portion for _, portion, _ in planned] == pytest.approx(
        [portion for _, portion, _ in schedule]
    )


def test_the_steps_a_fractional_run_trained_are_recorded(request_for, stub_env):
    request = request_for(epochs=1.5, batch_size=40)
    proc = run_real_script(request, stub_env)
    assert proc.returncode == 0, proc.stderr

    metrics = run_metrics(request)
    assert [e["steps"] for e in metrics["epochs"]] == [1, 1]
    assert metrics["steps_trained"] == 2
    assert metrics["epochs_trained"] == 2.0


def test_a_fraction_rounded_up_to_whole_steps_is_said_before_the_run(trainer, request_for):
    result = run_tune(request_for(epochs=1.5, batch_size=40))

    (said,) = [text for text in result.limitations if "rounded up" in text]
    assert "2 optimiser step(s)" in said
    assert "--epochs 1.5" in said
    training = check_named(result, TRAINING_CHECK)
    assert training.observed["steps_planned"] == 2


def test_a_long_generation_corpus_that_masked_its_prompt_passes(trainer, request_for):
    # The audit's corpus: 1448 of 1508 tokens are the completions, and every
    # one of the 60 prompt tokens was masked.
    trainer.supervised_tokens = 1448
    trainer.total_tokens = 1508

    result = run_tune(request_for())

    mask = check_named(result, MASKING_CHECK)
    assert mask.outcome is Outcome.PASSED
    assert mask.observed["prompt_tokens"] == 60
    assert mask.observed["masked_tokens"] == 60


@pytest.mark.parametrize("masked", [0, 100, 325])
def test_a_prompt_masked_only_in_part_fails(trainer, request_for, masked):
    # The tool-call shape the threshold was written for: ~330 prompt tokens,
    # ~24 completion tokens. Unmasked, or masked in part, it fails.
    trainer.masked_tokens = masked

    result = run_tune(request_for())

    mask = check_named(result, MASKING_CHECK)
    assert mask.outcome is Outcome.FAILED
    assert f"{masked} of 326 prompt tokens" in mask.detail
    assert "0.0625" in mask.detail and "0.5625" in mask.detail


def test_the_script_counts_the_masked_tokens_from_the_labels(request_for, stub_env, tmp_path):
    request = request_for()
    proc = run_real_script(request, stub_env)
    assert proc.returncode == 0, proc.stderr

    metrics = run_metrics(request)
    assert metrics["prompt_tokens"] == metrics["total_tokens"] - metrics["supervised_tokens"]
    assert metrics["masked_tokens"] == metrics["prompt_tokens"]

    # The measured failure: labels that are the input ids. The counts the
    # script reports catch it, and the check fails the run.
    masking = "labels = [IGNORE_INDEX] * len(prompt_ids) + list(completion_ids)"
    assert _TRAIN_SCRIPT.count(masking) == 1
    unmasked = request_for(output_dir=tmp_path / "unmasked")
    proc = run_real_script(
        unmasked, stub_env, script_source=_TRAIN_SCRIPT.replace(masking, "labels = list(input_ids)")
    )
    assert proc.returncode == 0, proc.stderr
    metrics = run_metrics(unmasked)
    assert metrics["masked_tokens"] == 0 < metrics["prompt_tokens"]
    check = masking_check(TrainingMetrics.from_dict(metrics), "unused")
    assert check.outcome is Outcome.FAILED


@pytest.mark.parametrize("left", ["model", "adapter", "metrics.json"])
def test_an_output_dir_holding_another_runs_outputs_is_refused(
    trainer, request_for, monkeypatch, left
):
    _refuse_provisioning(monkeypatch)
    request = request_for(method="lora")
    claim(request.output_dir)
    target = request.output_dir / left
    if left.endswith(".json"):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("{}", encoding="utf-8")
    else:
        target.mkdir(parents=True)
        (target / "config.json").write_text("{}", encoding="utf-8")

    result = run_tune(request)

    # Not attempted, which says nothing about the model: could not check.
    assert result.outcome is Outcome.UNCHECKED
    refused = check_named(result, OUTPUT_DIR_CHECK)
    assert str(target) in refused.detail
    assert "--output-dir" in refused.detail
    assert trainer.calls == []
    assert (target if left.endswith(".json") else target / "config.json").read_text() == "{}"


def test_a_resume_replaces_a_model_the_record_vouches_for(trainer, request_for):
    # The stopped attempt left files in model/ (forced here: the script saves
    # only as it finishes), and its parent recorded them as it ended.
    trainer.returncode = -9
    trainer.write_model = True
    trainer.checkpoint_step = 3
    stopped = run_tune(request_for())
    assert stopped.outcome is Outcome.UNCHECKED
    assert (stopped.request.model_dir / "config.json").is_file()
    trainer.returncode = 0

    resumed = run_tune(request_for(resume=True))

    assert resumed.ok
    assert any("replaced the outputs an earlier run recorded" in t for t in resumed.limitations)


def test_a_local_base_whose_family_cannot_be_told_says_how_to_record_it(
    trainer, request_for, tmp_path
):
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text(
        json.dumps({"model_type": "gemma3_text", "architectures": ["Gemma3ForCausalLM"]}),
        encoding="utf-8",
    )

    result = run_tune(request_for(model=str(base)))

    (said,) = [text for text in result.limitations if "--base-model" in text]
    assert "convert" in said
    assert str(base) in said
    # What convert will see: the run's record names the directory, and its
    # config the shared model type.
    model = result.request.model_dir
    (model / "litetune.json").write_text(json.dumps({"base_model": str(base)}), encoding="utf-8")
    (model / "config.json").write_text((base / "config.json").read_text(), encoding="utf-8")
    assert identify(str(model)).config_only

    # A directory whose path names the model is one convert can name too.
    named_base = tmp_path / "gemma-3-270m-it"
    named_base.mkdir()
    (named_base / "config.json").write_text((base / "config.json").read_text(), encoding="utf-8")
    named = run_tune(request_for(model=str(named_base), output_dir=tmp_path / "named"))
    assert not [text for text in named.limitations if "--base-model" in text]


def test_a_run_that_trained_nothing_does_not_say_training_completed(trainer, request_for, tmp_path):
    result = run_tune(request_for(data=tmp_path / "missing.jsonl"))

    assert NOT_VERIFIED not in result.limitations
    assert result.as_dict()["unverified_reason"] != NOT_VERIFIED
    assert "training completed" not in json.dumps(result.as_dict())


def test_a_run_that_trained_still_says_it_was_not_verified(trainer, request_for):
    result = run_tune(request_for())

    assert result.ok
    assert NOT_VERIFIED in result.limitations
    assert result.as_dict()["unverified_reason"] == NOT_VERIFIED


@pytest.mark.parametrize("prompt", [12345, None, ["a"], {"text": "a"}])
def test_a_prompt_that_is_not_text_is_refused_naming_its_line(
    trainer, request_for, tmp_path, monkeypatch, prompt
):
    _refuse_provisioning(monkeypatch)
    data = tmp_path / "rows.jsonl"
    data.write_text(
        json.dumps({"prompt": "plain text", "completion": "a"})
        + "\n"
        + json.dumps({"prompt": prompt, "completion": "b"})
        + "\n",
        encoding="utf-8",
    )

    result = run_tune(request_for(data=data, prompt_mode=None))

    refused = check_named(result, PROMPT_MODE_CHECK)
    # A request litetune refused to run: could not check, exit 4.
    assert refused.outcome is Outcome.UNCHECKED
    assert f"{data}:2" in refused.detail
    assert "not a string" in refused.detail
    assert trainer.calls == []


def test_a_run_stopped_by_a_loss_that_is_not_finite_is_not_told_to_resume(trainer, request_for):
    trainer.returncode = 1
    trainer.stderr = (
        f"ValueError: the training loss is nan at step 4 of 5 (epoch 1): {NON_FINITE_STOP}"
    )
    trainer.write_model = False
    trainer.write_metrics = False
    trainer.checkpoint_step = 3

    result = run_tune(request_for())

    (said,) = [t for t in result.limitations if "is kept in" in t]
    assert "lower --learning-rate" in said
    assert "to continue from it" not in said


@pytest.mark.parametrize("filled", [False, True])
def test_a_linked_model_directory_is_refused_and_nothing_is_removed_through_it(
    trainer, request_for, tmp_path, filled
):
    elsewhere = tmp_path / "other-disk"
    elsewhere.mkdir()
    if filled:
        (elsewhere / "theirs.bin").write_bytes(b"x")
    claim(tmp_path / "tuned")
    link = tmp_path / "tuned" / "model"
    link.symlink_to(elsewhere, target_is_directory=True)
    trainer.returncode = -9
    trainer.checkpoint_step = 3

    for resume in (False, True):
        result = run_tune(request_for(resume=resume))
        assert result.outcome is Outcome.UNCHECKED
        assert link.is_symlink()
        assert sorted(p.name for p in elsewhere.iterdir()) == (["theirs.bin"] if filled else [])
    assert _training_calls(trainer) == []


def _rows_file(path: Path, prompts: list[str]) -> Path:
    path.write_text(
        "".join(json.dumps({"prompt": p, "completion": "x"}) + "\n" for p in prompts),
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize("declared", [None, PromptMode.RUNTIME_RENDERED])
def test_one_rendered_prompt_among_nine_bare_ones_is_refused(
    trainer, request_for, tmp_path, monkeypatch, declared
):
    # 10% rendered: inside verify's bare band, and still twice-wrapped in training.
    _refuse_provisioning(monkeypatch)
    data = _rows_file(tmp_path / "rows.jsonl", [f"plain {i}" for i in range(9)] + [_rendered("x")])

    result = run_tune(request_for(data=data, prompt_mode=declared))

    check = check_named(result, PROMPT_MODE_CHECK)
    assert check.outcome is Outcome.UNCHECKED
    assert f"{data}:10" in check.detail
    assert f"{data}:1." in check.detail
    assert trainer.calls == []


def test_one_bare_prompt_among_nineteen_rendered_ones_is_refused(
    trainer, request_for, tmp_path, monkeypatch
):
    _refuse_provisioning(monkeypatch)
    data = _rows_file(tmp_path / "rows.jsonl", [_rendered(f"x{i}") for i in range(19)] + ["bare"])

    result = run_tune(request_for(data=data, prompt_mode=None))

    assert check_named(result, PROMPT_MODE_CHECK).outcome is Outcome.UNCHECKED
    assert f"{data}:20" in check_named(result, PROMPT_MODE_CHECK).detail


def test_a_bare_prompt_that_mentions_a_turn_marker_trains_runtime_rendered(
    trainer, request_for, tmp_path
):
    data = _rows_file(
        tmp_path / "rows.jsonl",
        [f"what does <|start_of_role|> mean in row {i}" for i in range(4)],
    )

    result = run_tune(request_for(data=data, prompt_mode=None))

    assert result.prompt_mode is PromptMode.RUNTIME_RENDERED


def test_a_run_stopped_by_its_loss_ends_failed_not_could_not_check(trainer, request_for):
    trainer.returncode = 1
    trainer.stderr = (
        f"{RUN_REFUSED_MARKER}the training loss is nan at step 2 of 5 (epoch 1): {NON_FINITE_STOP}"
    )
    trainer.write_metrics = False
    # Stopped at step 2, before the first snapshot: no checkpoint to resume, so
    # the masking question has nothing to be about (a kept checkpoint keeps it).
    trainer.checkpoint_step = None

    result = run_tune(request_for())

    assert result.outcome is Outcome.FAILED
    assert OUTCOME_EXIT_CODES[result.outcome] == 1
    assert MASKING_CHECK not in [c.name for c in result.checks.checks]


@pytest.mark.parametrize("where", ["model", "model/base", "adapter"])
def test_a_base_inside_the_output_directory_is_refused_without_asking_to_remove_it(
    trainer, request_for, tmp_path, monkeypatch, where
):
    _refuse_provisioning(monkeypatch)
    out = tmp_path / "out"
    base = out / where
    base.mkdir(parents=True)
    (base / "config.json").write_text("{}", encoding="utf-8")

    result = run_tune(request_for(model=str(base), output_dir=out))

    refused = check_named(result, OUTPUT_DIR_CHECK)
    assert refused.outcome is Outcome.UNCHECKED
    assert "write over the base" in refused.detail
    assert "move them" not in refused.detail and "remove" not in refused.detail
    assert (base / "config.json").read_text() == "{}"
    assert trainer.calls == []


# Every name a run writes under its output directory.
_WRITTEN = (
    "model",
    "adapter",
    "checkpoint",
    "checkpoint/LATEST",
    "checkpoint/step-00000005",
    "train_script.py",
    "train_config.json",
    "progress.jsonl",
    "metrics.json",
    "tune.json",
    OWNER_MARKER,
)


@pytest.mark.parametrize("claimed", [False, True])
@pytest.mark.parametrize("kind", planting.KINDS)
@pytest.mark.parametrize("name", _WRITTEN)
def test_nothing_planted_in_the_output_directory_is_written_through_or_deleted(
    trainer, request_for, tmp_path, name, kind, claimed
):
    outside = tmp_path / "outside"
    (outside / "dir").mkdir(parents=True)
    (outside / "file.txt").write_text("outside", encoding="utf-8")
    (outside / "dir" / "inside.txt").write_text("outside", encoding="utf-8")
    before = planting.tree(outside)
    out = tmp_path / "tuned"
    if claimed and name != OWNER_MARKER:
        claim(out)
    planting.plant(out / name, kind, outside)
    planted = out / name
    request = request_for(output_dir=out)

    code = main(
        [
            "tune",
            "--model",
            request.model,
            "--data",
            str(request.data),
            "--output-dir",
            str(out),
            "--prompt-mode",
            "prerendered",
        ]
    )

    assert planting.tree(outside) == before
    assert os.path.lexists(planted), "a planted entry was deleted"
    if kind.startswith("link"):
        assert planted.is_symlink()
    if kind == "dir":
        assert (planted / "theirs.txt").read_text(encoding="utf-8") == "theirs"
    # Not litetune's directory, or an entry its record does not list: nothing
    # runs, and nothing is written into it.
    assert code == 4
    assert trainer.configs == []
    if not claimed:
        assert not (out / OWNER_MARKER).exists() or name == OWNER_MARKER


def test_the_script_reads_a_row_holding_a_line_separator_whole(request_for, stub_env, tmp_path):
    # JSON allows U+2028, U+2029 and U+0085 raw inside a string, and a row ends
    # at a line feed only: splitlines() cut such a row in two after the
    # environment was provisioned.
    data = tmp_path / "separators.jsonl"
    data.write_text(
        "".join(
            json.dumps({"prompt": _rendered(f"x{sep}y {i}"), "completion": "z"}, ensure_ascii=False)
            + "\n"
            for i, sep in enumerate((" ", " ", "\u0085"))
        ),
        encoding="utf-8",
    )
    request = request_for(data=data)

    proc = run_real_script(request, stub_env)

    assert proc.returncode == 0, proc.stderr
    assert run_metrics(request)["n_examples"] == 3


def test_the_script_does_not_end_a_row_at_a_bare_carriage_return(request_for, stub_env, tmp_path):
    row = json.dumps({"prompt": _rendered("x"), "completion": "z"})
    data = tmp_path / "cr.jsonl"
    data.write_bytes((row + "\r" + row + "\n").encode("utf-8"))

    proc = run_real_script(request_for(data=data), stub_env)

    assert proc.returncode != 0
    assert "JSONDecodeError" in proc.stderr


def test_a_marker_that_is_a_link_is_not_litetunes(trainer, request_for, tmp_path):
    real = tmp_path / "real-marker"
    real.write_text(json.dumps({"run_id": "x"}), encoding="utf-8")
    out = tmp_path / "tuned"
    out.mkdir()
    (out / OWNER_MARKER).symlink_to(real)

    result = run_tune(request_for(output_dir=out))

    assert "is not a file litetune wrote" in check_named(result, OUTPUT_DIR_CHECK).detail
    assert trainer.calls == []


def test_a_resume_into_a_directory_litetune_did_not_mark_is_refused_as_such(
    trainer, request_for, tmp_path
):
    out = tmp_path / "tuned"
    (out / "checkpoint").mkdir(parents=True)

    result = run_tune(request_for(output_dir=out, resume=True))

    assert "continues a run in the output directory it claimed" in (
        check_named(result, OUTPUT_DIR_CHECK).detail
    )


def test_a_refused_directory_gets_no_report_and_the_refusal_is_printed(
    trainer, request_for, tmp_path, capsys
):
    out = tmp_path / "tuned"
    out.mkdir()
    (out / "notes.txt").write_text("theirs", encoding="utf-8")
    request = request_for(output_dir=out)

    code = main(
        [
            "tune",
            "--model",
            request.model,
            "--data",
            str(request.data),
            "--output-dir",
            str(out),
            "--prompt-mode",
            "prerendered",
        ]
    )

    assert code == 4
    assert sorted(p.name for p in out.iterdir()) == ["notes.txt"]
    assert "output directory" in capsys.readouterr().out
    result = run_tune(request)
    with pytest.raises(OSError, match="is not this run's"):
        write_report(result)


def test_a_recorded_file_that_changed_since_is_refused(trainer, request_for, tmp_path):
    out = tmp_path / "tuned"
    first = run_tune(request_for(output_dir=out, data=tmp_path / "missing.jsonl"))
    assert first.run_id is not None
    write_report(first)
    report = out / "tune.json"
    recorded = json.loads((out / OWNER_MARKER).read_text())["files"]["tune.json"]
    assert recorded == hashlib.sha256(report.read_bytes()).hexdigest()

    # Unchanged: a later run may write over it.
    assert run_tune(request_for(output_dir=out)).ok
    write_report(run_tune(request_for(output_dir=tmp_path / "other")))
    (out / "train_config.json").write_text("{}", encoding="utf-8")
    second = run_tune(request_for(output_dir=out, resume=True))

    refused = check_named(second, OUTPUT_DIR_CHECK)
    assert str(out / "train_config.json") in refused.detail
    assert (out / "train_config.json").read_text() == "{}"


def test_a_recorded_file_replaced_by_a_link_to_the_same_bytes_is_refused(
    trainer, request_for, tmp_path
):
    out = tmp_path / "tuned"
    write_report(run_tune(request_for(output_dir=out, data=tmp_path / "missing.jsonl")))
    copy = tmp_path / "same.json"
    copy.write_bytes((out / "tune.json").read_bytes())
    (out / "tune.json").unlink()
    (out / "tune.json").symlink_to(copy)

    result = run_tune(request_for(output_dir=out))

    assert str(out / "tune.json") in check_named(result, OUTPUT_DIR_CHECK).detail


def test_an_empty_directory_the_record_does_not_list_is_refused(trainer, request_for, tmp_path):
    out = tmp_path / "tuned"
    write_report(run_tune(request_for(output_dir=out, data=tmp_path / "missing.jsonl")))
    (out / "checkpoint").mkdir()

    result = run_tune(request_for(output_dir=out))

    assert str(out / "checkpoint") in check_named(result, OUTPUT_DIR_CHECK).detail
    assert (out / "checkpoint").is_dir()


@pytest.mark.parametrize(
    "key",
    [
        "../outside/file.txt",
        "/etc/hosts",
        "model/../../x",
        "./tune.json",
        "model//x",
        "model/./x",
        "elsewhere.txt",
        "",
        ".litetune-tune-run",
        "model\\x",
    ],
)
def test_a_record_with_a_key_no_run_could_write_is_unreadable_and_refuses_the_run(
    trainer, request_for, tmp_path, key
):
    out = tmp_path / "tuned"
    out.mkdir()
    (out / OWNER_MARKER).write_text(
        json.dumps({"run_id": "x", "dirs": [], "files": {key: "sha256:0"}}), encoding="utf-8"
    )

    result = run_tune(request_for(output_dir=out))

    assert "could not be read" in check_named(result, OUTPUT_DIR_CHECK).detail
    assert trainer.calls == []


class _ParentKilled(BaseException):
    """The parent process ending while its script trains: a kill, a power cut."""


def test_a_run_whose_parent_was_killed_after_a_snapshot_resumes(trainer, request_for, monkeypatch):
    def kill_the_parent_after_a_snapshot(stage, args, timeout=3600, **kwargs):
        if FakeTrainer.is_probe(args):
            return trainer.probe_result(args)
        trainer._train(args)
        raise _ParentKilled

    # The script writes its metrics as it finishes, so a run stopped mid-way has none.
    trainer.returncode = -9
    trainer.write_metrics = False
    trainer.checkpoint_step = 3
    monkeypatch.setattr(envs.StageEnv, "run", kill_the_parent_after_a_snapshot)
    with pytest.raises(_ParentKilled):
        run_tune(request_for())
    request = request_for()
    marker = json.loads((request.output_dir / OWNER_MARKER).read_text(encoding="utf-8"))
    assert not any(
        key.startswith("checkpoint") for key in [*marker["files"], *marker.get("dirs", [])]
    )
    monkeypatch.setattr(envs.StageEnv, "run", trainer)
    trainer.returncode = 0
    trainer.write_metrics = True

    resumed = run_tune(request_for(resume=True))

    assert resumed.ok, [c.detail for c in resumed.checks.checks if c.outcome is not Outcome.PASSED]
    assert check_named(resumed, RESUME_CHECK).outcome is Outcome.PASSED


def test_a_run_killed_with_its_parent_in_the_merge_resumes(request_for, stub_env, tmp_path):
    """A container that runs out of memory may kill both processes: the adapter is saved by
    then, and the script has put it on the record itself."""
    request = request_for(output_dir=tmp_path / "killed", method="lora")
    out = request.output_dir
    owned.write_marker(out, "a" * 32)
    proc = run_real_script(
        request, stub_env, extra_env={"LITETUNE_STUB_CRASH_IN_MERGE": "1"}, checkpoint_every=2
    )
    assert proc.returncode == 9, proc.stderr
    saved = [p for p in (out / "adapter").rglob("*") if p.is_file()]
    assert saved and not (out / "model").exists()
    vouched = _left_by_a_stopped_run(out, "a" * 32)

    def foreign():
        return [p for p in owned.unrecorded(out, _WRITTEN_NAMES, vouched) if "adapter" in p.parts]

    assert foreign() == []
    # By its bytes, not its name: one changed since is not the run's to replace.
    saved[0].write_bytes(b"theirs")
    (out / "adapter" / "notes.txt").write_text("theirs", encoding="utf-8")
    assert set(foreign()) == {saved[0], out / "adapter" / "notes.txt"}


def test_a_completed_run_is_run_again_in_its_own_directory(trainer, request_for):
    first = run_tune(request_for())
    assert first.ok
    write_report(first)

    again = run_tune(request_for())

    assert again.ok
    assert again.run_id == first.run_id
    assert any("replaced the outputs an earlier run recorded" in t for t in again.limitations)


def test_a_report_path_is_written_through_owned_wherever_it_points(trainer, request_for, tmp_path):
    out = tmp_path / "tuned"
    out.mkdir()
    (out / "notes.txt").write_text("theirs", encoding="utf-8")
    refused = run_tune(request_for(output_dir=out))
    assert refused.run_id is None

    # Inside an output directory the run did not claim: not written there.
    with pytest.raises(OSError, match="is not this run's"):
        write_report(refused, out / "elsewhere.json")
    assert sorted(p.name for p in out.iterdir()) == ["notes.txt"]

    # Outside it: never through a link at the path.
    target = tmp_path / "theirs.json"
    target.write_text("theirs", encoding="utf-8")
    (tmp_path / "report.json").symlink_to(target)
    with pytest.raises(OSError, match="symlink"):
        write_report(refused, tmp_path / "report.json")
    assert target.read_text(encoding="utf-8") == "theirs"

    written = write_report(refused, tmp_path / "reports" / "tune.json")
    assert json.loads(written.read_text(encoding="utf-8"))["run_id"] is None


def test_a_resume_after_a_killed_parent_still_refuses_a_snapshot_not_of_its_run(
    trainer, request_for, monkeypatch
):
    def kill_the_parent_after_a_snapshot(stage, args, timeout=3600, **kwargs):
        if FakeTrainer.is_probe(args):
            return trainer.probe_result(args)
        trainer._train(args)
        raise _ParentKilled

    trainer.returncode = -9
    trainer.write_metrics = False
    trainer.checkpoint_step = 3
    monkeypatch.setattr(envs.StageEnv, "run", kill_the_parent_after_a_snapshot)
    with pytest.raises(_ParentKilled):
        run_tune(request_for())
    # Empty: named as a snapshot, and no snapshot of this run.
    foreign = request_for().checkpoint_dir / "step-00000099"
    foreign.mkdir()
    monkeypatch.setattr(envs.StageEnv, "run", trainer)

    resumed = run_tune(request_for(resume=True))

    assert str(foreign) in check_named(resumed, OUTPUT_DIR_CHECK).detail
    assert foreign.is_dir()


def test_a_linked_output_root_is_written_under_the_folder_it_points_at(
    trainer, request_for, tmp_path
):
    """Owner, 2026-12-17: --output-dir may be a link (an output folder on another disk); it
    is resolved once, and links below it stay refused."""
    disk = tmp_path / "other-disk"
    disk.mkdir()
    (tmp_path / "tuned").symlink_to(disk, target_is_directory=True)
    result = run_tune(request_for())
    assert result.ok
    assert result.request.output_dir == disk.resolve()
    assert (disk / "model").is_dir() and (tmp_path / "tuned").is_symlink()


def _blocked_cache(tmp_path: Path, monkeypatch) -> Path:
    blocker = tmp_path / "cache-file"
    blocker.write_text("", encoding="utf-8")
    monkeypatch.setenv("LITETUNE_CACHE_DIR", str(blocker / "cache"))
    return tmp_path / "cache"


def test_a_failed_tune_leaves_the_marker_of_the_unlocked_run_it_raced(
    trainer, request_for, tmp_path, monkeypatch
):
    # Both claim the empty folder before either writes. A, without the lock, marks it and
    # trains; B, with the lock, fails on its missing split. B's end must not record into
    # A's marker or take A's mark out, so a third run still refuses the folder.
    out = tmp_path / "tuned"
    real_claim = owned.claim

    def racing(folder, names, **kwargs):
        claimed = real_claim(folder, names, **kwargs)  # B, with the lock
        owned._MARKS.add("a-run")  # A, in its own process, without the lock
        owned.write_marker(folder, "a-run")
        owned._MARKS.discard("a-run")
        owned._MARKED.clear()
        return claimed

    monkeypatch.setattr(owned, "claim", racing)
    result = run_tune(request_for(data=tmp_path / "absent.jsonl", output_dir=out))
    monkeypatch.setattr(owned, "claim", real_claim)
    assert check_named(result, TRAINING_CHECK).outcome is Outcome.FAILED
    marker = json.loads((out / OWNER_MARKER).read_text(encoding="utf-8"))
    assert marker["run_id"] == "a-run" and marker["unheld"] == "a-run"
    assert marker["files"] == {}
    third, why = owned.claim(out, list(tune._WRITTEN_NAMES))
    assert third is None and why is not None and "Pass a new --output-dir" in why, why


def test_a_tune_interrupted_in_its_final_record_is_resumed(
    trainer, request_for, tmp_path, monkeypatch
):
    # Without the lock, the run trains, and is interrupted while it hashes what it wrote
    # (`_record_outputs`): its folder is given back, its mark with it.
    writable = _blocked_cache(tmp_path, monkeypatch)
    out = tmp_path / "tuned"

    real = tune._record_outputs
    calls: list[Path] = []

    def interrupted(folder: Path, run_id: str) -> None:
        calls.append(folder)
        if len(calls) > 1:  # the last record, as the run ends; the first is before training
            raise KeyboardInterrupt
        real(folder, run_id)

    monkeypatch.setattr(tune, "_record_outputs", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_tune(request_for(output_dir=out))
    marker = json.loads((out / OWNER_MARKER).read_text(encoding="utf-8"))
    assert "unheld" not in marker
    owned.release_all()
    monkeypatch.setenv("LITETUNE_CACHE_DIR", str(writable))
    _, why = owned.claim(
        out,
        list(tune._WRITTEN_NAMES),
        resume=True,
        also=lambda run_id: tune._left_by_a_stopped_run(out, run_id),
    )
    assert len(calls) == 2
    # What a run with the lock stopped at the same place meets: the finished model is not on
    # the record yet. Not the mark of a run that cannot be told from a live one.
    assert why is not None and "could not lock it" not in why, why
    assert "is not what an earlier tune wrote there" in why


def test_a_tune_interrupted_after_its_claim_is_resumed(trainer, request_for, tmp_path, monkeypatch):
    writable = _blocked_cache(tmp_path, monkeypatch)
    out = tmp_path / "tuned"
    ids: list[str] = []

    def interrupted(request, events, claimed):
        run_id, refusal = tune._claim_output_dir(request)
        assert run_id is not None, refusal
        claimed.append(run_id)
        ids.append(run_id)
        owned.write_marker(request.output_dir, run_id)
        raise KeyboardInterrupt

    monkeypatch.setattr(tune, "_run_tune", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_tune(request_for(output_dir=out))
    owned.release_all()
    monkeypatch.setenv("LITETUNE_CACHE_DIR", str(writable))
    resumed, why = owned.claim(out, list(tune._WRITTEN_NAMES), resume=True)
    assert resumed == ids[0], why


def test_a_refused_tune_in_the_same_process_leaves_the_running_one_s_mark(
    trainer, train_data, tmp_path, monkeypatch
):
    # A, without the lock, is training; B in the same process is refused the folder and
    # gives back nothing; a third process then still refuses A's folder.
    from litetune import cli

    _blocked_cache(tmp_path, monkeypatch)
    out = tmp_path / "tuned"
    first, why = owned.claim(out, list(tune._WRITTEN_NAMES))
    assert first is not None, why
    owned.write_marker(out, first)
    code = cli.main(
        [
            "tune",
            "--model",
            "google/functiongemma-270m-it",
            "--data",
            str(train_data),
            "--output-dir",
            str(out),
            "--prompt-mode",
            "prerendered",
        ]
    )
    assert code != 0
    assert json.loads((out / OWNER_MARKER).read_text(encoding="utf-8"))["unheld"] == first
    owned.release_all()  # a third process
    third, why = owned.claim(out, list(tune._WRITTEN_NAMES))
    assert third is None and why is not None and "could not lock it" in why, why
