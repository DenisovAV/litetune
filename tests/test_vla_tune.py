"""`tune` for a SmolVLA policy on a LeRobot episode split, with no torch and no lerobot here.

`StageEnv.run` is faked by `FakeVlaToolchain`, this file's own: it answers the device probe
and, for the training script, reads the spec the stage wrote and writes what a real run would
-- the policy directory and the script's result -- or refuses, exits non-zero, is killed, times
out. The environment itself is a `StageEnv` made here (`FAKE_ENV`), not `envs.VLA`. The script's
helpers import nothing heavy and are `exec`'d here against plain values.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import planting
import pytest
from conftest import mark_provisioned, probe_answer
from vla_processors import PROCESSOR_FILES, write_processors

from litetune import envs
from litetune.checks import Outcome
from litetune.cli import build_parser
from litetune.tune import DEFAULT_TIMEOUT_S as LLM_DEFAULT_TIMEOUT_S
from litetune.tune import DEVICE_CHECK, ENV_CHECK, TRAINING_CHECK
from litetune.vla_dataset import DIGEST_SOURCE, PROCESSOR_FILES_SOURCE, read_split
from litetune.vla_tune import (
    _VLA_TRAIN_SCRIPT,
    DATA_CHECK,
    DATASET_CHECK,
    DEFAULT_BATCH_SIZE,
    DEFAULT_STEPS,
    DEFAULT_TIMEOUT_S,
    FEATURES_CHECK,
    LLM_ONLY_FLAGS,
    MODEL_CHECK,
    NOT_TRAINED,
    NOT_VERIFIED,
    POLICY_CHECK,
    REFUSED_EXIT,
    UNSET_RECIPE_FLAGS,
    VlaTuneError,
    VlaTuneRequest,
    plan_run,
    plan_steps,
    run_vla_tune,
    summarise,
    train_argv,
    write_report,
)

DATASET_SHA = "0123456789abcdef0123456789abcdef01234567"
BASE_SHA = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
TRAIN = [0, 2, 3, 5]
HELDOUT = [1, 4]
TRAIN_FRAMES = 1000

FAKE_ENV = envs.StageEnv(name="vla-test", requirements=("lerobot==0.7.0",))


# ---------------------------------------------------------------------------
# A fake VLA environment
# ---------------------------------------------------------------------------


def _flag(argv: list[str], name: str) -> str | None:
    prefix = f"--{name}="
    return next((a[len(prefix) :] for a in argv if a.startswith(prefix)), None)


@dataclass
class FakeVlaToolchain:
    """Stands in for `envs.StageEnv.run`: the device probe, then the training script."""

    probe_device: str | None = "cuda"
    probe_fields: dict[str, Any] = field(
        default_factory=lambda: {"cuda_build": "12.8", "device_count": 1}
    )
    returncode: int = 0
    stderr: str = ""
    # The stage the script reports it reached; "done" writes the policy.
    stage: str = "done"
    refuse_with: str | None = None
    # The script's refusal of a dataset wider than the base policy takes (`width_problem`).
    refuse_features_with: str | None = None
    raises: BaseException | None = None
    write_result: bool = True
    saved_config: dict[str, Any] = field(
        default_factory=lambda: {
            "type": "smolvla",
            "train_expert_only": False,
            "freeze_vision_encoder": True,
            "train_state_proj": True,
            "use_peft": False,
            "device": "cuda",
        }
    )
    result_overrides: dict[str, Any] = field(default_factory=dict)
    adapter_overrides: dict[str, Any] = field(default_factory=dict)
    # Digests the script reports for the dataset it loaded; None echoes the split's.
    loaded_digests: dict[str, str] | None = None
    refuse_dataset_with: str | None = None
    # What LeRobot's log holds when the script is stopped (`raises`).
    log_text: str | None = None
    # Whether the policy is written into the partial directory before `raises` fires.
    partial_before_raise: bool = False
    skip_files: tuple[str, ...] = ()
    specs: list[dict[str, Any]] = field(default_factory=list)
    calls: list[list[str]] = field(default_factory=list)
    child_envs: list[Any] = field(default_factory=list)

    def __call__(self, args, timeout: int = 3600, **kwargs) -> subprocess.CompletedProcess:
        self.calls.append(list(args))
        if len(args) >= 2 and args[1] == "-c":
            stdout = probe_answer(self.probe_device, **self.probe_fields) + "\n"
            return subprocess.CompletedProcess(args, 0, stdout, "")
        self.child_envs.append(kwargs.get("env"))
        spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
        self.specs.append(spec)
        if self.raises is not None:
            if self.log_text is not None:
                Path(spec["train_log"]).write_text(self.log_text, encoding="utf-8")
            if self.partial_before_raise:
                Path(spec["policy_dir"]).mkdir(parents=True)
                (Path(spec["policy_dir"]) / "config.json").write_text(
                    json.dumps(self.saved_config), encoding="utf-8"
                )
            raise self.raises
        out = Path(spec["result_out"])
        if self.refuse_with is not None:
            out.write_text(
                json.dumps(
                    {"stage": "model", "refused": self.refuse_with, "refused_check": "model"}
                ),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(args, REFUSED_EXIT, "", self.refuse_with)
        if self.refuse_features_with is not None:
            refusal = {"refused": self.refuse_features_with, "refused_check": "features"}
            out.write_text(json.dumps({"stage": "model", **refusal}), encoding="utf-8")
            return subprocess.CompletedProcess(args, REFUSED_EXIT, "", self.refuse_features_with)
        data = spec["dataset"]
        loaded = {
            "root": f"/cache/lerobot/{data['repo_id']}",
            "info_sha256": data["info_sha256"],
            "episodes_meta_sha256": data["episodes_meta_sha256"],
            "task_source_sha256": data["task_source_sha256"],
        } | (self.loaded_digests or {})
        if self.refuse_dataset_with is not None:
            out.write_text(
                json.dumps(
                    {
                        "stage": "dataset",
                        "dataset": loaded,
                        "refused": self.refuse_dataset_with,
                        "refused_check": "dataset",
                    }
                ),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(args, REFUSED_EXIT, "", self.refuse_dataset_with)
        argv = [*spec["train_argv"], f"--policy.pretrained_revision={BASE_SHA}"]
        result: dict[str, Any] = {
            "dataset": loaded,
            "stage": self.stage,
            "versions": {"lerobot": "0.7.0", "torch": "2.15.0", "peft": "0.22.0"},
            "base_revision": BASE_SHA,
            "policy_type": "smolvla",
            "argv": argv,
            "train_seconds": 12.5,
            "train_loss_last": 0.0421,
            "train_loss_line": "INFO step:200 smpl:13K ep:40 epch:12.80 loss:0.042",
            "train_returncode": 0,
        }
        if self.stage in ("save", "done"):
            result["checkpoint"] = f"{spec['run_dir']}/checkpoints/000016/pretrained_model"
            result["checkpoint_step"] = int(_flag(argv, "steps") or 0)
        if self.stage == "done":
            policy_dir = Path(spec["policy_dir"])
            policy_dir.mkdir(parents=True)
            files = {
                "config.json": json.dumps(self.saved_config).encode(),
                "model.safetensors": b"\1" * 32,
                "train_config.json": b"{}",
                **PROCESSOR_FILES,
            }
            for name, data in files.items():
                if name not in self.skip_files:
                    (policy_dir / name).parent.mkdir(parents=True, exist_ok=True)
                    (policy_dir / name).write_bytes(data)
            lora = _flag(argv, "peft.method_type") == "LORA"
            result["adapter"] = (
                {
                    "r": int(_flag(argv, "peft.r") or 0),
                    "alpha": int(_flag(argv, "peft.lora_alpha") or 0),
                    "targets": "(model\\.vlm_with_expert\\.lm_expert\\..*\\.(q|v)_proj|...)",
                    "base_model_name_or_path": "lerobot/smolvla_base",
                    "revision": BASE_SHA,
                    "merge": {"compared": 812, "changed_tensors": 24, "max_abs_change": 0.01},
                    "files": {
                        "adapter_model.safetensors": {"bytes": 8, "sha256": "e" * 64},
                        "adapter_config.json": {"bytes": 4, "sha256": "f" * 64},
                    },
                }
                | self.adapter_overrides
                if lora
                else None
            )
            result["reload"] = {
                "class": "SmolVLAPolicy",
                "tensors": 812,
                "only_in_saved": [],
                "only_in_loaded": [],
                "lora_keys": 0,
                "max_abs_diff": 0.0,
            }
            result["saved_config"] = self.saved_config
        result.update(self.result_overrides)
        if self.write_result:
            out.write_text(json.dumps(result), encoding="utf-8")
        return subprocess.CompletedProcess(args, self.returncode, "", self.stderr)


@pytest.fixture
def toolchain(monkeypatch, tmp_path) -> FakeVlaToolchain:
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))
    monkeypatch.delenv("LITETUNE_DEVICE", raising=False)

    def fake_provision(self, events=None, force: bool = False) -> Path:
        mark_provisioned(self)
        return self.path

    fake = FakeVlaToolchain()
    monkeypatch.setattr(envs.StageEnv, "provision", fake_provision)
    monkeypatch.setattr(envs.StageEnv, "run", fake)
    return fake


# ---------------------------------------------------------------------------
# A split, as `prepare` writes one
# ---------------------------------------------------------------------------


def _split_record(**overrides: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "kind": "lerobot-episodes",
        "schema": 1,
        "dataset": {
            "repo_id": "lerobot/libero",
            "path": None,
            "revision": DATASET_SHA,
            "codebase_version": "v3.0",
            "fps": 10,
            "robot_type": "panda",
            "total_episodes": 6,
            "total_frames": 1500,
            "features": {},
            "info_sha256": "a" * 64,
            "episodes_meta_sha256": "b" * 64,
            "task_source": "data",
            "task_source_sha256": "c" * 64,
        },
        "seed": 0,
        "heldout_rule": "per task: ...",
        "train_episodes": TRAIN,
        "heldout_episodes": HELDOUT,
        "tasks": {"put the bowl on the plate": {"train": TRAIN, "heldout": HELDOUT}},
        "frames": {"train": TRAIN_FRAMES, "heldout": 500},
    }
    record.update(overrides)
    return record


def _write_split(path: Path, **overrides: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_split_record(**overrides)), encoding="utf-8")
    return path


@pytest.fixture
def split(tmp_path) -> Path:
    return _write_split(tmp_path / "prepared" / "split.json")


def _request(split: Path, tmp_path: Path, **kwargs: Any) -> VlaTuneRequest:
    kwargs.setdefault("env", FAKE_ENV)
    return VlaTuneRequest(data=split, output_dir=tmp_path / "tuned", **kwargs)


def _check(result, name):
    matches = [c for c in result.checks.checks if c.name == name]
    assert matches, f"no {name!r} check in {[c.name for c in result.checks.checks]}"
    return matches[-1]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Steps and the arguments LeRobot is given
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("epochs", "frames", "batch", "steps"),
    [
        (65.0, 1000, 64, 1016),  # 1015.625 rounds up
        (2.0, 640, 64, 20),  # exact
        (0.01, 100, 64, 1),  # never zero
        (1.0, 19631, 64, 307),
    ],
)
def test_steps_are_epochs_times_frames_over_batch_rounded_up(epochs, frames, batch, steps):
    assert plan_steps(epochs, frames, batch) == steps


def test_without_epochs_the_run_is_lerobots_example_length(split, tmp_path):
    # smolvla.mdx:50,62-63: 20,000 steps at batch 64, whatever the dataset.
    plan = plan_run(_request(split, tmp_path), TRAIN_FRAMES)
    assert (DEFAULT_STEPS, DEFAULT_BATCH_SIZE) == (20000, 64)
    assert plan.as_dict() == {"steps": 20000, "epochs": 1280.0, "steps_from": "default"}
    # The epochs recorded are those the fixed steps make at the batch actually used.
    plan8 = plan_run(_request(split, tmp_path, batch_size=8), TRAIN_FRAMES)
    assert (plan8.steps, plan8.epochs) == (20000, 160.0)


def test_given_epochs_plan_the_steps(split, tmp_path):
    plan = plan_run(_request(split, tmp_path, epochs=2.0), TRAIN_FRAMES)
    assert plan.as_dict() == {"steps": 32, "epochs": 2.0, "steps_from": "epochs"}


@pytest.mark.parametrize(("epochs", "frames", "batch"), [(1.0, 0, 64), (0.0, 10, 64), (1.0, 10, 0)])
def test_steps_cannot_be_planned_from_nothing(epochs, frames, batch):
    with pytest.raises(VlaTuneError):
        plan_steps(epochs, frames, batch)


def test_the_lora_argv_is_pinned(split, tmp_path):
    request = _request(split, tmp_path, method="lora", seed=7)
    argv = train_argv(request, read_split(split), steps=1016, device="cuda")
    assert argv == [
        "--dataset.repo_id=lerobot/libero",
        f"--dataset.revision={DATASET_SHA}",
        "--dataset.episodes=[0,2,3,5]",
        "--policy.path=lerobot/smolvla_base",
        "--policy.input_features=null",
        "--policy.output_features=null",
        "--policy.push_to_hub=false",
        "--trackio.enable=false",
        "--policy.optimizer_lr=0.001",
        "--policy.scheduler_decay_lr=0.0001",
        "--policy.device=cuda",
        "--batch_size=64",
        "--steps=1016",
        "--seed=7",
        "--log_freq=200",
        "--save_freq=1016",
        f"--output_dir={tmp_path / 'tuned' / 'lerobot'}",
        "--peft.method_type=LORA",
        "--peft.r=64",
        "--peft.lora_alpha=64",
    ]


def test_the_full_argv_on_a_local_dataset_is_pinned(tmp_path):
    data = tmp_path / "data" / "my_robot"
    split = _write_split(
        tmp_path / "prepared" / "split.json",
        dataset=_split_record()["dataset"] | {"repo_id": None, "path": str(data), "revision": None},
    )
    policy = tmp_path / "base"
    policy.mkdir()
    (policy / "config.json").write_text('{"type": "smolvla"}', encoding="utf-8")
    request = _request(
        split, tmp_path, model=str(policy), learning_rate=2e-4, batch_size=8, epochs=1.0
    )
    argv = train_argv(request, read_split(split), steps=12, device=None)
    assert argv == [
        "--dataset.repo_id=local/my_robot",
        f"--dataset.root={data}",
        "--dataset.episodes=[0,2,3,5]",
        f"--policy.path={policy.resolve()}",
        "--policy.input_features=null",
        "--policy.output_features=null",
        "--policy.push_to_hub=false",
        "--trackio.enable=false",
        "--policy.optimizer_lr=0.0002",
        "--policy.scheduler_decay_lr=5e-06",
        "--batch_size=8",
        "--steps=12",
        "--seed=0",
        "--log_freq=12",
        "--save_freq=12",
        f"--output_dir={tmp_path / 'tuned' / 'lerobot'}",
    ]


def test_learning_rates_default_per_method(split, tmp_path):
    full = _request(split, tmp_path)
    lora = _request(split, tmp_path, method="lora")
    assert (full.rate, full.decay_rate) == (1e-4, pytest.approx(2.5e-6))
    assert (lora.rate, lora.decay_rate) == (1e-3, pytest.approx(1e-4))
    assert (lora.rank, lora.alpha, full.rank, full.alpha) == (64, 64, None, None)
    assert full.batch == 64 and full.steps_from == "default" and full.run_seed == 0


# ---------------------------------------------------------------------------
# A run
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("loss", [float("nan"), float("inf")])
def test_a_run_whose_last_loss_is_not_finite_fails(toolchain, split, tmp_path, loss):
    toolchain.result_overrides = {"train_loss_last": loss}

    result = run_vla_tune(_request(split, tmp_path))

    training = _check(result, TRAINING_CHECK)
    assert training.outcome is Outcome.FAILED
    assert "not finite" in training.detail
    assert not (tmp_path / "tuned" / "litetune.json").exists()
    assert not (tmp_path / "tuned" / "policy").exists()

    def refuse(name):
        raise ValueError(f"{name} is not JSON")

    report = write_report(result).read_text(encoding="utf-8")
    json.loads(report, parse_constant=refuse)


def test_a_full_run_writes_the_record_with_every_policy_file_digest(toolchain, split, tmp_path):
    result = run_vla_tune(_request(split, tmp_path))
    assert result.outcome is Outcome.PASSED, result.checks.as_dict()
    out = tmp_path / "tuned"
    record = json.loads((out / "litetune.json").read_text(encoding="utf-8"))
    policy = out / "policy"
    assert record["policy_files"] == {
        p.relative_to(policy).as_posix(): {"bytes": p.stat().st_size, "sha256": _sha256(p)}
        for p in sorted(policy.rglob("*"))
        if p.is_file()
    }
    # config, weights, train_config and the seven processor files, the tokenizer/ ones included.
    assert len(record["policy_files"]) == 10
    assert {"tokenizer/tokenizer.json", "tokenizer/special/added_tokens.json"} <= set(
        record["policy_files"]
    )
    steps = DEFAULT_STEPS
    assert {k: record[k] for k in ("direction", "policy", "base_model", "base_revision")} == {
        "direction": "vla",
        "policy": "smolvla",
        "base_model": "lerobot/smolvla_base",
        "base_revision": BASE_SHA,
    }
    assert {k: record[k] for k in ("method", "lora", "adapter", "seed", "steps")} == {
        "method": "full",
        "lora": None,
        "adapter": None,
        "seed": 0,
        "steps": steps,
    }
    assert (record["batch_size"], record["epochs"], record["learning_rate"]) == (64, 1280.0, 1e-4)
    assert record["steps_from"] == "default"
    assert any("no --epochs: 20000 steps" in t for t in result.limitations)
    # Read back from the saved config, not LeRobot's default (the fake says False).
    assert record["train_expert_only"] is False
    assert record["freeze_vision_encoder"] is True
    assert record["split"] == {"path": str(split.resolve()), "sha256": _sha256(split)}
    assert record["dataset"] == _split_record()["dataset"]
    assert record["device"]["device"] == "cuda" and record["device"]["trained_on"] == "cuda"
    assert record["versions"]["lerobot"] == "0.7.0"
    assert record["train_loss_last"] == 0.0421
    assert record["seconds"] == 12.5
    assert _check(result, TRAINING_CHECK).outcome is Outcome.PASSED
    assert _check(result, POLICY_CHECK).outcome is Outcome.PASSED
    assert result.policy_dir == policy
    # Built aside and moved into place once checked; nothing partial is left.
    assert toolchain.specs[0]["policy_dir"] == str(out / f".policy.partial-{os.getpid()}")
    assert not list(out.glob(".policy.partial-*"))
    dataset = _check(result, DATASET_CHECK)
    assert dataset.outcome is Outcome.PASSED
    assert dataset.observed["info_sha256"] == "a" * 64


def test_a_lora_run_records_the_adapter_it_merged(toolchain, split, tmp_path):
    result = run_vla_tune(_request(split, tmp_path, method="lora", lora_rank=32, lora_alpha=16))
    assert result.outcome is Outcome.PASSED, result.checks.as_dict()
    record = json.loads((tmp_path / "tuned" / "litetune.json").read_text(encoding="utf-8"))
    assert record["method"] == "lora"
    assert record["lora"]["r"] == 32 and record["lora"]["alpha"] == 16
    assert record["lora"]["targets"].startswith("(model")
    assert record["adapter"]["files"]["adapter_model.safetensors"]["sha256"] == "e" * 64
    assert record["learning_rate"] == 1e-3
    assert record["adapter"]["merge"]["changed_tensors"] == 24
    assert "--peft.r=32" in toolchain.specs[0]["train_argv"]


def test_the_script_is_given_the_argv_and_runs_in_the_injected_env(toolchain, split, tmp_path):
    request = _request(split, tmp_path)
    result = run_vla_tune(request)
    (spec,) = toolchain.specs
    steps = DEFAULT_STEPS
    assert spec["train_argv"] == train_argv(request, read_split(split), steps=steps, device="cuda")
    assert spec["train_module"] == "lerobot.scripts.lerobot_train"
    assert spec["revision"] is None and spec["model_is_local"] is False
    # The dataset as lerobot-train is given it, with the digests prepare recorded.
    assert spec["dataset"] == {
        "repo_id": "lerobot/libero",
        "root": None,
        "revision": DATASET_SHA,
        "info_sha256": "a" * 64,
        "episodes_meta_sha256": "b" * 64,
        "task_source": "data",
        "task_source_sha256": "c" * 64,
    }
    script_call = toolchain.calls[-1]
    assert script_call[0] == "python" and script_call[1].endswith("vla_train_script.py")
    assert Path(script_call[1]).read_text(encoding="utf-8") == _VLA_TRAIN_SCRIPT
    assert result.request.env is FAKE_ENV


def test_given_epochs_reach_lerobot_and_the_record(toolchain, split, tmp_path):
    result = run_vla_tune(_request(split, tmp_path, epochs=2.0))
    assert result.outcome is Outcome.PASSED, result.checks.as_dict()
    argv = toolchain.specs[0]["train_argv"]
    assert "--steps=32" in argv and "--save_freq=32" in argv
    record = json.loads((tmp_path / "tuned" / "litetune.json").read_text(encoding="utf-8"))
    assert (record["steps"], record["epochs"], record["steps_from"]) == (32, 2.0, "epochs")
    assert not any("no --epochs" in t for t in result.limitations)
    assert any("(2 epochs given)" in line for line in summarise(result))
    request = result.as_dict()["request"]
    assert (request["epochs"], request["steps_from"]) == (2.0, "epochs")


def test_a_local_dataset_reaches_the_script_as_lerobot_train_gets_it(toolchain, tmp_path):
    data = tmp_path / "data" / "my_robot"
    split = _write_split(
        tmp_path / "prepared" / "split.json",
        dataset=_split_record()["dataset"] | {"repo_id": None, "path": str(data), "revision": None},
    )
    run_vla_tune(_request(split, tmp_path))
    (spec,) = toolchain.specs
    assert {k: spec["dataset"][k] for k in ("repo_id", "root", "revision")} == {
        "repo_id": "local/my_robot",
        "root": str(data),
        "revision": None,
    }
    assert f"--dataset.repo_id={spec['dataset']['repo_id']}" in spec["train_argv"]


def test_the_parent_imports_no_training_stack(toolchain, split, tmp_path):
    run_vla_tune(_request(split, tmp_path))
    assert "torch" not in sys.modules
    assert "lerobot" not in sys.modules


def test_the_report_and_summary_describe_the_run(toolchain, split, tmp_path):
    result = run_vla_tune(_request(split, tmp_path, method="lora"))
    report = json.loads(write_report(result).read_text(encoding="utf-8"))
    assert report["schema"] == "litetune.tune-vla/1" and report["verified"] is False
    assert report["outcome"] == "passed" and report["steps"] == DEFAULT_STEPS
    assert report["split"]["train_episodes"] == 4
    lines = summarise(result)
    assert lines[0] == "outcome: passed"
    assert any("LoRA r 64 alpha 64" in line for line in lines)
    assert any("0.0421" in line for line in lines)
    assert report["plan"] == {"steps": 20000, "epochs": 1280.0, "steps_from": "default"}
    assert report["request"]["epochs"] is None
    assert report["request"]["steps_from"] == "default"
    assert any("20000 steps (the default step count, 1280.00 epochs" in line for line in lines)


def test_an_unanswered_probe_leaves_the_device_to_lerobot(toolchain, split, tmp_path):
    toolchain.probe_device = None
    toolchain.probe_fields = {}
    result = run_vla_tune(_request(split, tmp_path))
    assert not any(a.startswith("--policy.device") for a in toolchain.specs[0]["train_argv"])
    assert any("LeRobot chose one itself" in t for t in result.limitations)


def test_litetune_device_cpu_reaches_lerobot(toolchain, split, tmp_path, monkeypatch):
    monkeypatch.setenv("LITETUNE_DEVICE", "cpu")
    run_vla_tune(_request(split, tmp_path))
    assert "--policy.device=cpu" in toolchain.specs[0]["train_argv"]


def test_an_unknown_litetune_device_is_refused_before_the_environment(
    toolchain, split, tmp_path, monkeypatch
):
    monkeypatch.setenv("LITETUNE_DEVICE", "gpu")
    result = run_vla_tune(_request(split, tmp_path))
    assert _check(result, DEVICE_CHECK).outcome is Outcome.UNCHECKED
    assert toolchain.calls == []


def test_an_unprovisioned_environment_is_could_not_check(monkeypatch, split, tmp_path):
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))

    def never(*args, **kwargs):
        raise AssertionError("nothing may run in an environment that is not there")

    monkeypatch.setattr(envs.StageEnv, "run", never)
    result = run_vla_tune(_request(split, tmp_path, auto_provision=False))
    assert result.outcome is Outcome.UNCHECKED
    assert _check(result, ENV_CHECK).outcome is Outcome.UNCHECKED
    assert _check(result, DATA_CHECK).outcome is Outcome.PASSED


# ---------------------------------------------------------------------------
# Endings that are not a trained policy
# ---------------------------------------------------------------------------


def _no_record(tmp_path: Path) -> bool:
    return not (tmp_path / "tuned" / "litetune.json").exists()


def test_a_model_the_script_refuses_is_a_failed_model_check(toolchain, split, tmp_path):
    toolchain.refuse_with = "lerobot/pi0 is a 'pi0' policy"
    result = run_vla_tune(_request(split, tmp_path, model="lerobot/pi0"))
    assert _check(result, MODEL_CHECK).outcome is Outcome.FAILED
    assert "'pi0' policy" in _check(result, MODEL_CHECK).detail
    assert _no_record(tmp_path)


def test_an_unreadable_base_config_is_could_not_check(toolchain, split, tmp_path):
    toolchain.stage = "model"
    toolchain.returncode = 1
    toolchain.stderr = "huggingface_hub.errors.RepositoryNotFoundError: 404"
    result = run_vla_tune(_request(split, tmp_path))
    assert _check(result, MODEL_CHECK).outcome is Outcome.UNCHECKED
    assert result.outcome is Outcome.UNCHECKED


def test_a_non_zero_exit_in_training_is_failed_with_the_stderr_tail(toolchain, split, tmp_path):
    toolchain.stage = "train"
    toolchain.returncode = 1
    toolchain.stderr = "Traceback ...\nKeyError: 'observation.images.camera1'"
    stale = tmp_path / "tuned" / "litetune.json"
    stale.parent.mkdir(parents=True)
    stale.write_text('{"direction": "vla"}', encoding="utf-8")
    recorded(stale.parent)
    result = run_vla_tune(_request(split, tmp_path))
    check = _check(result, TRAINING_CHECK)
    assert check.outcome is Outcome.FAILED
    assert "camera1" in check.detail and "'train' stage" in check.detail
    assert _no_record(tmp_path)


def test_a_non_zero_exit_while_saving_is_the_policy_check(toolchain, split, tmp_path):
    toolchain.stage = "save"
    toolchain.returncode = 1
    toolchain.stderr = "RuntimeError: merge failed"
    result = run_vla_tune(_request(split, tmp_path, method="lora"))
    assert _check(result, POLICY_CHECK).outcome is Outcome.FAILED
    assert _no_record(tmp_path)


def test_a_killed_run_is_could_not_check(toolchain, split, tmp_path):
    toolchain.stage = "train"
    toolchain.returncode = -9
    result = run_vla_tune(_request(split, tmp_path))
    assert _check(result, TRAINING_CHECK).outcome is Outcome.UNCHECKED


def test_an_out_of_memory_ending_is_could_not_check(toolchain, split, tmp_path):
    toolchain.stage = "train"
    toolchain.returncode = 1
    toolchain.stderr = "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2 GiB"
    result = run_vla_tune(_request(split, tmp_path))
    assert _check(result, TRAINING_CHECK).outcome is Outcome.UNCHECKED


def test_a_timeout_is_could_not_check(toolchain, split, tmp_path):
    toolchain.raises = subprocess.TimeoutExpired(["python"], 5)
    result = run_vla_tune(_request(split, tmp_path, timeout_s=5))
    check = _check(result, TRAINING_CHECK)
    assert check.outcome is Outcome.UNCHECKED and "5s (timeout)" in check.detail
    assert _no_record(tmp_path)
    assert "LeRobot had not started: there is no" in check.detail


def test_a_timeout_before_the_first_logged_step_says_so(toolchain, split, tmp_path):
    toolchain.raises = subprocess.TimeoutExpired(["python"], 5)
    toolchain.log_text = "INFO ot_train.py:784 Creating dataset\n"
    result = run_vla_tune(_request(split, tmp_path, timeout_s=5))
    assert "LeRobot logged no training step" in _check(result, TRAINING_CHECK).detail


def test_a_timeout_names_the_step_reached_and_the_run_dir_to_remove(toolchain, split, tmp_path):
    toolchain.raises = subprocess.TimeoutExpired(["python"], 5)
    toolchain.log_text = (
        "INFO ot_train.py:889 step:11K smpl:704K ep:2K epch:704.00 loss:0.061 grdn:0.9\n"
        "INFO ot_train.py:889 step:12K smpl:768K ep:2K epch:768.00 loss:0.058 grdn:0.8\n"
        "INFO ot_train.py:933 something else\n"
    )
    result = run_vla_tune(_request(split, tmp_path, timeout_s=5))
    detail = _check(result, TRAINING_CHECK).detail
    assert f"LeRobot had logged step 12K (its lerobot_train.log) ({DEFAULT_STEPS} steps" in detail
    assert f"Remove {tmp_path / 'tuned' / 'lerobot'} before running again" in detail


def test_the_vla_timeout_default_is_a_day_not_the_llm_paths(split, tmp_path):
    assert DEFAULT_TIMEOUT_S == 24 * 3600 != LLM_DEFAULT_TIMEOUT_S
    assert _request(split, tmp_path).timeout_s == DEFAULT_TIMEOUT_S


def _no_policy(tmp_path: Path) -> bool:
    out = tmp_path / "tuned"
    return not (out / "policy").exists() and not list(out.glob(".policy.partial-*"))


def test_a_policy_left_by_a_stopped_run_is_removed(toolchain, split, tmp_path):
    toolchain.raises = subprocess.TimeoutExpired(["python"], 5)
    toolchain.partial_before_raise = True
    run_vla_tune(_request(split, tmp_path, timeout_s=5))
    assert _no_policy(tmp_path)


def test_a_policy_that_failed_its_checks_is_not_left_where_convert_looks(
    toolchain, split, tmp_path
):
    toolchain.result_overrides = {"checkpoint_step": 1}
    result = run_vla_tune(_request(split, tmp_path))
    assert result.outcome is Outcome.FAILED
    assert _no_policy(tmp_path)
    assert result.policy_dir is None


def test_a_policy_that_cannot_be_removed_is_said(toolchain, split, tmp_path, monkeypatch):
    import litetune.vla_tune as vla_tune

    def stuck(path):
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(vla_tune.shutil, "rmtree", stuck)
    toolchain.skip_files = ("model.safetensors",)
    result = run_vla_tune(_request(split, tmp_path))
    assert _check(result, POLICY_CHECK).outcome is Outcome.FAILED
    assert any("could not be removed" in t and ".policy.partial-" in t for t in result.limitations)


# -- the dataset LeRobot loads ------------------------------------------------


def test_a_dataset_whose_digests_differ_is_refused_by_the_script(toolchain, split, tmp_path):
    toolchain.refuse_dataset_with = "LeRobot loads the dataset from /stale, and its ..."
    result = run_vla_tune(_request(split, tmp_path))
    check = _check(result, DATASET_CHECK)
    assert check.outcome is Outcome.FAILED and "/stale" in check.detail
    assert not any(c.name == MODEL_CHECK for c in result.checks.checks)
    assert _no_record(tmp_path) and _no_policy(tmp_path)


def test_a_dataset_that_cannot_be_loaded_is_could_not_check(toolchain, split, tmp_path):
    toolchain.stage = "dataset"
    toolchain.returncode = 1
    toolchain.stderr = "huggingface_hub.errors.HfHubHTTPError: 503"
    result = run_vla_tune(_request(split, tmp_path))
    assert _check(result, DATASET_CHECK).outcome is Outcome.UNCHECKED
    assert _no_record(tmp_path)


@pytest.mark.parametrize(
    "digests",
    [
        {"info_sha256": "c" * 64},
        {"episodes_meta_sha256": "d" * 64},
        {"task_source_sha256": "e" * 64},
        {"task_source_sha256": None},
    ],
)
def test_a_script_reporting_another_dataset_is_a_failure(toolchain, split, tmp_path, digests):
    toolchain.loaded_digests = digests
    result = run_vla_tune(_request(split, tmp_path))
    assert _check(result, DATASET_CHECK).outcome is Outcome.FAILED
    assert _no_record(tmp_path) and _no_policy(tmp_path)


def test_a_script_reporting_no_dataset_is_a_failure(toolchain, split, tmp_path):
    toolchain.result_overrides = {"dataset": None}
    result = run_vla_tune(_request(split, tmp_path))
    assert _check(result, DATASET_CHECK).outcome is Outcome.FAILED


@pytest.mark.parametrize(
    "changes",
    [{"merge": {"compared": 812, "changed_tensors": 0, "max_abs_change": 0.0}}, {"merge": None}],
)
def test_a_lora_merge_that_changed_nothing_is_a_failure(toolchain, split, tmp_path, changes):
    toolchain.adapter_overrides = changes
    result = run_vla_tune(_request(split, tmp_path, method="lora"))
    check = _check(result, POLICY_CHECK)
    assert check.outcome is Outcome.FAILED and "the base, not the tuned one" in check.detail
    assert _no_record(tmp_path) and _no_policy(tmp_path)


def test_a_merge_that_lost_the_adapters_update_is_a_failure(toolchain, split, tmp_path):
    toolchain.adapter_overrides = {
        "merge": {
            "compared": 24,
            "changed_tensors": 24,
            "max_abs_change": 0.01,
            "nonfinite_tensors": 0,
            "lost_tensors": 3,
            "worst_relative_error": 0.9,
        }
    }
    result = run_vla_tune(_request(split, tmp_path, method="lora"))
    check = _check(result, POLICY_CHECK)
    assert check.outcome is Outcome.FAILED
    assert "did not apply the update in 3 tensor(s)" in check.detail
    assert _no_record(tmp_path) and _no_policy(tmp_path)


def test_a_merge_with_non_finite_tensors_is_a_failure(toolchain, split, tmp_path):
    toolchain.adapter_overrides = {
        "merge": {
            "compared": 812,
            "changed_tensors": 0,
            "max_abs_change": 0.0,
            "nonfinite_tensors": 24,
        }
    }
    result = run_vla_tune(_request(split, tmp_path, method="lora"))
    check = _check(result, POLICY_CHECK)
    assert check.outcome is Outcome.FAILED and "non-finite values in 24" in check.detail
    assert _no_record(tmp_path) and _no_policy(tmp_path)


def test_a_training_whose_last_loss_is_nan_is_a_failure(toolchain, split, tmp_path):
    toolchain.result_overrides = {"train_loss_last": math.nan}
    result = run_vla_tune(_request(split, tmp_path, method="lora"))
    check = _check(result, TRAINING_CHECK)
    assert check.outcome is Outcome.FAILED and "diverged" in check.detail
    assert _no_record(tmp_path) and _no_policy(tmp_path)


def test_exit_zero_without_a_result_is_a_failure(toolchain, split, tmp_path):
    toolchain.write_result = False
    result = run_vla_tune(_request(split, tmp_path))
    assert _check(result, POLICY_CHECK).outcome is Outcome.FAILED
    assert _no_record(tmp_path)


def test_a_checkpoint_short_of_the_planned_steps_is_a_training_failure(toolchain, split, tmp_path):
    toolchain.result_overrides = {"checkpoint_step": 200}
    result = run_vla_tune(_request(split, tmp_path))
    assert _check(result, TRAINING_CHECK).outcome is Outcome.FAILED
    assert _no_record(tmp_path)


@pytest.mark.parametrize(
    "reload",
    [
        {"max_abs_diff": 1e-3},
        {"lora_keys": 4},
        {"only_in_saved": ["model.state_proj.weight"]},
    ],
)
def test_a_policy_that_does_not_load_back_identically_is_a_failure(
    toolchain, split, tmp_path, reload
):
    base = {
        "class": "SmolVLAPolicy",
        "tensors": 812,
        "only_in_saved": [],
        "only_in_loaded": [],
        "lora_keys": 0,
        "max_abs_diff": 0.0,
    }
    toolchain.result_overrides = {"reload": base | reload}
    result = run_vla_tune(_request(split, tmp_path))
    assert _check(result, POLICY_CHECK).outcome is Outcome.FAILED
    assert _no_record(tmp_path)


def test_a_missing_processor_file_is_a_failure(toolchain, split, tmp_path):
    toolchain.skip_files = ("policy_postprocessor.json",)
    result = run_vla_tune(_request(split, tmp_path))
    check = _check(result, POLICY_CHECK)
    assert check.outcome is Outcome.FAILED and "policy_postprocessor.json" in check.detail


@pytest.mark.parametrize(
    "skipped, said",
    [
        (
            (
                "tokenizer/tokenizer.json",
                "tokenizer/tokenizer_config.json",
                "tokenizer/special/added_tokens.json",
            ),
            "artifact tokenizer, which is missing",
        ),
        (("policy_postprocessor_step_0_unnormalizer_processor.safetensors",), "state file"),
    ],
)
def test_a_policy_missing_a_declared_processor_file_is_a_failure(
    toolchain, split, tmp_path, skipped, said
):
    # The 2026-12 e2e failure: the tokenizer artifact the preprocessor declares was not copied.
    toolchain.skip_files = skipped
    result = run_vla_tune(_request(split, tmp_path))
    check = _check(result, POLICY_CHECK)
    assert check.outcome is Outcome.FAILED and said in check.detail
    assert _no_record(tmp_path)


def test_a_saved_config_still_marked_peft_is_a_failure(toolchain, split, tmp_path):
    toolchain.saved_config = toolchain.saved_config | {"use_peft": True}
    result = run_vla_tune(_request(split, tmp_path, method="lora"))
    assert _check(result, POLICY_CHECK).outcome is Outcome.FAILED


def test_an_adapter_of_another_rank_is_a_failure(toolchain, split, tmp_path):
    toolchain.adapter_overrides = {"r": 16}
    result = run_vla_tune(_request(split, tmp_path, method="lora"))
    assert _check(result, POLICY_CHECK).outcome is Outcome.FAILED


def test_a_full_run_that_produced_an_adapter_is_a_failure(toolchain, split, tmp_path):
    toolchain.result_overrides = {"adapter": {"r": 64, "alpha": 64}}
    result = run_vla_tune(_request(split, tmp_path))
    assert _check(result, POLICY_CHECK).outcome is Outcome.FAILED


# ---------------------------------------------------------------------------
# Refusals of the request, before any environment
# ---------------------------------------------------------------------------


def _refused(toolchain, request, match: str) -> None:
    with pytest.raises(VlaTuneError, match=match):
        run_vla_tune(request)
    assert toolchain.calls == []


def test_a_split_that_is_not_a_vla_split_is_refused(toolchain, tmp_path):
    split = _write_split(tmp_path / "split.json", kind="jsonl")
    _refused(toolchain, _request(split, tmp_path), "kind is 'jsonl'")


def test_a_split_with_overlapping_episodes_is_refused(toolchain, tmp_path):
    split = _write_split(tmp_path / "split.json", heldout_episodes=[1, 2])
    _refused(toolchain, _request(split, tmp_path), "both train and held-out")


def test_a_split_without_training_frames_is_refused(toolchain, tmp_path):
    split = _write_split(tmp_path / "split.json", frames={"heldout": 5})
    _refused(toolchain, _request(split, tmp_path), "frames.train")


@pytest.mark.parametrize(
    "dataset",
    [
        ({"info_sha256": None}, "is not a sha256"),
        ({"episodes_meta_sha256": "not-a-digest"}, "is not a sha256"),
        ({"task_source_sha256": None}, "task_source_sha256 is None"),
        ({"task_source": None}, "task_source is None"),
    ],
)
def test_a_split_without_the_dataset_digests_is_refused(toolchain, tmp_path, dataset):
    changes, match = dataset
    split = _write_split(tmp_path / "split.json", dataset=_split_record()["dataset"] | changes)
    _refused(toolchain, _request(split, tmp_path), match)


def test_a_local_policy_of_another_type_is_refused(toolchain, split, tmp_path):
    policy = tmp_path / "act_policy"
    policy.mkdir()
    (policy / "config.json").write_text('{"type": "act"}', encoding="utf-8")
    _refused(toolchain, _request(split, tmp_path, model=str(policy)), "'act' policy")


def test_a_vla_tune_output_is_refused_naming_its_policy(toolchain, split, tmp_path):
    tuned = tmp_path / "earlier"
    (tuned / "policy").mkdir(parents=True)
    (tuned / "litetune.json").write_text('{"direction": "vla"}', encoding="utf-8")
    _refused(
        toolchain,
        _request(split, tmp_path, model=str(tuned)),
        re.escape(str(Path("earlier", "policy"))),
    )


def test_a_model_that_is_neither_a_directory_nor_a_hub_id_is_refused(toolchain, split, tmp_path):
    _refused(toolchain, _request(split, tmp_path, model="./nowhere"), "neither")


def recorded(out: Path) -> Path:
    """Record what is in `out` as an earlier tune's (`owned.MARKER`)."""
    from litetune import owned
    from litetune.vla_tune import WRITTEN_NAMES

    owned.write_marker(out, "earlier-run")
    owned.record_outputs(out, WRITTEN_NAMES, run_id="earlier-run")
    return out


def test_an_earlier_runs_recorded_run_directory_is_replaced(toolchain, split, tmp_path):
    (tmp_path / "tuned" / "lerobot").mkdir(parents=True)
    (tmp_path / "tuned" / "lerobot" / "earlier.txt").write_text("earlier", encoding="utf-8")
    recorded(tmp_path / "tuned")

    result = run_vla_tune(_request(split, tmp_path))

    assert toolchain.specs
    assert not (tmp_path / "tuned" / "lerobot" / "earlier.txt").exists()
    assert any("replaced the outputs an earlier run recorded" in t for t in result.limitations)


def test_an_earlier_runs_recorded_policy_directory_is_replaced(toolchain, split, tmp_path):
    (tmp_path / "tuned" / "policy").mkdir(parents=True)
    (tmp_path / "tuned" / "policy" / "earlier.txt").write_text("earlier", encoding="utf-8")
    recorded(tmp_path / "tuned")

    result = run_vla_tune(_request(split, tmp_path))

    assert toolchain.specs
    assert not (tmp_path / "tuned" / "policy" / "earlier.txt").exists()
    assert any("replaced the outputs an earlier run recorded" in t for t in result.limitations)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"lora_rank": 8}, "--lora-rank: read with --method lora only"),
        ({"lora_alpha": 8}, "--lora-alpha: read with --method lora only"),
        ({"method": "qlora"}, "--method qlora"),
        ({"method": "lora", "lora_rank": 0}, "--lora-rank must be a positive integer"),
        ({"batch_size": 0}, "--batch-size must be a positive integer"),
        ({"learning_rate": 0.0}, "--learning-rate must be a positive number"),
        ({"epochs": float("nan")}, "--epochs must be a positive number"),
        ({"timeout_s": 0}, "--timeout-s must be at least 1"),
    ],
)
def test_bad_request_fields_are_refused(split, tmp_path, kwargs, match):
    with pytest.raises(VlaTuneError, match=match):
        _request(split, tmp_path, **kwargs)


def test_a_revision_for_a_local_policy_is_refused(split, tmp_path):
    policy = tmp_path / "base"
    policy.mkdir()
    with pytest.raises(VlaTuneError, match="no revision"):
        _request(split, tmp_path, model=str(policy), revision="main")


# ---------------------------------------------------------------------------
# The flags the CLI refuses on this path
# ---------------------------------------------------------------------------

# The `tune` flags the VLA path reads (vla_tune.LLM_ONLY_FLAGS's comment).
VLA_FLAGS = {
    "help",
    "model",
    "data",
    "output_dir",
    "method",
    "lora_rank",
    "lora_alpha",
    "learning_rate",
    "batch_size",
    "micro_batch_size",
    "epochs",
    "seed",
    "dtype",
    "revision",
    "timeout_s",
    "no_provision",
    "json",
}


def _tune_dests() -> dict[str, argparse.Action]:
    parser = build_parser()
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    return {a.dest: a for a in sub.choices["tune"]._actions}


def test_every_tune_flag_is_either_read_or_refused_by_name():
    dests = _tune_dests()
    refused = {dest for dest, _ in LLM_ONLY_FLAGS} | {d for d, _, _ in UNSET_RECIPE_FLAGS}
    assert refused.isdisjoint(VLA_FLAGS)
    assert set(dests) == refused | VLA_FLAGS


def test_each_refused_flag_is_named_as_typed_and_defaults_to_not_given():
    dests = _tune_dests()
    for dest, flag in [*LLM_ONLY_FLAGS, *((d, f) for d, f, _ in UNSET_RECIPE_FLAGS)]:
        assert flag in dests[dest].option_strings, dest
        assert dests[dest].default in (None, False), dest


# ---------------------------------------------------------------------------
# The script's helpers, exec'd here
# ---------------------------------------------------------------------------


@pytest.fixture
def script() -> dict[str, Any]:
    namespace: dict[str, Any] = {"__name__": "vla_train_script"}
    exec(compile(_VLA_TRAIN_SCRIPT, "vla_train_script.py", "exec"), namespace)
    return namespace


def test_the_last_logged_loss_is_read_off_lerobots_log(script):
    log = "\n".join(
        [
            "INFO 2026-12-08 10:00:00 ot_train.py:784 Output dir: /x",
            "INFO 2026-12-08 10:01:00 ot_train.py:889 step:200 smpl:13K ep:40 epch:12.80 "
            "loss:0.153 grdn:1.204 lr:1.0e-04 updt_s:0.410 data_s:0.002",
            "INFO 2026-12-08 10:02:00 ot_train.py:889 step:400 smpl:26K ep:80 epch:25.60 "
            "loss:0.042 grdn:0.811 lr:9.9e-05 updt_s:0.401 data_s:0.002",
            "INFO 2026-12-08 10:02:01 ot_train.py:933 Checkpoint policy after step 400",
        ]
    )
    loss, line = script["last_loss"](log)
    assert loss == 0.042 and "step:400" in line


def test_no_logged_loss_is_none_not_zero(script):
    assert script["last_loss"]("INFO End of training\n") == (None, None)


def test_the_script_copies_exactly_the_processor_files_in_their_layout(script, tmp_path):
    checkpoint, policy_dir = tmp_path / "pretrained_model", tmp_path / "policy"
    expected = write_processors(checkpoint)
    for name in ("config.json", "model.safetensors", "policy_preprocessor_stale.json"):
        (checkpoint / name).write_bytes(b"x")
    policy_dir.mkdir()
    assert script["copy_processors"](checkpoint, policy_dir) == expected
    copied = sorted(
        p.relative_to(policy_dir).as_posix() for p in policy_dir.rglob("*") if p.is_file()
    )
    assert copied == expected
    for name in expected:
        assert (policy_dir / name).read_bytes() == PROCESSOR_FILES[name]


def test_the_script_never_copies_a_processor_file_over_one_written(script, tmp_path):
    checkpoint, policy_dir = tmp_path / "pretrained_model", tmp_path / "policy"
    write_processors(checkpoint)
    (policy_dir / "tokenizer").mkdir(parents=True)
    (policy_dir / "tokenizer" / "tokenizer.json").write_bytes(b"written first")
    with pytest.raises(FileExistsError):
        script["copy_processors"](checkpoint, policy_dir)
    assert (policy_dir / "tokenizer" / "tokenizer.json").read_bytes() == b"written first"


def test_the_script_uses_the_shared_processor_definition(script):
    assert PROCESSOR_FILES_SOURCE in _VLA_TRAIN_SCRIPT
    shared: dict[str, Any] = {}
    exec(compile(PROCESSOR_FILES_SOURCE, "processor_source", "exec"), shared)
    assert script["processor_files"].__code__.co_code == shared["processor_files"].__code__.co_code


def test_the_script_hashes_the_dataset_with_the_shared_source(script):
    # One algorithm: prepare's script and this one embed the same source.
    assert DIGEST_SOURCE in _VLA_TRAIN_SCRIPT
    shared: dict[str, Any] = {}
    exec(compile(DIGEST_SOURCE, "digest_source", "exec"), shared)
    assert script["dataset_digests"].__code__.co_code == shared["dataset_digests"].__code__.co_code
    assert "meta_digests" not in script


def test_the_dataset_digests_cover_the_task_source(script, tmp_path):
    (tmp_path / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (tmp_path / "data" / "chunk-000").mkdir(parents=True)
    (tmp_path / "meta" / "info.json").write_bytes(b"{}")
    (tmp_path / "meta" / "episodes" / "chunk-000" / "file-000.parquet").write_bytes(b"ep")
    (tmp_path / "meta" / "tasks.parquet").write_bytes(b"tasks")
    (tmp_path / "data" / "chunk-000" / "file-000.parquet").write_bytes(b"rows")
    episodes = script["dataset_digests"](str(tmp_path), "meta/episodes")
    data = script["dataset_digests"](str(tmp_path), "data")
    assert episodes["task_source_sha256"] is None
    assert (
        data["task_source_sha256"]
        == hashlib.sha256(
            (
                f"meta/tasks.parquet\0{hashlib.sha256(b'tasks').hexdigest()}\n"
                f"data/chunk-000/file-000.parquet\0{hashlib.sha256(b'rows').hexdigest()}\n"
            ).encode()
        ).hexdigest()
    )
    assert data["info_sha256"] == episodes["info_sha256"] == hashlib.sha256(b"{}").hexdigest()


@pytest.mark.parametrize(
    ("key", "name"),
    [
        ("info_sha256", "meta/info.json"),
        ("episodes_meta_sha256", "meta/episodes/**/*.parquet"),
        ("task_source_sha256", "meta/tasks.parquet and data/**/*.parquet"),
    ],
)
def test_a_dataset_problem_names_the_digest_that_differs(script, key, name):
    expected = {
        "info_sha256": "a" * 64,
        "episodes_meta_sha256": "b" * 64,
        "task_source_sha256": "c" * 64,
    }
    assert script["dataset_problem"](expected, dict(expected), "/root") is None
    problem = script["dataset_problem"](expected, expected | {key: "f" * 64}, "/r")
    assert f"{key} ({name}) is {'f' * 64}" in problem
    others = [k for k in expected if k != key]
    assert not any(f"{k} (" in problem for k in others)
    assert "HF_LEROBOT_HOME" in problem


# `float` inside `_Tensor` is its method, as torch's is.
_Number = float


@dataclass
class _Tensor:
    """Just what `merge_change` asks of a torch tensor."""

    values: tuple[float, ...]
    dtype: str = "torch.float32"

    @property
    def shape(self) -> tuple[int]:
        return (len(self.values),)

    def _other(self, other: _Tensor | float) -> tuple[float, ...]:
        if isinstance(other, _Tensor):
            return other.values
        return (other,) * len(self.values)

    def __add__(self, other: _Tensor | float) -> _Tensor:
        return _Tensor(tuple(a + b for a, b in zip(self.values, self._other(other), strict=True)))

    def __mul__(self, other: float) -> _Tensor:
        return _Tensor(tuple(a * other for a in self.values))

    def __truediv__(self, other: _Tensor) -> _Tensor:
        return _Tensor(tuple(a / b for a, b in zip(self.values, other.values, strict=True)))

    def numel(self) -> int:
        return len(self.values)

    def float(self) -> _Tensor:
        return self

    def detach(self) -> _Tensor:
        return self

    def cpu(self) -> _Tensor:
        return self

    def __sub__(self, other: _Tensor) -> _Tensor:
        return _Tensor(tuple(a - b for a, b in zip(self.values, other.values, strict=True)))

    def abs(self) -> _Tensor:
        return _Tensor(tuple(abs(v) for v in self.values))

    def max(self) -> _Tensor:
        return _Tensor((max(self.values),))

    def item(self) -> _Number:
        return self.values[0]

    def isfinite(self) -> _Finite:
        return _Finite(all(math.isfinite(v) for v in self.values))


@dataclass
class _Finite:
    value: bool

    def all(self) -> bool:
        return self.value


def test_the_merge_change_counts_tensors_the_merge_moved(script):
    before = {"q.weight": _Tensor((1.0, 2.0)), "v.weight": _Tensor((3.0,)), "x": _Tensor((0.0,))}
    after = {"q.weight": _Tensor((1.0, 2.5)), "v.weight": _Tensor((3.0,)), "y": _Tensor((1.0,))}
    assert script["merge_change"](before, after) == {
        "compared": 2,
        "changed_tensors": 1,
        "max_abs_change": 0.5,
        "nonfinite_tensors": 0,
    }
    same = {"q.weight": _Tensor((1.0, 2.0))}
    assert script["merge_change"](same, dict(same))["changed_tensors"] == 0


def test_the_merge_change_counts_a_nan_merge_as_non_finite_not_unchanged(script):
    """A diverged adapter merges nan into the weights; nan - w compares as no change."""
    before = {"q.weight": _Tensor((1.0, 2.0)), "v.weight": _Tensor((3.0,))}
    after = {"q.weight": _Tensor((math.nan, 2.0)), "v.weight": _Tensor((3.5,))}
    got = script["merge_change"](before, after)
    assert got["nonfinite_tensors"] == 1 and got["changed_tensors"] == 1


def test_the_merge_change_counts_an_update_the_merge_rounded_away(script):
    before = {"q.weight": _Tensor((1.0, 2.0)), "v.weight": _Tensor((3.0, 4.0))}
    expected = {"q.weight": _Tensor((0.5, 0.25)), "v.weight": _Tensor((0.002, 0.001))}
    # q kept its update; v's float32 weight did not take its update.
    after = {"q.weight": _Tensor((1.5, 2.25)), "v.weight": _Tensor((3.0, 4.0))}
    got = script["merge_change"](before, after, expected)
    assert got["changed_tensors"] == 1 and got["lost_tensors"] == 1
    assert got["worst_relative_error"] > 1.0 and got["unmatched_tensors"] == 0
    # Within float32's rounding of base + update, an update is kept, however small it is.
    eps = script["DTYPE_EPS"]["torch.float32"]
    near = {**after, "v.weight": _Tensor((3.002 * (1 + eps), 4.001))}
    assert script["merge_change"](before, near, expected)["lost_tensors"] == 0
    tiny = {"w.weight": _Tensor((1e-6,))}
    one = {"w.weight": _Tensor((1.0,))}
    merged = {"w.weight": _Tensor((1.0 + 1e-6 + 0.4 * eps,))}
    assert script["merge_change"](one, merged, tiny)["lost_tensors"] == 0
    beyond = {"w.weight": _Tensor((1.0 + 1e-6 + 8 * eps,))}
    assert script["merge_change"](one, beyond, tiny)["lost_tensors"] == 1


@pytest.mark.parametrize(
    ("in_file", "loaded"),
    [
        # lerobot/pi05_libero_finetuned_v044's keys carry the prefix already.
        ("model.time_mlp_in.weight", "model.time_mlp_in.weight"),
        # An OpenPI checkpoint's (lerobot/pi05_base): no prefix, and the older MLP name.
        ("action_time_mlp_in.weight", "model.time_mlp_in.weight"),
        ("action_time_mlp_out.bias", "model.time_mlp_out.bias"),
        (
            "paligemma_with_expert.gemma_expert.model.layers.0.self_attn.q_proj.weight",
            "model.paligemma_with_expert.gemma_expert.model.layers.0.self_attn.q_proj.weight",
        ),
    ],
)
def test_a_pi05_files_key_is_the_name_lerobot_loads_it_under(script, in_file, loaded):
    assert script["pi05_state_name"](in_file) == loaded


def test_the_merge_change_matches_a_zero_update_on_an_unchanged_weight(script):
    before = {"q.weight": _Tensor((1.0,)), "z.weight": _Tensor((5.0, 6.0))}
    expected = {"q.weight": _Tensor((0.5,)), "z.weight": _Tensor((0.0, 0.0))}
    after = {"q.weight": _Tensor((1.5,)), "z.weight": _Tensor((5.0, 6.0))}
    got = script["merge_change"](before, after, expected)
    assert got["lost_tensors"] == 0 and got["unmatched_tensors"] == 0
    assert got["changed_tensors"] == 1


def test_the_merge_change_checks_a_bfloat16_weight_within_bfloat16s_rounding(script):
    # An update below what bfloat16 holds at the weight's size leaves the weight as it was.
    before = {"v.weight": _Tensor((3.0,), "torch.bfloat16")}
    expected = {"v.weight": _Tensor((0.002,))}
    after = {"v.weight": _Tensor((3.0,), "torch.bfloat16")}
    assert script["merge_change"](before, after, expected)["lost_tensors"] == 0
    # A dtype the check has no epsilon for leaves the tensor unmatched, not passed.
    odd = {"v.weight": _Tensor((3.002,), "torch.float8_e4m3fn")}
    assert script["merge_change"](before, odd, expected)["unmatched_tensors"] == 1


# -- check_dataset, against stand-ins for the two LeRobot names it imports ----


@dataclass
class _FakeLeRobot:
    """`LeRobotDatasetMetadata` resolving to `root`, the hub cache, and the downloads asked for."""

    root: Path
    hub_cache: Path
    downloads: list[dict[str, Any]] = field(default_factory=list)
    data_files: dict[str, bytes] = field(default_factory=dict)

    def install(self, monkeypatch) -> None:
        fake = self

        class Metadata:
            def __init__(self, repo_id, root=None, revision=None):
                self.root = fake.root
                self.revision = revision

        def snapshot_download(repo_id, **kwargs):
            fake.downloads.append({"repo_id": repo_id, **kwargs})
            for rel, data in fake.data_files.items():
                (fake.root / rel).parent.mkdir(parents=True, exist_ok=True)
                (fake.root / rel).write_bytes(data)
            return str(fake.root)

        modules = {
            "lerobot": types.ModuleType("lerobot"),
            "lerobot.datasets": types.ModuleType("lerobot.datasets"),
            "lerobot.datasets.dataset_metadata": types.ModuleType("dm"),
            "lerobot.utils": types.ModuleType("lerobot.utils"),
            "lerobot.utils.constants": types.ModuleType("constants"),
            "huggingface_hub": types.ModuleType("huggingface_hub"),
        }
        modules["lerobot.datasets.dataset_metadata"].LeRobotDatasetMetadata = Metadata  # type: ignore[attr-defined]
        modules["lerobot.utils.constants"].HF_LEROBOT_HUB_CACHE = fake.hub_cache  # type: ignore[attr-defined]
        modules["huggingface_hub"].snapshot_download = snapshot_download  # type: ignore[attr-defined]
        for name, module in modules.items():
            monkeypatch.setitem(sys.modules, name, module)


def _meta_tree(root: Path) -> dict[str, str]:
    """A dataset's meta/ (no data/), and the split's digests of it with data/rows."""
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (root / "meta" / "info.json").write_bytes(b"{}")
    (root / "meta" / "episodes" / "chunk-000" / "file-000.parquet").write_bytes(b"ep")
    (root / "meta" / "tasks.parquet").write_bytes(b"tasks")
    shared: dict[str, Any] = {}
    exec(compile(DIGEST_SOURCE, "digest_source", "exec"), shared)
    (root / "data" / "chunk-000").mkdir(parents=True)
    (root / "data" / "chunk-000" / "file-000.parquet").write_bytes(b"rows")
    digests = shared["dataset_digests"](str(root), "data")
    (root / "data" / "chunk-000" / "file-000.parquet").unlink()
    return digests


def _spec(digests: dict[str, str], root: str | None) -> dict[str, Any]:
    return {
        "dataset": {
            "repo_id": "lerobot/libero",
            "root": root,
            "revision": DATASET_SHA,
            "task_source": "data",
            **digests,
        }
    }


def test_a_hub_snapshot_gets_its_data_files_before_they_are_hashed(script, tmp_path, monkeypatch):
    cache = tmp_path / "hub"
    root = cache / "datasets--lerobot--libero" / "snapshots" / DATASET_SHA
    digests = _meta_tree(root)
    fake = _FakeLeRobot(root, cache, data_files={"data/chunk-000/file-000.parquet": b"rows"})
    fake.install(monkeypatch)
    found, problem = script["check_dataset"](_spec(digests, None))
    assert problem is None, problem
    assert (
        found["data_fetched"] is True
        and found["task_source_sha256"] == digests["task_source_sha256"]
    )
    (download,) = fake.downloads
    assert download["allow_patterns"] == ["data/**"] and download["revision"] == DATASET_SHA
    assert download["cache_dir"] == cache


def test_a_local_copy_outside_the_hub_cache_is_hashed_as_it_is(script, tmp_path, monkeypatch):
    # A stale HF_LEROBOT_HOME/<repo_id> without data/: nothing is fetched into it, and the data
    # digest it fails is named.
    root = tmp_path / "home" / "lerobot" / "libero"
    digests = _meta_tree(root)
    fake = _FakeLeRobot(root, tmp_path / "hub")
    fake.install(monkeypatch)
    found, problem = script["check_dataset"](_spec(digests, None))
    assert fake.downloads == [] and found["data_fetched"] is False
    assert problem is not None and "task_source_sha256 (" in problem


def test_a_user_root_is_never_fetched_into(script, tmp_path, monkeypatch):
    # Even inside the hub cache: a --dataset.root is the user's directory.
    cache = tmp_path / "hub"
    root = cache / "inside"
    digests = _meta_tree(root)
    (root / "meta" / "tasks.parquet").unlink()
    fake = _FakeLeRobot(root, cache, data_files={"data/chunk-000/file-000.parquet": b"rows"})
    fake.install(monkeypatch)
    _, problem = script["check_dataset"](_spec(digests, str(root)))
    assert fake.downloads == []
    # A file the digests cover is missing: named, not a crash.
    assert problem is not None and "has no" in problem and "tasks.parquet" in problem


def test_a_changed_tasks_file_is_named(script, tmp_path, monkeypatch):
    cache = tmp_path / "hub"
    root = cache / "snap"
    digests = _meta_tree(root)
    (root / "meta" / "tasks.parquet").write_bytes(b"other tasks")
    fake = _FakeLeRobot(root, cache, data_files={"data/chunk-000/file-000.parquet": b"rows"})
    fake.install(monkeypatch)
    _, problem = script["check_dataset"](_spec(digests, None))
    assert problem is not None and "task_source_sha256 (meta/tasks.parquet" in problem
    assert "info_sha256 (" not in problem


_VLA_WRITTEN = (
    "lerobot",
    "policy",
    ".policy.partial-12345",
    "vla_train_script.py",
    "vla_train_spec.json",
    "vla_train_result.json",
    "lerobot_train.log",
    "litetune.json",
    "tune.json",
    ".litetune-tune-run",
)


@pytest.mark.parametrize("claimed", [False, True])
@pytest.mark.parametrize("kind", planting.KINDS)
@pytest.mark.parametrize("name", _VLA_WRITTEN)
def test_nothing_planted_in_the_output_directory_is_written_through_or_deleted(
    toolchain, split, tmp_path, name, kind, claimed
):
    target = planting.outside(tmp_path)
    before = planting.tree(target)
    out = tmp_path / "tuned"
    if claimed and name != planting.MARKER:
        planting.mark(out)
    planted = out / name
    planting.plant(planted, kind, target)

    with pytest.raises(VlaTuneError, match="training was not attempted"):
        run_vla_tune(_request(split, tmp_path))

    assert planting.tree(target) == before
    assert planting.left_alone(planted, kind)
    assert toolchain.calls == []


def test_a_second_run_into_a_directory_the_first_recorded_is_let_in(toolchain, split, tmp_path):
    toolchain.returncode = 1
    toolchain.stderr = "Traceback: something"
    first = run_vla_tune(_request(split, tmp_path))
    assert (tmp_path / "tuned" / "vla_train_script.py").is_file()
    marker = json.loads((tmp_path / "tuned" / planting.MARKER).read_text(encoding="utf-8"))
    assert "vla_train_script.py" in marker["files"]

    second = run_vla_tune(_request(split, tmp_path))

    assert second.run_id == first.run_id


def test_a_report_path_inside_an_unclaimed_directory_is_refused(split, tmp_path):
    from litetune.checks import CheckSet
    from litetune.vla_tune import VlaTuneResult
    from litetune.vla_tune import write_report as write

    out = tmp_path / "tuned"
    out.mkdir()
    result = VlaTuneResult(request=_request(split, tmp_path), checks=CheckSet(name="t"))

    with pytest.raises(OSError, match="is not this run's"):
        write(result, out / "report.json")
    assert list(out.iterdir()) == []


# ---------------------------------------------------------------------------
# What the record and the report say
# ---------------------------------------------------------------------------


def test_a_groot_run_records_the_decay_floor_it_was_not_given(toolchain, split, tmp_path):
    base = tmp_path / "groot-base"
    base.mkdir()
    (base / "config.json").write_text(json.dumps({"type": "groot"}), encoding="utf-8")
    toolchain.saved_config = {"type": "groot", "use_peft": False, "device": "cuda"}
    result = run_vla_tune(_request(split, tmp_path, model=str(base)))
    assert result.outcome is Outcome.PASSED, result.checks.as_dict()
    (spec,) = toolchain.specs
    assert not any(a.startswith("--policy.scheduler_decay_lr") for a in spec["train_argv"])
    record = json.loads((tmp_path / "tuned" / "litetune.json").read_text(encoding="utf-8"))
    assert record["scheduler_decay_lr"] is None


def test_a_smolvla_run_records_the_decay_floor_it_was_given(toolchain, split, tmp_path):
    result = run_vla_tune(_request(split, tmp_path))
    assert result.outcome is Outcome.PASSED
    record = json.loads((tmp_path / "tuned" / "litetune.json").read_text(encoding="utf-8"))
    assert f"--policy.scheduler_decay_lr={record['scheduler_decay_lr']!r}" in record["lerobot_argv"]


def test_a_trained_run_says_training_completed(toolchain, split, tmp_path):
    result = run_vla_tune(_request(split, tmp_path))
    assert result.outcome is Outcome.PASSED
    assert result.limitations[0] == NOT_VERIFIED
    assert result.as_dict()["unverified_reason"] == NOT_VERIFIED


@pytest.mark.parametrize("how", ["refused", "failed", "features"])
def test_a_run_that_did_not_train_does_not_say_training_completed(toolchain, split, tmp_path, how):
    if how == "refused":
        toolchain.refuse_with = "lerobot/pi0 is a 'pi0' policy"
    elif how == "features":
        toolchain.refuse_features_with = "the dataset's action is 40 wide"
    else:
        toolchain.returncode, toolchain.stage = 1, "train"
        toolchain.stderr = "AttributeError: 'NoneType' object has no attribute 'shape'"
    result = run_vla_tune(_request(split, tmp_path))
    assert result.outcome is not Outcome.PASSED
    assert NOT_VERIFIED not in result.limitations
    assert result.as_dict()["unverified_reason"] == NOT_TRAINED
    assert not any("training completed" in line for line in summarise(result))


def test_a_dataset_wider_than_the_policy_takes_fails_with_the_reason(toolchain, tmp_path):
    features = {
        "observation.state": {"dtype": "float32", "shape": [40]},
        "action": {"dtype": "float32", "shape": [7]},
        "observation.images.top": {"dtype": "image", "shape": [64, 64, 3]},
    }
    dataset = {**_split_record()["dataset"], "features": features}
    split = _write_split(tmp_path / "prepared" / "split.json", dataset=dataset)
    toolchain.refuse_features_with = (
        "the dataset's observation.state is 40 wide, and the policy takes at most 32 "
        "(max_state_dim in its config.json)"
    )
    result = run_vla_tune(_request(split, tmp_path))
    assert result.outcome is Outcome.FAILED
    assert _check(result, FEATURES_CHECK).outcome is Outcome.FAILED
    assert "40 wide" in _check(result, FEATURES_CHECK).detail
    (spec,) = toolchain.specs
    assert spec["widths"] == {"observation.state": 40, "action": 7}


@pytest.mark.parametrize(
    ("widths", "said"),
    [
        ({"observation.state": 32, "action": 32}, None),
        ({"observation.state": 33, "action": 7}, "observation.state is 33 wide"),
        ({"observation.state": 8, "action": 40}, "action is 40 wide"),
        ({}, None),
    ],
)
def test_the_script_compares_the_widths_with_the_policy_s_own_limits(script, widths, said):
    config = {"type": "smolvla", "max_state_dim": 32, "max_action_dim": 32}
    got = script["width_problem"](config, widths)
    assert (got is None) if said is None else (said in got and "at most 32" in got)
    # A config that does not say its limit is not given one.
    assert script["width_problem"]({"type": "smolvla"}, {"action": 400}) is None


def test_a_pi05_state_wider_than_max_state_dim_is_left_to_the_prompt_length(script):
    config = {"type": "pi05", "max_state_dim": 32, "max_action_dim": 32}
    assert script["width_problem"](config, {"observation.state": 40, "action": 7}) is None
    assert "action is 40 wide" in script["width_problem"](config, {"action": 40})


# ---------------------------------------------------------------------------
# The base policy's revision with the Hub offline
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_hub(monkeypatch, tmp_path):
    """A huggingface_hub whose Hub answers per `hub.online`, and whose cache holds one
    snapshot of lerobot/smolvla_base at BASE_SHA."""
    snapshot = tmp_path / "hub" / "models--lerobot--smolvla_base" / "snapshots" / BASE_SHA
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text(json.dumps({"type": "smolvla"}), encoding="utf-8")
    hub = types.ModuleType("huggingface_hub")
    hub.online = True
    hub.asked = []
    hub.downloads = []

    class HfApi:
        def model_info(self, repo, revision=None):
            hub.asked.append(repo)
            if not hub.online:
                raise ConnectionError("cannot reach huggingface.co")
            return types.SimpleNamespace(sha="f" * 40)

    def hf_hub_download(repo, name, revision=None, local_files_only=False):
        hub.downloads.append((repo, revision, local_files_only))
        if local_files_only:
            if repo != "lerobot/smolvla_base" or revision not in (None, BASE_SHA):
                raise FileNotFoundError(f"{repo} at {revision} is not in the cache")
            return str(snapshot / name)
        if not hub.online:
            raise ConnectionError("cannot reach huggingface.co")
        return str(snapshot / name)

    hub.HfApi = HfApi
    hub.hf_hub_download = hf_hub_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    return hub


def _hub_spec(**over: Any) -> dict[str, Any]:
    return {"model_is_local": False, "model": "lerobot/smolvla_base", "revision": None, **over}


def test_with_the_hub_offline_the_base_is_read_from_the_cached_snapshot(
    script, fake_hub, monkeypatch
):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    config, sha, problem, how = script["model_config"](_hub_spec())
    assert config == {"type": "smolvla"} and problem is None
    assert sha == BASE_SHA and how == "cache: HF_HUB_OFFLINE is set"
    assert fake_hub.asked == []


def test_when_the_hub_does_not_answer_the_cached_snapshot_is_used(script, fake_hub):
    fake_hub.online = False
    config, sha, problem, how = script["model_config"](_hub_spec())
    assert sha == BASE_SHA and problem is None
    assert how.startswith("cache: asking the Hub failed (ConnectionError")


def test_the_hub_s_answer_is_used_when_it_answers(script, fake_hub):
    _, sha, _, how = script["model_config"](_hub_spec())
    assert sha == "f" * 40 and how == "hub"


def test_with_no_cached_snapshot_the_hub_s_error_stands(script, fake_hub):
    fake_hub.online = False
    with pytest.raises(ConnectionError):
        script["model_config"](_hub_spec(model="lerobot/other"))


def test_the_record_keeps_where_the_base_revision_came_from(toolchain, split, tmp_path):
    toolchain.result_overrides = {"base_revision_source": "cache: HF_HUB_OFFLINE is set"}
    result = run_vla_tune(_request(split, tmp_path))
    assert result.outcome is Outcome.PASSED
    record = json.loads((tmp_path / "tuned" / "litetune.json").read_text(encoding="utf-8"))
    assert record["base_revision"] == BASE_SHA
    assert record["base_revision_source"] == "cache: HF_HUB_OFFLINE is set"
    assert any("huggingface_hub's cache" in t for t in result.limitations)


TRAIN_ARGV = ["--dataset.repo_id=lerobot/libero", "--policy.path=lerobot/smolvla_base", "--steps=3"]


def test_a_base_the_hub_resolved_is_trained_at_its_commit(script):
    assert script["base_argv"](TRAIN_ARGV, BASE_SHA, "hub", None) == [
        *TRAIN_ARGV,
        f"--policy.pretrained_revision={BASE_SHA}",
    ]
    assert script["base_argv"](TRAIN_ARGV, None, None, None) == TRAIN_ARGV


@pytest.mark.parametrize(
    "how", ["cache: HF_HUB_OFFLINE is set", "cache: asking the Hub failed (HfHubHTTPError: 401)"]
)
def test_a_base_read_from_the_cache_is_trained_from_its_snapshot_folder(script, how, tmp_path):
    snapshot = tmp_path / "models--lerobot--smolvla_base" / "snapshots" / BASE_SHA
    got = script["base_argv"](TRAIN_ARGV, BASE_SHA, how, snapshot)
    # The Hub is never asked for the base again; the dataset arguments stay as they are.
    assert got == [TRAIN_ARGV[0], f"--policy.path={snapshot}", TRAIN_ARGV[2]]
    assert not any(a.startswith("--policy.pretrained_revision") for a in got)


def test_the_cached_snapshot_is_the_folder_model_config_read(script, fake_hub, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    _, sha, _, _ = script["model_config"](_hub_spec())
    folder = script["cached_snapshot"](_hub_spec(), sha)
    assert folder.name == BASE_SHA and (folder / "config.json").is_file()
    assert fake_hub.downloads[-1] == ("lerobot/smolvla_base", BASE_SHA, True)


def test_the_training_child_keeps_this_environment():
    # Offline for the whole child would stop a dataset that is not cached yet from downloading.
    assert "proc = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT)\n" in (
        _VLA_TRAIN_SCRIPT
    )
    assert 'base_argv(spec["train_argv"], sha, how, snapshot)' in _VLA_TRAIN_SCRIPT


def test_a_relative_local_base_is_recorded_absolute(toolchain, split, tmp_path, monkeypatch):
    base = tmp_path / "work" / "groot-base"
    base.mkdir(parents=True)
    (base / "config.json").write_text(json.dumps({"type": "groot"}), encoding="utf-8")
    toolchain.saved_config = {"type": "groot", "use_peft": False, "device": "cuda"}
    monkeypatch.chdir(tmp_path / "work")
    result = run_vla_tune(_request(split, tmp_path, model="groot-base"))
    assert result.outcome is Outcome.PASSED, result.checks.as_dict()
    record = json.loads((tmp_path / "tuned" / "litetune.json").read_text(encoding="utf-8"))
    assert record["base_model"] == str(base.resolve())


# ---------------------------------------------------------------------------
# The recipe flags LeRobot takes: --micro-batch-size and --dtype, and the two it cannot set
# ---------------------------------------------------------------------------


def _policy(tmp_path: Path, kind: str, **config: Any) -> Path:
    policy = tmp_path / f"base-{kind}"
    policy.mkdir(exist_ok=True)
    (policy / "config.json").write_text(json.dumps({"type": kind, **config}), encoding="utf-8")
    return policy


@pytest.mark.parametrize("kind", ["smolvla", "groot", "pi05"])
def test_without_the_new_flags_the_request_and_argv_are_unchanged(split, tmp_path, kind):
    model = "lerobot/smolvla_base" if kind == "smolvla" else str(_policy(tmp_path, kind))
    request = _request(split, tmp_path, model=model)
    assert (request.micro_batch_size, request.dtype, request.accumulation) == (None, None, 1)
    out = request.as_dict()
    assert not {"micro_batch_size", "gradient_accumulation_steps", "dtype"} & set(out)
    argv = train_argv(request, read_split(split), steps=40, device="cpu")
    assert not [a for a in argv if a.startswith(("--accelerator.", "--policy.dtype"))]
    assert "--batch_size=" + str(request.batch) in argv and "--steps=40" in argv


def test_a_micro_batch_accumulates_and_counts_lerobots_steps_in_micro_batches(split, tmp_path):
    request = _request(split, tmp_path, batch_size=64, micro_batch_size=16)
    assert request.accumulation == 4
    argv = train_argv(request, read_split(split), steps=1016, device="cuda")
    plain = train_argv(
        _request(split, tmp_path, batch_size=64), read_split(split), steps=1016, device="cuda"
    )
    changed = {a for a in argv} ^ {a for a in plain}
    assert changed == {
        "--accelerator.gradient_accumulation.steps=4",
        "--batch_size=16",
        "--batch_size=64",
        "--steps=4064",
        "--steps=1016",
        "--log_freq=800",
        "--log_freq=200",
        "--save_freq=4064",
        "--save_freq=1016",
    }
    # The plan is in optimiser steps, as before: the same frames per update.
    assert (
        plan_run(request, TRAIN_FRAMES).steps
        == plan_run(_request(split, tmp_path, batch_size=64), TRAIN_FRAMES).steps
    )
    out = request.as_dict()
    assert (out["batch_size"], out["micro_batch_size"], out["gradient_accumulation_steps"]) == (
        64,
        16,
        4,
    )


def test_a_groot_micro_batch_scales_max_steps(split, tmp_path):
    request = _request(split, tmp_path, model=str(_policy(tmp_path, "groot")), micro_batch_size=8)
    assert request.batch == 32 and request.accumulation == 4
    argv = train_argv(request, read_split(split), steps=100, device="cuda")
    assert _flag(argv, "policy.max_steps") == "400"
    assert _flag(argv, "steps") == "400" and _flag(argv, "batch_size") == "8"


def test_a_pi05_micro_batch_scales_its_warmup_and_decay(split, tmp_path):
    request = _request(split, tmp_path, model=str(_policy(tmp_path, "pi05")), micro_batch_size=16)
    assert request.batch == 64 and request.accumulation == 4
    argv = train_argv(request, read_split(split), steps=100, device="cuda")
    assert _flag(argv, "policy.scheduler_warmup_steps") == "4000"
    assert _flag(argv, "policy.scheduler_decay_steps") == "120000"
    long = train_argv(request, read_split(split), steps=40000, device="cuda")
    assert _flag(long, "policy.scheduler_decay_steps") == "160000"


@pytest.mark.parametrize(
    ("kwargs", "said"),
    [
        ({"batch_size": 64, "micro_batch_size": 24}, "a divisor of the batch"),
        ({"batch_size": 8, "micro_batch_size": 16}, "a divisor of the batch"),
        ({"micro_batch_size": 0}, "--micro-batch-size must be a positive integer"),
        ({"micro_batch_size": True}, "--micro-batch-size must be a positive integer"),
    ],
)
def test_a_micro_batch_that_does_not_split_the_batch_is_refused(split, tmp_path, kwargs, said):
    with pytest.raises(VlaTuneError, match=said):
        _request(split, tmp_path, **kwargs)


@pytest.mark.parametrize("kind", ["groot", "pi05"])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_a_dtype_reaches_lerobot_for_groot_and_pi05(split, tmp_path, kind, dtype):
    request = _request(split, tmp_path, model=str(_policy(tmp_path, kind)), dtype=dtype)
    argv = train_argv(request, read_split(split), steps=10, device="cuda")
    assert _flag(argv, "policy.dtype") == dtype
    assert request.as_dict()["dtype"] == dtype


def test_a_dtype_is_refused_for_smolvla_and_float16_for_every_policy(split, tmp_path):
    with pytest.raises(VlaTuneError, match="SmolVLA's modeling does not read a dtype"):
        _request(split, tmp_path, dtype="float32")
    with pytest.raises(VlaTuneError, match="one of bfloat16, float32"):
        _request(split, tmp_path, model=str(_policy(tmp_path, "pi05")), dtype="float16")


def test_a_micro_batch_and_dtype_reach_the_spec_and_the_record(toolchain, split, tmp_path):
    request = _request(
        split,
        tmp_path,
        model=str(_policy(tmp_path, "groot")),
        micro_batch_size=16,
        dtype="bfloat16",
        epochs=2.0,
    )
    toolchain.saved_config = toolchain.saved_config | {"type": "groot"}
    toolchain.result_overrides = {"policy_type": "groot"}
    result = run_vla_tune(request)
    spec = toolchain.specs[0]
    assert spec["accumulation"] == 2
    assert result.outcome is Outcome.PASSED, result.checks.as_dict()
    assert "--policy.dtype=bfloat16" in spec["train_argv"]
    record = json.loads((tmp_path / "tuned" / "litetune.json").read_text(encoding="utf-8"))
    assert (record["micro_batch_size"], record["gradient_accumulation_steps"]) == (16, 2)
    assert record["dtype"] == "bfloat16"
    assert result.as_dict()["request"]["micro_batch_size"] == 16


def test_the_checkpoint_check_counts_micro_batches(toolchain, split, tmp_path):
    result = run_vla_tune(_request(split, tmp_path, epochs=2.0, micro_batch_size=32))
    assert result.outcome is Outcome.PASSED, result.checks.as_dict()
    assert toolchain.specs[0]["accumulation"] == 2
    assert "--steps=64" in toolchain.specs[0]["train_argv"]
    record = json.loads((tmp_path / "tuned" / "litetune.json").read_text(encoding="utf-8"))
    assert (record["steps"], record["batch_size"], record["micro_batch_size"]) == (32, 64, 32)
    # A checkpoint at the optimiser steps alone is short of the micro-batches planned.
    toolchain.result_overrides = {"checkpoint_step": 32}
    again = run_vla_tune(_request(split, tmp_path / "again", epochs=2.0, micro_batch_size=32))
    assert _check(again, TRAINING_CHECK).outcome is Outcome.FAILED


def test_a_run_without_a_micro_batch_gives_the_script_no_accumulation(toolchain, split, tmp_path):
    assert run_vla_tune(_request(split, tmp_path)).outcome is Outcome.PASSED
    assert "accumulation" not in toolchain.specs[0]
    record = json.loads((tmp_path / "tuned" / "litetune.json").read_text(encoding="utf-8"))
    assert not {"micro_batch_size", "gradient_accumulation_steps", "dtype"} & set(record)


def test_smolvlas_schedule_is_scaled_from_the_bases_config(script):
    scaled = script["scaled_schedule_argv"]
    assert scaled({"scheduler_warmup_steps": 500, "scheduler_decay_steps": 9000}, 1) == []
    assert scaled({"scheduler_warmup_steps": 500, "scheduler_decay_steps": 9000}, 3) == [
        "--policy.scheduler_warmup_steps=1500",
        "--policy.scheduler_decay_steps=27000",
    ]
    # SmolVLAConfig's own values for a config.json naming neither.
    assert scaled({}, 2) == [
        "--policy.scheduler_warmup_steps=2000",
        "--policy.scheduler_decay_steps=60000",
    ]
    for bad in (True, "1000", -1, 1.5):
        with pytest.raises(ValueError, match="not a step count"):
            scaled({"scheduler_warmup_steps": bad}, 2)


def test_the_scripts_smolvla_schedule_is_vla_tunes(script):
    from litetune.vla_tune import SMOLVLA_DECAY_STEPS, SMOLVLA_WARMUP_STEPS

    assert dict(script["SMOLVLA_SCHEDULE"]) == {
        "scheduler_warmup_steps": SMOLVLA_WARMUP_STEPS,
        "scheduler_decay_steps": SMOLVLA_DECAY_STEPS,
    }


@pytest.fixture
def vla_dispatched(monkeypatch):
    from litetune import vla_tune

    seen: list[VlaTuneRequest] = []

    def fake(request, events=None):
        from litetune.checks import CheckSet
        from litetune.vla_tune import VlaTuneResult

        seen.append(request)
        return VlaTuneResult(request=request, checks=CheckSet(name="train"))

    monkeypatch.setattr(vla_tune, "run_vla_tune", fake)
    return seen


def _cli(split: Path, tmp_path: Path, *extra: str) -> int:
    from litetune.cli import main

    return main(["tune", "--data", str(split), "--output-dir", str(tmp_path / "t"), *extra])


def test_the_cli_passes_micro_batch_and_dtype_to_the_request(vla_dispatched, split, tmp_path):
    model = str(_policy(tmp_path, "pi05"))
    _cli(split, tmp_path, "--model", model, "--micro-batch-size", "8", "--dtype", "bfloat16")
    (request,) = vla_dispatched
    assert (request.micro_batch_size, request.dtype, request.accumulation) == (8, "bfloat16", 8)


@pytest.mark.parametrize(
    ("flag", "value", "said"),
    [
        ("--max-seq-length", "64", "policy_preprocessor.json"),
        ("--lora-dropout", "0.1", "PeftConfig has no dropout field"),
        ("--lora-dropout", "0", "PeftConfig has no dropout field"),
    ],
)
def test_the_cli_refuses_a_recipe_flag_lerobot_cannot_set_with_why(
    vla_dispatched, split, tmp_path, capsys, flag, value, said
):
    assert _cli(split, tmp_path, "--model", "lerobot/smolvla_base", flag, value) != 0
    assert vla_dispatched == []
    err = capsys.readouterr().err
    assert flag in err and said in err


def _run_script_main(script, tmp_path: Path, kind: str, config: dict[str, Any], **spec: Any):
    """The script's main() up to lerobot-train, which exits 1: what it was given to run."""
    seen: list[list[str]] = []

    def run(argv, stdout=None, stderr=None):
        seen.append(list(argv))
        return subprocess.CompletedProcess(argv, 1)

    script["model_config"] = lambda s: (config, None, None, None)
    script["check_dataset"] = lambda s: ({}, None)
    script["versions"] = lambda: {}
    script["__file__"] = "vla_train_script.py"
    script["subprocess"] = types.SimpleNamespace(run=run, STDOUT=subprocess.STDOUT)
    spec_path = tmp_path / "spec.json"
    full = {
        "policy_type": kind,
        "model": "base",
        "model_is_local": True,
        "train_module": "lerobot.scripts.lerobot_train",
        "train_argv": ["--steps=40"],
        "train_log": str(tmp_path / "train.log"),
        "run_dir": str(tmp_path / "run"),
        "policy_dir": str(tmp_path / "policy"),
        "result_out": str(tmp_path / "result.json"),
        "widths": {},
    } | spec
    spec_path.write_text(json.dumps(full), encoding="utf-8")
    old = sys.argv
    sys.argv = ["vla_train_script.py", str(spec_path)]
    try:
        with pytest.raises(SystemExit) as stop:
            script["main"]()
    finally:
        sys.argv = old
    assert stop.value.code in (1, REFUSED_EXIT)
    return seen, json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))


def test_the_scripts_main_scales_smolvlas_schedule_only_with_accumulation(script, tmp_path):
    config = {"type": "smolvla", "scheduler_warmup_steps": 100, "scheduler_decay_steps": 900}
    (a, b) = (tmp_path / "a", tmp_path / "b")
    a.mkdir()
    b.mkdir()
    seen, _ = _run_script_main(script, a, "smolvla", config, accumulation=4)
    assert seen[0][-2:] == [
        "--policy.scheduler_warmup_steps=400",
        "--policy.scheduler_decay_steps=3600",
    ]
    plain, _ = _run_script_main(script, b, "smolvla", config)
    assert plain[0][-1] == "--steps=40"


def test_the_scripts_main_refuses_a_schedule_that_is_not_a_step_count(script, tmp_path):
    config = {"type": "smolvla", "scheduler_warmup_steps": "soon"}
    seen, result = _run_script_main(script, tmp_path, "smolvla", config, accumulation=2)
    assert seen == []
    assert result["refused_check"] == "model" and "not a step count" in result["refused"]


def test_the_scripts_main_leaves_groot_and_pi05_schedules_to_train_argv(script, tmp_path):
    config = {"type": "groot", "scheduler_warmup_steps": 100}
    seen, _ = _run_script_main(script, tmp_path, "groot", config, accumulation=4)
    assert not [a for a in seen[0] if "scheduler_" in a]


def test_a_run_refused_at_its_marker_is_a_refusal_in_a_line(
    toolchain, split, tmp_path, monkeypatch
):
    from litetune import owned
    from litetune.vla_tune import VlaTuneError

    def refused(out: Path, run_id: str) -> None:
        raise owned.OwnedPathError(f"{out} was claimed by another run (abc)")

    monkeypatch.setattr(owned, "write_marker", refused)
    with pytest.raises(VlaTuneError, match="training was not attempted: .* another run"):
        run_vla_tune(_request(split, tmp_path))
    assert owned._HELD == {}
