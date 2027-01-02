"""`tune` for a SmolVLA policy on a LeRobot episode split (the VLA direction, docs/notes/vla.md).

`litetune tune --model lerobot/smolvla_base --data D/split.json --output-dir T` lands here
when `--data` is a VLA split (`vla_dataset.is_vla_split`). Training is LeRobot's own:
`lerobot.scripts.lerobot_train` runs inside `envs.VLA` with the split's dataset at the
revision prepare resolved and exactly the split's training episodes (`train_argv`). Nothing
LeRobot trains is reimplemented here.

**Defaults, and where each comes from.** `envs.VLA` pins LeRobot 0.7.1; the citations are
0.7.0's. Its docs are not in the wheel or the sdist, so they are cited at the v0.7.0 tag of
huggingface/lerobot (commit 410c095), and the code at the 0.7.0 wheel:

- batch 64: `docs/source/smolvla.mdx:62`, LeRobot's SmolVLA fine-tuning example.
- full learning rate 1e-4: `SmolVLAConfig.optimizer_lr`,
  `lerobot/policies/smolvla/configuration_smolvla.py:74`; its cosine schedule decays to
  `scheduler_decay_lr` 2.5e-6 (`:83`), a fortieth of the peak, which is kept as a ratio when
  the rate is given.
- LoRA: rank 64, alpha 64, learning rate 1e-3 decaying to 1e-4
  (`docs/source/peft_training.mdx:24-25,31-32`); "1e-4 normal, so 1e-3 using LoRA"
  (`:63-64`). The targets are SmolVLA's own default
  (`modeling_smolvla.py:473-482`): this module passes none.
- 20,000 steps when `--epochs` is not given: LeRobot's fine-tuning example ("Training the model
  for 20k steps will roughly take ~4 hrs on a single A100 GPU", `smolvla.mdx:50,62-63`, batch
  64). It is a fixed step count, the same on every dataset, and a choice: nothing says it suits
  a given dataset. The record keeps the epochs it implies (steps × batch / training frames) and
  `steps_from: "default"`. With `--epochs` the steps are `ceil(epochs × training frames /
  batch)` and `steps_from` is `"epochs"`. LeRobot writes one checkpoint, at the last step
  (`--save_freq` = steps; `configs/train.py:170-172`).
- seed 0: litetune's default for every tune path; LeRobot's own is 1000
  (`lerobot/configs/train.py:143`).

"Full" is LeRobot's SmolVLA default, not every weight: the action expert and the state
projection train, the VLM and its vision encoder stay frozen (`configuration_smolvla.py:69-71`).
The saved config's `train_expert_only` and `freeze_vision_encoder` are recorded as read back.

**What is written.** `T/lerobot/` is LeRobot's run directory. LeRobot 0.7.0 saves a PEFT run's
checkpoint as the adapter only (`adapter_model.safetensors`, `adapter_config.json`, no
`model.safetensors`; `lerobot/common/train_utils.py:230-247,335-337`), so after training the
script loads the base the adapter names, applies it and merges it (`merge_and_unload`), the way
LeRobot itself loads an adapter (`lerobot/policies/factory.py:413-447`), and checks that the merge
changed at least one of the base's tensors. `T/policy/` is a plain LeRobot policy directory
either way, with the checkpoint's pre- and post-processor files beside it, and is loaded back
with `SmolVLAPolicy.from_pretrained` and compared tensor by tensor with what was saved. It is
built as `T/.policy.partial-<pid>` and renamed only once those checks pass, and removed when they
do not. `T/litetune.json` records the run (`RECORD_SCHEMA`) with the sha256 of every file in
`T/policy/`; `T/tune.json` is the report.

**The dataset LeRobot loads.** LeRobot 0.7.0 reads a copy under `HF_LEROBOT_HOME/<repo_id>`
before the pinned revision (`lerobot/datasets/dataset_metadata.py:118-152`). Before training, the
script loads the metadata the same way and recomputes, at the root it loaded, the three digests
prepare recorded, with the same code (`vla_dataset.DIGEST_SOURCE`, embedded in both scripts); a
mismatch in any of them is refused, naming which.

The training runs in `envs.VLA` as a generated script; this process imports neither torch nor
lerobot.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import shutil
import subprocess
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from litetune import devices, envs, jsonfile, owned
from litetune._version import __version__
from litetune.checks import Check, CheckSet, Outcome, guard
from litetune.events import EventStream
from litetune.exits import read_returncode
from litetune.owned import OWNED, output_root
from litetune.tune import (
    _GPU_FAILURE_RE,
    DEVICE_CHECK,
    ENV_CHECK,
    METHODS,
    RESUME_FLAG,
    TRAINING_CHECK,
    _mps_advice,
    _tail,
)
from litetune.vla_dataset import (
    DATASET_CHECK_SOURCE,
    DIRECTION,
    POLICY_TYPES,
    PROCESSOR_FILES_SOURCE,
    RECORD_NAME,
    VlaError,
    VlaSplit,
    is_vla_policy,
    processor_files,
    read_split,
)
from litetune.vla_groot import GROOT_LOADER_SOURCE
from litetune.vla_pi05 import config_refusal as pi05_config_refusal
from litetune.vla_pi05_script import LOADER_SOURCE as PI05_LOADER_SOURCE

logger = logging.getLogger(__name__)

# A Hub repo id, `org/name`: the shape `vla_dataset._HUB_ID` accepts for a dataset.
_HUB_ID = re.compile(r"[A-Za-z0-9][\w.-]*/[\w.-]+")

# LeRobot's own step counter as it logs it ("step:12K", `MetricsTracker.__str__`).
_LOGGED_STEP = re.compile(r"\bstep:(\S+)")
# The split's digests of the dataset (`vla_dataset.DIGEST_SOURCE`), all re-checked against the
# copy LeRobot loads.
DATASET_DIGESTS = ("info_sha256", "episodes_meta_sha256", "task_source_sha256")
PARTIAL_PREFIX = ".policy.partial-"

VLA_TUNE_SCHEMA = "litetune.tune-vla/1"
RECORD_SCHEMA = "litetune.vla-policy/1"
POLICY_TYPE = POLICY_TYPES[0]
# GR00T N1.7 (LeRobot `groot`), trained by the same lerobot-train run in envs.VLA_GROOT, from a
# local policy directory (`VlaTuneRequest.policy_type`). Its defaults are GrootConfig's own
# (lerobot 0.7.0 `policies/groot/configuration_groot.py:342-377`): batch 32, learning rate 1e-4,
# a cosine schedule to zero after a warmup of 5% of `max_steps` (`get_scheduler_preset`, :514-525;
# `--policy.max_steps` is set to the run's steps, so the warmup is 5% of this run). "Full" is that
# config's trainable set (tune_projector, tune_diffusion_model, tune_vlln; the language model and
# vision tower frozen). LoRA (LeRobot's PEFT; GrootConfig's own lora_* fields are not wired, :359-
# 369) needs explicit targets, since GrootPolicy names none (`_get_default_peft_targets`): the
# attention projections of the DiT and of the VL self-attention, `GROOT_LORA_TARGETS`. The
# embodiment tables (state encoder, action encoder and decoder) are CategorySpecificLinear
# parameters, not nn.Linear modules, which LoRA does not wrap: a LoRA run keeps them as they are,
# so it suits an embodiment the policy already has; a new robot needs the full run.
GROOT = "groot"
GROOT_DEFAULT_BATCH_SIZE = 32
# GrootConfig.max_steps (`configuration_groot.py:376`).
GROOT_DEFAULT_STEPS = 10_000
GROOT_LORA_TARGETS = (
    r".*\.action_head\.(model|vl_self_attention)\.transformer_blocks\.\d+\.attn1\."
    r"(to_q|to_k|to_v|to_out\.0)"
)
# π0.5 (LeRobot `pi05`), trained by the same lerobot-train run in envs.VLA_PI05, from a local
# policy directory. Its defaults are PI05Config's own (lerobot 0.7.1
# `policies/pi05/configuration_pi05.py:111-123`): learning rate 2.5e-5, cosine to 2.5e-6 after a
# warmup of 1,000 steps over 30,000 decay steps (which LeRobot scales down when --steps is fewer),
# and LeRobot's π0.5 LIBERO recipe's batch 64 and 30,000 steps (docs pi05.mdx:77-104, "Sized for a
# single 80 GB GPU"). LoRA is LeRobot's PEFT with LeRobot's own defaults for π0.5: rank 16
# (`configs/default.py` PeftConfig.r), alpha left to PEFT's LoraConfig default, 8, as LeRobot
# leaves it (PeftConfig.lora_alpha None), and the targets PI05Policy names
# (`modeling_pi05.py:1621-1636`, `PI05_LORA_TARGETS`): the action expert's q and v projections and
# the action and time projections; the vision tower and Gemma 2B are not adapted. The LoRA rate is
# PI05Config's, and Physical Intelligence's own LoRA recipe on LIBERO uses the same peak:
# `pi0_libero_low_mem_finetune` (gemma_2b_lora and gemma_300m_lora) keeps TrainConfig's default
# CosineDecaySchedule, peak_lr 2.5e-5 over 1,000 warmup and 30,000 decay steps to 2.5e-6
# (openpi 215abfb2, src/openpi/training/config.py:488,678-697 and optimizer.py:16-22).
PI05 = "pi05"
PI05_DEFAULT_BATCH_SIZE = 64
PI05_DEFAULT_STEPS = 30_000
PI05_DEFAULT_LEARNING_RATE = {"full": 2.5e-5, "lora": 2.5e-5}
PI05_DECAY_FRACTION = 2.5e-6 / 2.5e-5
# PI05Config.scheduler_warmup_steps and scheduler_decay_steps (configuration_pi05.py:121-122).
PI05_WARMUP_STEPS = 1_000
PI05_DECAY_STEPS = 30_000
PI05_LORA_RANK = 16
PI05_LORA_ALPHA = 8
PI05_LORA_TARGETS = (
    r"(.*\.gemma_expert\..*\.self_attn\.(q|v)_proj|model\.(action_in_proj|action_out_proj|"
    r"time_mlp_in|time_mlp_out))"
)

DEFAULT_MODEL = "lerobot/smolvla_base"
DEFAULT_METHOD = "full"
# The sources of each are in the module docstring.
DEFAULT_BATCH_SIZE = 64
DEFAULT_STEPS = 20_000
DEFAULT_SEED = 0
DEFAULT_LORA_RANK = 64
DEFAULT_LORA_ALPHA = 64
DEFAULT_LEARNING_RATE = {"full": 1e-4, "lora": 1e-3}
# SmolVLAConfig's scheduler_warmup_steps and scheduler_decay_steps (lerobot 0.7.1
# `policies/smolvla/configuration_smolvla.py:81-82`), for a base whose config.json names neither.
SMOLVLA_WARMUP_STEPS = 1_000
SMOLVLA_DECAY_STEPS = 30_000
# The dtypes `--policy.dtype` takes: GrootConfig and PI05Config refuse any other (lerobot 0.7.1
# `configuration_groot.py:452-453`, `configuration_pi05.py:145-146`). SmolVLA's modeling never
# reads the dtype its config inherits (`configs/policies.py:67`); its VLM is loaded in bfloat16
# (`smolvlm_with_expert.py:96`).
POLICY_DTYPES = ("bfloat16", "float32")
# GR00T's, LoRA included: GrootConfig's optimizer_lr. SmolVLA's LoRA rate, 1e-3, diverged on GR00T
# N1.7: `tune --method lora` of nvidia/gr00t17-lerobot-libero_spatial-640 on its LIBERO-Spatial
# data (batch 32, A100, 2026-12-17) went from loss 0.013 at step 200 to 1.24 by step 800 and nan
# from about step 2,200, every adapter tensor non-finite; at 1e-4 the same run ended at 0.009.
GROOT_DEFAULT_LEARNING_RATE = {"full": 1e-4, "lora": 1e-4}
# Where the cosine schedule ends, as a fraction of the peak: SmolVLAConfig's 2.5e-6 / 1e-4, and
# peft_training.mdx's 1e-4 / 1e-3.
DECAY_FRACTION = {"full": 2.5e-6 / 1e-4, "lora": 1e-4 / 1e-3}
# LeRobot logs the running loss every `log_freq` steps, 200 by default (`configs/train.py:163`).
# A shorter run logs at its last step instead, so that it reports a loss at all.
LOG_FREQ = 200
# A bound, not a measurement: LeRobot says 20k steps "will roughly take ~4 hrs on a single A100
# GPU" (`smolvla.mdx:50`), and the LLM tune path's 6 h would kill the default run on any GPU
# more than 1.5 times slower, with nothing saved (one checkpoint, at the last step). Nothing has
# measured how long a run takes here.
DEFAULT_TIMEOUT_S = 24 * 3600

RUN_DIR_NAME = "lerobot"
POLICY_DIR_NAME = "policy"
SCRIPT_NAME = "vla_train_script.py"
SPEC_NAME = "vla_train_spec.json"
RESULT_NAME = "vla_train_result.json"
TRAIN_LOG_NAME = "lerobot_train.log"
TRAIN_MODULE = "lerobot.scripts.lerobot_train"

# What `T/policy/` must hold to be loaded with its processors: `SmolVLAPolicy.from_pretrained`
# reads `config.json` and `SAFETENSORS_SINGLE_FILE` (`huggingface_hub.constants`, imported at
# `lerobot/policies/pretrained.py:26`, read at `:199`), and the processors are saved under the
# names `policy_preprocessor` / `policy_postprocessor` (`lerobot/utils/constants.py:82-83`).
POLICY_REQUIRED_FILES = (
    "config.json",
    "model.safetensors",
    "policy_preprocessor.json",
    "policy_postprocessor.json",
)

DATA_CHECK = "episode split"
DATASET_CHECK = "dataset LeRobot loads is the split's"
MODEL_CHECK = "base policy"
FEATURES_CHECK = "dataset fits the policy"
POLICY_CHECK = "merged policy written"

REFUSED_EXIT = 3
_STDOUT_TAIL = 4000

NOT_VERIFIED = (
    "training completed and nothing has been measured: LeRobot's training loss says how the "
    "policy fits the training episodes, not how it acts on the held-out ones. `litetune verify` "
    "of a converted folder on the split's held-out episodes, scored by action, is what measures "
    "it"
)
# `unverified_reason` of a run whose training did not pass: NOT_VERIFIED says training completed.
NOT_TRAINED = (
    "this run produced no trained policy, so there is nothing to verify; the checks say why it "
    "stopped"
)

# The `tune` flags the VLA path does not read, by `argparse` dest, with the flag as typed
# (`cli._add_tune`). Each is None (False for a switch) unless it was given, so the CLI can refuse
# one that was given by name rather than ignore it. What the VLA path reads: --model, --data,
# --output-dir, --method, --lora-rank, --lora-alpha, --learning-rate, --batch-size,
# --micro-batch-size, --epochs, --seed, --dtype, --revision, --timeout-s, --no-provision, --json.
# The recipe flags it cannot pass on are `UNSET_RECIPE_FLAGS`, refused with the reason.
LLM_ONLY_FLAGS: tuple[tuple[str, str], ...] = (
    ("prompt_mode", "--prompt-mode"),
    ("force_prompt_mode", "--force-prompt-mode"),
    ("declarations", "--declarations"),
    ("decision", "--decision"),
    ("heldout", "--heldout"),
    ("tasks", "--tasks"),
    ("vision_tokens", "--vision-tokens"),
    ("adapter_targets", "--adapter-targets"),
    ("quantized_base", "--quantized-base"),
    ("delivery", "--delivery"),
    ("attn_implementation", "--attn-implementation"),
    ("resume", RESUME_FLAG),
)

# Recipe flags of the LLM path that LeRobot 0.7.1 gives a VLA run no way to set, each with why.
UNSET_RECIPE_FLAGS: tuple[tuple[str, str, str], ...] = (
    (
        "max_seq_length",
        "--max-seq-length",
        "SmolVLA and π0.5 train at the width of the tokenizer step saved with the base "
        "(policy_preprocessor.json), which lerobot-train loads and overrides only the device, "
        "normalizer and rename steps of (lerobot 0.7.1 scripts/lerobot_train.py:660-689), so a "
        "new tokenizer_max_length would change the policy's config.json and not the width it "
        "trains on; GrootConfig has no token limit",
    ),
    (
        "lora_dropout",
        "--lora-dropout",
        "LeRobot's PeftConfig has no dropout field (lerobot 0.7.1 configs/default.py:246-276), "
        "so its LoRA keeps PEFT's own default",
    ),
)


class VlaTuneError(VlaError):
    """A VLA tune request that cannot run, with the reason. Not a statement about any policy."""


def _vla_env() -> envs.StageEnv:
    return envs.VLA


def _config_type(model: Path) -> str | None:
    try:
        config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    kind = config.get("type") if isinstance(config, dict) else None
    return kind if isinstance(kind, str) else None


@dataclass(frozen=True)
class VlaTuneRequest:
    """One SmolVLA fine-tune. A field left None takes the default its constant documents."""

    data: Path
    output_dir: Path
    model: str = DEFAULT_MODEL
    method: str = DEFAULT_METHOD
    lora_rank: int | None = None
    lora_alpha: int | None = None
    learning_rate: float | None = None
    batch_size: int | None = None
    # Frames per forward pass; the rest of `batch` is accumulated (`accumulation`). None: no
    # accumulation, every frame of the batch in one pass.
    micro_batch_size: int | None = None
    epochs: float | None = None
    seed: int | None = None
    # `--policy.dtype`, GR00T and π0.5 only (`POLICY_DTYPES`); None leaves the base config's.
    dtype: str | None = None
    # The base policy's Hub revision; None is what `main` resolves to when the run starts, and
    # the commit it resolved to is what is recorded.
    revision: str | None = None
    timeout_s: int = DEFAULT_TIMEOUT_S
    auto_provision: bool = True
    env: envs.StageEnv = field(default_factory=_vla_env)

    def __post_init__(self) -> None:
        object.__setattr__(self, "data", Path(self.data))
        object.__setattr__(self, "output_dir", output_root(self.output_dir))
        if self.method not in METHODS:
            raise VlaTuneError(
                f"--method {self.method}: a SmolVLA run is one of {', '.join(METHODS)}"
            )
        if self.method != "lora":
            given = [
                flag
                for flag, value in (
                    ("--lora-rank", self.lora_rank),
                    ("--lora-alpha", self.lora_alpha),
                )
                if value is not None
            ]
            if given:
                raise VlaTuneError(
                    f"{', '.join(given)}: read with --method lora only; this is a "
                    f"{self.method} run"
                )
        for flag, value in (
            ("--lora-rank", self.lora_rank),
            ("--lora-alpha", self.lora_alpha),
            ("--batch-size", self.batch_size),
            ("--micro-batch-size", self.micro_batch_size),
        ):
            if value is not None and (isinstance(value, bool) or value < 1):
                raise VlaTuneError(f"{flag} must be a positive integer, got {value!r}")
        for flag, number in (("--learning-rate", self.learning_rate), ("--epochs", self.epochs)):
            if number is not None and not (math.isfinite(number) and number > 0):
                raise VlaTuneError(f"{flag} must be a positive number, got {number!r}")
        if self.timeout_s < 1:
            raise VlaTuneError(f"--timeout-s must be at least 1, got {self.timeout_s}")
        if self.revision is not None and self.model_is_local:
            raise VlaTuneError(
                f"--revision {self.revision}: {self.model} is a local directory, which has no "
                "revision to pin"
            )
        if self.micro_batch_size is not None and self.batch % self.micro_batch_size:
            raise VlaTuneError(
                f"--micro-batch-size {self.micro_batch_size}: the batch of {self.batch} frames "
                "is accumulated over whole micro-batches; pass a divisor of the batch"
            )
        if self.dtype is not None:
            if self.dtype not in POLICY_DTYPES:
                raise VlaTuneError(
                    f"--dtype {self.dtype}: LeRobot builds a GR00T or π0.5 policy in one of "
                    f"{', '.join(POLICY_DTYPES)}"
                )
            if self.policy_type not in (GROOT, PI05):
                raise VlaTuneError(
                    f"--dtype {self.dtype}: SmolVLA's modeling does not read a dtype (lerobot "
                    "0.7.1; its VLM loads in bfloat16), so a SmolVLA run has none to set; --dtype "
                    "is read for GR00T and π0.5"
                )
        if self.policy_type == GROOT and self.env is envs.VLA:
            object.__setattr__(self, "env", envs.VLA_GROOT)
        if self.policy_type == PI05 and self.env is envs.VLA:
            object.__setattr__(self, "env", envs.VLA_PI05)

    @property
    def policy_type(self) -> str:
        """`groot` or `pi05` for a local GR00T or π0.5 policy directory; `smolvla` otherwise (a
        Hub id is read as SmolVLA here, and the script refuses one of another type)."""
        kind = _config_type(Path(self.model)) if self.model_is_local else None
        if kind in (GROOT, PI05):
            return kind
        return POLICY_TYPE

    # -- what the run uses -------------------------------------------------

    @property
    def model_is_local(self) -> bool:
        return Path(self.model).exists()

    @property
    def rate(self) -> float:
        return (
            self.learning_rate
            if self.learning_rate is not None
            else {
                GROOT: GROOT_DEFAULT_LEARNING_RATE,
                PI05: PI05_DEFAULT_LEARNING_RATE,
            }.get(self.policy_type, DEFAULT_LEARNING_RATE)[self.method]
        )

    @property
    def rate_is_default(self) -> bool:
        return self.learning_rate is None

    @property
    def decay_rate(self) -> float:
        if self.policy_type == PI05:
            return self.rate * PI05_DECAY_FRACTION
        return self.rate * DECAY_FRACTION[self.method]

    @property
    def batch(self) -> int:
        if self.batch_size is not None:
            return self.batch_size
        return {GROOT: GROOT_DEFAULT_BATCH_SIZE, PI05: PI05_DEFAULT_BATCH_SIZE}.get(
            self.policy_type, DEFAULT_BATCH_SIZE
        )

    @property
    def accumulation(self) -> int:
        """Micro-batches per optimiser step: `batch` / `micro_batch_size`, 1 without one."""
        return self.batch // self.micro_batch_size if self.micro_batch_size is not None else 1

    @property
    def steps_from(self) -> str:
        return "epochs" if self.epochs is not None else "default"

    @property
    def run_seed(self) -> int:
        return self.seed if self.seed is not None else DEFAULT_SEED

    @property
    def rank(self) -> int | None:
        if self.method != "lora":
            return None
        if self.lora_rank is not None:
            return self.lora_rank
        return PI05_LORA_RANK if self.policy_type == PI05 else DEFAULT_LORA_RANK

    @property
    def alpha(self) -> int | None:
        if self.method != "lora":
            return None
        if self.lora_alpha is not None:
            return self.lora_alpha
        return PI05_LORA_ALPHA if self.policy_type == PI05 else DEFAULT_LORA_ALPHA

    @property
    def run_dir(self) -> Path:
        return self.output_dir / RUN_DIR_NAME

    @property
    def policy_dir(self) -> Path:
        return self.output_dir / POLICY_DIR_NAME

    @property
    def policy_path(self) -> str:
        """What `--policy.path` is given: a local directory absolute, a Hub id as it is."""
        return str(Path(self.model).resolve()) if self.model_is_local else self.model

    def as_dict(self) -> dict[str, Any]:
        out = {
            "direction": DIRECTION,
            "model": self.model,
            "revision": self.revision,
            "data": str(self.data),
            "output_dir": str(self.output_dir),
            "method": self.method,
            "lora_rank": self.rank,
            "lora_alpha": self.alpha,
            "learning_rate": self.rate,
            "learning_rate_source": "default for the method" if self.rate_is_default else "given",
            "scheduler_decay_lr": self.decay_rate,
            "batch_size": self.batch,
            "epochs": self.epochs,
            "steps_from": self.steps_from,
            "seed": self.run_seed,
            "timeout_s": self.timeout_s,
            "environment": {
                "name": self.env.name,
                "identity": self.env.identity,
                "requirements": envs.shown_requirements(self.env.requirements),
            },
        }
        # Only when given, so a run without them records what it recorded before.
        if self.micro_batch_size is not None:
            out["micro_batch_size"] = self.micro_batch_size
            out["gradient_accumulation_steps"] = self.accumulation
        if self.dtype is not None:
            out["dtype"] = self.dtype
        if self.policy_type == GROOT:
            out["policy"] = GROOT
            out["scheduler_decay_lr"] = None
            out["lora_targets"] = GROOT_LORA_TARGETS if self.method == "lora" else None
        if self.policy_type == PI05:
            out["policy"] = PI05
            out["lora_targets"] = PI05_LORA_TARGETS if self.method == "lora" else None
        return out


def plan_steps(epochs: float, frames: int, batch_size: int) -> int:
    """Optimiser steps for `epochs` passes over `frames` at `batch_size`: ceil(e × f / b).

    LeRobot counts one step per batch of frames (`MetricsTracker`'s `epch` is
    samples / num_frames, `lerobot/utils/logging_utils.py`), so this many steps sees each
    training frame `epochs` times on average.
    """
    if frames < 1 or batch_size < 1 or not epochs > 0:
        raise VlaTuneError(
            f"cannot plan steps for {epochs} epochs of {frames} frames at batch {batch_size}"
        )
    return max(1, math.ceil(epochs * frames / batch_size))


@dataclass(frozen=True)
class StepPlan:
    """How long the run trains, and why: `steps_from` is "epochs" (given) or "default"."""

    steps: int
    epochs: float
    steps_from: str

    def as_dict(self) -> dict[str, Any]:
        return {"steps": self.steps, "epochs": self.epochs, "steps_from": self.steps_from}


def plan_run(request: VlaTuneRequest, frames: int) -> StepPlan:
    """`--epochs` turned into steps, or `DEFAULT_STEPS` and the epochs that many steps make."""
    if request.epochs is not None:
        steps = plan_steps(request.epochs, frames, request.batch)
        return StepPlan(steps=steps, epochs=request.epochs, steps_from="epochs")
    if frames < 1:
        raise VlaTuneError(f"cannot plan a run over {frames} training frames")
    default = {GROOT: GROOT_DEFAULT_STEPS, PI05: PI05_DEFAULT_STEPS}.get(
        request.policy_type, DEFAULT_STEPS
    )
    return StepPlan(
        steps=default,
        epochs=default * request.batch / frames,
        steps_from="default",
    )


def log_freq_for(steps: int) -> int:
    return min(LOG_FREQ, steps)


def _float_arg(value: float) -> str:
    return repr(float(value))


def feature_widths(split: VlaSplit) -> dict[str, int]:
    """The width of the split's `observation.state` and `action`, from meta/info.json's features
    as prepare recorded them, where a feature is one-dimensional."""
    features = split.dataset.get("features")
    widths: dict[str, int] = {}
    for key in ("observation.state", "action"):
        feature = features.get(key) if isinstance(features, Mapping) else None
        shape = feature.get("shape") if isinstance(feature, Mapping) else None
        if (
            isinstance(shape, list)
            and len(shape) == 1
            and isinstance(shape[0], int)
            and not isinstance(shape[0], bool)
        ):
            widths[key] = shape[0]
    return widths


def dataset_args(split: VlaSplit) -> tuple[str, str | None, str | None]:
    """`(repo_id, root, revision)` as LeRobot is given them, by `lerobot-train` and the script."""
    repo_id = split.repo_id
    local = split.local_path
    if repo_id is None:
        if local is None:
            raise VlaTuneError(f"{split.path}: the dataset names neither a repo_id nor a path")
        # `DatasetConfig.repo_id` is required (`lerobot/configs/default.py:35`); with `root`
        # given the dataset is read from that directory and the id only names it.
        repo_id = f"local/{Path(local).name}"
    return repo_id, local, split.revision


def train_argv(
    request: VlaTuneRequest, split: VlaSplit, *, steps: int, device: str | None
) -> list[str]:
    """`lerobot-train`'s arguments, without `--policy.pretrained_revision`.

    The script adds the revision once it has resolved the Hub's `main` to a commit, or, when it
    read the base from huggingface_hub's cache, gives the cached snapshot folder as
    `--policy.path` instead (`base_argv`); a local policy directory has none.
    `--policy.input_features=null` and `output_features=null` are what LeRobot's PEFT example
    passes (`peft_training.mdx:22-23`); `make_policy` then takes the
    features from the dataset (`lerobot/policies/factory.py:338-341`), which is why no camera
    rename map is passed. That is read from the code, not established by a run. `--policy.device`
    is left out when the device probe could not answer; LeRobot then picks one itself.

    `steps` are optimiser steps. With a micro-batch, LeRobot counts its steps, its log and save
    frequencies and its schedule in micro-batches (one loop step is one micro-batch, and the
    Accelerator steps the scheduler on every one of them, `step_scheduler_with_optimizer` False:
    lerobot 0.7.1 scripts/lerobot_train.py:769-773 and :845-872, configs/accelerator.py:416), so
    each of those is given `accumulation` times over: a batch of frames per update and the
    schedule counted over the frames seen. LeRobot cycles a loader that keeps its last, shorter
    micro-batch (`drop_last=False`), so an epoch's last update can hold fewer frames. SmolVLA's
    warmup and decay come from the base's config.json, which the script reads, so the script
    scales those (`scaled_schedule_argv`).
    """
    k = request.accumulation
    loop_steps = steps * k
    repo_id, local, revision = dataset_args(split)
    argv = [f"--dataset.repo_id={repo_id}"]
    if local is not None:
        argv.append(f"--dataset.root={local}")
    if revision is not None:
        argv.append(f"--dataset.revision={revision}")
    argv += [
        "--dataset.episodes=[" + ",".join(str(e) for e in split.train_episodes) + "]",
        f"--policy.path={request.policy_path}",
        "--policy.input_features=null",
        "--policy.output_features=null",
        "--policy.push_to_hub=false",
        # LeRobot 0.7.1 logs to trackio unless told not to (`configs/default.py`): it asks for a
        # package only its `training` extra brings, and would sync the run to a Hugging Face Space.
        "--trackio.enable=false",
        f"--policy.optimizer_lr={_float_arg(request.rate)}",
    ]
    if request.policy_type == GROOT:
        # GrootConfig has no decay floor: its cosine runs to zero, warmed up over 5% of
        # max_steps, which is set to this run's steps.
        argv.append(f"--policy.max_steps={loop_steps}")
    else:
        argv.append(f"--policy.scheduler_decay_lr={_float_arg(request.decay_rate)}")
    if request.policy_type == PI05:
        # A checkpoint's own config.json carries the schedule it was trained with (v044: decay
        # over 6,000 steps), which lerobot-train would reuse: over this run's 30,000 steps the
        # rate would sit at its floor for the last 24,000. PI05Config's warmup and decay steps
        # instead, the decay at least the run's steps: LeRobot scales both down to a shorter run
        # (CosineDecayWithWarmupSchedulerConfig.build, lerobot 0.7.1 optim/schedulers.py:145-162)
        # and a longer one decays to its last step.
        argv += [
            f"--policy.scheduler_warmup_steps={PI05_WARMUP_STEPS * k}",
            f"--policy.scheduler_decay_steps={max(steps, PI05_DECAY_STEPS) * k}",
        ]
        if request.method == "full":
            # A full tune trains every weight, PI05Config's default (configuration_pi05.py:
            # 107-108); a checkpoint trained with its VLM frozen would pass both on from its
            # config.json. A LoRA run's scope is its targets, so it leaves them as they are.
            argv += ["--policy.train_expert_only=false", "--policy.freeze_vision_encoder=false"]
        # v044's config.json asks for torch.compile in max-autotune mode; this run turns it off
        # on every device, PI05Config's default (configuration_pi05.py:102); the LoRA run took
        # 14.08 GB without it, by LeRobot's mem_gb (2026-12-25).
        argv.append("--policy.compile_model=false")
    if request.dtype is not None:
        argv.append(f"--policy.dtype={request.dtype}")
    if device is not None:
        argv.append(f"--policy.device={device}")
    if request.micro_batch_size is not None:
        argv.append(f"--accelerator.gradient_accumulation.steps={k}")
    argv += [
        f"--batch_size={request.micro_batch_size or request.batch}",
        f"--steps={loop_steps}",
        f"--seed={request.run_seed}",
        f"--log_freq={log_freq_for(steps) * k}",
        # One checkpoint, at the last step: LeRobot's default also saves every 20,000 steps.
        f"--save_freq={loop_steps}",
        f"--output_dir={request.run_dir}",
    ]
    if request.method == "lora":
        argv += [
            "--peft.method_type=LORA",
            f"--peft.r={request.rank}",
            f"--peft.lora_alpha={request.alpha}",
        ]
        if request.policy_type == GROOT:
            argv.append(f"--peft.target_modules={GROOT_LORA_TARGETS}")
        if request.policy_type == PI05:
            # PI05Policy's own default targets, named so the run does not depend on them.
            argv.append(f"--peft.target_modules={PI05_LORA_TARGETS}")
    return argv


# ---------------------------------------------------------------------------
# The script that runs inside envs.VLA
# ---------------------------------------------------------------------------
#
# Its helpers above `main` import nothing, so the tests `exec` them against plain values. The
# dataset digests are `vla_dataset.DIGEST_SOURCE`, embedded as prepare embeds it: one algorithm.
_VLA_TRAIN_SCRIPT = (
    r'''
"""litetune: SmolVLA fine-tune with lerobot-train, then a plain policy directory."""
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REFUSED_EXIT = 3
POLICY_TYPE = "smolvla"
TRAIN_MODULE = "lerobot.scripts.lerobot_train"
ADAPTER_CONFIG = "adapter_config.json"
ADAPTER_WEIGHTS = "adapter_model.safetensors"
VERSIONED = (
    "lerobot", "torch", "transformers", "peft", "accelerate", "huggingface-hub", "safetensors",
    "draccus",
)
# `MetricsTracker.__str__`: "step:<n> smpl:<n> ep:<n> epch:<x> loss:<x> ..."
# (lerobot/utils/logging_utils.py, AverageMeter "{name}:{avg:.3f}").
LOSS_LINE = re.compile(r"\bstep:\S+\s.*?\bloss:(\S+)")
TAIL = 4000
# SmolVLAConfig's scheduler_warmup_steps and scheduler_decay_steps (vla_tune.SMOLVLA_*_STEPS).
SMOLVLA_SCHEDULE = (("scheduler_warmup_steps", 1000), ("scheduler_decay_steps", 30000))


def write(path, record):
    Path(path).write_text(json.dumps(record, indent=2), encoding="utf-8")


def last_loss(text):
    """The last loss LeRobot logged, with its line, or (None, None)."""
    found = None
    for line in text.splitlines():
        match = LOSS_LINE.search(line)
        if match:
            found = (match.group(1), line.strip())
    if found is None:
        return None, None
    try:
        return float(found[0]), found[1]
    except ValueError:
        return None, found[1]


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


'''
    # The digests and the check of the dataset LeRobot loaded (`check_dataset`), shared with
    # verify's offline script (`vla_dataset.DATASET_CHECK_SOURCE`).
    + DATASET_CHECK_SOURCE
    # `processor_files(directory)`: the processor files a policy needs, artifacts included
    # (`vla_dataset.PROCESSOR_FILES_SOURCE`, the definition convert and verify use).
    + PROCESSOR_FILES_SOURCE
    # `groot_load` and `groot_base_from_defaults`: how a GR00T policy is loaded without the base
    # its config names (`vla_groot.PATCHES`), the export's and verify's own code.
    + GROOT_LOADER_SOURCE
    # `pi05_strict_from_pretrained`: π0.5 loaded strictly (`vla_pi05.PATCHES` pi05_strict_load),
    # the export's and verify's own code.
    + PI05_LOADER_SOURCE
    + r'''

# Each dtype's machine epsilon (torch.finfo(dtype).eps), by str(dtype): a merged weight is
# checked against base + update within the rounding of the dtype it is held in (`merge_change`).
DTYPE_EPS = {"torch.float32": 2.0**-23, "torch.float16": 2.0**-10, "torch.bfloat16": 2.0**-7}
# How many epsilons of |base + update| and |update| an element of a merged weight may sit from
# base + update: PEFT rounds the update once in the weight's dtype and the sum once more
# (peft 0.22.0 tuners/lora/layer.py), each within half an epsilon; four leaves room for the
# update's own matmul in that dtype.
MERGE_ROUNDINGS = 4.0
# The smallest normal float32: a bound of zero (a zero weight and a zero update) still divides.
FLOAT_TINY = 2.0**-126


def expected_deltas(peft_model):
    """Each LoRA layer's base weight as it is before the merge (a copy) and the update the layer
    adds to it (PEFT's `get_delta_weight`, summed over the active adapters), both on the CPU,
    keyed by the merged policy's state-dict name: ({name: base}, {name: update in float32})."""
    bases, deltas = {}, {}
    for name, module in peft_model.named_modules():
        if not hasattr(module, "get_delta_weight") or not hasattr(module, "base_layer"):
            continue
        delta = None
        for adapter in module.active_adapters:
            if adapter in getattr(module, "lora_A", {}):
                d = module.get_delta_weight(adapter).detach().float().cpu()
                delta = d if delta is None else delta + d
        if delta is not None:
            key = name.removeprefix("base_model.model.") + ".weight"
            bases[key] = module.base_layer.weight.detach().clone().cpu()
            deltas[key] = delta
    return bases, deltas


def merge_change(before, after, expected=None):
    """How many tensors the merge changed, of those both state dicts hold, and how many of the
    merged ones hold a value that is not finite (a diverged adapter: its nan would otherwise
    compare as no change). With `expected` (`expected_deltas`), also each adapted weight against
    its base plus the adapter's update: the worst element's distance as a fraction of what the
    weight's dtype rounds (`MERGE_ROUNDINGS` epsilons of |base + update| and |update|), and how
    many tensors exceed it, a merge that lost the update. An update of zero on a weight the merge
    left alone matches; that the merge changed anything at all is `changed_tensors`."""
    shared = sorted(set(before) & set(after))
    changed = nonfinite = 0
    worst = 0.0
    for key in shared:
        a = before[key].float()
        b = after[key].detach().float().cpu()
        if a.shape != b.shape:
            continue
        if b.numel() and not bool(b.isfinite().all()):
            nonfinite += 1
            continue
        delta = (a - b).abs().max().item() if a.numel() else 0.0
        if delta > 0:
            changed += 1
            worst = max(worst, delta)
    out = {"compared": len(shared), "changed_tensors": changed, "max_abs_change": worst,
           "nonfinite_tensors": nonfinite}
    if expected is not None:
        lost, relative, missing = 0, 0.0, 0
        for key, want in expected.items():
            if key not in before or key not in after:
                missing += 1
                continue
            merged = after[key].detach()
            eps = DTYPE_EPS.get(str(merged.dtype))
            want = want.float()
            if eps is None or tuple(merged.shape) != tuple(want.shape):
                missing += 1
                continue
            if not want.numel():
                continue
            target = before[key].float() + want
            bound = (target.abs() + want.abs()) * (MERGE_ROUNDINGS * eps) + FLOAT_TINY
            error = ((merged.float().cpu() - target).abs() / bound).max().item()
            relative = max(relative, error)
            lost += error > 1.0
        out.update({"expected_tensors": len(expected), "unmatched_tensors": missing,
                    "worst_relative_error": relative, "lost_tensors": lost})
    return out


def versions():
    out = {}
    for name in VERSIONED:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def hub_offline():
    """HF_HUB_OFFLINE as huggingface_hub reads it (`constants._is_true`: 1, ON, YES or TRUE)."""
    return os.environ.get("HF_HUB_OFFLINE", "").upper() in ("1", "ON", "YES", "TRUE")


def model_config(spec):
    """The base policy's config.json, the commit it was read at (None for a local dir), a
    problem, and where the commit came from: None for a local dir, "hub" when the Hub resolved
    the revision, else "cache: <why>". With HF_HUB_OFFLINE set, or when the Hub does not answer,
    the revision is the snapshot huggingface_hub's cache holds for it (`local_files_only`; the
    snapshot folder is named by its commit); with no such snapshot the Hub's error stands."""
    if spec["model_is_local"]:
        path = Path(spec["policy_path"]) / "config.json"
        if not path.is_file():
            return None, None, f"{spec['policy_path']} has no config.json", None
        return json.loads(path.read_text(encoding="utf-8")), None, None, None
    from huggingface_hub import HfApi, hf_hub_download

    asked = None
    if not hub_offline():
        try:
            sha = HfApi().model_info(spec["model"], revision=spec["revision"]).sha
        except Exception as exc:  # noqa: BLE001 -- a cached snapshot may still answer
            asked = exc
        else:
            path = hf_hub_download(spec["model"], "config.json", revision=sha)
            return json.loads(Path(path).read_text(encoding="utf-8")), sha, None, "hub"
    try:
        path = Path(hf_hub_download(spec["model"], "config.json", revision=spec["revision"],
                                    local_files_only=True))
    except Exception as cached:
        if asked is not None:
            raise asked from cached
        raise
    how = ("cache: HF_HUB_OFFLINE is set" if asked is None else
           f"cache: asking the Hub failed ({type(asked).__name__}: {asked})"[:600])
    return json.loads(path.read_text(encoding="utf-8")), path.parent.name, None, how


def cached_snapshot(spec, sha):
    """The snapshot folder huggingface_hub's cache holds for the base at commit `sha`, read from
    the cache alone (`local_files_only`): where `model_config` read the base's config."""
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(spec["model"], "config.json", revision=sha,
                                local_files_only=True)).parent


def base_argv(train_argv, sha, how, snapshot):
    """lerobot-train's policy arguments for the base: the Hub id at the commit `sha` when the Hub
    resolved it; the cached snapshot folder as `--policy.path`, with no revision, when the base
    was read from the cache (`how` "cache: ..."), so training never asks the Hub for the base
    again (a 401 on a gated base would end the run as a training failure) while the dataset is
    fetched as it always is. lerobot-train takes a local policy folder as `--policy.path`, as
    tune does for a local base (`VlaTuneRequest.policy_path`)."""
    if how is not None and how.startswith("cache"):
        return [f"--policy.path={snapshot}" if a.startswith("--policy.path=") else a
                for a in train_argv]
    if sha is not None:
        return [*train_argv, f"--policy.pretrained_revision={sha}"]
    return list(train_argv)


def scaled_schedule_argv(config, accumulation):
    """SmolVLA's warmup and decay steps, the base's config.json values (SmolVLAConfig's when it
    names none), `accumulation` times over: with gradient accumulation LeRobot counts its schedule
    in micro-batches (`vla_tune.train_argv`). Nothing for an accumulation of 1."""
    if accumulation == 1:
        return []
    argv = []
    for name, default in SMOLVLA_SCHEDULE:
        value = config.get(name, default)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"the base's config.json has {name} {value!r}, not a step count")
        argv.append(f"--policy.{name}={value * accumulation}")
    return argv


def width_problem(config, widths):
    """Why the dataset's state or action is wider than the policy takes (`max_state_dim`,
    `max_action_dim` in its config.json), or None. SmolVLA pads a narrower vector to those widths
    and passes a wider one through unpadded (`pad_vector`, lerobot/policies/common/
    vla_utils.py:116-127); GR00T refuses a wider one (groot/configuration_groot.py:482-500).
    π0.5 writes the state into the prompt as one bin per value (lerobot 0.7.1
    policies/pi05/processor_pi05.py:73-88) and no layer reads it (it has no state_proj,
    modeling_pi05.py:1286-1288; the proprioceptive memory that would is refused): its state's
    limit is the prompt's length, which `pi05_preflight_prompts` holds it to."""
    limits = (("observation.state", "max_state_dim"), ("action", "max_action_dim"))
    if config.get("type") == "pi05":
        limits = limits[1:]
    for key, limit_name in limits:
        width, limit = (widths or {}).get(key), config.get(limit_name)
        if isinstance(width, int) and isinstance(limit, int) and width > limit:
            return (f"the dataset's {key} is {width} wide, and the policy takes at most {limit} "
                    f"({limit_name} in its config.json)")
    return None


def policy_class(kind):
    """The LeRobot policy class of `kind`; for GR00T, with the loader that reads no base."""
    if kind == "groot":
        from lerobot.policies.groot import GrootPolicy

        groot_base_from_defaults()
        return GrootPolicy
    if kind == "pi05":
        from lerobot.policies.pi05 import PI05Policy

        pi05_strict_from_pretrained()
        return PI05Policy
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    return SmolVLAPolicy


def lerobot_train(kind="groot"):
    """`python <this script> --lerobot-train[-pi05] <args>`: lerobot-train in this process, the
    policy's loader in place first (lerobot-train builds the policy with its from_pretrained):
    GR00T's, or π0.5's strict one."""
    import runpy

    if kind == "pi05":
        pi05_strict_from_pretrained()
        # LeRobot's tokenizer step would train on a cut prompt without saying so: every task
        # checked before the first update, and every batch as it is tokenized.
        pi05_preflight_prompts()
        pi05_refuse_every_truncation()
    else:
        groot_base_from_defaults()
    sys.argv = [TRAIN_MODULE, *sys.argv[2:]]
    runpy.run_module(TRAIN_MODULE, run_name="__main__", alter_sys=True)


def save_policy(checkpoint, policy_dir, kind=POLICY_TYPE):
    """Write `policy_dir` from a LeRobot checkpoint: the adapter merged, or the weights copied."""
    from lerobot.configs.policies import PreTrainedConfig

    cls = policy_class(kind)

    policy_dir.mkdir(parents=True)
    adapter = None
    if (checkpoint / ADAPTER_CONFIG).is_file():
        from peft import PeftConfig, PeftModel

        config = PreTrainedConfig.from_pretrained(checkpoint)
        if kind in ("pi05", "groot"):
            import torch

            # GR00T's own default is float32 (GrootConfig.dtype), so this changes a GR00T merge
            # only after a `--dtype bfloat16` run: GrootPolicy casts to float32 only when its
            # config says so (lerobot 0.7.1 modeling_groot.py:120-121). LeRobot builds π0.5 in
            # its config's dtype, the checkpoint's bfloat16, with only the vision path and the
            # norms kept in float32 (lerobot 0.7.1 modeling_pi05.py:426-447),
            # and PEFT adds the update in the weight's own dtype (peft 0.22.0
            # tuners/lora/layer.py:1474,1486): there the merge rounds most of it away. Both merge in
            # float32; π0.5's file is written by `write_in_base_layout`.
            config.dtype = torch.float32
        peft_config = PeftConfig.from_pretrained(str(checkpoint))
        base = cls.from_pretrained(
            peft_config.base_model_name_or_path, config=config, revision=peft_config.revision
        )
        merged = PeftModel.from_pretrained(base, str(checkpoint), config=peft_config)
        # A copy of each adapted base weight, which the merge writes into, and the update it
        # should add: if PEFT loads no adapter weights the merge changes nothing and the
        # "merged" policy is the base. Each merged element is also checked against base + update
        # within the weight's own dtype rounding: π0.5 and GR00T merge in float32, which keeps it.
        before, expected = expected_deltas(merged)
        policy = merged.merge_and_unload()
        merge = merge_change(before, policy.state_dict(), expected)
        adapted = sorted(expected)
        del expected, before
        policy.config.use_peft = False
        if kind == "pi05":
            from transformers.utils import cached_file

            base_weights = cached_file(
                str(peft_config.base_model_name_or_path), "model.safetensors",
                revision=peft_config.revision,
            )
            # The config says float32: LeRobot builds the policy in its config's dtype, and in the
            # checkpoint's bfloat16 it would round the adapted weights' update away again, so the
            # policy a LeRobot app loads would not be the one convert and verify read. The file
            # keeps the base's layout either way.
            write_in_base_layout(policy, base_weights, policy_dir, adapted)
        else:
            policy.save_pretrained(policy_dir)
        raw = json.loads((checkpoint / ADAPTER_CONFIG).read_text(encoding="utf-8"))
        targets = raw.get("target_modules")
        adapter = {
            "r": raw.get("r"),
            "alpha": raw.get("lora_alpha"),
            "targets": sorted(targets) if isinstance(targets, list) else targets,
            "base_model_name_or_path": raw.get("base_model_name_or_path"),
            "revision": raw.get("revision"),
            # Modules PEFT trains whole: π0.5's file is written from the base's tensors and the
            # adapted ones only (`write_in_base_layout`), so these would be dropped. Refused.
            "modules_to_save": raw.get("modules_to_save"),
            "merge": merge,
            "files": {
                name: {
                    "bytes": (checkpoint / name).stat().st_size,
                    "sha256": digest(checkpoint / name),
                }
                for name in (ADAPTER_CONFIG, ADAPTER_WEIGHTS)
                if (checkpoint / name).is_file()
            },
        }
    else:
        for name in ("config.json", "model.safetensors"):
            shutil.copy2(checkpoint / name, policy_dir / name)
        policy = cls.from_pretrained(checkpoint)
    if (checkpoint / "train_config.json").is_file():
        shutil.copy2(checkpoint / "train_config.json", policy_dir / "train_config.json")
    copy_processors(checkpoint, policy_dir)
    return policy, adapter


def pi05_state_name(name):
    """The state-dict name LeRobot loads a π0.5 file's tensor under (lerobot 0.7.1
    policies/pi05/modeling_pi05.py, `_fix_pytorch_state_dict_keys` and
    `_convert_openpi_state_dict`): OpenPI's `action_time_mlp_in.` and `action_time_mlp_out.` are
    `time_mlp_in.` and `time_mlp_out.`, and a key without the `model.` prefix gains it."""
    for old, new in (("action_time_mlp_in.", "time_mlp_in."),
                     ("action_time_mlp_out.", "time_mlp_out.")):
        if name.startswith(old):
            name = new + name[len(old):]
            break
    return name if name.startswith("model.") else "model." + name


def write_in_base_layout(policy, base_weights, policy_dir, adapted):
    """The merged π0.5 policy as its base's `model.safetensors` holds it: every tensor the adapter
    left alone byte for byte the base's, under the base's name and in its dtype, and each adapted
    one (`adapted`, the state-dict names `expected_deltas` gives) in float32, which keeps its
    update (`merge_change`). A base file's name is matched to the policy's by LeRobot's own
    rule (`pi05_state_name`): an OpenPI checkpoint's keys carry no `model.` prefix. LeRobot's own
    save writes its in-memory state instead: the lm_head again as the language embedding and the
    vision path in float32, a file larger than the base's. Raises ValueError if an adapted
    weight is not in the base's file under its name and shape."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    state = policy.state_dict()
    out = {}
    with safe_open(str(base_weights), "pt") as base:
        names = {pi05_state_name(name): name for name in base.keys()}
        missing = [name for name in adapted if name not in names]
        if missing:
            raise ValueError(
                f"the base's model.safetensors has no {', '.join(missing[:5])}: the merged "
                "weights cannot be written in its layout"
            )
        wanted = {names[name]: name for name in adapted}
        metadata = base.metadata()
        for name in base.keys():
            tensor = base.get_tensor(name)
            if name in wanted:
                merged = state[wanted[name]].detach().to("cpu", torch.float32).contiguous()
                if tuple(merged.shape) != tuple(tensor.shape):
                    raise ValueError(
                        f"{name} is {tuple(merged.shape)} merged and {tuple(tensor.shape)} in "
                        "the base's model.safetensors"
                    )
                tensor = merged
            out[name] = tensor
    policy.config._save_pretrained(policy_dir)
    save_file(out, str(policy_dir / "model.safetensors"), metadata=metadata)


def copy_processors(checkpoint, policy_dir):
    """Copy exactly the processor files, artifact directories included, in their relative
    layout: the tokenizer step's `tokenizer/` is required by `make_pre_post_processors`
    (lerobot 0.7.0 processor/pipeline.py:1088-1092). Returns what was copied."""
    names = processor_files(checkpoint)
    for name in names:
        # Never over a file already written (the merged config.json, say): "xb" refuses one.
        (policy_dir / name).parent.mkdir(parents=True, exist_ok=True)
        with open(checkpoint / name, "rb") as reader, open(policy_dir / name, "xb") as writer:
            shutil.copyfileobj(reader, writer)
    return names


def reload_check(policy, policy_dir, kind=POLICY_TYPE):
    """Load `policy_dir` as LeRobot will and compare every tensor with what was saved."""
    cls = policy_class(kind)

    reloaded = cls.from_pretrained(policy_dir)
    saved = policy.state_dict()
    loaded = reloaded.state_dict()
    shared = sorted(set(saved) & set(loaded))
    worst = 0.0
    for key in shared:
        a = saved[key].detach().float().cpu()
        b = loaded[key].detach().float().cpu()
        if a.shape != b.shape:
            worst = float("inf")
            break
        if a.numel():
            worst = max(worst, (a - b).abs().max().item())
    return {
        "class": type(reloaded).__name__,
        "tensors": len(loaded),
        "only_in_saved": sorted(set(saved) - set(loaded))[:20],
        "only_in_loaded": sorted(set(loaded) - set(saved))[:20],
        "lora_keys": sum(1 for key in loaded if "lora_" in key),
        "max_abs_diff": worst,
    }


def main():
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = spec["result_out"]
    result = {"stage": "model", "versions": versions()}
    write(out, result)

    kind = spec.get("policy_type", POLICY_TYPE)
    config, sha, problem, how = model_config(spec)
    refused_check = "model"
    if problem is None and config.get("type") != kind:
        problem = (
            f"{spec['model']} is a {config.get('type')!r} policy (config.json 'type'); this "
            f"run trains {kind!r}"
        )
        if config.get("type") == "groot" and not spec["model_is_local"]:
            problem += (
                ": a GR00T policy is trained from a local directory (download it first and "
                "give the directory as --model)"
            )
        if config.get("type") == "pi05" and not spec["model_is_local"]:
            problem += (
                ": a π0.5 policy is trained from a local directory (download it first and "
                "give the directory as --model)"
            )
    if problem is None:
        problem = width_problem(config, spec.get("widths"))
        refused_check = "features"
    if problem is not None:
        result.update(refused=problem, refused_check=refused_check)
        write(out, result)
        print(problem, file=sys.stderr)
        sys.exit(REFUSED_EXIT)
    result.update(base_revision=sha, base_revision_source=how, policy_type=config.get("type"),
                  stage="dataset")
    write(out, result)

    found, problem = check_dataset(spec)
    result["dataset"] = found
    if problem is not None:
        result.update(refused=problem, refused_check="dataset")
        write(out, result)
        print(problem, file=sys.stderr)
        sys.exit(REFUSED_EXIT)

    snapshot = cached_snapshot(spec, sha) if how is not None and how.startswith("cache") else None
    policy_args = base_argv(spec["train_argv"], sha, how, snapshot)
    if kind == POLICY_TYPE:
        try:
            policy_args += scaled_schedule_argv(config, spec.get("accumulation", 1))
        except ValueError as exc:
            result.update(refused=str(exc), refused_check="model")
            write(out, result)
            print(exc, file=sys.stderr)
            sys.exit(REFUSED_EXIT)
    if kind == "groot":
        argv = [sys.executable, __file__, "--lerobot-train", *policy_args]
    elif kind == "pi05":
        argv = [sys.executable, __file__, "--lerobot-train-pi05", *policy_args]
    else:
        # `-P`: the working directory off `sys.path`, so a `torch.py` there is not imported.
        argv = [sys.executable, "-P", "-m", spec["train_module"], *policy_args]
    result.update(stage="train", argv=list(policy_args))
    write(out, result)
    started = time.perf_counter()
    with open(spec["train_log"], "w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT)
    result["train_seconds"] = time.perf_counter() - started
    text = Path(spec["train_log"]).read_text(encoding="utf-8", errors="replace")
    result["train_loss_last"], result["train_loss_line"] = last_loss(text)
    result["train_returncode"] = proc.returncode
    write(out, result)
    if proc.returncode != 0:
        sys.stderr.write(text[-TAIL:])
        sys.stderr.flush()
        if proc.returncode < 0 and hasattr(os, "kill"):
            # Killed (the OOM killer, say): die by the same signal, so the parent reads a kill.
            os.kill(os.getpid(), -proc.returncode)
        sys.exit(proc.returncode)

    last = Path(spec["run_dir"]) / "checkpoints" / "last"
    checkpoint = last.resolve() / "pretrained_model"
    step_file = last.resolve() / "training_state" / "training_step.json"
    result.update(
        stage="save",
        checkpoint=str(checkpoint),
        checkpoint_step=json.loads(step_file.read_text(encoding="utf-8")).get("step"),
    )
    write(out, result)

    policy_dir = Path(spec["policy_dir"])
    policy, adapter = save_policy(checkpoint, policy_dir, kind)
    result["adapter"] = adapter
    result["reload"] = reload_check(policy, policy_dir, kind)
    saved = json.loads((policy_dir / "config.json").read_text(encoding="utf-8"))
    keys = ("type", "train_expert_only", "freeze_vision_encoder", "train_state_proj",
            "use_peft", "device")
    if kind == "groot":
        keys = ("type", "tune_llm", "tune_visual", "tune_projector", "tune_diffusion_model",
                "tune_vlln", "use_peft", "device")
    if kind == "pi05":
        keys = ("type", "train_expert_only", "freeze_vision_encoder", "use_peft", "dtype",
                "device")
    result["saved_config"] = {key: saved.get(key) for key in keys}
    result["stage"] = "done"
    write(out, result)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--lerobot-train":
        lerobot_train()
    elif len(sys.argv) > 1 and sys.argv[1] == "--lerobot-train-pi05":
        lerobot_train("pi05")
    else:
        main()
'''
)


# ---------------------------------------------------------------------------
# The result and the report
# ---------------------------------------------------------------------------


@dataclass
class VlaTuneResult:
    """What the run produced. `verified` is a property, and False."""

    request: VlaTuneRequest
    checks: CheckSet
    split: VlaSplit | None = None
    train_frames: int | None = None
    steps: int | None = None
    plan: StepPlan | None = None
    argv: list[str] | None = None
    script_result: dict[str, Any] | None = None
    record: dict[str, Any] | None = None
    policy_dir: Path | None = None
    device: str | None = None
    device_probe: envs.DeviceProbe | None = None
    host: dict[str, Any] | None = None
    mps_memory: devices.MpsMemory | None = None
    returncode: int | None = None
    seconds: float | None = None
    stderr: str = ""
    # The id the output directory was claimed under (`owned.claim`); `None` for a
    # result no run made, whose report is written nowhere in that directory.
    run_id: str | None = None
    stdout_tail: str = ""
    limitations: list[str] = field(default_factory=list)

    @property
    def outcome(self) -> Outcome:
        return self.checks.outcome

    @property
    def ok(self) -> bool:
        return self.outcome is Outcome.PASSED

    @property
    def verified(self) -> bool:
        return False

    def limitation(self, text: str) -> None:
        if text not in self.limitations:
            self.limitations.append(text)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": VLA_TUNE_SCHEMA,
            "direction": DIRECTION,
            "verified": False,
            "unverified_reason": (
                NOT_VERIFIED if NOT_VERIFIED in self.limitations else NOT_TRAINED
            ),
            "outcome": self.outcome.value,
            "request": self.request.as_dict(),
            "split": (
                {
                    "path": str(self.split.path),
                    "train_episodes": len(self.split.train_episodes),
                    "heldout_episodes": len(self.split.heldout_episodes),
                    "train_frames": self.train_frames,
                }
                if self.split is not None
                else None
            ),
            "steps": self.steps,
            "plan": self.plan.as_dict() if self.plan is not None else None,
            "argv": self.argv,
            "script_result": self.script_result,
            "record": self.record,
            "policy_dir": str(self.policy_dir) if self.policy_dir is not None else None,
            "device": self.device,
            "device_probe": self.device_probe.as_dict() if self.device_probe else None,
            "host": self.host,
            "mps_memory": self.mps_memory.as_dict() if self.mps_memory else None,
            "returncode": self.returncode,
            "seconds": round(self.seconds, 3) if self.seconds is not None else None,
            "checks": self.checks.as_dict(),
            "stderr": self.stderr,
            "stdout_tail": self.stdout_tail,
            "limitations": list(self.limitations),
        }


def write_report(result: VlaTuneResult, path: Path | None = None) -> Path:
    """`tune.json`, written for a run that did not finish too."""
    # A NaN or infinite number, which `json.dumps` writes as no JSON, as a string.
    text = jsonfile.dumps(result.as_dict(), indent=2, default=str).encode("utf-8")
    return owned.write_report(result.request.output_dir, WRITTEN_NAMES, result.run_id, text, path)


POLICY_LABELS = {POLICY_TYPE: "SmolVLA", GROOT: "GR00T N1.7", PI05: "π0.5"}


def summarise(result: VlaTuneResult) -> list[str]:
    request = result.request
    full = {
        GROOT: "full (GrootConfig's default: projector, DiT and vlln)",
        # PI05Config freezes nothing by default (configuration_pi05.py:107-108).
        PI05: "full (PI05Config's default: every weight)",
    }.get(request.policy_type, "full (LeRobot's SmolVLA default: expert and state projection)")
    method = f"LoRA r {request.rank} alpha {request.alpha}" if request.method == "lora" else full
    source = "default for the method" if request.rate_is_default else "given"
    lines = [
        f"outcome: {result.outcome.value}",
        f"  {POLICY_LABELS[request.policy_type]} fine-tune of {request.model}, {method}, "
        f"learning rate {request.rate:g} "
        f"({source}), batch {request.batch}",
    ]
    if result.split is not None and result.plan is not None:
        plan = result.plan
        how = (
            f"{plan.epochs:g} epochs given"
            if plan.steps_from == "epochs"
            else f"the default step count, {plan.epochs:.2f} epochs of this split"
        )
        lines.append(
            f"  {len(result.split.train_episodes)} training episodes, {result.train_frames} "
            f"frames: {plan.steps} steps ({how})"
        )
    if result.record is not None:
        loss = result.record.get("train_loss_last")
        lines.append(
            f"  last logged training loss {loss:.4f}"
            if isinstance(loss, float)
            else "  no training loss was logged"
        )
    if result.policy_dir is not None:
        lines.append(f"  policy {result.policy_dir}")
    for check in result.checks.checks:
        if check.outcome is not Outcome.PASSED:
            lines.append(f"  {check.outcome.value}: {check.name} — {check.detail}")
    for text in result.limitations:
        lines.append(f"  note: {text}")
    return lines


# ---------------------------------------------------------------------------
# The stage
# ---------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_digests(directory: Path) -> dict[str, dict[str, Any]]:
    """`{path: {bytes, sha256}}` for every regular file under `directory`, by sorted
    `/`-separated relative path (a processor artifact directory such as `tokenizer/` included)."""
    return {
        path.relative_to(directory).as_posix(): {
            "bytes": path.stat().st_size,
            "sha256": _sha256(path),
        }
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def _read_request(request: VlaTuneRequest) -> tuple[VlaSplit, int]:
    """The split, its training frames, and the refusals that need no environment."""
    try:
        split = read_split(request.data)
    except VlaError as exc:
        raise VlaTuneError(f"--data {request.data}: {exc}") from exc
    frames = split.raw.get("frames")
    train_frames = frames.get("train") if isinstance(frames, Mapping) else None
    if not isinstance(train_frames, int) or isinstance(train_frames, bool) or train_frames < 1:
        raise VlaTuneError(
            f"--data {request.data}: frames.train is {train_frames!r}, not a positive count; "
            "the steps are planned from it"
        )
    model = Path(request.model)
    if not request.model_is_local and _HUB_ID.fullmatch(request.model) is None:
        raise VlaTuneError(
            f"--model {request.model} is neither an existing policy directory nor a Hub id "
            "(org/name)"
        )
    if request.model_is_local:
        if not model.is_dir():
            raise VlaTuneError(f"--model {request.model} is a file, not a policy directory")
        if (
            (model / POLICY_DIR_NAME).is_dir()
            and is_vla_policy(model)
            and not (model / "config.json").is_file()
        ):
            raise VlaTuneError(
                f"--model {request.model} is a VLA tune's output directory; the policy it trained "
                f"is {model / POLICY_DIR_NAME}"
            )
        config_path = model / "config.json"
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise VlaTuneError(
                f"--model {request.model}: no readable config.json ({exc}), so it is not a "
                "LeRobot policy directory"
            ) from exc
        kind = config.get("type") if isinstance(config, dict) else None
        if kind not in (POLICY_TYPE, GROOT, PI05):
            raise VlaTuneError(
                f"--model {request.model} is a {kind!r} policy (config.json 'type'); the VLA path "
                f"trains {POLICY_TYPE!r}, {GROOT!r} and {PI05!r}"
            )
        if kind == PI05:
            # What convert refuses, tune refuses: a policy it trains it could not export. MEM's
            # proprio_history_proj is also kept from a no_init_weights model on load
            # (modeling_pi05.py:1233-1243), so the strict load would pass with it uninitialised.
            refusal = pi05_config_refusal(config)
            if refusal is not None:
                raise VlaTuneError(f"--model {request.model}: {refusal}")
    # `read_split` has refused a split without the digests tune re-checks (`_check_digests`).
    # An earlier run's run directory and policy, which the record vouches for
    # (`owned.claim`), are replaced before this run writes (`_run`).
    return split, train_frames


def _finish(
    result: VlaTuneResult, events: EventStream, check: Check, attempted: bool
) -> VlaTuneResult:
    result.checks.add(check)
    events.check(check)
    events.stage_finished(result.outcome.value, attempted=attempted, direction=DIRECTION)
    return result


def _policy_problem(
    request: VlaTuneRequest, script: Mapping[str, Any], policy_dir: Path
) -> tuple[str, Any] | None:
    """Why the saved policy is not the one this run asked for, with what was observed, or None."""
    missing = [name for name in POLICY_REQUIRED_FILES if not (policy_dir / name).is_file()]
    if missing:
        present = sorted(p.name for p in policy_dir.iterdir()) if policy_dir.is_dir() else []
        return (f"{policy_dir} has no {', '.join(missing)}", {"files": present})
    try:
        processor_files(policy_dir)
    except VlaError as exc:
        return (f"{policy_dir}: its processors cannot be loaded: {exc}", None)
    saved = script.get("saved_config")
    kind = request.policy_type
    if not isinstance(saved, Mapping) or saved.get("type") != kind or saved.get("use_peft"):
        return (f"the saved config.json is not a plain {kind} policy: {saved!r}", saved)
    reload = script.get("reload")
    if not isinstance(reload, Mapping):
        return ("the script did not report loading the saved policy back", None)
    if (
        reload.get("only_in_saved")
        or reload.get("only_in_loaded")
        or reload.get("lora_keys")
        or reload.get("max_abs_diff") != 0.0
    ):
        return (
            "the policy loaded back from disk is not the one saved: "
            f"{reload.get('lora_keys')!r} LoRA tensors, max |Δ| {reload.get('max_abs_diff')!r}, "
            f"only saved {reload.get('only_in_saved')!r}, "
            f"only loaded {reload.get('only_in_loaded')!r}",
            dict(reload),
        )
    adapter = script.get("adapter")
    if request.method == "lora":
        if not isinstance(adapter, Mapping):
            return ("a LoRA run whose checkpoint held no adapter to merge", None)
        if (adapter.get("r"), adapter.get("alpha")) != (request.rank, request.alpha):
            return (
                f"the adapter is r {adapter.get('r')!r} alpha {adapter.get('alpha')!r}, not the "
                f"r {request.rank} alpha {request.alpha} asked for",
                dict(adapter),
            )
        saved = adapter.get("modules_to_save")
        if saved and kind == PI05:
            return (
                f"the adapter trains {saved!r} whole (modules_to_save), which the merged policy "
                "does not carry: only the LoRA-adapted weights are written into the base's layout",
                dict(adapter),
            )
        merge = adapter.get("merge")
        bad = merge.get("nonfinite_tensors") if isinstance(merge, Mapping) else None
        if isinstance(bad, int) and not isinstance(bad, bool) and bad > 0:
            return (
                f"the merged policy holds non-finite values in {bad} tensor(s): the adapter "
                "diverged, so nothing was written",
                merge,
            )
        lost = merge.get("lost_tensors") if isinstance(merge, Mapping) else None
        if isinstance(merge, Mapping) and isinstance(lost, int) and not isinstance(lost, bool):
            if lost > 0:
                return (
                    f"merging the adapter did not apply the update in {lost} tensor(s) (worst "
                    f"element {merge.get('worst_relative_error')!r} times what the weight's dtype "
                    "rounds from base + update): the policy written is not the tuned one",
                    merge,
                )
        unmatched = merge.get("unmatched_tensors") if isinstance(merge, Mapping) else None
        if isinstance(unmatched, int) and not isinstance(unmatched, bool) and unmatched > 0:
            return (
                f"{unmatched} adapted tensor(s) could not be compared with the adapter's update "
                "(absent from the merged policy or of another shape): the merge is unchecked",
                merge,
            )
        changed = merge.get("changed_tensors") if isinstance(merge, Mapping) else None
        if not isinstance(changed, int) or isinstance(changed, bool) or changed < 1:
            return (
                f"merging the adapter changed {changed!r} of the base's tensors: no adapter "
                "weights were applied, so the policy written is the base, not the tuned one",
                merge,
            )
    elif adapter is not None:
        return ("a full run whose checkpoint held a LoRA adapter", adapter)
    return None


def _discard(partial: Path) -> str | None:
    """Remove a policy directory that did not pass; what is left behind, said, if it cannot be."""
    try:
        # Never through a link: it is this run's own directory or nothing.
        OWNED["check_owned"](partial.parent, partial)
        shutil.rmtree(partial)
    except OSError as exc:
        logger.exception("could not remove the unchecked policy directory %s", partial)
        return (
            f"{partial} holds a policy that did not pass its checks and could not be removed "
            f"({type(exc).__name__}: {exc}); remove it by hand, it is not a trained policy"
        )
    return None


def _last_logged_step(log: Path) -> str:
    """The last `step:` LeRobot logged, as it formats it (`format_big_number`: "12K"), said."""
    if not log.exists():
        # The script stops before it opens the log: reading the model's or the dataset's metadata.
        return f"LeRobot had not started: there is no {log}"
    try:
        text = log.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        logger.exception("could not read LeRobot's log %s", log)
        return f"LeRobot's log {log} could not be read ({type(exc).__name__}: {exc})"
    steps = _LOGGED_STEP.findall(text)
    if not steps:
        return f"LeRobot logged no training step in {log}"
    return f"LeRobot had logged step {steps[-1]} (its {log.name})"


# What a VLA run writes at the top of its output directory (`owned`).
WRITTEN_NAMES = (
    RUN_DIR_NAME,
    POLICY_DIR_NAME,
    PARTIAL_PREFIX + "*",
    SCRIPT_NAME,
    SPEC_NAME,
    RESULT_NAME,
    TRAIN_LOG_NAME,
    RECORD_NAME,
    "tune.json",
)


def run_vla_tune(request: VlaTuneRequest, events: EventStream | None = None) -> VlaTuneResult:
    """`_run_vla_tune` in an output directory it claimed (`owned.claim`): one it may not
    write into is refused before anything is read, and what the run wrote is recorded as
    it ends."""
    run_id, why = owned.claim(request.output_dir, WRITTEN_NAMES)
    if why is not None or run_id is None:
        raise VlaTuneError(f"training was not attempted: {why}")
    try:
        result = _run_vla_tune(request, events, run_id)
    except BaseException:
        # The run ended without a report: its folder is given back here (`owned.hold`).
        owned.release(request.output_dir, run_id)
        raise
    result.run_id = run_id
    out = request.output_dir
    if os.path.isfile(out / owned.MARKER):
        try:
            owned.record_outputs(out, WRITTEN_NAMES, run_id=run_id)
        except (OSError, ValueError) as exc:
            logger.exception("could not record what the run wrote into %s", out)
            result.limitation(
                f"what this run wrote into {out} could not be recorded in {owned.MARKER} "
                f"({type(exc).__name__}: {exc}); the next run there refuses what is unrecorded"
            )
    return result


def _run_vla_tune(
    request: VlaTuneRequest, events: EventStream | None, run_id: str
) -> VlaTuneResult:
    """Fine-tune inside `request.env`. A refused request raises `VlaTuneError`; everything
    that happens once the environment is involved is a check in the result.

    The policy is written into `T/.policy.partial-<pid>` and renamed to `T/policy` only once
    every check on it has passed; on any other ending it is removed, so that `convert` and
    `verify`, which accept a bare LeRobot policy directory, never find an unchecked one there.
    """
    partial = request.output_dir / f"{PARTIAL_PREFIX}{os.getpid()}"
    result: VlaTuneResult | None = None
    try:
        result = _run(request, events, partial, run_id)
        return result
    finally:
        if partial.exists():
            left = _discard(partial)
            if left is not None and result is not None:
                result.limitation(left)


def _run(
    request: VlaTuneRequest, events: EventStream | None, partial: Path, run_id: str
) -> VlaTuneResult:
    envs.forget_reported_drops()
    events = events or EventStream(echo_json=False)

    # -- the request, before the environment is touched --------------------
    split, train_frames = _read_request(request)
    plan = plan_run(request, train_frames)
    steps = plan.steps

    events.stage_started("train", model=request.model, direction=DIRECTION)
    result = VlaTuneResult(
        request=request,
        checks=CheckSet(name=f"train:{request.model}:{DIRECTION}"),
        split=split,
        train_frames=train_frames,
        steps=steps,
        plan=plan,
    )
    # NOT_VERIFIED says training completed; it is added where the training check passes, so a run
    # refused or failed does not carry it.
    if plan.steps_from == "default" and request.policy_type == GROOT:
        result.limitation(
            f"no --epochs: {plan.steps} steps, GrootConfig's max_steps, which is "
            f"{plan.epochs:.2f} epochs of this split; a choice, not a value measured on this "
            "dataset"
        )
    elif plan.steps_from == "default" and request.policy_type == PI05:
        result.limitation(
            f"no --epochs: {plan.steps} steps, LeRobot's π0.5 LIBERO recipe, which is "
            f"{plan.epochs:.2f} epochs of this split; a choice, not a value measured on this "
            "dataset"
        )
    elif plan.steps_from == "default":
        result.limitation(
            f"no --epochs: {DEFAULT_STEPS} steps, the length of LeRobot's SmolVLA fine-tuning "
            f"example, which is {plan.epochs:.2f} epochs of this split; a choice, not a value "
            "measured on this dataset"
        )
    data_check = Check.passed(
        DATA_CHECK,
        f"{len(split.train_episodes)} training episodes ({train_frames} frames) of "
        f"{split.repo_id or split.local_path}"
        + (f" at {split.revision[:12]}" if split.revision else "")
        + f"; {len(split.heldout_episodes)} held out for verify",
        observed={
            "train_episodes": len(split.train_episodes),
            "heldout_episodes": len(split.heldout_episodes),
            "train_frames": train_frames,
            **plan.as_dict(),
        },
    )
    result.checks.add(data_check)
    events.check(data_check)

    try:
        setting = devices.device_setting(os.environ)
    except devices.DeviceSettingError as exc:
        return _finish(
            result,
            events,
            Check.unchecked(DEVICE_CHECK, f"training was not attempted: {exc}"),
            attempted=False,
        )

    # -- the environment ---------------------------------------------------
    with guard(ENV_CHECK) as sink:
        if request.auto_provision:
            request.env.provision(events=events)
        if request.env.ready:
            sink.append(
                Check.passed(
                    ENV_CHECK,
                    f"{request.env.name} ({request.env.identity}) ready at {request.env.path}",
                    observed={
                        "name": request.env.name,
                        "identity": request.env.identity,
                        "requirements": envs.shown_requirements(request.env.requirements),
                    },
                )
            )
        else:
            sink.append(
                Check.unchecked(
                    ENV_CHECK,
                    f"environment {request.env.name!r} {request.env.unready_detail}",
                    observed={"name": request.env.name, "identity": request.env.identity},
                )
            )
    environment = result.checks.add(sink[0])
    events.check(environment)
    if not environment.conclusive:
        result.limitation(f"training was not attempted: {environment.detail}")
        events.stage_finished(result.outcome.value, attempted=False, direction=DIRECTION)
        return result

    # -- the device --------------------------------------------------------
    probe = devices.apply_device_setting(envs.resolve_device(request.env, events=events), setting)
    result.device = probe.device
    result.device_probe = probe
    if not probe.answered:
        result.limitation(
            f"{probe.detail}, so this run's device was not established before it started; "
            "--policy.device was not given and LeRobot chose one itself"
        )
    elif probe.cuda_build_without_a_device or probe.cpu_on_macos:
        result.limitation(probe.detail)
    if probe.source == devices.DEVICE_VARIABLE:
        result.limitation(probe.detail)
        events.note(probe.detail, device=probe.device, source=probe.source)
    result.host = devices.host_record(probe)

    child_env: dict[str, str] | None = None
    if probe.device == "mps":
        try:
            result.mps_memory = devices.prepare_mps(probe, os.environ)
        except devices.MpsMemoryRefused as exc:
            result.limitation(f"training was not attempted: {exc}")
            return _finish(
                result,
                events,
                Check.unchecked(
                    DEVICE_CHECK,
                    f"training was not attempted on mps: {exc}",
                    observed={"device": probe.device, "host": result.host},
                ),
                attempted=False,
            )
        child_env = result.mps_memory.child_env
        for text in result.mps_memory.limitations:
            result.limitation(text)
        events.note(
            result.mps_memory.summary(),
            **{k: v for k, v in result.mps_memory.variables.items() if v is not None},
        )

    # -- run it ------------------------------------------------------------
    # Through `owned` alone: no write follows a symlink there, and the
    # directory's record lists what was written.
    workspace = request.output_dir
    OWNED["make_owned_dir"](workspace, workspace)
    try:
        owned.write_marker(workspace, run_id)
    except (OSError, owned.RecordRefused) as exc:
        # Another run's marker, or one that does not read: a refusal, said in a line.
        raise VlaTuneError(f"training was not attempted: {exc}") from None
    # A rerun replaces what an earlier run recorded here: LeRobot does not
    # train into an existing run directory, and a policy is not overwritten
    # file by file. Anything unrecorded was refused when the directory was claimed.
    replaced = owned.remove_recorded(
        workspace,
        WRITTEN_NAMES,
        (RUN_DIR_NAME, POLICY_DIR_NAME, RECORD_NAME, RESULT_NAME),
        run_id=run_id,
    )
    if replaced:
        result.limitation(
            f"replaced the outputs an earlier run recorded in {workspace} ({len(replaced)} "
            f"entries under {RUN_DIR_NAME}/, {POLICY_DIR_NAME}/ and {RECORD_NAME})"
        )
    for existing, what in (
        (request.run_dir, "LeRobot's run directory"),
        (request.policy_dir, "the policy directory"),
    ):
        if existing.exists():
            raise VlaTuneError(
                f"{existing} is still there after the earlier run's recorded files were "
                f"removed ({what}); LeRobot does not train into an existing run directory and "
                "litetune does not overwrite a policy. Give another --output-dir"
            )
    script = workspace / SCRIPT_NAME
    OWNED["write_owned"](workspace, script, _VLA_TRAIN_SCRIPT.encode("utf-8"))
    result_out = workspace / RESULT_NAME
    spec_path = workspace / SPEC_NAME
    result.argv = train_argv(request, split, steps=steps, device=probe.device)
    repo_id, root, revision = dataset_args(split)
    if partial.exists():
        # This process's id from an earlier run that was itself killed; nothing checked it.
        if (left := _discard(partial)) is not None:
            raise VlaTuneError(left)
    spec = {
        "model": request.model,
        "policy_type": request.policy_type,
        "model_is_local": request.model_is_local,
        "policy_path": request.policy_path,
        "revision": request.revision,
        "train_module": TRAIN_MODULE,
        "train_argv": result.argv,
        "train_log": str(workspace / TRAIN_LOG_NAME),
        "run_dir": str(request.run_dir),
        "policy_dir": str(partial),
        "result_out": str(result_out),
        "widths": feature_widths(split),
        # What lerobot-train is given, and the digests prepare recorded for what it loads.
        "dataset": {
            "repo_id": repo_id,
            "root": root,
            "revision": revision,
            "info_sha256": split.dataset["info_sha256"],
            "episodes_meta_sha256": split.dataset["episodes_meta_sha256"],
            "task_source": split.dataset["task_source"],
            "task_source_sha256": split.dataset["task_source_sha256"],
        },
    }
    if request.micro_batch_size is not None:
        # Micro-batches per optimiser step, for SmolVLA's schedule (`scaled_schedule_argv`).
        spec["accumulation"] = request.accumulation
    OWNED["write_owned"](workspace, spec_path, json.dumps(spec, indent=2).encode("utf-8"))
    # A previous attempt's result, or record, would be read as this one's.
    OWNED["unlink_owned"](workspace, result_out)
    OWNED["unlink_owned"](workspace, workspace / RECORD_NAME)
    # Written by LeRobot and the script; neither may be reached through a link.
    for written in (request.run_dir, partial, workspace / TRAIN_LOG_NAME):
        OWNED["check_owned"](workspace, written)

    events.note(
        f"training {request.model} ({request.method}) on {len(split.train_episodes)} episodes, "
        f"{steps} steps at batch {request.batch}",
        device=probe.device,
    )
    started = time.perf_counter()
    try:
        proc = request.env.run(
            ["python", str(script), str(spec_path)], timeout=request.timeout_s, env=child_env
        )
    except subprocess.TimeoutExpired:
        result.seconds = time.perf_counter() - started
        logger.warning("SmolVLA training timed out after %ss", request.timeout_s)
        return _finish(
            result,
            events,
            Check.unchecked(
                TRAINING_CHECK,
                f"no result after {request.timeout_s}s (timeout): the run did not finish, which "
                "says nothing about the policy or the data. "
                f"{_last_logged_step(workspace / TRAIN_LOG_NAME)} "
                f"({steps * request.accumulation} steps planned); "
                "LeRobot saves its "
                "one checkpoint at the last step, so nothing was kept. Remove "
                f"{request.run_dir} before running again: LeRobot does not train into an "
                "existing run directory",
                observed={"timeout_s": request.timeout_s, "steps": steps * request.accumulation},
            ),
            attempted=True,
        )
    except OSError as exc:
        logger.exception("could not start the SmolVLA training script")
        result.seconds = time.perf_counter() - started
        return _finish(
            result,
            events,
            Check.unchecked(
                TRAINING_CHECK,
                f"the training script could not be started: {type(exc).__name__}: {exc}",
            ),
            attempted=False,
        )
    result.seconds = time.perf_counter() - started
    result.returncode = proc.returncode
    result.stderr = proc.stderr or ""
    result.stdout_tail = (proc.stdout or "")[-_STDOUT_TAIL:]

    script_error = ""
    if result_out.is_file():
        try:
            loaded = json.loads(result_out.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            logger.exception("the SmolVLA training script wrote a result that could not be read")
            script_error = f"{type(exc).__name__}: {exc}"
        else:
            if isinstance(loaded, dict):
                result.script_result = loaded
            else:
                script_error = f"{result_out} does not hold a JSON object"
    else:
        script_error = f"no result file at {result_out}"
    script_result = result.script_result or {}
    # Where the script got to: a failure after training finished is the policy's, not training's.
    failed_check = (
        POLICY_CHECK if script_result.get("stage") in ("save", "done") else TRAINING_CHECK
    )

    reading = read_returncode(proc.returncode)
    if not reading.conclusive:
        return _finish(
            result,
            events,
            Check.unchecked(
                failed_check,
                f"training was {reading.describe('the policy or the data')}. "
                f"stderr: {_tail(result.stderr) or 'none'}",
                observed=reading.as_dict() | {"seconds": round(result.seconds, 3)},
            ),
            attempted=True,
        )
    if (
        proc.returncode == REFUSED_EXIT
        and "refused" in script_result
        and script_result.get("refused_check") == "dataset"
    ):
        return _finish(
            result,
            events,
            Check.failed(
                DATASET_CHECK,
                str(script_result["refused"]),
                observed={
                    "split": {k: split.dataset.get(k) for k in DATASET_DIGESTS},
                    "loaded": script_result.get("dataset"),
                },
            ),
            attempted=True,
        )
    if (
        proc.returncode == REFUSED_EXIT
        and "refused" in script_result
        and script_result.get("refused_check") == "features"
    ):
        return _finish(
            result,
            events,
            Check.failed(
                FEATURES_CHECK,
                str(script_result["refused"]),
                observed={"widths": feature_widths(split)},
            ),
            attempted=True,
        )
    if proc.returncode == REFUSED_EXIT and "refused" in script_result:
        return _finish(
            result,
            events,
            Check.failed(
                MODEL_CHECK,
                f"the training script refused the model: {script_result['refused']}",
                observed={"model": request.model, "revision": request.revision},
            ),
            attempted=True,
        )
    gpu_failure = _GPU_FAILURE_RE.search(result.stderr) if proc.returncode != 0 else None
    if gpu_failure is not None:
        return _finish(
            result,
            events,
            Check.unchecked(
                failed_check,
                f"training exited {proc.returncode} on a machine failure "
                f"({gpu_failure.group(0)}), which says nothing about the policy or the data"
                f"{_mps_advice(result.stderr, result.mps_memory)}: "
                f"{_tail(result.stderr) or 'no stderr'}",
                observed={
                    "returncode": proc.returncode,
                    "matched": gpu_failure.group(0),
                    "device": probe.device,
                },
            ),
            attempted=True,
        )
    if proc.returncode != 0 and script_result.get("stage") == "model":
        # The base policy's config could not be read (the Hub unreachable, a repo that is not
        # there): nothing was trained, and no verdict on the model was reached either.
        return _finish(
            result,
            events,
            Check.unchecked(
                MODEL_CHECK,
                f"the base policy's config.json could not be read: "
                f"{_tail(result.stderr) or 'no stderr'}",
                observed={"model": request.model, "revision": request.revision},
            ),
            attempted=True,
        )
    if proc.returncode != 0 and script_result.get("stage") == "dataset":
        # The dataset's metadata could not be loaded or hashed: nothing was trained.
        return _finish(
            result,
            events,
            Check.unchecked(
                DATASET_CHECK,
                f"the dataset's metadata could not be loaded as LeRobot loads it: "
                f"{_tail(result.stderr) or 'no stderr'}",
                observed={"dataset": split.repo_id or split.local_path},
            ),
            attempted=True,
        )
    if proc.returncode != 0:
        return _finish(
            result,
            events,
            Check.failed(
                failed_check,
                f"the training script exited {proc.returncode} at its "
                f"{script_result.get('stage')!r} stage: {_tail(result.stderr) or 'no stderr'}",
                observed={
                    "returncode": proc.returncode,
                    "stage": script_result.get("stage"),
                    "stderr_tail": _tail(result.stderr, 2000),
                },
            ),
            attempted=True,
        )
    if result.script_result is None or script_result.get("stage") != "done":
        return _finish(
            result,
            events,
            Check.failed(
                POLICY_CHECK,
                "the training script exited zero without reporting a saved policy "
                f"({script_error or 'stage ' + repr(script_result.get('stage'))})",
                observed={"result_out": str(result_out)},
            ),
            attempted=True,
        )

    loaded = script_result.get("dataset")
    expected = {key: split.dataset.get(key) for key in DATASET_DIGESTS}
    seen = (
        {key: loaded.get(key) for key in DATASET_DIGESTS} if isinstance(loaded, Mapping) else None
    )
    if not isinstance(loaded, Mapping) or seen != expected:
        return _finish(
            result,
            events,
            Check.failed(
                DATASET_CHECK,
                f"the training script reports the dataset it loaded as {seen!r}, not the split's "
                f"{expected!r}",
                observed={"split": expected, "loaded": loaded},
            ),
            attempted=True,
        )
    dataset_check = Check.passed(
        DATASET_CHECK,
        f"LeRobot loaded {loaded.get('root')}, whose meta/info.json and episodes metadata hash "
        "to the split's",
        observed=dict(loaded),
    )
    result.checks.add(dataset_check)
    events.check(dataset_check)

    # LeRobot counts micro-batches (`train_argv`): `steps` optimiser steps are this many.
    loop_steps = steps * request.accumulation
    if script_result.get("checkpoint_step") != loop_steps:
        return _finish(
            result,
            events,
            Check.failed(
                TRAINING_CHECK,
                f"LeRobot's last checkpoint is at step {script_result.get('checkpoint_step')!r}, "
                f"not the {loop_steps} steps planned",
                observed={
                    "checkpoint_step": script_result.get("checkpoint_step"),
                    "steps": loop_steps,
                },
            ),
            attempted=True,
        )
    last = script_result.get("train_loss_last")
    if isinstance(last, float) and not math.isfinite(last):
        # LeRobot logs `loss:nan` and goes on to save the policy; a policy
        # trained to a loss that is not finite holds no usable weights.
        return _finish(
            result,
            events,
            Check.failed(
                TRAINING_CHECK,
                f"LeRobot's last logged training loss is {last}: not finite, so the policy it "
                "saved is not a trained one; the training diverged, try a lower "
                f"--learning-rate ({script_result.get('train_loss_line')!r})",
                observed={
                    "train_loss_last": str(last),
                    "train_loss_line": script_result.get("train_loss_line"),
                },
            ),
            attempted=True,
        )
    train_seconds = script_result.get("train_seconds")
    trained = Check.passed(
        TRAINING_CHECK,
        f"LeRobot trained {steps} steps"
        + (f" in {train_seconds:.1f}s" if isinstance(train_seconds, int | float) else ""),
        observed={
            "steps": steps,
            "train_loss_last": script_result.get("train_loss_last"),
            "train_loss_line": script_result.get("train_loss_line"),
        },
    )
    result.checks.add(trained)
    events.check(trained)
    result.limitations.insert(0, NOT_VERIFIED)
    source = script_result.get("base_revision_source")
    if isinstance(source, str) and source.startswith("cache"):
        result.limitation(
            f"the base's revision {script_result.get('base_revision')} is the snapshot in "
            f"huggingface_hub's cache, not one the Hub resolved now ({source})"
        )

    problem = _policy_problem(request, script_result, partial)
    if problem is not None:
        detail, observed = problem
        return _finish(
            result, events, Check.failed(POLICY_CHECK, detail, observed=observed), attempted=True
        )

    saved = script_result["saved_config"]
    adapter = script_result.get("adapter")
    record: dict[str, Any] = {
        "schema": RECORD_SCHEMA,
        "direction": DIRECTION,
        "policy": request.policy_type,
        # A local base absolute, as `--policy.path` gave it: a relative one would read as a Hub id.
        "base_model": request.policy_path,
        "base_revision": script_result.get("base_revision"),
        "base_revision_source": script_result.get("base_revision_source"),
        "method": request.method,
        "lora": (
            {
                "r": adapter.get("r"),
                "alpha": adapter.get("alpha"),
                "targets": adapter.get("targets"),
            }
            if isinstance(adapter, Mapping)
            else None
        ),
        "adapter": (
            {
                "files": adapter.get("files"),
                "base_model_name_or_path": adapter.get("base_model_name_or_path"),
                "revision": adapter.get("revision"),
                "merge": adapter.get("merge"),
                "checkpoint": script_result.get("checkpoint"),
            }
            if isinstance(adapter, Mapping)
            else None
        ),
        "train_expert_only": saved.get("train_expert_only"),
        "freeze_vision_encoder": saved.get("freeze_vision_encoder"),
        "train_state_proj": saved.get("train_state_proj"),
        "split": {"path": str(request.data.resolve()), "sha256": _sha256(request.data)},
        "dataset": dict(split.dataset),
        "train_episodes": len(split.train_episodes),
        "train_frames": train_frames,
        "seed": request.run_seed,
        "steps": steps,
        "batch_size": request.batch,
        "epochs": plan.epochs,
        "steps_from": plan.steps_from,
        "learning_rate": request.rate,
        # What lerobot-train was given: GR00T's run passes no decay floor (`train_argv`).
        "scheduler_decay_lr": None if request.policy_type == GROOT else request.decay_rate,
        "device": probe.as_dict() | {"trained_on": saved.get("device")},
        "versions": script_result.get("versions"),
        "train_loss_last": script_result.get("train_loss_last"),
        "seconds": script_result.get("train_seconds"),
        "litetune_version": __version__,
        "lerobot_argv": script_result.get("argv"),
        "policy_files": file_digests(partial),
    }
    # Only when given, so a run without them records what it recorded before.
    if request.micro_batch_size is not None:
        record["micro_batch_size"] = request.micro_batch_size
        record["gradient_accumulation_steps"] = request.accumulation
    if request.dtype is not None:
        record["dtype"] = request.dtype
    try:
        OWNED["check_owned"](workspace, request.policy_dir)
        partial.rename(request.policy_dir)
    except OSError as exc:
        logger.exception("could not move %s to %s", partial, request.policy_dir)
        return _finish(
            result,
            events,
            Check.failed(
                POLICY_CHECK,
                f"the checked policy in {partial} could not be moved to {request.policy_dir}: "
                f"{type(exc).__name__}: {exc}",
            ),
            attempted=True,
        )
    OWNED["write_owned"](
        workspace, workspace / RECORD_NAME, json.dumps(record, indent=2).encode("utf-8")
    )
    result.record = record
    result.policy_dir = request.policy_dir
    events.artifact(str(request.policy_dir), name="policy", verified=False)
    reload = script_result["reload"]
    return _finish(
        result,
        events,
        Check.passed(
            POLICY_CHECK,
            f"{request.policy_dir}: {len(record['policy_files'])} files, loaded back with "
            f"{reload.get('class')} and identical in all {reload.get('tensors')} tensors"
            + (" (LoRA merged)" if request.method == "lora" else "")
            + " — trained, not verified",
            observed={"policy_dir": str(request.policy_dir), "verified": False},
        ),
        attempted=True,
    )
