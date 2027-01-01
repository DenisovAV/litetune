"""`verify` for a SmolVLA export: the same actions offline, the same successes in LIBERO.

`litetune verify` lands here, scored by action, when the model is a folder `convert litertlm`
(`vla_dataset.is_vla_litert_folder`) or `convert onnx` (`is_vla_onnx_folder`) wrote for a VLA
checkpoint and the reference is that checkpoint (`vla_dataset.is_vla_policy`). Wherever ONNX
Runtime is named below, a LiteRT folder is served by ai-edge-litert's CompiledModel instead, on
the accelerator `--backend` names (cpu, gpu or npu) and nothing else (`CANDIDATE_SOURCE`); the
accelerator that ran is checked against the one asked for and recorded. A GR00T N1.7 folder
(`vla_groot`) is served the same way with its own scripts: `vla_groot.OFFLINE_SCRIPT` in
`envs.VLA_GROOT` and `GROOT_CLOSED_LOOP_SCRIPT` in `envs.VLA_GROOT_SIM`, GR00TN17.get_action
answered by its four graphs; a π0.5 folder (`vla_pi05`, `vla_pi05_onnx`) by
`vla_pi05_verify.OFFLINE_SCRIPT` in `envs.VLA_PI05` and `PI05_CLOSED_LOOP_SCRIPT` in
`envs.VLA_PI05_SIM`, PI05Pytorch.sample_actions answered by its graphs. The report and every check
are the same. Two measurements, as
docs/notes/vla.md section 3 lays them out:

- **offline** (`OFFLINE_SCRIPT`, in `envs.VLA`, CPU, float32): the held-out episodes of the split,
  loaded with LeRobot's own `LeRobotDataset` at the split's revision, one sample every
  `chunk_size` frames. The dataset LeRobot loads is held to the split's three digests first, by
  the check tune runs too (`vla_dataset.DATASET_CHECK_SOURCE`, over the digest code prepare ran):
  LeRobot 0.7.0 reads a local copy under `HF_LEROBOT_HOME` before the pinned revision
  (`datasets/dataset_metadata.py:118-152`), and for tasks read from data/ a revision snapshot
  holding meta/ only gets its data/ files fetched before it is hashed.
  Each sample goes once through the reference policy's own preprocessor, and then twice
  through `SmolVLAPolicy.predict_action_chunk` with the same seeded noise: once as LeRobot
  computes it, once with `VLAFlowMatching.sample_actions` served by
  ONNX Runtime on the CPU -- the substitution
  lora_project/measurements/2026-12-08-vla-smolvla/eval_onnx.py makes. Everything around the
  graph -- image resize and padding, state padding, the unpadding of the action -- is LeRobot's
  code on both sides. Reported: mean and max |Δ| per action dimension and overall, in normalized
  units and after the reference's postprocessor (raw units), and each side's error against the
  recorded actions as context. Chunks within an episode are correlated, so the interval is over
  episodes: per-episode means, then mean ± Z95·sd/√n (`episode_interval`).
- **closed loop** (`CLOSED_LOOP_SCRIPT`, in `envs.VLA_SIM`, Linux only): first a listing run that
  picks the rendering backend, lists LIBERO's tasks and tokenizes every one with the reference's
  preprocessor; then LeRobot's own `lerobot-eval` on the fixed LIBERO protocol
  (`LIBERO_SUITES`, `EPISODES_PER_TASK` per task, `init_states`, hard reset, batch 1,
  `start_seed` = the split's seed), once with the reference and once with `sample_actions` served
  by ONNX Runtime, both with the backend the listing run chose. Per-episode success is paired by
  (suite, task id, episode index, seed) (`pair_episodes`) into `metrics.paired_difference`, and
  the success drop is gated against `--max-conversion-cost` by `verify._gate`'s rule (`gate`).
  The seed in that key is derived, not read: LeRobot 0.7.0's eval_info.json records no seed per
  episode, and at batch 1 episode i of every task starts from `start_seed + i`
  (`scripts/lerobot_eval.py`, `eval_policy`'s seeds range).

Only the closed loop decides the verdict; offline numbers have no threshold. Without a
closed-loop result (not Linux, or a split that is not LIBERO) the run is `unmeasured`, never
`passed`: the quantity the gate is about -- task success -- was not established.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import os as _os
import statistics
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Final, Protocol

from litetune import container as containers
from litetune import devices as cpu_devices
from litetune import envs
from litetune._version import __version__
from litetune.checks import Check, CheckSet, Outcome
from litetune.evaluate import (
    adapters_of,
    software_adapter,
    software_adapter_refusal,
    unnamed_adapter_refusal,
)
from litetune.events import EventStream
from litetune.metrics import (
    Z95,
    Difference,
    Proportion,
    cost_warnings,
    interval_text,
    paired_difference,
    resolved_cost_limitation,
    rows_short_of,
    warning_lines,
)
from litetune.progress import POLL_S
from litetune.storage import hash_file
from litetune.verify import EXIT_CODES, MANIFEST_SCHEMA, NEAR_ZERO, Status
from litetune.vla_dataset import (
    CONVERT_RECORD_NAME,
    DATASET_CHECK_SOURCE,
    DIRECTION,
    POLICY_TYPES,
    RECORD_NAME,
    VlaError,
    VlaSplit,
    _json_object,
    is_vla_litert_folder,
    is_vla_onnx_folder,
    is_vla_policy,
    processor_files,
    read_split,
    split_dataset_spec,
)
from litetune.vla_groot import (
    GROOT_CANDIDATE_SOURCE,
    groot_graphs,
    groot_processor_model,
)
from litetune.vla_groot import OFFLINE_SCRIPT as GROOT_OFFLINE_SCRIPT
from litetune.vla_groot_onnx import data_files as groot_onnx_files
from litetune.vla_groot_onnx import groot_onnx_graphs
from litetune.vla_litert import EMBEDDING_TABLES_SOURCE
from litetune.vla_pi05 import GRAPHS as PI05_GRAPHS
from litetune.vla_pi05 import TOKENIZER_FINGERPRINT, pi05_graphs, pi05_tokenizer
from litetune.vla_pi05_onnx import pi05_onnx_graphs
from litetune.vla_pi05_verify import CLOSED_LOOP_ACTION_STEPS as PI05_ACTION_STEPS
from litetune.vla_pi05_verify import (
    OFFLINE_POLICY_OVERHEAD,
    PI05_CANDIDATE_SOURCE,
    PI05_REFERENCE_SOURCE,
    closed_loop_refusal,
    linux_litert_gpu_plan,
    linux_litert_gpu_refusal,
    offline_plan,
    pi05_memory,
    policy_held,
)
from litetune.vla_pi05_verify import OFFLINE_SCRIPT as PI05_OFFLINE_SCRIPT
from litetune.vla_tune import POLICY_DIR_NAME

logger = logging.getLogger(__name__)

SCORER = "action"
SCORER_MEANS = (
    "offline: |Δ| between the reference's and the candidate's action chunks on held-out frames, "
    "same preprocessing and same noise on both sides, reported, not gated; closed loop: "
    "per-episode LIBERO success paired by start state, gated on the drop in success"
)

# The offline run's torch and its export's runtime, each, without --threads (`run_threads`); the
# same count as the LLM path's DEFAULT_THREADS. Measured on a Mac whose os.cpu_count() is 18
# (the ONNX fp32 file of lerobot/smolvla_libero, 11 chunks of two held-out episodes, two runs
# each, 2026-12-17), seconds per chunk, torch / ONNX Runtime: 1 thread 1.20 / 1.17, 2 threads
# 0.96 / 0.92, 4 threads 0.85 / 0.85, 8 threads 0.98 / 0.88, all 18 1.21 / 2.68 (the quieter
# of the two runs; in the other all 18 gave ONNX Runtime 4.68 against 1.16 at 4).
OFFLINE_THREADS = 4
# Bounds on a stage run, not measurements of one: a run past them is reported as a timeout.
OFFLINE_TIMEOUT_S = 4 * 3600
LISTING_TIMEOUT_S = 3600
CLOSED_LOOP_TIMEOUT_S = 24 * 3600

# The published LIBERO protocol (docs/notes/vla.md section 3, LeRobot `docs/source/libero.mdx`):
# four suites of ten tasks, ten episodes per task, fixed initial states, hard resets.
LIBERO_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
TASKS_PER_SUITE = 10
EPISODES_PER_TASK = 10
PROTOCOL_EPISODES = len(LIBERO_SUITES) * TASKS_PER_SUITE * EPISODES_PER_TASK


@dataclass(frozen=True)
class ClosedLoopProtocol:
    """Which episodes the closed loop runs: the first `tasks_per_suite` tasks of each suite,
    `episodes_per_task` episodes each."""

    name: str
    tasks_per_suite: int
    episodes_per_task: int

    @property
    def per_suite(self) -> int:
        return self.tasks_per_suite * self.episodes_per_task


FULL_PROTOCOL = ClosedLoopProtocol("full", TASKS_PER_SUITE, EPISODES_PER_TASK)
# What the closed loop runs in a container (`container`): one episode of task 0 of each suite,
# on both sides. A full run in the 6-CPU Linux VM of a Mac was estimated at 30-70 hours (one
# 80-step episode took 490 s there, 2026-12-28), past CLOSED_LOOP_TIMEOUT_S. It shows whether the
# converted policy completes LIBERO tasks in closed loop beside the float one on the same seeds;
# it measures no conversion cost.
SMOKE_PROTOCOL = ClosedLoopProtocol("smoke", 1, 1)
SMOKE_GATE = (
    "the smoke protocol ran (task 0 of each suite it covers, one episode per side, in a "
    "container): it shows the converted policy in closed loop and measures no conversion cost"
)
SMOKE_LIMITATION = (
    "the closed loop ran the smoke protocol in a Linux container on this machine: one episode "
    "of task 0 of each suite it covers per side. Each episode says whether that policy finished "
    "that task on that seed; together they are not a measurement of either policy or of the "
    "conversion. The full protocol runs on a Linux machine"
)
LIBERO_REPOS = ("lerobot/libero", "HuggingFaceVLA/libero")
# `lerobot/libero`'s shapes (docs/notes/vla.md section 1 table: state 8, action 7, two cameras),
# and the observation names LeRobot's LIBERO env gives its two cameras by default
# (`LiberoEnvConfig.camera_name_mapping` in lerobot 0.7.0 envs/configs.py), in that order.
LIBERO_STATE_DIM = 8
LIBERO_ACTION_DIM = 7
LIBERO_CAMERAS = ("observation.images.image", "observation.images.image2")
# The cameras a LIBERO dataset names: LeRobot's own (lerobot/libero), or the agent view and the
# wrist as the IPEC-COMMUNITY/libero_*_no_noops_1.0.0_lerobot conversions name them, the data
# GR00T N1.7's LIBERO checkpoints were trained on (their train_config.json).
LIBERO_DATASET_CAMERAS = (
    LIBERO_CAMERAS,
    ("observation.images.image", "observation.images.wrist_image"),
)
SEED_SOURCE = "derived from the protocol: start_seed + episode index at batch size 1"
# How each closed-loop episode's flow-matching noise is drawn (the script's `episode_noise`, for
# SmolVLA through `seed_episode_noise`, for GR00T through `seed_groot_noise`):
# in the protocol and the reference key, so a change to the rule is a new name.
NOISE_RULE = (
    "per episode: a CPU torch.Generator seeded by sha256('{suite}:{task_id}:{seed}'), first 8 "
    "bytes"
)

# Names of what the export takes and returns (the convert contract, `vla_convert`).
ONNX_NAME = "model.onnx"
LITERT_NAME = "model.tflite"
# `--backend` for a LiteRT folder: CompiledModel's HardwareAccelerator of that name, alone.
ACCELERATORS = ("cpu", "gpu", "npu")
POLICY_CONFIG = "config.json"
POLICY_WEIGHTS = "model.safetensors"

REFUSED_EXIT = 3

REQUEST_CHECK = "the request can be measured"
MODEL_CHECK = "the candidate is a VLA ONNX or LiteRT folder"
ACCELERATOR_CHECK = "the export runs on the accelerator asked for"
NOISE_CHECK = "each side drew its policy's noise per episode"
FILES_CHECK = "the candidate's files are the ones convert wrote"
REFERENCE_CHECK = "the reference is a VLA policy"
TIED_CHECK = "the candidate was converted from the reference"
SPLIT_CHECK = "the split is the reference's"
DATASET_CHECK = "the dataset LeRobot loaded is the split's"
PROCESSOR_CHECK = "the candidate's processors are the reference's"
ENV_CHECK = "stage environment"
OFFLINE_CHECK = "offline actions"
SERVED_CHECK = "the candidate served every sample through the export"
FINITE_CHECK = "offline actions are finite"
WIDTH_CHECK = "every instruction fits the export width"
TOKENIZER_CHECK = "the tokenizer computes what the export was converted with"
CLOSED_LOOP_CHECK = "closed-loop episodes"
RENDER_CHECK = "both sides rendered with one backend"
DEVICE_CHECK = "the policies ran where the environment's torch could run them"
PROTOCOL_CHECK = "each side ran the whole LIBERO protocol"
PAIRING_CHECK = "closed-loop episodes pair by start state"
GATE_CHECK = "conversion cost within threshold"
CAMERA_CHECK = "LIBERO's cameras map onto the policy's by name"
# A refusal of a kind this host does not know: its own check, not one it was not about.
REFUSAL_CHECK = "the offline script ran without a refusal of a kind verify does not know"
# The check each kind of refusal the offline script names is about (`refusal_check`).
REFUSAL_CHECKS: Final[Mapping[str, str]] = {
    "dataset": DATASET_CHECK,
    "accelerator": ACCELERATOR_CHECK,
    "tokenizer": TOKENIZER_CHECK,
    "width": WIDTH_CHECK,
    "interface": MODEL_CHECK,
    "rank2": MODEL_CHECK,
}


def refusal_check(refusal: Mapping[str, Any]) -> str:
    """The check a refusal of the offline script fails (`REFUSAL_CHECKS`); `REFUSAL_CHECK` for a
    kind not listed there."""
    return REFUSAL_CHECKS.get(str(refusal.get("kind")), REFUSAL_CHECK)


LIMITATIONS = (
    "the simulator's initial states are not held-out episodes of the training data: the closed "
    "loop measures the policy on LIBERO's own task set",
    "a paired episode diverges after the first differing action, so the pairing is on the start "
    "state, not on the trajectory",
    "offline |Δ| has no threshold: it says how far the two sides' actions are apart on recorded "
    "frames, not whether the difference matters to a task",
)
NO_THRESHOLD = (
    "no threshold configured; 'passed' here means task success was measured on both sides, not "
    "that the drop met a bar"
)
NOT_LINUX = "LeRobot's LIBERO environment runs on Linux only (libero.mdx); this host is {platform}"
NOT_LIBERO = (
    "the split's dataset is not LIBERO ({why}), and LIBERO is the only simulator this verify "
    "drives; task success is not measured"
)
NO_CLOSED_LOOP = (
    "task success was not measured ({why}); offline |Δ| alone does not establish what conversion "
    "cost a robot, so the run is unmeasured, not passed"
)
FLOORED = (
    "the reference succeeds in {value:.4f} of episodes, at or near zero: a conversion cost is how "
    "far the export fell below its float policy, and there is no room below a baseline already "
    "at the floor (verify's own rule for a float twin at NEAR_ZERO). A reference near the "
    "ceiling is still gated"
)
CEILING = (
    "both sides succeed in at least {bound:.2f} of episodes: the benchmark is near saturation for "
    "this policy, so a drop is bounded by the room left above the candidate. The drop is still "
    "gated: only a reference at the floor makes a run unmeasured, since a ceiling does not hide "
    "a candidate that falls, and a floor leaves no room to fall"
)
DEVICE_ARITHMETIC = (
    "the reference's sample_actions ran on CUDA and the candidate's on {runtime}; the success "
    "drop includes the difference between the two devices' arithmetic, not only the conversion"
)


class StageEnvLike(Protocol):
    """What this module asks of a stage environment; `envs.StageEnv` has this shape."""

    @property
    def name(self) -> str: ...

    @property
    def ready(self) -> bool: ...

    @property
    def unready_detail(self) -> str: ...

    def refusal(self) -> str | None: ...

    def provision(self, events: Any = None, force: bool = False) -> Path: ...

    def run(
        self, args: list[str], timeout: int = ..., env: Mapping[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]: ...


class SimInContainer:
    """The simulator's environment in a Linux container (`container.Plan`), as `StageEnvLike`:
    every run mounts the folders the closed loop reads and writes, and nothing else."""

    def __init__(
        self, plan: containers.Plan, reads: Sequence[Path], writes: Sequence[Path], auto: bool
    ) -> None:
        self.plan, self.reads, self.writes, self.auto = plan, list(reads), list(writes), auto
        self._ready = False
        self._detail: str | None = None

    @property
    def name(self) -> str:
        return self.plan.env.name

    @property
    def identity(self) -> str | None:
        return self.plan.identity

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def unready_detail(self) -> str:
        return self._detail or f"is not provisioned in its {self.plan.platform} container"

    def refusal(self) -> str | None:
        return None

    def check(self, events: Any = None) -> None:
        """Without auto-provisioning: whether the environment is already in its volume, asked
        inside (`provision --check`), and nothing built."""
        try:
            self.plan.provision(events=events, build=False)
        except containers.ContainerError as exc:
            self._detail = str(exc)
            return
        self._ready = True

    def provision(self, events: Any = None, force: bool = False) -> Path:
        self.plan.provision(events=events, build=self.auto)
        self._ready = True
        return Path(containers.ENV_ROOT)

    def run(
        self, args: list[str], timeout: int | None = 3600, env: Mapping[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        return self.plan.entry(
            ["run", self.name, "--", *args], timeout, self.reads, self.writes, env
        )


def hub_cache() -> Path:
    """The Hugging Face hub cache this host uses: HF_HUB_CACHE, else HF_HOME/hub, else
    huggingface/hub under the XDG cache home (huggingface_hub's constants)."""
    if _os.environ.get("HF_HUB_CACHE"):
        return Path(_os.environ["HF_HUB_CACHE"])
    home = _os.environ.get("HF_HOME") or str(
        Path(_os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "huggingface"
    )
    return Path(home) / "hub"


# A GR00T or π0.5 policy off Linux: the container path runs SmolVLA's closed loop.
SMOLVLA_CONTAINER = (
    "; on a Mac where a local Docker runs, litetune runs a SmolVLA policy's closed loop in a "
    "Linux container"
)
NO_CONTAINER = (
    "; on a Mac where a local Docker runs, litetune runs the closed loop in a Linux container "
    "instead, and here {why}"
)
CONTAINER_GPU = (
    "--backend gpu: the closed loop runs in a Linux container on this machine, and a container "
    "here has no GPU; the closed loop with a GPU runs on a Linux machine with one"
)


@dataclass(frozen=True)
class VlaVerifyRequest:
    """Everything one VLA verification needs.

    `model` is one recipe's folder (`C/<recipe>`), `reference` the tune output or a bare LeRobot
    policy directory, `data` the VLA `split.json`. `not_applicable` names the other verify flags
    given that do not apply here, by their CLI names; they are refused, not ignored.
    """

    model: Path
    reference: Path
    data: Path
    limit: int | None = None
    max_conversion_cost: float | None = None
    # None: the closed loop shares every CPU this machine reports (`os.cpu_count()`) among its
    # child processes, and the offline run, one process, takes OFFLINE_THREADS (`run_threads`).
    # A fixed 4 for the closed loop left 12 of 16 vCPUs idle and doubled its ONNX side on a
    # 16-vCPU machine (2026-12-08: ~32% CPU for 20 h; the cross-check on all cores took 82.7
    # s/episode). Every CPU for the offline run made it slower (OFFLINE_THREADS); on two cloud
    # machines, not one, the same 693 chunks of ONNX fp32 took 13,192 s at 128 threads on 128
    # vCPUs (2026-12-16) and 4,698 s at 4 threads on 16 vCPUs (2026-12-08).
    threads: int | None = None
    timeout_s: int | None = None
    auto_provision: bool = True
    reference_role: str = "float_twin"
    not_applicable: tuple[str, ...] = ()
    # The LiteRT accelerator a `convert litertlm` folder runs on (`ACCELERATORS`); an ONNX folder
    # runs on ONNX Runtime's CPU execution provider and takes only "cpu"; a π0.5 one also takes
    # "gpu" (`vla_pi05_onnx.gpu_provider`, by `platform`).
    backend: str = "cpu"
    # `None` is `envs.VLA` / `envs.VLA_SIM`; tests hand in fakes.
    offline_env: StageEnvLike | None = None
    sim_env: StageEnvLike | None = None
    platform: str = sys.platform
    # The Docker a closed loop runs in where this host cannot run it; tests hand in a fake.
    docker: containers.Docker | None = None

    def resolved_offline_env(
        self, groot: bool = False, pi05: bool = False, cuda: bool = False
    ) -> StageEnvLike:
        """`cuda`: a π0.5 ONNX folder on onnxruntime's CUDA execution provider, whose
        onnxruntime-gpu cannot share an environment with onnxruntime."""
        if self.offline_env is not None:
            return self.offline_env
        if pi05:
            return envs.VLA_PI05_CUDA if cuda else envs.VLA_PI05
        return envs.VLA_GROOT if groot else envs.VLA

    def resolved_sim_env(
        self, groot: bool = False, pi05: bool = False, cuda: bool = False
    ) -> StageEnvLike:
        if self.sim_env is not None:
            return self.sim_env
        if pi05:
            return envs.VLA_PI05_SIM_CUDA if cuda else envs.VLA_PI05_SIM
        return envs.VLA_GROOT_SIM if groot else envs.VLA_SIM


@dataclass
class VlaVerifyResult:
    status: Status
    manifest: dict[str, Any]

    @property
    def exit_code(self) -> int:
        return EXIT_CODES[self.status]


# ---------------------------------------------------------------------------
# The scripts
# ---------------------------------------------------------------------------

# The export as both scripts serve it: `open_candidate(spec, threads)` gives an object with
# `image_names` (image0 ...), `width` (the language tokens it takes), `run(feeds)` taking the
# inputs by their role (image0 ..., image_mask, lang_tokens, lang_mask, state, noise) and
# returning the actions as numpy, and `runtime` (what ran, for the report). spec["litert"], when
# present, is a `convert litertlm` folder's graph: {path, accelerator, threads, inputs: [{name,
# role}], output}; else spec["onnx"] is a `convert onnx` graph, run by ONNX Runtime's CPU
# execution provider. LiteRT runs through CompiledModel on exactly the accelerator asked for:
# no CPU in the accelerator set, so an op the GPU or NPU cannot take is the runtime's refusal
# ("Some ops are not accelerated", ai-edge-litert 2.3.0), never a silent CPU fallback. `Refused`
# is the including script's.
CANDIDATE_SOURCE = (
    r"""
NAMED_INPUTS = ("image_mask", "lang_tokens", "lang_mask", "state", "noise")


class OnnxCandidate:
    def __init__(self, path, threads):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
        inputs = {i.name: i for i in self.session.get_inputs()}
        self.image_names = sorted(
            (n for n in inputs if n.startswith("image") and n[5:].isdigit()),
            key=lambda n: int(n[5:]),
        )
        missing = [n for n in NAMED_INPUTS if n not in inputs]
        if missing or not self.image_names:
            raise RuntimeError(f"the export lacks inputs {missing or ['image0']}: {sorted(inputs)}")
        self.width = inputs["lang_tokens"].shape[1]
        if not isinstance(self.width, int):
            raise RuntimeError(f"the export's lang_tokens width is not fixed: {self.width!r}")
        self.runtime = {"name": "onnxruntime", "providers": self.session.get_providers()}

    def run(self, feeds):
        return self.session.run(["actions"], feeds)[0]


"""
    + EMBEDDING_TABLES_SOURCE
    + r'''

class LitertCandidate:
    SIGNATURE = "serving_default"

    def __init__(self, litert, threads):
        import numpy as np
        from ai_edge_litert.compiled_model import CompiledModel
        from ai_edge_litert.hardware_accelerator import HardwareAccelerator
        from ai_edge_litert.options import CpuOptions, GpuOptions, Options

        self.np = np
        accelerator = litert["accelerator"]
        chosen = {"cpu": HardwareAccelerator.CPU, "gpu": HardwareAccelerator.GPU,
                  "npu": HardwareAccelerator.NPU}[accelerator]
        # spec["litert"]["threads"] is the host's choice (one on a CPU with SME2, as convert's
        # parity runs); None leaves the process's own share, as the closed loop's children get.
        threads = litert["threads"] if litert.get("threads") is not None else threads
        # The GPU computes in float32 (enforce_f32): its default float16 activations moved
        # SmolVLA's actions by up to 1.88 against the CPU on random inputs, float32 by 1.4e-4
        # (lerobot/smolvla_libero fp32, Metal, ai-edge-litert 2.3.0, 2026-12-10).
        # constant_tensor_sharing on the GPU exactly when no embedding table is float: with it,
        # ai-edge-litert 2.3.0's Metal delegate builds blockwise int4 fully connected weights
        # through its external-weights path, where without it building them overran a heap
        # buffer; with it, a float32 embedding table stops the process ("EMBEDDING_LOOKUP:
        # Unsupported external weights type: 1"), and the int8 one compiles (2026-12-12).
        # Never on Linux (`gpu_sharing`, LiteRT#13533).
        sharing = gpu_sharing(litert["path"], accelerator == "gpu")
        options = Options(hardware_accelerators=chosen,
                          cpu_options=CpuOptions(num_threads=threads),
                          gpu_options=GpuOptions(enforce_f32=True,
                                                 constant_tensor_sharing=sharing))
        try:
            self.model = CompiledModel.from_file(litert["path"], options=options)
        except Exception as exc:
            said = f"{type(exc).__name__}: {exc}"
            raise Refused(
                f"LiteRT could not compile the export for the {accelerator} accelerator, with "
                f"no CPU fallback: {said}",
                {"kind": "accelerator", "accelerator": accelerator, "error": said[-1500:]},
            ) from exc
        signatures = self.model.get_signature_list()
        if self.SIGNATURE not in signatures:
            raise RuntimeError(
                f"the export has no {self.SIGNATURE} signature: {sorted(signatures)}"
            )
        names = list(signatures[self.SIGNATURE]["inputs"])
        outputs = list(signatures[self.SIGNATURE]["outputs"])
        roles = {e["name"]: e["role"] for e in litert["inputs"]}
        if names != [e["name"] for e in litert["inputs"]] or outputs != [litert["output"]]:
            raise RuntimeError(
                f"the export's signature takes {names} and returns {outputs}; its convert.json "
                f"says {[e['name'] for e in litert['inputs']]} and {litert['output']}"
            )
        self.details = self.model.get_input_tensor_details(self.SIGNATURE)
        out = self.model.get_output_tensor_details(self.SIGNATURE)[litert["output"]]
        self.out_shape = [int(x) for x in out["shape"]]
        self.names, self.roles, self.output = names, roles, litert["output"]
        self.image_names = [roles[n] for n in names if roles[n].startswith("image")
                            and roles[n][5:].isdigit()]
        missing = [r for r in NAMED_INPUTS if r not in roles.values()]
        if missing or not self.image_names:
            raise RuntimeError(f"the export's interface lacks {missing or ['image0']}")
        lang = next(n for n in names if roles[n] == "lang_tokens")
        self.width = int(self.details[lang]["shape"][1])
        fully = self.model.is_fully_accelerated()
        self.runtime = {"name": "ai-edge-litert", "api": "CompiledModel",
                        "accelerator": accelerator, "threads": threads,
                        "fully_accelerated": bool(fully),
                        "gpu_precision": "float32" if accelerator == "gpu" else None,
                        "constant_tensor_sharing": sharing if accelerator == "gpu" else None}

    def run(self, feeds):
        np = self.np
        buffers = {}
        for name in self.names:
            dtype = np.dtype(str(self.details[name]["dtype"]))
            buffer = self.model.create_input_buffer_by_name(self.SIGNATURE, name)
            buffer.write(np.ascontiguousarray(np.asarray(feeds[self.roles[name]]).astype(dtype)))
            buffers[name] = buffer
        out = {self.output: self.model.create_output_buffer_by_name(self.SIGNATURE, self.output)}
        self.model.run_by_name(self.SIGNATURE, buffers, out)
        count = int(np.prod(self.out_shape))
        return out[self.output].read(count, np.float32).reshape(self.out_shape)


def open_candidate(spec, threads):
    if spec.get("litert"):
        return LitertCandidate(spec["litert"], threads)
    return OnnxCandidate(spec["onnx"], threads)


def candidate_width(spec):
    """The language width without loading the graph's weights."""
    if spec.get("groot"):
        return int(spec["groot"]["interface"]["width"])
    if spec.get("litert"):
        for entry in spec["litert"]["inputs"]:
            if entry["role"] == "lang_tokens":
                return int(entry["shape"][1])
        raise RuntimeError("the export's interface has no lang_tokens input")
    import onnx

    graph = onnx.load(spec["onnx"], load_external_data=False).graph
    for value in graph.input:
        if value.name == "lang_tokens":
            return value.type.tensor_type.shape.dim[1].dim_value
    raise RuntimeError("the export has no lang_tokens input")
'''
)

_OFFLINE_SOURCE = r'''
"""Offline action comparison: the reference policy against its ONNX export, same inputs, same noise.

Reads JSON {policy, onnx, dataset: {repo_id, root, revision, info_sha256, episodes_meta_sha256,
task_source, task_source_sha256}, episodes, tasks, seed, threads, report} from argv[1]. Writes JSON
to spec["report"]. An instruction the export cannot take whole, or a dataset that is not the
split's, is {"error", "refusal": {"kind", ...}} and exit 3. LeRobot 0.7.0 APIs only.
`check_metadata` is vla_dataset.DATASET_CHECK_SOURCE, put ahead of this source.
"""
import hashlib
import importlib.metadata
import json
import sys
import time
from pathlib import Path

REFUSED_EXIT = 3
VERSIONED = ("lerobot", "torch", "transformers", "onnxruntime", "ai-edge-litert", "numpy")


class Refused(Exception):
    def __init__(self, message, refusal):
        super().__init__(message)
        self.refusal = refusal


def versions():
    out = {}
    for name in VERSIONED:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def noise_seed(seed, episode, frame):
    """One seed per sample, from the split's seed and the frame's place in the dataset."""
    digest = hashlib.sha256(f"{seed}:{episode}:{frame}".encode()).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def tokenizer_step(preprocessor):
    for step in preprocessor.steps:
        if type(step).__name__ == "TokenizerProcessorStep":
            return step
    raise RuntimeError("the reference's preprocessor has no TokenizerProcessorStep")


def token_count(step, task):
    # NewLineTaskProcessorStep runs before the tokenizer and appends a newline.
    text = task if task.endswith("\n") else task + "\n"
    return len(step.input_tokenizer(text, truncation=False)["input_ids"])


def width_refusal(tokens, width, max_length):
    over = {t: n for t, n in tokens.items() if n > width}
    if over:
        return Refused(
            f"{len(over)} instruction(s) tokenize longer than the export's lang_tokens width "
            f"{width}; the export would see a truncated instruction",
            {"kind": "width", "width": width, "over": over},
        )
    cut = {t: n for t, n in tokens.items() if n > max_length}
    if cut:
        return Refused(
            f"{len(cut)} instruction(s) tokenize longer than the preprocessor's max_length "
            f"{max_length}; both sides would see a truncated instruction",
            {"kind": "width", "width": width, "max_length": max_length, "over": cut},
        )
    return None


def dataset_refusal(meta, expected):
    """`check_metadata` (vla_dataset.DATASET_CHECK_SOURCE) on what LeRobot loaded: what it
    found, and a refusal when the dataset is not the split's."""
    found, problem = check_metadata(meta, expected)
    if problem is not None:
        return found, Refused(problem, {"kind": "dataset", "found": found})
    return found, None


def clone(batch):
    import torch

    return {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def run(spec):
    import numpy as np
    import torch
    from torch.utils.data import default_collate

    from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata, resolve_delta_timestamps
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.smolvla import SmolVLAPolicy

    started = time.monotonic()
    ds = spec["dataset"]
    meta = LeRobotDatasetMetadata(ds["repo_id"], root=ds["root"], revision=ds["revision"])
    found, refusal = dataset_refusal(meta, ds)
    if refusal is not None:
        raise refusal

    torch.set_num_threads(spec["threads"])
    policy = SmolVLAPolicy.from_pretrained(spec["policy"])
    policy.config.device = "cpu"
    policy = policy.to("cpu").float().eval()
    config = policy.config
    pre, post = make_pre_post_processors(
        policy_cfg=config,
        pretrained_path=spec["policy"],
        preprocessor_overrides={"device_processor": {"device": "cpu"}},
    )

    candidate = open_candidate(spec, spec["threads"])
    image_names, width = candidate.image_names, candidate.width

    step = tokenizer_step(pre)
    tokens = {task: token_count(step, task) for task in spec["tasks"]}
    refusal = width_refusal(tokens, width, step.max_length)
    if refusal is not None:
        raise refusal

    dataset = LeRobotDataset(
        ds["repo_id"],
        root=ds["root"],
        episodes=spec["episodes"],
        delta_timestamps=resolve_delta_timestamps(config, meta),
        revision=ds["revision"],
    )
    columns = dataset.select_columns(["episode_index", "frame_index"])
    episodes = [int(x) for x in columns["episode_index"]]
    frames = [int(x) for x in columns["frame_index"]]
    chunk = config.chunk_size
    rows = [i for i, f in enumerate(frames) if f % chunk == 0]
    wanted = set(spec["episodes"])
    seen = {episodes[i] for i in rows}
    if seen != wanted:
        raise RuntimeError(
            f"the dataset returned episodes {sorted(seen)[:10]}..., asked for "
            f"{sorted(wanted)[:10]}...: not the held-out episodes"
        )

    action_dim = config.action_feature.shape[0]
    captured = {}
    original = policy.model.sample_actions

    def reference(images, img_masks, lang_tokens, lang_masks, state, noise=None, **kwargs):
        return original(images, img_masks, lang_tokens, lang_masks, state, noise=noise, **kwargs)

    def served(images, img_masks, lang_tokens, lang_masks, state, noise=None, **kwargs):
        pad = width - lang_tokens.shape[1]
        if pad < 0:
            raise Refused(
                f"an instruction reached the model as {lang_tokens.shape[1]} tokens; the export "
                f"takes {width}",
                {"kind": "width", "width": width, "tokens": int(lang_tokens.shape[1])},
            )
        if len(images) != len(image_names):
            raise RuntimeError(f"{len(images)} camera images, the export takes {len(image_names)}")
        feeds = {
            name: img.detach().cpu().numpy().astype(np.float32)
            for name, img in zip(image_names, images)
        }
        pad_ = torch.nn.functional.pad
        feeds["image_mask"] = torch.stack(img_masks, dim=1).cpu().numpy().astype(bool)
        feeds["lang_tokens"] = pad_(lang_tokens, (0, pad), value=0).cpu().numpy().astype(np.int64)
        feeds["lang_mask"] = pad_(lang_masks, (0, pad), value=False).cpu().numpy().astype(bool)
        feeds["state"] = state.detach().cpu().numpy().astype(np.float32)
        feeds["noise"] = noise.detach().cpu().numpy().astype(np.float32)
        out = candidate.run(feeds)
        captured["served"] = captured.get("served", 0) + 1
        return torch.from_numpy(out).to(state.device)

    samples, skipped, nonfinite = [], 0, {"reference": [], "candidate": []}
    for row in rows:
        item = dataset[row]
        episode, frame, task = int(item["episode_index"]), int(item["frame_index"]), item["task"]
        if task not in tokens:
            tokens[task] = token_count(step, task)
            refusal = width_refusal({task: tokens[task]}, width, step.max_length)
            if refusal is not None:
                raise refusal
        batch = pre(default_collate([item]))
        generator = torch.Generator().manual_seed(noise_seed(spec["seed"], episode, frame))
        noise = torch.randn(
            (1, chunk, config.max_action_dim), generator=generator, dtype=torch.float32
        )
        policy.reset()
        policy.model.sample_actions = reference
        ref = policy.predict_action_chunk(clone(batch), noise=noise.clone())[0].double()
        policy.reset()
        policy.model.sample_actions = served
        cand = policy.predict_action_chunk(clone(batch), noise=noise.clone())[0].double()
        policy.model.sample_actions = original
        bad = False
        for side, value in (("reference", ref), ("candidate", cand)):
            if not bool(torch.isfinite(value).all()):
                nonfinite[side].append({"episode": episode, "frame": frame})
                bad = True
        if bad:
            skipped += 1
            continue
        raw_ref = post(ref.float()).double()
        raw_cand = post(cand.float()).double()
        truth = item["action"].double()
        valid = ~item["action_is_pad"].bool()
        d_norm = (ref - cand).abs()
        d_raw = (raw_ref - raw_cand).abs()
        samples.append(
            {
                "episode": episode,
                "frame": frame,
                "steps": int(ref.shape[0]),
                "norm_sum": d_norm.sum(0).tolist(),
                "norm_max": d_norm.max(0).values.tolist(),
                "raw_sum": d_raw.sum(0).tolist(),
                "raw_max": d_raw.max(0).values.tolist(),
                "gt_steps": int(valid.sum()),
                "reference_gt_sum": (raw_ref - truth).abs()[valid].sum(0).tolist(),
                "candidate_gt_sum": (raw_cand - truth).abs()[valid].sum(0).tolist(),
            }
        )
    names = meta.features.get("action", {}).get("names")
    return {
        "versions": versions(),
        "device": "cpu",
        "dtype": "float32",
        "threads": spec["threads"],
        "metadata_root": str(meta.root),
        "dataset": found,
        "width": width,
        "max_length": step.max_length,
        "chunk_size": chunk,
        "num_steps": config.num_steps,
        "action_dim": action_dim,
        "action_names": names if isinstance(names, list) else None,
        "camera_inputs": image_names,
        "tokens": tokens,
        "rows": len(rows),
        "skipped": skipped,
        "onnx_calls": captured.get("served", 0),
        "runtime": candidate.runtime,
        "samples": samples,
        "nonfinite": nonfinite,
        "seconds": time.monotonic() - started,
    }


def main():
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    report = Path(spec["report"])
    try:
        out = run(spec)
    except Refused as exc:
        report.write_text(json.dumps({"error": str(exc), "refusal": exc.refusal}), encoding="utf-8")
        sys.exit(REFUSED_EXIT)
    report.write_text(json.dumps(out), encoding="utf-8")


if __name__ == "__main__":
    main()
'''

# The dataset check tune's script runs too, with the digest code prepare ran (`vla_dataset`),
# first so that `check_metadata` is defined when `main` runs.
OFFLINE_SCRIPT = DATASET_CHECK_SOURCE + CANDIDATE_SOURCE + _OFFLINE_SOURCE

_CLOSED_LOOP_SOURCE = r'''
"""The closed loop in LIBERO: list the tasks, or run one side of LeRobot's own lerobot-eval.

Reads JSON from argv[1]. mode "tasks" {policy, onnx, suites, libero_config_dir, report}: choose
the rendering backend, list every task of the suites and tokenize its language with the
reference's preprocessor (no truncation), read the export's lang_tokens width, and say whether
torch sees a GPU, and each suite's step limit. mode "rollouts" {side, policy, onnx, suites,
episodes_per_task, seed, threads, rename_map, render, output_dir, libero_config_dir, report, and
optionally progress_out, cuda_expected, tasks_per_suite, step_limits}: the (suite, task) units
packed into child processes (mode "child", this file again; `assignment`), all at once, each
with threads // children threads, supervised for stalls and against a deadline (`rollouts`,
`supervise`). In each, side "candidate" replaces
VLAFlowMatching.sample_actions with an ONNX Runtime CPU session before lerobot-eval starts (as
lora_project/measurements/2026-12-08-vla-smolvla/eval_onnx.py does); side "reference" runs
LeRobot unchanged. Float32 on both sides: --policy.use_amp=false --tf32=false. An instruction the
export cannot take whole is exit 3; a stopped side is exit 1 with {"error", ...}. With
progress_out, every process appends JSON lines to that file: the side's device and renderer
first, then one per env build and one per episode (`watch_episodes`).
"""
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

REFUSED_EXIT = 3
VERSIONED = ("lerobot", "torch", "transformers", "onnxruntime", "ai-edge-litert", "numpy", "mujoco",
             "hf-libero")
PROBE_TIMEOUT_S = 300
RENDER_VARIABLES = ("MUJOCO_GL", "PYOPENGL_PLATFORM", "MUJOCO_EGL_DEVICE_ID")
RENDER_MODULES = ("mujoco", "OpenGL", "robosuite", "libero.libero")

# Which EGL devices robosuite 1.4.0 can open: it initialises only device MUJOCO_EGL_DEVICE_ID
# (else the CUDA_VISIBLE_DEVICES one, else 0) with eglGetPlatformDisplayEXT + eglInitialize
# (robosuite/renderers/context/egl_context.py:36-65), where mujoco's own Renderer tries every
# device. So the same two calls, per device, in a process of its own: PyOpenGL binds its
# platform at import, so a failed EGL attempt cannot fall back to OSMesa in one process.
EGL_PROBE = """
import json
from mujoco.egl import egl_ext as EGL
from OpenGL import error
usable = []
for device in EGL.eglQueryDevicesEXT():
    display = EGL.eglGetPlatformDisplayEXT(EGL.EGL_PLATFORM_DEVICE_EXT, device, None)
    ok = False
    if display != EGL.EGL_NO_DISPLAY and EGL.eglGetError() == EGL.EGL_SUCCESS:
        try:
            ok = EGL.eglInitialize(display, None, None) == EGL.EGL_TRUE
            ok = ok and EGL.eglGetError() == EGL.EGL_SUCCESS
        except error.GLError:
            ok = False
        if ok:
            EGL.eglTerminate(display)
    usable.append(bool(ok))
print(json.dumps(usable))
"""

OSMESA_PROBE = """
import mujoco
model = mujoco.MjModel.from_xml_string("<mujoco><worldbody><geom size='.1'/></worldbody></mujoco>")
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
renderer = mujoco.Renderer(model, 8, 8)
renderer.update_scene(data)
renderer.render()
print("ok")
"""


class Refused(Exception):
    def __init__(self, message, refusal):
        super().__init__(message)
        self.refusal = refusal


def versions():
    out = {}
    for name in VERSIONED:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def probe(code, variables):
    env = {k: v for k, v in os.environ.items() if k not in RENDER_VARIABLES}
    env.update(variables)
    try:
        proc = subprocess.run(
            [sys.executable, "-P", "-c", code],
            env=env,
            capture_output=True,
            text=True,
            timeout=PROBE_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        return None, f"no answer after {PROBE_TIMEOUT_S} s"
    if proc.returncode != 0:
        return None, (proc.stderr or "").strip()[-600:] or f"exited {proc.returncode}"
    return proc.stdout.strip(), None


def egl_device(usable, visible):
    """The first EGL device robosuite can open, or None.

    robosuite 1.4.0 asserts that MUJOCO_EGL_DEVICE_ID is in CUDA_VISIBLE_DEVICES when that is set
    (robosuite/utils/binding_utils.py:29-35), so a device outside it is not a choice.
    """
    allowed = [v.strip() for v in visible.split(",") if v.strip()] if visible else None
    for index, ok in enumerate(usable):
        if ok and (allowed is None or str(index) in allowed):
            return index
    return None


def apply_render(variables):
    loaded = [m for m in RENDER_MODULES if m in sys.modules]
    if loaded:
        raise RuntimeError(f"{loaded} imported before the rendering backend was set")
    for name in RENDER_VARIABLES:
        os.environ.pop(name, None)
    os.environ.update(variables)


def choose_render(given):
    """Set the rendering backend for this process: `given` as it is, or probed here.

    EGL on the first device robosuite can open, else OSMesa; both sides of the closed loop are
    handed the listing run's choice, since pixels can differ between backends. MUJOCO_GL=osmesa
    in the environment asks for OSMesa without trying EGL: a closed loop split across a GPU
    machine and a CPU-only one (the reference cache) renders with the same software renderer on
    both, where EGL would be the GPU on one and something else on the other.
    """
    if given is not None:
        apply_render(given["variables"])
        return {"variables": dict(given["variables"]), "probe": "given by the listing run"}
    tried = {}
    if os.environ.get("MUJOCO_GL") == "osmesa":
        out, error = probe(OSMESA_PROBE, {"MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa"})
        if out is None:
            raise RuntimeError(f"MUJOCO_GL=osmesa was asked for; OSMesa does not render: {error}")
        variables = {"MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa"}
        apply_render(variables)
        return {"variables": variables, "probe": {"osmesa": {"asked": True, "rendered": True}}}
    out, error = probe(EGL_PROBE, {"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl"})
    usable = json.loads(out) if out is not None else []
    tried["egl"] = {"usable_devices": usable, "error": error}
    index = egl_device(usable, os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    if index is not None:
        variables = {
            "MUJOCO_GL": "egl",
            "PYOPENGL_PLATFORM": "egl",
            "MUJOCO_EGL_DEVICE_ID": str(index),
        }
    else:
        out, error = probe(OSMESA_PROBE, {"MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa"})
        tried["osmesa"] = {"rendered": out is not None, "error": error}
        if out is None:
            raise RuntimeError(f"no rendering backend works on this machine: {tried}")
        variables = {"MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa"}
    apply_render(variables)
    return {"variables": variables, "probe": tried}


def write_libero_config(directory):
    """Write LIBERO's config.yaml into `directory` and point LIBERO_CONFIG_PATH at it.

    When $LIBERO_CONFIG_PATH/config.yaml (default ~/.libero) is missing, hf-libero asks where to
    keep its datasets: 0.1.5 always, which on a stage's empty stdin was an EOFError that ended
    lerobot-eval; 0.1.6 only on a terminal (libero/libero/__init__.py:102-115), else it writes
    its defaults under the user's home. So the file is written first, with the five paths
    `get_default_path_dict(None)` gives (:17-41), dumped as that module dumps it (:138-139).
    Must run before anything imports libero.libero: the module reads the path at import.
    """
    import importlib.util

    import yaml

    if "libero.libero" in sys.modules:
        raise RuntimeError("libero.libero was imported before its config was written")
    # Imports the parent package `libero` only (an empty __init__.py in hf-libero 0.1.6),
    # not libero/libero/__init__.py, which is the module that prompts.
    found = importlib.util.find_spec("libero.libero")
    if found is None or not found.submodule_search_locations:
        raise RuntimeError("libero.libero is not installed (hf-libero)")
    root = os.path.abspath(list(found.submodule_search_locations)[0])
    paths = {
        "benchmark_root": root,
        "bddl_files": os.path.join(root, "./bddl_files"),
        "init_states": os.path.join(root, "./init_files"),
        "datasets": os.path.join(root, "../datasets"),
        "assets": os.path.join(root, "./assets"),
    }
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    config = directory / "config.yaml"
    with open(config, "w") as f:
        yaml.dump(paths, f)
    os.environ["LIBERO_CONFIG_PATH"] = str(directory)
    return str(config)


# hf-libero 0.1.6 ships no scene or object files: get_assets_path (libero/libero/__init__.py:70-99)
# uses libero/libero/assets when present, which the wheel has not, else downloads the Hub dataset
# lerobot/libero-assets into ~/.cache/libero/assets (utils/download_utils.py:109-161), and when the
# download fails it prints a warning and returns the missing package path, so the failure surfaces
# only as a FileNotFoundError on a scene XML once an episode builds its arena (measured: a cloud VM
# with HF_HUB_OFFLINE=1, 2026-12-11). The five subdirectories are the ones
# download_assets_from_huggingface lists (:137-138).
LIBERO_ASSET_DIRS = (
    "articulated_objects",
    "stable_scanned_objects",
    "turbosquid_objects",
    "stable_hope_objects",
    "scenes",
)


def tree_sha256(root):
    """One digest of every file under `root`: its path relative to `root` and its bytes, in
    sorted order. LIBERO's scenes and objects come from the Hub dataset lerobot/libero-assets,
    unpinned (`libero_assets`), so the reference key holds what was on disk."""
    digest = hashlib.sha256()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            path = os.path.join(dirpath, name)
            digest.update(os.path.relpath(path, root).encode("utf-8") + b"\0")
            with open(path, "rb") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    digest.update(block)
            digest.update(b"\0")
    return digest.hexdigest()


def libero_assets():
    """Where LIBERO's assets are, downloaded now if they are not; stops when any is missing.

    Runs in the listing, before any episode, with the call the arenas make, so the children
    find what it put in place, and a machine that cannot get the assets (HF_HUB_OFFLINE, no
    network) stops here rather than in every child after its policy has loaded.
    """
    from libero.libero import get_assets_path

    path = os.path.abspath(get_assets_path())
    missing = [
        name
        for name in LIBERO_ASSET_DIRS
        if not os.path.isdir(os.path.join(path, name)) or not os.listdir(os.path.join(path, name))
    ]
    if missing:
        offline = os.environ.get("HF_HUB_OFFLINE")
        why = (
            f"HF_HUB_OFFLINE={offline} is set, so it was not downloaded"
            if offline
            else "the download did not complete"
        )
        raise Stopped(
            {
                "error": (
                    f"LIBERO's assets are not at {path}: missing or empty {', '.join(missing)}. "
                    "hf-libero ships none and downloads the Hugging Face dataset "
                    "lerobot/libero-assets into ~/.cache/libero/assets on first use; "
                    f"{why}. Run once with network access, or put the dataset there."
                ),
                "libero_assets": path,
                "missing": missing,
            }
        )
    return path


def tokenizer_step(preprocessor):
    for step in preprocessor.steps:
        if type(step).__name__ == "TokenizerProcessorStep":
            return step
    raise RuntimeError("the reference's preprocessor has no TokenizerProcessorStep")


def token_count(step, task):
    # NewLineTaskProcessorStep runs before the tokenizer and appends a newline.
    text = task if task.endswith("\n") else task + "\n"
    return len(step.input_tokenizer(text, truncation=False)["input_ids"])


def list_tasks(spec):
    render = choose_render(None)
    libero_config = write_libero_config(spec["libero_config_dir"])
    import torch
    from libero.libero import benchmark
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies import make_pre_post_processors
    from lerobot.sim.integrations.libero import TASK_SUITE_MAX_STEPS

    assets = libero_assets()
    processor = None
    if spec.get("groot"):
        # GR00T's processor model at the commit it resolves to here, pinned for this listing
        # and for every side (`groot_pin_processor`), and keyed with the reference.
        model = spec["groot_processor_model"]
        processor = {"model": model, "revision": groot_processor_revision(model)}
        groot_pin_processor(processor["model"], processor["revision"])
    config = PreTrainedConfig.from_pretrained(spec["policy"])
    pre, _ = make_pre_post_processors(
        policy_cfg=config,
        pretrained_path=spec["policy"],
        preprocessor_overrides={"device_processor": {"device": "cpu"}},
    )
    if spec.get("groot"):
        # A GR00T prompt is the template, the image tokens and the instruction: counted by
        # running the preprocessor on a blank observation with the task's text.
        def count(language):
            return groot_prompt_tokens(pre, config, language)

        max_length = candidate_width(spec)
    else:
        step = tokenizer_step(pre)

        def count(language):
            return token_count(step, language)

        max_length = step.max_length
    bench = benchmark.get_benchmark_dict()
    suites = {}
    for name in spec["suites"]:
        suite = bench[name]()
        suites[name] = [
            {
                "task_id": i,
                "language": suite.get_task(i).language,
                "tokens": count(suite.get_task(i).language),
            }
            for i in range(len(suite.tasks))
        ]
    sizes = [len(rows) for rows in suites.values()]
    by_units = threads_by_units(spec, sizes, cpu_count(), memory_bytes())
    return {
        "mode": "tasks",
        "render": render,
        "groot_processor": processor,
        # What this host renders with, read before any side runs, for the reference key.
        "gl": gl_strings(),
        # The threads each process of the reference side gets on this host, as `rollouts` plans
        # them, for every number of tasks the closed loop can run: the host narrows the suites
        # to those the split covers after this listing (`covered_suites`).
        "threads_per_child": by_units.get(str(sum(sizes))),
        "threads_per_child_by_units": by_units,
        "libero_config": libero_config,
        "libero_assets": assets,
        "libero_assets_sha256": tree_sha256(assets),
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_cuda_build": torch.version.cuda,
        # Each suite's episode step limit, from LeRobot's own table (lerobot 0.7.0
        # sim/integrations/libero.py:134-140), which LiberoEnv applies (:225-229).
        "step_limits": {name: TASK_SUITE_MAX_STEPS.get(name) for name in spec["suites"]},
        "suites": suites,
        "width": candidate_width(spec),
        "max_length": max_length,
        "versions": versions(),
    }


def threads_by_units(spec, sizes, cpus, memory):
    """The threads each process of the reference side gets for every number of tasks a subset
    of the suites (`sizes`, tasks per suite) holds: {str(units): threads}, as `rollouts` plans
    a side of that many units (`side_children`, `threads_per_child`)."""
    reference = {**spec, "side": "reference"}
    return {
        str(units): threads_per_child(
            spec["threads"], side_children(reference, units, cpus, memory)
        )
        for units in subset_sums(sizes)
        if units
    }


def subset_sums(sizes):
    """Every total a subset of `sizes` adds up to, 0 included, sorted."""
    totals = {0}
    for size in sizes:
        totals |= {t + size for t in totals}
    return sorted(totals)


def serve_candidate(spec, served):
    """Replace VLAFlowMatching.sample_actions with the export (`open_candidate`); its width. A
    GR00T folder replaces GR00TN17.get_action with its graphs (`groot_serve`), in LiteRT or in
    ONNX Runtime as its runtime says (`groot_candidate`)."""
    if spec.get("groot"):
        candidate = groot_candidate(spec["groot"], spec["threads"])
        served["runtime"] = candidate.runtime
        groot_serve(candidate, served)
        return candidate.width
    import torch
    from lerobot.policies.smolvla import modeling_smolvla

    candidate = open_candidate(spec, spec["threads"])
    width, image_names = candidate.width, candidate.image_names
    served["runtime"] = candidate.runtime

    def sample_actions(self, images, img_masks, lang_tokens, lang_masks, state, noise=None, **kw):
        batch = state.shape[0]
        if noise is None:
            noise = self.sample_noise(
                (batch, self.config.chunk_size, self.config.max_action_dim), state.device
            )
        pad = width - lang_tokens.shape[1]
        if pad < 0:
            raise Refused(
                f"an instruction reached the model as {lang_tokens.shape[1]} tokens; the export "
                f"takes {width}",
                {"kind": "width", "width": width, "tokens": int(lang_tokens.shape[1])},
            )
        if len(images) != len(image_names):
            raise RuntimeError(f"{len(images)} camera images, the export takes {len(image_names)}")
        feeds = {n: i.detach().float().cpu().numpy() for n, i in zip(image_names, images)}
        pad_ = torch.nn.functional.pad
        feeds["image_mask"] = torch.stack(img_masks, dim=1).cpu().numpy().astype(bool)
        feeds["lang_tokens"] = pad_(lang_tokens, (0, pad), value=0).cpu().numpy().astype("int64")
        feeds["lang_mask"] = pad_(lang_masks, (0, pad), value=False).cpu().numpy().astype(bool)
        feeds["state"] = state.detach().float().cpu().numpy()
        feeds["noise"] = noise.detach().float().cpu().numpy()
        out = candidate.run(feeds)
        served["calls"] += 1
        return torch.from_numpy(out).to(state.device)

    modeling_smolvla.VLAFlowMatching.sample_actions = sample_actions
    return width


# Several suite processes append to one progress file at once. Each line is one write() on a
# descriptor opened O_APPEND, and POSIX write() moves the offset to the end and writes with "no
# intervening file modification operation" between the two; lines are kept under PIPE_BUF (4096
# on Linux) as the bound the lead asked for, so a line is never split across writes.
LINE_LIMIT = 4096
TEXT_LIMIT = 200


def append_progress(path, record):
    data = (json.dumps(record) + "\n").encode("utf-8")
    if len(data) >= LINE_LIMIT:
        raise ValueError(f"a progress line of {len(data)} bytes; they are kept under {LINE_LIMIT}")
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        written = os.write(fd, data)
    finally:
        os.close(fd)
    if written != len(data):
        raise OSError(f"wrote {written} of {len(data)} bytes of a progress line to {path}")


# What reading the episode limit can raise: LocalVectorEnv.call raises TypeError for arguments
# and builds the env first (lerobot 0.7.0 sim/local_vector_env.py:362-369); the rest is a
# vector env without the attribute or an empty answer.
LIMIT_ERRORS = (AttributeError, TypeError, IndexError, KeyError, ValueError)


def episode_limit(env, cap):
    """The step limit rollout reads, as rollout reads it (lerobot 0.7.0
    scripts/lerobot_eval.py:287-289): (limit, None), or (None, why it could not be read)."""
    try:
        limit = int(env.call("_max_episode_steps")[0])
    except LIMIT_ERRORS as exc:
        return None, f"env.call('_max_episode_steps') raised {type(exc).__name__}: {exc}"
    return (limit if cap is None else min(limit, cap)), None


def episode_record(side, task, seeds, start_seed, data, seconds, limit, unread):
    """One progress line from what rollout returned (lerobot 0.7.0 scripts/lerobot_eval.py:438-
    442): "done" and "success" are (batch, steps) tensors, batch 1 here, so the sequence length
    is the steps the episode took and any success in it is the episode's."""
    suite, task_id = task if task is not None else (None, None)
    return {
        "side": side,
        "event": "episode",
        "suite": suite,
        "task_id": task_id,
        "episode_index": seeds[0] - start_seed if seeds else None,
        "success": bool(data["success"].any()),
        "steps": int(data["done"].shape[1]),
        "seconds": round(seconds, 3),
        "max_steps": limit,
        "max_steps_unread": unread,
    }


def episode_noise_seed(suite, task_id, seed):
    """The noise seed of one episode: its suite, task id and episode seed, nothing about the
    process that runs it."""
    digest = hashlib.sha256(f"{suite}:{task_id}:{seed}".encode()).digest()
    return int.from_bytes(digest[:8], "big") & (2**63 - 1)


def episode_noise(lerobot_eval):
    """A draw of flow-matching noise from a CPU generator seeded by the episode, for the policy's
    noise sampler to call (`seed_episode_noise`, `seed_groot_noise`).

    LeRobot draws a policy's noise from torch's global generator, which every lerobot-eval run
    seeds once (scripts/lerobot_eval.py:833): an episode's noise then depends on which episodes
    its process ran before it, so on two hosts that pack the tasks into different processes the
    same episode starts from different noise. Here each rollout -- one episode at batch 1 -- gets
    a generator seeded by (suite, task id, episode seed) (`episode_noise_seed`), drawn on the CPU
    and moved to the policy's device, so the reference and the candidate draw the same noise for
    the same episode on any host, device or packing, until their trajectories part. A draw
    outside a rollout, or a rollout whose task is unknown, is refused rather than taken from the
    global generator. `draw.counted["draws"]` counts the draws, which the child reports: a side
    whose policy drew none did not draw through this sampler."""
    import torch

    local = threading.local()
    counted = {"draws": 0}
    run_one, rollout = lerobot_eval.run_one, lerobot_eval.rollout

    def named_run_one(task_group, task_id, env, **kwargs):
        local.task = (task_group, int(task_id))
        try:
            return run_one(task_group, task_id, env, **kwargs)
        finally:
            local.task = None

    def seeded_rollout(*args, **kwargs):
        task = getattr(local, "task", None)
        seeds = list(kwargs.get("seeds") or [])
        if task is None or len(seeds) != 1:
            raise RuntimeError(
                f"an episode's noise needs its task and one seed; got task {task}, seeds {seeds}"
            )
        local.generator = torch.Generator(device="cpu").manual_seed(
            episode_noise_seed(task[0], task[1], seeds[0])
        )
        try:
            return rollout(*args, **kwargs)
        finally:
            local.generator = None

    def draw(shape, device):
        generator = getattr(local, "generator", None)
        if generator is None:
            raise RuntimeError("flow-matching noise was asked for outside a seeded episode")
        counted["draws"] += 1
        return torch.randn(shape, generator=generator, dtype=torch.float32).to(device)

    lerobot_eval.run_one = named_run_one
    lerobot_eval.rollout = seeded_rollout
    draw.counted = counted
    return draw


def seed_episode_noise(lerobot_eval, modeling):
    """Draw every episode's SmolVLA noise per episode (`episode_noise`): LeRobot draws it in
    `VLAFlowMatching.sample_noise` (lerobot 0.7.0 policies/smolvla/modeling_smolvla.py:598-599,
    from policies/common/flow_matching.py:137), which is replaced. Returns the draw count."""
    draw = episode_noise(lerobot_eval)

    def sample_noise(self, shape, device):
        return draw(shape, device)

    modeling.VLAFlowMatching.sample_noise = sample_noise
    return draw.counted


def seed_groot_noise(lerobot_eval, groot_n1_7):
    """Draw every episode's GR00T noise per episode (`episode_noise`): LeRobot draws it with
    flow_matching's `sample_noise` as groot_n1_7 imported it (lerobot 0.7.0
    policies/groot/groot_n1_7.py:32-38, called at :662-665 when get_action is given no noise),
    so that name is replaced; the candidate's get_action (`groot_serve`) draws through the same
    name. GR00T draws standard-normal noise in the action dtype, float32 here (no bfloat16)."""
    import torch

    draw = episode_noise(lerobot_eval)

    def sample_noise(shape, device, *, dtype=torch.float32, distribution="normal"):
        if distribution != "normal":
            raise RuntimeError(f"GR00T asked for {distribution} noise; it draws normal noise")
        return draw(shape, device).to(dtype)

    groot_n1_7.sample_noise = sample_noise
    return draw.counted


def observe_policy_device(lerobot_eval, seen):
    """Record where each rollout's policy runs once LeRobot has built it: the device types of its
    parameters and of the actions its select_action returns. lerobot-eval passes the policy to
    `rollout` by keyword (lerobot 0.7.0 scripts/lerobot_eval.py:586-602), which calls
    select_action at :326. `seen` collects {"parameters": set, "actions": set}; a rollout
    without its policy is refused rather than left unread."""
    rollout = lerobot_eval.rollout

    def observed_rollout(*args, **kwargs):
        policy = kwargs.get("policy")
        if policy is None:
            raise RuntimeError(
                "rollout was called without its policy keyword: where the policy runs is unread"
            )
        seen["parameters"].update(p.device.type for p in policy.parameters())
        own = "select_action" in vars(policy)
        select = policy.select_action

        def select_action(*a, **k):
            out = select(*a, **k)
            device = getattr(out, "device", None)
            if device is not None:
                seen["actions"].add(device.type)
            return out

        policy.select_action = select_action
        try:
            return rollout(*args, **kwargs)
        finally:
            if own:
                policy.select_action = select
            else:
                del policy.select_action

    lerobot_eval.rollout = observed_rollout


def observed_device(seen):
    """The one device a child's policy ran on: read from both its parameters and its actions,
    and the same in both. None when either was not read (a policy with no parameters, actions
    with no device) or they name more than one device."""
    parameters, actions = set(seen["parameters"]), set(seen["actions"])
    if len(parameters) != 1 or parameters != actions:
        return None
    return parameters.pop()


def watch_episodes(lerobot_eval, spec, progress, current=None):
    """Time lerobot-eval's make_env and every rollout, appending a line to `progress` for each.

    eval_policy calls `rollout` once per batch (lerobot 0.7.0 scripts/lerobot_eval.py:586-602),
    and the batch is 1, so one call is one episode; `run_one(task_group, task_id, env, ...)`
    (:1008) names the task it runs. Both are looked up in lerobot_eval's namespace when called,
    so replacing them there is enough. A thread-local holds the task, in case tasks run in
    threads (`max_parallel_tasks`, :1180-1185). Every line names spec["child"], the process the
    supervisor watches; `current["suite"]`, when given, is the suite make_env is building.
    """
    local = threading.local()
    side, start_seed, child = spec["side"], spec["seed"], spec.get("child")
    make_env, run_one, rollout = lerobot_eval.make_env, lerobot_eval.run_one, lerobot_eval.rollout

    def timed_make_env(*args, **kwargs):
        started = time.monotonic()
        envs = make_env(*args, **kwargs)
        append_progress(
            progress,
            {
                "side": side,
                "child": child,
                "event": "make_env",
                "suites": [current["suite"]] if current else list(spec["suites"]),
                "seconds": round(time.monotonic() - started, 3),
            },
        )
        return envs

    def named_run_one(task_group, task_id, env, **kwargs):
        local.task = (task_group, int(task_id))
        try:
            return run_one(task_group, task_id, env, **kwargs)
        finally:
            local.task = None

    def timed_rollout(*args, **kwargs):
        env = kwargs["env"] if "env" in kwargs else args[0]
        started = time.monotonic()
        limit, unread = episode_limit(env, kwargs.get("max_episode_steps"))
        task = getattr(local, "task", None)
        seeds = list(kwargs.get("seeds") or [])
        heartbeat(env, task, seeds, started, limit)
        try:
            data = rollout(*args, **kwargs)
        finally:
            env.__dict__.pop("step", None)
        record = episode_record(
            side, task, seeds, start_seed, data, time.monotonic() - started, limit, unread
        )
        append_progress(progress, {**record, "child": child})
        return data

    def heartbeat(env, task, seeds, started, limit):
        """Wrap this env's step for one rollout: rollout steps it once per loop iteration
        (lerobot 0.7.0 scripts/lerobot_eval.py:304-341, `step += 1` at :416), so every
        HEARTBEAT_STEPS calls are HEARTBEAT_STEPS env steps of this episode."""
        step, count = env.step, [0]
        suite, task_id = task if task is not None else (None, None)

        def counted(*args, **kwargs):
            out = step(*args, **kwargs)
            count[0] += 1
            if count[0] % HEARTBEAT_STEPS == 0:
                append_progress(
                    progress,
                    {
                        "side": side,
                        "child": child,
                        "event": "heartbeat",
                        "suite": suite,
                        "task_id": task_id,
                        "episode_index": seeds[0] - start_seed if seeds else None,
                        "steps": count[0],
                        "seconds": round(time.monotonic() - started, 3),
                        "max_steps": limit,
                    },
                )
            return out

        env.step = counted

    lerobot_eval.make_env = timed_make_env
    lerobot_eval.run_one = named_run_one
    lerobot_eval.rollout = timed_rollout


def eval_info_episodes(info, seed):
    """Per-episode success from lerobot-eval's eval_info.json, keyed as the host pairs them."""
    episodes = []
    for task in info["per_task"]:
        for index, success in enumerate(task["metrics"]["successes"]):
            # Derived, not read: eval_info.json records no seed per episode; at batch 1
            # episode i of every task starts from start_seed + i (lerobot 0.7.0
            # scripts/lerobot_eval.py:580-585, eval_policy's seeds range).
            episodes.append(
                {
                    "suite": task["task_group"],
                    "task_id": int(task["task_id"]),
                    "episode_index": index,
                    "seed": seed + index,
                    "success": bool(success),
                }
            )
    return episodes


GL_PROBE_XML = "<mujoco><worldbody><geom size='.1'/></worldbody></mujoco>"


def _short(value):
    if value is None:
        return None
    text = value.decode("utf-8", "replace") if isinstance(value, bytes) else str(value)
    return text[:TEXT_LIMIT]


def gl_strings():
    """GL_VENDOR and GL_RENDERER of a context made as the sim's are, after rendering one frame.

    mujoco 3.3.7's Renderer makes its context current when it is built and again to render
    (mujoco/renderer.py:84-88, 158-159), and its EGL context opens the
    MUJOCO_EGL_DEVICE_ID device (mujoco/egl/__init__.py:37-46), the one robosuite opens.
    """
    try:
        import mujoco
        from OpenGL import GL

        model = mujoco.MjModel.from_xml_string(GL_PROBE_XML)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        renderer = mujoco.Renderer(model, 8, 8)
        try:
            renderer.update_scene(data)
            renderer.render()
            vendor = GL.glGetString(GL.GL_VENDOR)
            name = GL.glGetString(GL.GL_RENDERER)
        finally:
            renderer.close()
    except Exception as exc:  # noqa: BLE001 -- a probe: what failed is recorded, the run goes on
        return {
            "gl_vendor": None,
            "gl_renderer": None,
            "gl_unread": _short(f"{type(exc).__name__}: {exc}"),
        }
    return {"gl_vendor": _short(vendor), "gl_renderer": _short(name), "gl_unread": None}


def side_device(spec):
    """Where this side's torch policy runs, "cpu" or "cuda", as the host chose it from the
    candidate's device class (`vla_verify.reference_device_for`): spec["reference_device"] for
    the reference, spec["candidate_device"] for the candidate."""
    return spec["reference_device"] if spec["side"] == "reference" else spec["candidate_device"]


def side_start(spec, render, threads_per_child, children):
    """The side's first progress line: where its policy runs and what it renders with."""
    import torch

    cuda = bool(torch.cuda.is_available())
    return {
        "side": spec["side"],
        "event": "side_start",
        "device": side_device(spec),
        "cuda_available": cuda,
        "torch_cuda_build": torch.version.cuda,
        "gpu_name": _short(torch.cuda.get_device_name(0)) if cuda else None,
        "render": dict(render["variables"]),
        "threads_per_child": threads_per_child,
        "children": children,
        **gl_strings(),
    }


# When a side is stopped (`stop_reason`). The numbers are choices, set against what the
# diagnosis measured on one T4 VM (measurements/2026-12-08-vla-smolvla/diag): 0.26-0.46 s per
# env step, episodes of 30-50 s that succeed and 65-127 s that run to the step limit, a first
# env reset of 10-21 s, make_env under 1 s.
# - The deadline is 3x the slowest suite's worst case (every one of its episodes run to its step
#   limit at the slowest seconds-per-step seen so far) plus STARTUP_S for what happens outside
#   episodes. Recomputed as lines arrive; it only ever grows.
# - A child heartbeats every HEARTBEAT_STEPS env steps; it has stalled when nothing arrives for
#   3x HEARTBEAT_STEPS steps at its slowest seconds-per-step, and never before STALL_FLOOR_S
#   (also the allowance while no seconds-per-step is known). At the slowest measured 0.46 s per
#   step that is 69 s, so the floor rules: 600 s covers an env reset between episodes (10-21 s)
#   many times over, and a slower machine raises the allowance with its own steps.
# - A child with no heartbeat or episode at all within STARTUP_S of starting is stuck before its
#   first episode.
DEADLINE_FACTOR = 3
STALL_FACTOR = 3
HEARTBEAT_STEPS = 50
STALL_FLOOR_S = 600
STARTUP_S = 1800
SUPERVISE_POLL_S = 5.0


def threads_per_child(threads, children):
    """The side's threads shared out among its child processes, at least one each: torch's
    set_num_threads and ONNX Runtime's intra_op_num_threads in every child."""
    return max(1, int(threads) // children)


# vCPUs per child process. A choice: on the 16-vCPU T4 VM, 4 children (4 vCPUs each) ran at a
# load of about 9-11 with llvmpipe rendering on the CPU (the 2026-12-09 verify run), so 3 per
# child keeps the CPU busy without queueing far past it.
CPUS_PER_CHILD = 3


# Memory per child process, a bound and not a measurement of a child: one process holding
# lerobot/smolvla_libero's torch policy and the LiteRT fp32 graph peaked at 9.1 GiB on macOS
# arm64 (4.8 GiB with the int8 graph; ru_maxrss, ai-edge-litert 2.3.0, 2026-12-11), and a
# child also holds LIBERO's MuJoCo env.
MEMORY_PER_CHILD = 10 * 2**30


def cpu_count():
    return os.cpu_count()


# Where a Linux container's memory limit is read: cgroup v2's memory.max, cgroup v1's
# memory.limit_in_bytes. "max" (v2) and v1's no-limit value leave the physical memory in force.
CGROUP_MEMORY_LIMITS = (
    "/sys/fs/cgroup/memory.max",
    "/sys/fs/cgroup/memory/memory.limit_in_bytes",
)


def cgroup_limit_files(proc="/proc/self/cgroup", root="/sys/fs/cgroup"):
    """Every memory limit file that bounds this process: its own cgroup's and each parent's up
    to the root, for cgroup v2 (the "0::" line, memory.max) and v1 (the memory controller's
    line, memory.limit_in_bytes), as /proc/self/cgroup names them; then the root's
    (`CGROUP_MEMORY_LIMITS`). Only the root's where the process's cgroup cannot be read."""
    files = []
    try:
        with open(proc, encoding="ascii") as f:
            lines = f.read().splitlines()
    except (OSError, UnicodeDecodeError):
        lines = []
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        _, controllers, path = parts
        if controllers == "":
            base, name = root, "memory.max"
        elif "memory" in controllers.split(","):
            base, name = root + "/memory", "memory.limit_in_bytes"
        else:
            continue
        here = path.strip("/")
        while here:
            files.append(f"{base}/{here}/{name}")
            here = here.rpartition("/")[0]
    files.extend(CGROUP_MEMORY_LIMITS)
    return files


def windows_memory_bytes():
    """The machine's physical memory on Windows, where os.sysconf is missing (kernel32
    GlobalMemoryStatusEx, ullTotalPhys); None elsewhere or where the call fails."""
    if sys.platform != "win32":
        return None
    import ctypes

    class MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = MemoryStatusEx()
    status.dwLength = ctypes.sizeof(MemoryStatusEx)
    try:
        ok = getattr(ctypes, "windll").kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    except (AttributeError, OSError):
        return None
    return int(status.ullTotalPhys) if ok and status.ullTotalPhys > 0 else None


def memory_bytes(proc="/proc/self/cgroup", root="/sys/fs/cgroup"):
    """The memory this process's children may use: the machine's physical memory, or the lowest
    cgroup limit from this process's cgroup up to the root where one is set and lower (a
    container sees the host's memory through sysconf, so children sized by it would be killed
    for memory; `cgroup_limit_files`); None where neither says."""
    known = []
    try:
        known.append(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, ValueError, OSError):
        windows = windows_memory_bytes()
        if windows:
            known.append(windows)
    for path in cgroup_limit_files(proc, root):
        try:
            with open(path, encoding="ascii") as f:
                text = f.read().strip()
        except (OSError, UnicodeDecodeError):
            continue
        if text.isdigit() and int(text) > 0:
            known.append(int(text))
    return min(known) if known else None


def child_count(units, cpus, memory=None):
    """How many child processes: one per CPUS_PER_CHILD vCPUs and, when the memory is known,
    one per MEMORY_PER_CHILD bytes, at least one, at most one per unit of work."""
    count = (cpus or 0) // CPUS_PER_CHILD
    if memory:
        count = min(count, int(memory) // MEMORY_PER_CHILD)
    return max(1, min(units, count))


def pack_units(units, weights, children):
    """Greedy longest-first packing: each (suite, task_id) unit, heaviest first (its suite's
    step limit), to the child with the least weight so far (the first such on a tie). Returns
    one list of units per child, in the order they were given."""
    bins = [[] for _ in range(children)]
    loads = [0] * children
    order = sorted(range(len(units)), key=lambda i: -weights[units[i][0]])
    for i in order:
        k = loads.index(min(loads))
        bins[k].append(units[i])
        loads[k] += weights[units[i][0]]
    return [sorted(b, key=units.index) for b in bins]


def grouped(units, suites):
    """A child's units as [[suite, [task ids] or None], ...] in the side's suite order; None is
    every task of that suite."""
    out = []
    for suite in suites:
        ids = [task_id for s, task_id in units if s == suite]
        if ids:
            out.append([suite, None if None in ids else sorted(ids)])
    return out


class Stopped(Exception):
    """A side stopped before every suite finished; `report` is what the host reads."""

    def __init__(self, report):
        super().__init__(report.get("error"))
        self.report = report


def _positive_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def child_activity(progress, side, children):
    """Per child, from this side's heartbeat and episode lines: how many there are (`beats`),
    episodes done, and the slowest seconds-per-step seen over its suites (`sps`)."""
    out = {c: {"beats": 0, "episodes": 0, "sps": None} for c in children}
    if progress is None or not os.path.exists(progress):
        return out
    with open(progress, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if not isinstance(record, dict) or record.get("side") != side:
                continue
            event, child = record.get("event"), record.get("child")
            if event not in ("heartbeat", "episode") or child not in out:
                continue
            seen = out[child]
            seen["beats"] += 1
            seen["episodes"] += event == "episode"
            steps, seconds = record.get("steps"), record.get("seconds")
            if _positive_int(steps) and isinstance(seconds, int | float) and seconds >= 0:
                sps = seconds / steps
                seen["sps"] = sps if seen["sps"] is None else max(seen["sps"], sps)
    return out


def projection(activity, budget):
    """Per child, the worst case for all its work: `budget[child]` env steps (every episode run
    to its suite's step limit) at the slowest seconds-per-step seen; None while a child has
    reported none yet.

    All of the work, not what is left from now: measured from now, a deadline would always lie
    beyond the time already spent and could never be reached. Every factor is fixed or a
    running maximum, so the projection, and the deadline from it, only grow.
    """
    out = {}
    for child, steps in budget.items():
        seen = activity.get(child) or {}
        if seen.get("sps") is None:
            return None
        out[child] = steps * seen["sps"]
    return out


def stall_allowance(seen):
    """How long a suite with heartbeats may go without one."""
    if seen.get("sps") is None:
        return STALL_FLOOR_S
    return max(STALL_FLOOR_S, STALL_FACTOR * HEARTBEAT_STEPS * seen["sps"])


def deadline_from(projected):
    """(the slowest child's worst case, the deadline): 3x it plus STARTUP_S."""
    worst = max(projected.values())
    return worst, DEADLINE_FACTOR * worst + STARTUP_S


def stop_reason(activity, last, running, elapsed, now, expected, deadline, worst):
    """A stop report when the side is past its deadline, a child never started its first
    episode, or a child stopped stepping; else None."""
    base = {
        "elapsed_s": elapsed,
        "episodes_done": {child: seen["episodes"] for child, seen in activity.items()},
        "episodes_expected": sum(expected.values()) if expected else None,
        "factor": DEADLINE_FACTOR,
        "projected_s": worst,
        "deadline_s": deadline,
    }
    if deadline is not None and elapsed > deadline:
        return {"error": "deadline", "deadline": {**base, "why": "past the deadline"}}
    for child in running:
        seen, quiet = activity[child], now - last[child]
        if seen["beats"] == 0:
            if quiet > STARTUP_S:
                why = (
                    f"{child} reported no env step in the {quiet:.0f} s since it started (the "
                    f"startup allowance is {STARTUP_S} s): stuck before its first episode"
                )
                return {
                    "error": "deadline",
                    "deadline": {**base, "why": why, "stalled_child": child, "stall": "startup"},
                }
        elif quiet > stall_allowance(seen):
            why = (
                f"{child} reported no env step for {quiet:.0f} s, over the "
                f"{stall_allowance(seen):.0f} s allowed ({STALL_FACTOR}x {HEARTBEAT_STEPS} steps "
                f"at the slowest seconds-per-step seen, at least {STALL_FLOOR_S} s)"
            )
            return {
                "error": "deadline",
                "deadline": {**base, "why": why, "stalled_child": child, "stall": "steps"},
            }
    return None


def child_failure(name, child, code):
    """What a failed child process said: its report's error and refusal, else its log's end."""
    said, refusal = None, None
    if os.path.exists(child["report"]):
        try:
            report = json.loads(Path(child["report"]).read_text(encoding="utf-8"))
        except ValueError:
            report = {}
        said, refusal = report.get("error"), report.get("refusal")
    if said is None and os.path.exists(child["log"]):
        said = Path(child["log"]).read_text(encoding="utf-8", errors="replace").strip()[-2000:]
    work = "; ".join(
        f"{suite} {'all tasks' if ids is None else 'tasks ' + ','.join(map(str, ids))}"
        for suite, ids in child.get("units") or []
    )
    out = {
        "error": f"{name} ({work or 'no units'}) failed (exit {code}): {said or 'no output'}",
        "child": name,
        "units": child.get("units"),
    }
    if refusal is not None:
        out["refusal"] = refusal
    return out


def supervise(
    children, expected, progress, side, clock, sleep, poll_s=SUPERVISE_POLL_S, budget=None
):
    """Wait for every child process; None when all exit 0, else a stop report.

    A failed child stops the side, naming its suites and tasks. With `budget` (each child's
    worst-case env steps), once a seconds-per-step has arrived from every child, the deadline
    is 3x the slowest child's worst case plus STARTUP_S, recomputed every poll and only ever
    growing (`projection`); the stall and startup rules hold throughout, per child
    (`stop_reason`). `expected` is each child's episode count, for the report.
    """
    started = clock()
    beats = {name: 0 for name in children}
    last = {name: started for name in children}
    deadline, worst = None, None
    while True:
        now = clock()
        activity = child_activity(progress, side, list(children))
        for name, seen in activity.items():
            if seen["beats"] > beats[name]:
                last[name] = now
            beats[name] = seen["beats"]
        codes = {name: child["process"].poll() for name, child in children.items()}
        failed = [name for name, code in codes.items() if code not in (None, 0)]
        if failed:
            return child_failure(failed[0], children[failed[0]], codes[failed[0]])
        if all(code == 0 for code in codes.values()):
            return None
        if budget is not None:
            projected = projection(activity, budget)
            if projected is not None:
                worst, deadline = deadline_from(projected)
        running = [name for name, code in codes.items() if code is None]
        stop = stop_reason(activity, last, running, now - started, now, expected, deadline, worst)
        if stop is not None:
            return stop
        sleep(poll_s)


def stop_children(children, wait_s=30):
    for child in children.values():
        process = child["process"]
        if process.poll() is None:
            process.terminate()
    for child in children.values():
        process = child["process"]
        try:
            process.wait(timeout=wait_s)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def merge_reports(spec, start, reports, seconds):
    """One side's report from its children's reports: their episodes in suite, task and
    episode order, as one process running every suite lists them."""
    suites = list(spec["suites"])
    names = list(reports)
    # The device the children's policies ran on, as each observed it (`observed_device`); None
    # when they disagree or one could not say. The host compares it with the expected one.
    devices = {str(reports[name]["device"]) for name in names}
    candidate = spec["side"] == "candidate"
    episodes = [episode for name in names for episode in reports[name]["episodes"]]
    episodes.sort(key=lambda e: (suites.index(e["suite"]), e["task_id"], e["episode_index"]))
    return {
        "mode": "rollouts",
        "side": spec["side"],
        "device": reports[names[0]]["device"] if len(devices) == 1 else None,
        "requested_device": start["device"],
        "child_devices": {
            name: {
                "device": reports[name]["device"],
                "observed": reports[name].get("observed_devices"),
            }
            for name in names
        },
        "amp": False,
        "tf32": False,
        "render": spec["render"],
        "onnx_width": reports[names[0]]["onnx_width"],
        "onnx_calls": sum(reports[n]["onnx_calls"] for n in names) if candidate else None,
        "noise_draws": sum(reports[n]["noise_draws"] for n in names),
        "runtime": reports[names[0]].get("runtime"),
        "libero_config": {name: reports[name]["libero_config"] for name in names},
        "argv": {name: reports[name]["argv"] for name in names},
        "episodes": episodes,
        "versions": reports[names[0]]["versions"],
        "side_start": start,
        "threads_per_child": start["threads_per_child"],
        "assignment": {name: reports[name]["units"] for name in names},
        "children": {
            name: {
                "seconds": reports[name]["seconds"],
                "threads": reports[name]["threads"],
                "units": reports[name]["units"],
            }
            for name in names
        },
        "seconds": seconds,
    }


def memory_children(spec, memory):
    """At most how many children fit in memory, for a GR00T folder; None for any other.

    A GR00T child holds the whole policy in float32 (about 1.3x its weights file): on the GPU for
    a reference on CUDA, so one per GPU's memory, and in RAM for the candidate, whose torch half
    only preprocesses (its model is the LiteRT graphs, in RAM too). spec["groot_memory"] says how
    many bytes each side's child needs: {"gpu": bytes, "ram": bytes}; `memory` is this machine's
    (`memory_bytes`), None where the platform does not say."""
    need = spec.get("groot_memory")
    if not spec.get("groot") or not isinstance(need, dict):
        return None
    # The reference holds no graphs: its RAM need is the policy's, as on the GPU.
    held = need["gpu"] if spec["side"] == "reference" else need["ram"]
    fits = max(1, int(memory // max(1, held))) if memory else None
    if spec["side"] == "reference" and side_device(spec) == "cuda":
        import torch

        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_properties(0).total_memory
            on_gpu = max(1, int(gpu // max(1, need["gpu"])))
            fits = on_gpu if fits is None else min(fits, on_gpu)
    return fits


def side_children(spec, units, cpus, memory):
    """How many child processes a side runs `units` units of work in: `child_count`, then at
    most as many as fit in memory (`memory_children`, a GR00T folder's)."""
    count = child_count(units, cpus, memory)
    limit = memory_children(spec, memory)
    return count if limit is None else max(1, min(count, limit))


def assignment(spec, cpus, memory=None):
    """The side's (suite, task) units packed into child processes: {name: grouped units}.

    With tasks_per_suite, a unit is one task, weighted by its suite's step limit
    (spec["step_limits"]) so that the suite with the longest episodes spreads over children;
    without it, a unit is a whole suite. `side_children` decides how many children.
    """
    suites = list(spec["suites"])
    tasks = spec.get("tasks_per_suite")
    if tasks:
        units = [(suite, task_id) for suite in suites for task_id in range(tasks[suite])]
    else:
        units = [(suite, None) for suite in suites]
    limits = spec.get("step_limits") or {}
    weights = {suite: limits.get(suite) or 1 for suite in suites}
    bins = pack_units(units, weights, side_children(spec, len(units), cpus, memory))
    return {f"child-{k}": grouped(b, suites) for k, b in enumerate(bins) if b}


def child_budget(spec, units):
    """A child's worst-case env steps: every episode of its tasks run to the step limit; None
    when the spec does not give the counts and limits that takes."""
    tasks, limits = spec.get("tasks_per_suite"), spec.get("step_limits")
    if not tasks or not limits:
        return None
    total = 0
    for suite, ids in units:
        count = tasks[suite] if ids is None else len(ids)
        total += count * spec["episodes_per_task"] * limits[suite]
    return total


def rollouts(spec):
    """One side: its (suite, task) units packed into child processes, all at once, supervised,
    their reports merged.

    A task run in any child runs the episodes it runs in one four-suite process: lerobot-eval
    builds one env per (suite, task) for the task ids it is given (lerobot 0.7.0
    envs/configs.py:469 task_ids, passed on at :503-504; sim/integrations/libero.py:72-80,
    516-534 keep each task's own id), every task's eval_policy gets the same start_seed
    (scripts/lerobot_eval.py:1143-1160, :990) and seeds episode i with start_seed + i at batch 1
    (:580-585, reset at :233), and each task's env picks init state i for its i-th reset
    (sim/integrations/libero.py:209-211, 380-382). The policy's noise is drawn per episode
    (`seed_episode_noise`), so it does not depend on how the tasks are packed either.
    """
    render = choose_render(spec["render"])
    started = time.monotonic()
    cpus = cpu_count()
    memory = memory_bytes()
    plan = assignment(spec, cpus, memory)
    threads = threads_per_child(spec["threads"], len(plan))
    start = side_start(spec, render, threads, len(plan))
    start["memory_bytes"] = memory
    progress = spec.get("progress_out")
    if progress:
        append_progress(progress, start)
    if start["device"] == "cuda" and not start["cuda_available"]:
        raise Stopped(
            {
                "error": (
                    f"the {spec['side']} policy is to run on CUDA, the candidate's device class, "
                    "and this environment's torch sees no GPU"
                ),
                "side_start": start,
            }
        )
    out_root = Path(spec["output_dir"])
    out_root.mkdir(parents=True, exist_ok=True)
    tasks = spec.get("tasks_per_suite")
    expected = (
        {
            name: sum(
                (tasks[suite] if ids is None else len(ids)) * spec["episodes_per_task"]
                for suite, ids in units
            )
            for name, units in plan.items()
        }
        if tasks
        else None
    )
    budgets = {name: child_budget(spec, units) for name, units in plan.items()}
    budget = None if None in budgets.values() else budgets
    children = {}
    try:
        for name, units in plan.items():
            child_spec = {
                **spec,
                "mode": "child",
                "child": name,
                "units": units,
                "suites": [suite for suite, _ in units],
                "threads": threads,
                "device": start["device"],
                "render": render,
                "output_dir": str(out_root / name),
                "libero_config_dir": str(Path(spec["libero_config_dir"]) / name),
                "report": str(out_root / f"{name}.report.json"),
            }
            spec_path = out_root / f"{name}.spec.json"
            spec_path.write_text(json.dumps(child_spec), encoding="utf-8")
            log_path = out_root / f"{name}.log"
            with open(log_path, "w", encoding="utf-8") as log:
                process = subprocess.Popen(
                    [sys.executable, os.path.abspath(__file__), str(spec_path)],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            children[name] = {
                "process": process,
                "report": child_spec["report"],
                "log": str(log_path),
                "units": units,
            }
        stopped = supervise(
            children,
            expected,
            progress,
            spec["side"],
            time.monotonic,
            time.sleep,
            budget=budget,
        )
    finally:
        stop_children(children)
    if stopped is not None:
        raise Stopped({**stopped, "side_start": start, "assignment": plan, "cpu_count": cpus})
    reports = {
        name: json.loads(Path(child["report"]).read_text(encoding="utf-8"))
        for name, child in children.items()
    }
    merged = merge_reports({**spec, "render": render}, start, reports, time.monotonic() - started)
    return {**merged, "cpu_count": cpus}


def task_ids_arg(ids):
    """--env.task_ids as LiberoEnvConfig.task_ids takes it (lerobot 0.7.0 envs/configs.py:469):
    draccus reads each CLI value with its YAML parser (draccus 0.11.6 argparsing.py:157), so
    "[0,3]" arrives as a list."""
    return f"--env.task_ids=[{','.join(str(i) for i in ids)}]"


def run_child(spec):
    """One child of one side, in its own process: for each suite it holds, one lerobot-eval run
    restricted to its tasks, on the given device, one after the other."""
    render = choose_render(spec["render"])
    libero_config = write_libero_config(spec["libero_config_dir"])
    import torch

    started = time.monotonic()
    device = spec["device"]
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("told to run on cuda, and this process's torch sees no GPU")
    torch.set_num_threads(spec["threads"])
    served = {"calls": 0}
    if spec.get("groot"):
        # Both sides load the policy as the export did (vla_groot.PATCHES), and lerobot-eval
        # compares its cameras, declared height x width x channels, by their channels.
        groot_base_from_defaults()
        groot_channels_first_check()
        # The processor model at the commit the listing resolved (`groot_pin_processor`).
        groot_pin_processor(spec["groot_processor"]["model"], spec["groot_processor"]["revision"])
    width = serve_candidate(spec, served) if spec["side"] == "candidate" else None
    from lerobot.scripts import lerobot_eval

    if spec.get("groot"):
        from lerobot.policies.groot import groot_n1_7

        noise = seed_groot_noise(lerobot_eval, groot_n1_7)
    else:
        from lerobot.policies.smolvla import modeling_smolvla

        noise = seed_episode_noise(lerobot_eval, modeling_smolvla)
    # Where the policy LeRobot built runs, read off it (`observe_policy_device`): what the child
    # reports as its device, not the device it was asked for.
    seen = {"parameters": set(), "actions": set()}
    observe_policy_device(lerobot_eval, seen)
    current = {"suite": None}
    if spec.get("progress_out"):
        watch_episodes(lerobot_eval, spec, spec["progress_out"], current)
    argvs, episodes = {}, []
    for suite, ids in spec["units"]:
        out_dir = Path(spec["output_dir"]) / suite
        argv = [
            "lerobot-eval",
            f"--policy.path={spec['policy']}",
            f"--policy.device={device}",
            "--policy.use_amp=false",
            "--tf32=false",
            "--env.type=libero",
            f"--env.task={suite}",
            "--env.init_states=true",
            "--env.hard_reset=true",
            f"--eval.n_episodes={spec['episodes_per_task']}",
            "--eval.batch_size=1",
            f"--seed={spec['seed']}",
            f"--output_dir={out_dir}",
        ]
        if ids is not None:
            argv.append(task_ids_arg(ids))
        if spec["rename_map"]:
            argv.append(f"--rename_map={json.dumps(spec['rename_map'])}")
        hw = spec.get("observation_hw")
        if hw:
            # The cameras rendered at the size the checkpoint declares (LeRobot's LIBERO default
            # is 360x360, LiberoEnvConfig).
            argv += [f"--env.observation_height={hw[0]}", f"--env.observation_width={hw[1]}"]
        if spec.get("groot"):
            # The reference in float32, as the export was compared with (no bfloat16 autocast).
            argv.append("--policy.use_bf16=false")
        current["suite"] = suite
        sys.argv = argv
        lerobot_eval.main()
        info = json.loads((out_dir / "eval_info.json").read_text(encoding="utf-8"))
        episodes.extend(eval_info_episodes(info, spec["seed"]))
        argvs[suite] = argv[1:]
    return {
        "mode": "child",
        "side": spec["side"],
        "child": spec.get("child"),
        "units": spec["units"],
        "device": observed_device(seen),
        "requested_device": device,
        "observed_devices": {k: sorted(v) for k, v in seen.items()},
        "threads": spec["threads"],
        "render": render,
        "onnx_width": width,
        "onnx_calls": served["calls"] if spec["side"] == "candidate" else None,
        # How many noise draws went through the per-episode sampler (`episode_noise`).
        "noise_draws": noise["draws"],
        "runtime": served.get("runtime"),
        "libero_config": libero_config,
        "argv": argvs,
        "episodes": episodes,
        "versions": versions(),
        "seconds": time.monotonic() - started,
    }


MODES = {"tasks": "list_tasks", "rollouts": "rollouts", "child": "run_child"}


def main():
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    report = Path(spec["report"])
    try:
        out = globals()[MODES[spec["mode"]]](spec)
    except Refused as exc:
        report.write_text(json.dumps({"error": str(exc), "refusal": exc.refusal}), encoding="utf-8")
        sys.exit(REFUSED_EXIT)
    except Stopped as exc:
        report.write_text(json.dumps(exc.report), encoding="utf-8")
        sys.exit(REFUSED_EXIT if "refusal" in exc.report else 1)
    report.write_text(json.dumps(out), encoding="utf-8")


if __name__ == "__main__":
    main()
'''

# The export's runtime first, so that `open_candidate` is defined when `main` runs.
CLOSED_LOOP_SCRIPT = CANDIDATE_SOURCE + _CLOSED_LOOP_SOURCE
# A GR00T folder's: its candidate (`vla_groot.GROOT_CANDIDATE_SOURCE`) beside SmolVLA's.
GROOT_CLOSED_LOOP_SCRIPT = CANDIDATE_SOURCE + GROOT_CANDIDATE_SOURCE + _CLOSED_LOOP_SOURCE

# π0.5's closed loop runs SmolVLA's and GR00T's script with its own candidate and these hooks,
# which wrap the functions where a π0.5 child differs, so that the two scripts above stay what
# their cached references were keyed on (`reference_key_fields` hashes the script that runs).
# Every spec this script is given is a π0.5 folder's.
_PI05_CLOSED_LOOP_HOOKS = r'''

_PI05_LISTING = {}
_smolvla_candidate_width = candidate_width
_smolvla_serve_candidate = serve_candidate
_smolvla_tokenizer_step = tokenizer_step
_smolvla_list_tasks = list_tasks
_groot_memory_children = memory_children
_smolvla_run_child = run_child
_smolvla_merge_reports = merge_reports


def merge_reports(spec, start, reports, seconds):
    """SmolVLA's merge, with every child's runtime record ("child_runtimes"; "runtime" None when
    they differ) and the adapter lines each child's log holds ("adapter_lines", None for a log
    that could not be read): the host checks each child, not only the first."""
    merged = _smolvla_merge_reports(spec, start, reports, seconds)
    runtimes = {name: report.get("runtime") for name, report in reports.items()}
    merged["child_runtimes"] = runtimes
    if len({json.dumps(r, sort_keys=True) for r in runtimes.values()}) != 1:
        merged["runtime"] = None
    lines = {}
    for name in reports:
        log = Path(spec["output_dir"]) / f"{name}.log"
        try:
            text = log.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            print(f"the log of {name} could not be read: {exc}", file=sys.stderr)
            lines[name] = None
            continue
        lines[name] = [line for line in text.splitlines() if "Selected adapter:" in line]
    merged["adapter_lines"] = lines
    return merged


def candidate_width(spec):
    """The prompt width the π0.5 export takes (its interface)."""
    return int(spec["pi05"]["interface"]["width"])


def serve_candidate(spec, served):
    """Replace PI05Pytorch.sample_actions with the export (`pi05_serve`); its width."""
    candidate = pi05_candidate(spec["pi05"], spec["threads"])
    served["runtime"] = candidate.runtime
    pi05_serve(candidate, served)
    return candidate.width


def tokenizer_step(preprocessor):
    _PI05_LISTING["pre"] = preprocessor
    return _smolvla_tokenizer_step(preprocessor)


def token_count(step, task):
    """A π0.5 prompt carries the state as bins (`pi05_prompt_tokens`); the sides refuse a
    longer one as they meet it (`pi05_refuse_truncation_everywhere`)."""
    return pi05_prompt_tokens(_PI05_LISTING["pre"], _PI05_LISTING["config"], task)


def list_tasks(spec):
    # PreTrainedConfig finds "pi05" among the config classes imported so far; importing
    # lerobot.policies imports PI05Config (lerobot 0.7.1 policies/__init__.py), and nothing
    # before this line has. SmolVLA's listing imports it before its own config load.
    import lerobot.policies  # noqa: F401
    from lerobot.configs.policies import PreTrainedConfig

    _PI05_LISTING["config"] = PreTrainedConfig.from_pretrained(spec["policy"])
    # The tokenizer as the preprocessor loads it, recorded by the pin (`pi05_pin_tokenizer`,
    # nothing pinned yet): a Hub id at the commit its revision, or main, resolves to, or the
    # policy's own folder (a tune output's), read with no Hub access; then what it computes
    # (`tokenizer_fingerprint`), which every side is held to and the reference is keyed on.
    seen = pi05_pin_tokenizer({})
    try:
        listed = _smolvla_list_tasks(spec)
        step = next(
            s for s in _PI05_LISTING["pre"].steps if type(s).__name__ == "TokenizerProcessorStep"
        )
        if seen.get("source") is None:
            raise RuntimeError("the preprocessor built its tokenizer without loading one")
        tokenizer = {**seen, "fingerprint": tokenizer_fingerprint(step.input_tokenizer)}
        return {**listed, "pi05_tokenizer": tokenizer}
    finally:
        _PI05_LISTING.clear()


def pi05_tokenizer_revision(model, revision=None):
    """The commit `revision` of `model` (the Hub's main when None) resolves to here: the snapshot
    huggingface_hub fetches its tokenizer_config.json into (the cached one when offline)."""
    from pathlib import Path

    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(model, "tokenizer_config.json", revision=revision)).parent.name


def pi05_pin_tokenizer(tokenizer):
    """Every tokenizer LeRobot's TokenizerProcessorStep loads goes through here: it loads the one
    its preprocessor names at the revision the name carries, the Hub's main when it carries none
    (lerobot 0.7.1 processor/tokenizer_processor.py, AutoTokenizer.from_pretrained(repo_id,
    revision=revision, code_revision=revision)), or a local folder.

    With `tokenizer` empty (the listing): a local folder, the tokenizer LeRobot saved into a tune
    output and its processor names, loads as it is, with no Hub access; a Hub id loads at the
    commit its revision resolves to (`pi05_tokenizer_revision`). Which is recorded in the mapping
    returned; a second load from another source is refused.

    With the listing's record, fingerprint included (every side): a Hub id loads at the recorded
    commit, and another model or a revision that is neither the one the listing was asked for nor
    that commit is refused; a local folder loads as it is; and every tokenizer loaded is held to
    the fingerprint (`tokenizer_fingerprint`)."""
    from pathlib import Path

    from lerobot.processor import tokenizer_processor

    auto = tokenizer_processor.AutoTokenizer
    record = dict(tokenizer)
    listing = "fingerprint" not in record
    expected = record.get("fingerprint")

    def held(loaded):
        if expected is not None and tokenizer_fingerprint(loaded) != expected:
            raise RuntimeError(
                "the preprocessor's tokenizer does not compute what this run pinned (fingerprint "
                f"{expected})"
            )
        return loaded

    def note(found):
        if record.get("source") is not None and {k: record.get(k) for k in found} != found:
            raise RuntimeError(
                f"the preprocessor loads tokenizers from two sources ({record!r}, then {found!r})"
            )
        record.update(found)

    class PinnedAutoTokenizer:
        @staticmethod
        def from_pretrained(repo_id, *args, revision=None, code_revision=None, **kwargs):
            if revision is None and Path(repo_id).is_dir():
                if listing:
                    note({"source": "folder"})
                return held(auto.from_pretrained(repo_id, *args, **kwargs))
            if listing:
                commit = pi05_tokenizer_revision(repo_id, revision)
                note({"source": "hub", "model": repo_id, "requested": revision, "revision": commit})
            elif not (
                record.get("source") == "hub"
                and repo_id == record.get("model")
                and revision in (None, record.get("requested"), record.get("revision"))
            ):
                raise RuntimeError(
                    f"the preprocessor asks for tokenizer {repo_id!r} at {revision!r}; this run "
                    f"pinned {record!r}"
                )
            commit = record["revision"]
            return held(
                auto.from_pretrained(
                    repo_id, *args, revision=commit, code_revision=commit, **kwargs
                )
            )

    tokenizer_processor.AutoTokenizer = PinnedAutoTokenizer
    return record


def memory_children(spec, memory):
    """GR00T's plan, from the spec's π0.5 need (`vla_pi05_verify.pi05_memory`). A candidate on the
    GPU is also capped by the GPU's memory, each child holding its own graphs there
    ("candidate_gpu"), where torch reads that memory (a CUDA device: ONNX Runtime's CUDA provider,
    or LiteRT's GPU accelerator on Linux, whose WebGPU runs on the same NVIDIA GPU); `Stopped`
    when one child's graphs alone exceed it. Where torch sees no CUDA device (a Mac), one child,
    the one process offline verify ran there."""
    fits = _groot_memory_children({**spec, "groot": spec["pi05"]}, memory)
    need = spec.get("groot_memory") or {}
    if spec["side"] == "reference" or not need.get("candidate_gpu"):
        return fits
    import torch

    on_gpu = 1
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_properties(0).total_memory
        on_gpu = int(gpu // max(1, need["candidate_gpu"]))
        if on_gpu < 1:
            raise Stopped(
                {
                    "error": (
                        "one candidate child is planned at up to "
                        f"{need['candidate_gpu'] / 1e9:.1f} GB of the GPU's memory for its graphs, "
                        f"an upper bound, and the GPU has {gpu / 1e9:.1f} GB: the plan does not "
                        "start a child it cannot bound"
                    )
                }
            )
    return on_gpu if fits is None else min(fits, on_gpu)


def seed_episode_noise(lerobot_eval, modeling):
    """π0.5's noise per episode (`seed_pi05_noise`), in place of SmolVLA's."""
    from lerobot.policies.pi05 import modeling_pi05

    return seed_pi05_noise(lerobot_eval, modeling_pi05)


def seed_pi05_noise(lerobot_eval, modeling_pi05):
    """Draw every episode's π0.5 noise per episode (`episode_noise`): LeRobot draws it in
    `PI05Pytorch.sample_noise` (lerobot 0.7.1 policies/pi05/modeling_pi05.py, called by
    sample_actions when it is given no noise), which is replaced; the candidate's sample_actions
    (`pi05_serve`) draws through the same method. Returns the draw count."""
    draw = episode_noise(lerobot_eval)

    def sample_noise(self, shape, device):
        return draw(shape, device)

    modeling_pi05.PI05Pytorch.sample_noise = sample_noise
    return draw.counted


def pi05_policy_key(cfg, args, kwargs):
    """What make_policy builds a policy from, as text: the policy config, the env's features
    and the rename map. Read before make_policy runs, which fills the config's features."""
    import dataclasses

    env_cfg = kwargs.get("env_cfg")
    return json.dumps(
        {
            "policy": dataclasses.asdict(cfg),
            "env_features": getattr(env_cfg, "features", None),
            "rename_map": kwargs.get("rename_map"),
            "args": args,
        },
        sort_keys=True,
        default=str,
    )


def pi05_policy_once(lerobot_eval):
    """lerobot_eval.make_policy builds the policy on its first call in this child and hands the
    same policy to every later suite's lerobot-eval run, which asks for the same one (the same
    key, `pi05_policy_key`; any other is refused).

    A child runs lerobot-eval once per suite it holds (`run_child`), and each run builds its own
    policy (lerobot 0.7.1 scripts/lerobot_eval.py eval_main, make_policy), the float32 policy
    again each time (v044's 4,143,404,816 parameters, `vla_pi05_verify.policy_parameters`,
    16.6 GB); here it is loaded once. Nothing of the policy is carried between episodes: rollout
    resets it first, and eval_main puts it in eval mode. Returns the count of builds and reuses."""
    make_policy = lerobot_eval.make_policy
    held = {"builds": 0, "reuses": 0}

    def make_policy_once(cfg, *args, **kwargs):
        key = pi05_policy_key(cfg, args, kwargs)
        if "policy" in held:
            if key != held["key"]:
                raise RuntimeError(
                    "a later suite's lerobot-eval asked for a policy other than the one this "
                    "child built; one policy is held per child"
                )
            held["reuses"] += 1
            return held["policy"]
        policy = make_policy(cfg, *args, **kwargs)
        held.update(policy=policy, key=key)
        held["builds"] += 1
        return policy

    lerobot_eval.make_policy = make_policy_once
    return held


def run_child(spec):
    """SmolVLA's child with the policy loaded as the export loaded it and n_action_steps of each
    chunk run (`pi05_eval_loader`), a prompt the tokenizer would cut refused, lerobot-eval
    told LeRobot's LIBERO horizon for π0.5 (`vla_pi05_verify.CLOSED_LOOP_ACTION_STEPS`), and
    one policy built for all the suites the child runs (`pi05_policy_once`), and the
    tokenizer the listing loaded, held to what it computes (`pi05_pin_tokenizer`)."""
    pi05_pin_tokenizer(spec["pi05_tokenizer"])
    pi05_eval_loader(spec["pi05_action_steps"])
    pi05_refuse_truncation_everywhere()
    from lerobot.scripts import lerobot_eval

    evaluate, make_policy = lerobot_eval.main, lerobot_eval.make_policy

    def main_with_horizon(*args, **kwargs):
        # run_child records sys.argv as the run's argv, so the horizon is recorded with it.
        sys.argv.append(f"--policy.n_action_steps={spec['pi05_action_steps']}")
        return evaluate(*args, **kwargs)

    lerobot_eval.main = main_with_horizon
    held = pi05_policy_once(lerobot_eval)
    try:
        report = _smolvla_run_child(spec)
    finally:
        lerobot_eval.main, lerobot_eval.make_policy = evaluate, make_policy
        held.pop("policy", None)
        held.pop("key", None)
    return {**report, "policy_builds": held["builds"], "policy_reuses": held["reuses"]}
'''
_MAIN_MARK = '\nif __name__ == "__main__":'
if _CLOSED_LOOP_SOURCE.count(_MAIN_MARK) != 1:
    raise ImportError("the closed-loop script no longer ends in one __main__ block")
_CLOSED_LOOP_BODY, _CLOSED_LOOP_MAIN = _CLOSED_LOOP_SOURCE.split(_MAIN_MARK)
PI05_CLOSED_LOOP_SCRIPT = (
    CANDIDATE_SOURCE
    + GROOT_CANDIDATE_SOURCE
    + PI05_CANDIDATE_SOURCE
    + _CLOSED_LOOP_BODY
    + _PI05_CLOSED_LOOP_HOOKS
    + _MAIN_MARK
    + _CLOSED_LOOP_MAIN
)

# What π0.5's reference cache key hashes (`reference_key_fields`): the closed-loop script with
# the candidate's serving code (`vla_pi05_verify._PI05_CANDIDATE`, the host glue, ONNX Runtime's
# GPU setup) left out, π0.5's reference side (`PI05_REFERENCE_SOURCE`) kept.
PI05_REFERENCE_KEY_SCRIPT = (
    CANDIDATE_SOURCE
    + GROOT_CANDIDATE_SOURCE
    + PI05_REFERENCE_SOURCE
    + _CLOSED_LOOP_BODY
    + _PI05_CLOSED_LOOP_HOOKS
    + _MAIN_MARK
    + _CLOSED_LOOP_MAIN
)


# ---------------------------------------------------------------------------
# Running a script
# ---------------------------------------------------------------------------


@dataclass
class ScriptRun:
    """One script's report, or why there is none. `refused` is a refusal the script named."""

    report: dict[str, Any] = field(default_factory=dict)
    failure: str | None = None
    refused: bool = False
    # The host's own timeout on the stage run fired: the outer cap, not the script's deadline.
    timed_out: bool = False
    # Docker did not start the script's container (`ContainerError`): the script never ran.
    container_failed: bool = False
    # The GPU adapters the runtime said on stderr it selected (`evaluate.adapters_of`).
    adapters: list[dict[str, str]] = field(default_factory=list)

    @property
    def refusal(self) -> dict[str, Any]:
        value = self.report.get("refusal")
        return value if isinstance(value, dict) else {}


def _tail(text: str | None, limit: int = 2000) -> str:
    return envs.masked_tail(text, limit)


def pi05_files(model: Path) -> dict[str, int]:
    """Each π0.5 LiteRT graph's file size in `model`, for the memory plans' scaling."""
    return {
        g: (model / f"{g}.tflite").stat().st_size
        for g in PI05_GRAPHS
        if (model / f"{g}.tflite").is_file()
    }


def pi05_adapter_problem(
    candidate: Mapping[str, Any],
    adapters: list[dict[str, str]],
    platform: str,
    finished: bool = True,
) -> str | None:
    """Why a π0.5 run on LiteRT's GPU accelerator is not a GPU run, or None: the "Selected
    adapter" line Dawn writes names a software adapter (llvmpipe, lavapipe, SwiftShader), which
    answers with success, or, for a run that `finished` on Linux, there is no such line at all
    (`evaluate.unnamed_adapter_refusal`). An unfinished run is left to its own failure: a refusal
    or a crash says more than a missing line. ONNX Runtime's providers write no adapter line, so
    an ONNX run is not checked here; its profile is (`onnx_runtime_problem`)."""
    served = _mapping(candidate.get("pi05"))
    if not (served.get("runtime", "litert") == "litert" and served.get("accelerator") == "gpu"):
        return None
    software = software_adapter(adapters)
    if software is not None:
        return software_adapter_refusal(software, platform).replace("LiteRT-LM", "the runtime")
    if not finished:
        return None
    return unnamed_adapter_refusal(adapters, platform)


def child_problem(
    report: Mapping[str, Any], candidate: Mapping[str, Any], platform: str
) -> str | None:
    """Why a π0.5 candidate side's children did not all run as asked, or None: their runtime
    records differ (each is checked, not only the first's), or one child's log names a
    software adapter or, on Linux, none (`pi05_adapter_problem`)."""
    runtimes = report.get("child_runtimes")
    if not isinstance(runtimes, Mapping) or not runtimes:
        return "the candidate side does not give each child's runtime record"
    if len({json.dumps(r, sort_keys=True) for r in runtimes.values()}) != 1:
        return f"the candidate's children ran on different runtimes: {dict(runtimes)!r}"
    lines = _mapping(report.get("adapter_lines"))
    for name in runtimes:
        said = lines.get(name)
        problem = pi05_adapter_problem(
            candidate, adapters_of("\n".join(said) if isinstance(said, list) else ""), platform
        )
        if problem is not None:
            return f"child {name}: {problem}"
    return None


def run_script(
    env: StageEnvLike,
    source: str,
    spec: dict[str, Any],
    work: Path,
    name: str,
    timeout: int,
) -> ScriptRun:
    """Write `source` and `spec` under `work`, run it in `env`, read its report back."""
    run = ScriptRun()
    script, spec_path, report = work / f"{name}.py", work / f"{name}.json", work / f"{name}.out"
    # By rename: in a folder a container writes, a link planted at either name is replaced,
    # never followed.
    containers.replace_text(script, source)
    containers.replace_text(spec_path, json.dumps({**spec, "report": str(report)}))
    # Gone before the run, so a report there afterwards is this run's (`ran_if_reported`).
    report.unlink(missing_ok=True)
    try:
        try:
            proc = env.run(["python", str(script), str(spec_path)], timeout=timeout)
        except containers.ContainerError as exc:
            proc = containers.ran_if_reported(exc, report)
    except subprocess.TimeoutExpired:
        run.failure = f"no result after {timeout} s (timeout)"
        run.timed_out = True
        return run
    except containers.ContainerError as exc:
        run.failure = f"the container did not start the script: {exc}"
        run.container_failed = True
        return run
    except OSError as exc:
        run.failure = f"the script could not be started: {type(exc).__name__}: {exc}"
        return run
    run.adapters = adapters_of(proc.stderr)
    if report.is_file():
        try:
            with containers.open_plain(report) as handle:
                loaded = json.loads(handle.read())
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            run.failure = f"the script's report could not be read: {exc}"
            return run
        if not isinstance(loaded, dict):
            run.failure = "the script's report is not a JSON object"
            return run
        run.report = loaded
    if proc.returncode != 0:
        said = run.report.get("error") or _tail(proc.stderr) or "no stderr"
        run.refused = proc.returncode == REFUSED_EXIT and "refusal" in run.report
        run.failure = f"the script exited {proc.returncode}: {said}"
    elif not report.is_file():
        run.failure = "the script wrote no report" + (
            f": {_tail(proc.stderr)}" if _tail(proc.stderr) else ""
        )
    return run


# ---------------------------------------------------------------------------
# Pure arithmetic: everything the verdict and the report rest on
# ---------------------------------------------------------------------------


def _numbers(value: Any, length: int, what: str) -> list[float]:
    if (
        not isinstance(value, list)
        or len(value) != length
        or not all(
            isinstance(x, int | float) and not isinstance(x, bool) and math.isfinite(x)
            for x in value
        )
    ):
        raise ValueError(f"{what} is not a list of {length} finite numbers")
    return [float(x) for x in value]


def _count(value: Any, what: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{what} is not a non-negative integer")
    return value


def episode_interval(values: Sequence[float]) -> dict[str, Any]:
    """Mean of per-episode values ± Z95·sd/√n, sd the sample standard deviation (n − 1).

    One episode has no spread to estimate, so it gets no interval rather than a zero-width one.
    """
    n = len(values)
    if n == 0:
        raise ValueError("no episodes to form an interval over")
    mean = sum(values) / n
    if n < 2:
        return {
            "mean": mean,
            "n_episodes": n,
            "ci95": None,
            "detail": "one episode: no spread between episodes to estimate an interval from",
        }
    sd = math.sqrt(sum((x - mean) ** 2 for x in values) / (n - 1))
    half = Z95 * sd / math.sqrt(n)
    return {"mean": mean, "n_episodes": n, "ci95": half, "low": mean - half, "high": mean + half}


@dataclass(frozen=True)
class _Sample:
    episode: int
    steps: int
    norm_sum: list[float]
    norm_max: list[float]
    raw_sum: list[float]
    raw_max: list[float]
    gt_steps: int
    reference_gt_sum: list[float]
    candidate_gt_sum: list[float]


def _sample(value: Any, dims: int, index: int) -> _Sample:
    if not isinstance(value, dict):
        raise ValueError(f"sample {index} is not an object")
    where = f"sample {index}"
    steps = _count(value.get("steps"), f"{where}.steps")
    if steps == 0:
        raise ValueError(f"{where}.steps is 0")
    return _Sample(
        episode=_count(value.get("episode"), f"{where}.episode"),
        steps=steps,
        norm_sum=_numbers(value.get("norm_sum"), dims, f"{where}.norm_sum"),
        norm_max=_numbers(value.get("norm_max"), dims, f"{where}.norm_max"),
        raw_sum=_numbers(value.get("raw_sum"), dims, f"{where}.raw_sum"),
        raw_max=_numbers(value.get("raw_max"), dims, f"{where}.raw_max"),
        gt_steps=_count(value.get("gt_steps"), f"{where}.gt_steps"),
        reference_gt_sum=_numbers(value.get("reference_gt_sum"), dims, f"{where}.reference_gt_sum"),
        candidate_gt_sum=_numbers(value.get("candidate_gt_sum"), dims, f"{where}.candidate_gt_sum"),
    )


def _episode_means(
    samples: Sequence[_Sample], total: str, steps: str, dims: int
) -> dict[int, float]:
    """Per episode: the summed |Δ| over its samples and dimensions over its step count × dims."""
    sums: dict[int, float] = {}
    counts: dict[int, int] = {}
    for s in samples:
        sums[s.episode] = sums.get(s.episode, 0.0) + sum(getattr(s, total))
        counts[s.episode] = counts.get(s.episode, 0) + getattr(s, steps)
    return {e: sums[e] / (counts[e] * dims) for e in sorted(sums) if counts[e] > 0}


def offline_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    """The offline block from the script's per-sample numbers. `ValueError` on a malformed report.

    Mean |Δ| per dimension is the sum over every sample's chunk steps over the step count; max is
    the largest over every step. Error against the recorded actions counts only the steps the
    dataset did not pad (`action_is_pad`). The interval is over episodes (`episode_interval`).
    """
    dims = _count(report.get("action_dim"), "action_dim")
    if dims == 0:
        raise ValueError("action_dim is 0")
    raw = report.get("samples")
    if not isinstance(raw, list) or not raw:
        raise ValueError("the report holds no samples")
    samples = [_sample(v, dims, i) for i, v in enumerate(raw)]
    names = report.get("action_names")
    if not (
        isinstance(names, list) and len(names) == dims and all(isinstance(n, str) for n in names)
    ):
        names = [str(d) for d in range(dims)]
    steps = sum(s.steps for s in samples)
    gt_steps = sum(s.gt_steps for s in samples)

    def column(attr: str, d: int) -> float:
        return sum(getattr(s, attr)[d] for s in samples)

    def peak(attr: str, d: int) -> float:
        return max(getattr(s, attr)[d] for s in samples)

    per_dim = []
    for d, name in enumerate(names):
        entry: dict[str, Any] = {
            "dim": d,
            "name": name,
            "normalized": {
                "mean_abs": column("norm_sum", d) / steps,
                "max_abs": peak("norm_max", d),
            },
            "raw": {"mean_abs": column("raw_sum", d) / steps, "max_abs": peak("raw_max", d)},
        }
        if gt_steps:
            entry["ground_truth_mae_raw"] = {
                "reference": column("reference_gt_sum", d) / gt_steps,
                "candidate": column("candidate_gt_sum", d) / gt_steps,
            }
        per_dim.append(entry)

    def overall(total: str, maxes: str) -> dict[str, Any]:
        means = _episode_means(samples, total, "steps", dims)
        return {
            "mean_abs": sum(sum(getattr(s, total)) for s in samples) / (steps * dims),
            "max_abs": max(max(getattr(s, maxes)) for s in samples),
            "per_episode": episode_interval(list(means.values())),
        }

    block: dict[str, Any] = {
        "samples": len(samples),
        "episodes": len({s.episode for s in samples}),
        "chunk_steps": steps,
        "normalized": overall("norm_sum", "norm_max"),
        "raw": overall("raw_sum", "raw_max"),
        "per_dim": per_dim,
    }
    if gt_steps:
        block["ground_truth_mae_raw"] = {
            side: {
                "mean_abs": sum(sum(getattr(s, attr)) for s in samples) / (gt_steps * dims),
                "per_episode": episode_interval(
                    list(_episode_means(samples, attr, "gt_steps", dims).values())
                ),
            }
            for side, attr in (("reference", "reference_gt_sum"), ("candidate", "candidate_gt_sum"))
        }
    return block


def served_problem(report: Mapping[str, Any]) -> str | None:
    """Whether ONNX Runtime served the candidate on every sample the script drew, or why not."""
    try:
        rows = _count(report.get("rows"), "rows")
        calls = _count(report.get("onnx_calls"), "onnx_calls")
        skipped = _count(report.get("skipped"), "skipped")
    except ValueError as exc:
        return f"the offline report does not count its samples: {exc}"
    samples = report.get("samples")
    measured = len(samples) if isinstance(samples, list) else -1
    if calls != rows:
        return (
            f"ONNX Runtime served {calls} of {rows} samples: the candidate side was not the export "
            "on every sample"
        )
    if measured + skipped != rows:
        return f"{measured} measured and {skipped} skipped samples, of {rows} drawn"
    return None


EpisodeKey = tuple[str, int, int, int]


def _episodes(report: Mapping[str, Any], side: str) -> dict[EpisodeKey, bool]:
    raw = report.get("episodes")
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"the {side} side reports no episodes")
    out: dict[EpisodeKey, bool] = {}
    for i, e in enumerate(raw):
        if not isinstance(e, dict):
            raise ValueError(f"{side} episode {i} is not an object")
        suite, success = e.get("suite"), e.get("success")
        if not isinstance(suite, str) or not isinstance(success, bool):
            raise ValueError(f"{side} episode {i} has no suite name or no boolean success")
        key = (
            suite,
            _count(e.get("task_id"), f"{side} episode {i}.task_id"),
            _count(e.get("episode_index"), f"{side} episode {i}.episode_index"),
            _count(e.get("seed"), f"{side} episode {i}.seed"),
        )
        if key in out:
            raise ValueError(f"the {side} side reports episode {key} twice")
        out[key] = success
    return out


def pair_episodes(
    reference: Mapping[str, Any], candidate: Mapping[str, Any]
) -> tuple[list[EpisodeKey], list[bool], list[bool]]:
    """Both sides' successes in one key order. `ValueError` unless both ran the same start states.

    The key is (suite, task id, episode index, seed): two episodes with the same key started
    from the same LIBERO initial state and seed, which is what makes them a pair. The seed is
    derived from the protocol (`SEED_SOURCE`), not read from LeRobot.
    """
    ref, cand = _episodes(reference, "reference"), _episodes(candidate, "candidate")
    if ref.keys() != cand.keys():
        only_ref = sorted(ref.keys() - cand.keys())
        only_cand = sorted(cand.keys() - ref.keys())
        raise ValueError(
            f"the two sides did not run the same episodes: {len(only_ref)} only in the reference "
            f"(first {only_ref[:3]}), {len(only_cand)} only in the candidate "
            f"(first {only_cand[:3]})"
        )
    keys = sorted(ref)
    return keys, [ref[k] for k in keys], [cand[k] for k in keys]


@dataclass(frozen=True)
class LiberoTasks:
    """The listing run's answer: every task of every suite, its language and its token count."""

    tasks: Mapping[str, tuple[tuple[int, str, int], ...]]
    width: int
    max_length: int
    # Each suite's episode step limit, as LeRobot's LIBERO env applies it.
    step_limits: Mapping[str, int] = field(default_factory=dict)

    @property
    def languages(self) -> set[str]:
        return {language for rows in self.tasks.values() for _, language, _ in rows}

    def expected_episodes(
        self, seed: int, episodes_per_task: int = EPISODES_PER_TASK
    ) -> set[EpisodeKey]:
        """Every key the protocol runs: each task, `episodes_per_task` episodes from `seed`."""
        return {
            (suite, task_id, i, seed + i)
            for suite, rows in self.tasks.items()
            for task_id, _, _ in rows
            for i in range(episodes_per_task)
        }

    def first(self, count: int) -> LiberoTasks:
        """These tasks with only the first `count` of each suite (task ids 0..count-1)."""
        return LiberoTasks(
            tasks={s: tuple(r for r in rows if r[0] < count) for s, rows in self.tasks.items()},
            width=self.width,
            max_length=self.max_length,
            step_limits=dict(self.step_limits),
        )

    def only(self, suites: Sequence[str]) -> LiberoTasks:
        """These tasks restricted to `suites`."""
        return LiberoTasks(
            tasks={s: self.tasks[s] for s in suites},
            width=self.width,
            max_length=self.max_length,
            step_limits={s: self.step_limits[s] for s in suites if s in self.step_limits},
        )

    def too_long(self) -> dict[str, int]:
        """Task languages whose tokens exceed the export width or the preprocessor's max_length."""
        limit = min(self.width, self.max_length)
        return {
            language: tokens
            for rows in self.tasks.values()
            for _, language, tokens in rows
            if tokens > limit
        }


def libero_tasks(report: Mapping[str, Any]) -> LiberoTasks:
    """Read the listing run's report. `ValueError` on anything but the whole protocol.

    Exactly `LIBERO_SUITES`, each with exactly `TASKS_PER_SUITE` tasks numbered 0.., so that the
    episodes derived from it are `PROTOCOL_EPISODES`: a shortened listing would otherwise derive a
    shortened protocol and accept rollouts of it.
    """
    suites = report.get("suites")
    if not isinstance(suites, dict) or tuple(suites) != LIBERO_SUITES:
        shown = list(suites) if isinstance(suites, dict) else suites
        raise ValueError(f"the listing reports suites {shown}, not {list(LIBERO_SUITES)}")
    tasks: dict[str, tuple[tuple[int, str, int], ...]] = {}
    for suite, rows in suites.items():
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"the listing reports no tasks for {suite}")
        parsed = []
        for i, row in enumerate(rows):
            if not isinstance(row, dict) or not isinstance(row.get("language"), str):
                raise ValueError(f"{suite} task {i} has no language")
            parsed.append(
                (
                    _count(row.get("task_id"), f"{suite} task {i}.task_id"),
                    row["language"],
                    _count(row.get("tokens"), f"{suite} task {i}.tokens"),
                )
            )
        if sorted(t for t, _, _ in parsed) != list(range(TASKS_PER_SUITE)):
            raise ValueError(
                f"the listing reports {suite}'s task ids {sorted(t for t, _, _ in parsed)}, not "
                f"0..{TASKS_PER_SUITE - 1}"
            )
        tasks[suite] = tuple(parsed)
    width = _count(report.get("width"), "width")
    max_length = _count(report.get("max_length"), "max_length")
    if width == 0 or max_length == 0:
        raise ValueError("the listing reports a zero width or max_length")
    limits = report.get("step_limits")
    if not isinstance(limits, dict) or set(limits) != set(LIBERO_SUITES):
        raise ValueError(f"the listing reports step limits {limits!r}, not one per suite")
    step_limits = {suite: _count(limits[suite], f"{suite}'s step limit") for suite in LIBERO_SUITES}
    if 0 in step_limits.values():
        raise ValueError(f"the listing reports a zero step limit: {step_limits}")
    return LiberoTasks(tasks=tasks, width=width, max_length=max_length, step_limits=step_limits)


def covered_suites(split_tasks: Iterable[str], listed: LiberoTasks) -> list[str]:
    """The LIBERO suites the split's dataset covers: each suite, in `LIBERO_SUITES` order, one of
    whose task languages is one of the split's tasks. lerobot/libero holds all four suites' tasks;
    a LIBERO-Spatial dataset, libero_spatial alone."""
    wanted = set(split_tasks)
    return [
        suite
        for suite in LIBERO_SUITES
        if any(language in wanted for _, language, _ in listed.tasks.get(suite, ()))
    ]


def protocol_problem(
    report: Mapping[str, Any],
    side: str,
    expected: set[EpisodeKey],
    per_suite: int = FULL_PROTOCOL.per_suite,
) -> str | None:
    """Whether one side ran exactly the protocol's episodes, or what it ran instead. The protocol
    is `per_suite` episodes of each suite it runs (`covered_suites`): `EPISODES_PER_TASK` of each
    of `TASKS_PER_SUITE` tasks, all four suites making `PROTOCOL_EPISODES`, or the smoke
    protocol's one of task 0."""
    suites = {key[0] for key in expected}
    whole = len(suites) * per_suite
    if not suites <= set(LIBERO_SUITES) or len(expected) != whole:
        return f"the protocol derived {len(expected)} episodes, not {whole}"
    try:
        ran = set(_episodes(report, side))
    except ValueError as exc:
        return str(exc)
    if ran == expected:  # and so PROTOCOL_EPISODES, checked of `expected` above
        return None
    missing, extra = sorted(expected - ran), sorted(ran - expected)
    return (
        f"the {side} side ran {len(ran)} episodes, the protocol {len(expected)}: "
        f"{len(missing)} missing (first {missing[:3]}), {len(extra)} not in it (first {extra[:3]})"
    )


# ---------------------------------------------------------------------------
# Closed-loop progress: one JSON line per episode, and one for building the envs
# ---------------------------------------------------------------------------


def _number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _optional_count(value: Any, what: str) -> int | None:
    return None if value is None else _count(value, what)


def progress_line(text: str) -> dict[str, Any]:
    """One line of a rollouts progress file, checked. `ValueError` naming what is wrong.

    {"side", "event": "side_start", "device", "cuda_available", "torch_cuda_build", "gpu_name",
    "render", "threads_per_child", "children", "gl_vendor", "gl_renderer", "gl_unread"},
    {"side", "event": "make_env", "suites": [...], "seconds"} or {"side", "event": "episode",
    "suite", "task_id", "episode_index", "success", "steps", "seconds", "max_steps",
    "max_steps_unread"}; `CLOSED_LOOP_SCRIPT`'s `side_start` and `watch_episodes` write them.
    """
    try:
        record = json.loads(text)
    except ValueError as exc:
        raise ValueError(f"not JSON: {exc}") from exc
    if not isinstance(record, dict) or not isinstance(record.get("side"), str):
        raise ValueError("not an object with a side")
    event = record.get("event")
    if event == "side_start":
        if record.get("device") not in ("cpu", "cuda"):
            raise ValueError(f"device is {record.get('device')!r}")
        if not isinstance(record.get("cuda_available"), bool):
            raise ValueError(f"cuda_available is {record.get('cuda_available')!r}")
        for key in ("gl_vendor", "gl_renderer", "gl_unread", "gpu_name", "torch_cuda_build"):
            if record.get(key) is not None and not isinstance(record[key], str):
                raise ValueError(f"{key} is {record[key]!r}")
        if record.get("gl_renderer") is None and not isinstance(record.get("gl_unread"), str):
            raise ValueError("gl_renderer is null and gl_unread does not say why")
        return record
    if not _number(record.get("seconds")) or record["seconds"] < 0:
        raise ValueError(f"seconds is {record.get('seconds')!r}")
    if event == "make_env":
        suites = record.get("suites")
        if not isinstance(suites, list) or not all(isinstance(s, str) for s in suites):
            raise ValueError("make_env without a list of suites")
        return record
    if event not in ("episode", "heartbeat"):
        raise ValueError(f"event is {event!r}")
    if record.get("suite") is not None and not isinstance(record["suite"], str):
        raise ValueError(f"suite is {record['suite']!r}")
    if event == "heartbeat":
        _optional_count(record.get("task_id"), "task_id")
        _optional_count(record.get("episode_index"), "episode_index")
        _count(record.get("steps"), "steps")
        _optional_count(record.get("max_steps"), "max_steps")
        return record
    _optional_count(record.get("task_id"), "task_id")
    _optional_count(record.get("episode_index"), "episode_index")
    if not isinstance(record.get("success"), bool):
        raise ValueError(f"success is {record.get('success')!r}")
    _count(record.get("steps"), "steps")
    limit = _optional_count(record.get("max_steps"), "max_steps")
    unread = record.get("max_steps_unread")
    if limit is None and not isinstance(unread, str):
        raise ValueError("max_steps is null and max_steps_unread does not say why")
    return record


@dataclass
class ProgressFile:
    """A progress file read whole: its records, and its lines that did not parse."""

    records: list[dict[str, Any]] = field(default_factory=list)
    malformed: list[str] = field(default_factory=list)
    unread: str | None = None


def read_progress(path: Path) -> ProgressFile:
    """Every line of `path`; a line that does not parse is kept as a problem, never raised."""
    read = ProgressFile()
    try:
        with containers.open_plain(path) as handle:
            text = handle.read()
    except FileNotFoundError:
        read.unread = "the side wrote no progress file"
        return read
    except OSError as exc:
        logger.exception("could not read the progress file %s", path)
        read.unread = f"the progress file could not be read: {exc}"
        return read
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            read.records.append(progress_line(line))
        except ValueError as exc:
            read.malformed.append(f"line {number}: {exc}")
    return read


def _spread(seconds: Sequence[float]) -> dict[str, float] | None:
    if not seconds:
        return None
    return {
        "mean": sum(seconds) / len(seconds),
        "median": statistics.median(seconds),
        "max": max(seconds),
    }


def _hit_max(episodes: Sequence[Mapping[str, Any]]) -> float | None:
    """Of the episodes whose limit was read, the share that ran to it."""
    known = [e for e in episodes if e.get("max_steps") is not None]
    if not known:
        return None
    return sum(1 for e in known if e["steps"] >= e["max_steps"]) / len(known)


def side_timings(read: ProgressFile) -> dict[str, Any]:
    """How long one side spent where, from its progress file."""
    episodes = [r for r in read.records if r["event"] == "episode"]
    builds = [r["seconds"] for r in read.records if r["event"] == "make_env"]
    seconds = [float(e["seconds"]) for e in episodes]
    per_suite: dict[str, Any] = {}
    for suite in sorted({str(e.get("suite")) for e in episodes}):
        mine = [e for e in episodes if str(e.get("suite")) == suite]
        times = [float(e["seconds"]) for e in mine]
        per_suite[suite] = {
            "episodes": len(mine),
            "successes": sum(1 for e in mine if e["success"]),
            "seconds_per_episode": _spread(times),
            "total_seconds": sum(times),
            "hit_max_steps": _hit_max(mine),
        }
    make_env = sum(builds) if builds else None
    return {
        "make_env_seconds": make_env,
        "episodes": len(episodes),
        "seconds_per_episode": _spread(seconds),
        "total_seconds": sum(seconds) + (make_env or 0.0),
        "hit_max_steps": _hit_max(episodes),
        "max_steps_unread": sorted(
            {e["max_steps_unread"] for e in episodes if e.get("max_steps") is None}
        ),
        "per_suite": per_suite,
        "malformed_lines": len(read.malformed),
        "first_malformed": read.malformed[0] if read.malformed else None,
        "progress_unread": read.unread,
    }


def side_start_of(read: ProgressFile) -> dict[str, Any] | None:
    """The side's `side_start` line, the first it writes, or None when it wrote none."""
    return next((r for r in read.records if r["event"] == "side_start"), None)


DEVICE_FIELDS = (
    "device",
    "cuda_available",
    "torch_cuda_build",
    "gpu_name",
    "threads_per_child",
    "children",
    "memory_bytes",
)
RENDERER_FIELDS = ("gl_vendor", "gl_renderer", "gl_unread", "render")


def _picked(record: Mapping[str, Any] | None, keys: Sequence[str]) -> dict[str, Any] | None:
    return None if record is None else {key: record.get(key) for key in keys}


# Mesa's software rasterizers, by the GL_RENDERER string they report.
SOFTWARE_RENDERERS = ("llvmpipe", "softpipe", "swrast")
SOFTWARE_RENDERING = (
    "both sides rendered the simulator's cameras with {renderer}, a software rasterizer on the "
    "CPU, and the same way; rendering competes with the policies for the CPU"
)
PARALLEL_SUITES = (
    "the reference side ran the suites' tasks spread across {ref_children} process(es) of "
    "{ref_threads} thread(s), the candidate side across {cand_children} of {cand_threads}; each "
    "episode draws its flow-matching noise from a generator seeded by its suite, task and seed, "
    "so how the tasks were packed does not change it, while torch's other draws are each "
    "process's own"
)


def software_renderer(name: str | None) -> bool:
    return name is not None and any(s in name.lower() for s in SOFTWARE_RENDERERS)


def pi05_listed_tokenizer_problem(
    tokenizer: Mapping[str, Any], config_model: Any, interface: Mapping[str, Any]
) -> str | None:
    """Why the closed loop cannot take the tokenizer the listing loaded (`pi05_pin_tokenizer`),
    or None: the listing must say where it came from (the Hub id the policy's config names, at a
    commit, or the policy's own folder) and what it computes, and that must be what the export
    was converted with (convert.json's `tokenizer_fingerprint`)."""
    fingerprint = tokenizer.get("fingerprint")
    named = config_model.split("@")[0] if isinstance(config_model, str) else None
    source = tokenizer.get("source")
    known = source == "folder" or (
        source == "hub"
        and tokenizer.get("model") == named
        and isinstance(tokenizer.get("revision"), str)
        and bool(tokenizer["revision"])
    )
    measured = isinstance(fingerprint, str) and TOKENIZER_FINGERPRINT.fullmatch(fingerprint)
    if not (known and measured):
        return (
            "listing LIBERO's tasks: the listing did not say where π0.5's tokenizer came from "
            f"and what it computes ({dict(tokenizer)!r})"
        )
    exported = interface.get("tokenizer_fingerprint")
    if exported != fingerprint:
        return (
            f"listing LIBERO's tasks: the policy's tokenizer computes otherwise (fingerprint "
            f"{fingerprint}) than the one the export was converted with ({exported}): its graphs "
            "were not checked on these ids"
        )
    return None


def reference_device_for(backend: str) -> str:
    """Where the closed loop's float reference runs its torch policy: on the candidate's device
    class. A candidate on the GPU (`--backend gpu`) is compared with a reference on CUDA; one on
    the CPU or an NPU with a reference on the CPU. On SmolVLA the same LiteRT CPU candidates
    were 0.0325 and 0.0475 below a reference on CUDA, a cost that resolved, and 0.0025 and 0.0175
    below one on the CPU, which did not (MEASUREMENTS.md, *A robot policy: SmolVLA in LIBERO*)."""
    return "cuda" if backend == "gpu" else "cpu"


def other_device(device: str) -> str:
    return "cpu" if device == "cuda" else "cuda"


# One GR00T candidate process's peak, measured: offline verify of the fp32 folder (the policy in
# float32 on the CPU, 12.6 GB weights file, and the four graphs, 10.7 GB) peaked at 41.6 GB
# resident on a Mac mini (2026-12-11, /usr/bin/time -l), which the policy at 1.3x its weights plus
# 2.4x the graphs covers. A closed-loop candidate child holds the same.
GROOT_POLICY_FACTOR = 1.3
GROOT_GRAPH_FACTOR = 2.4


def groot_memory(policy: Path, folder: Path) -> dict[str, int]:
    """What one GR00T closed-loop child needs (`memory_children`): the float32 policy at
    `GROOT_POLICY_FACTOR` times its weights file, on the GPU for the reference and in RAM for
    both sides, and for the candidate its graphs at `GROOT_GRAPH_FACTOR` times their files: the
    LiteRT `.tflite` files, or an ONNX folder's graphs and their `.onnx.data` weights (the factor
    was measured on LiteRT; ONNX Runtime's own peak is not measured)."""
    weights = (policy / POLICY_WEIGHTS).stat().st_size
    graphs = sum(
        p.stat().st_size
        for pattern in ("*.tflite", "*.onnx", "*.onnx.data")
        for p in folder.glob(pattern)
    )
    held = int(weights * GROOT_POLICY_FACTOR)
    return {"gpu": held, "ram": held + int(graphs * GROOT_GRAPH_FACTOR)}


def device_problem(expected: Mapping[str, str], report: Mapping[str, Any], side: str) -> str | None:
    """Why a side's device cannot be measured as it ran, or None: its policy ran, as the
    children read it off the policy LeRobot built (`observe_policy_device`), on another device
    than the one its candidate's device class gives it (`expected`, from `reference_device_for`),
    or the children could not say one device. A reused reference's report is read the same way.
    A GR00T candidate's torch half runs no model arithmetic (its four graphs do, in LiteRT), so
    it is expected on the CPU."""
    ran = report.get("device")
    if ran is None:
        return (
            f"the {side} side's policy did not run on one device it could read: "
            f"{report.get('child_devices')!r}"
        )
    if ran != expected.get(side):
        return (
            f"the {side} policy ran on {ran!r} (read off its parameters and actions), and it is "
            f"to run on {expected.get(side)!r}: the reference runs on the candidate's device "
            f"class (expected {dict(expected)})"
        )
    return None


def deadline_reason(stop: Mapping[str, Any]) -> str:
    """The manifest's reason for a side the script stopped at its deadline."""

    def hours(key: str) -> float | None:
        value = stop.get(key)
        return value / 3600.0 if isinstance(value, int | float) and _number(value) else None

    projected, deadline, elapsed = hours("projected_s"), hours("deadline_s"), hours("elapsed_s")
    projection_text = (
        f"every episode run to its step limit projected {projected:.1f} h at worst, and the "
        f"deadline is {deadline:.1f} h ({stop.get('factor')}x that, plus the startup allowance)"
        if projected is not None and deadline is not None
        else "no projection yet"
    )
    done = _mapping(stop.get("episodes_done"))
    total = sum(v for v in done.values() if isinstance(v, int))
    when = f"{elapsed:.1f} h" if elapsed is not None else "an unknown time"
    return (
        f"stopped at {when}: {projection_text}; {total} of "
        f"{stop.get('episodes_expected')} done ({stop.get('why')})"
    )


def progress_so_far(timings: Mapping[str, Any]) -> str:
    """What a stopped side had done, for the reason a manifest gives."""
    if timings.get("progress_unread"):
        return str(timings["progress_unread"])
    suites = _mapping(timings.get("per_suite"))
    shown = ", ".join(f"{s} {_mapping(v).get('episodes')}" for s, v in suites.items()) or "none"
    return f"its progress file shows {timings.get('episodes')} episode(s) done ({shown})"


def describe_episode(record: Mapping[str, Any], done: int) -> str:
    """The line a person reads while a side runs."""
    if record["event"] == "side_start":
        gpu = f" ({record['gpu_name']})" if record.get("gpu_name") else ""
        renderer = record.get("gl_renderer") or f"an unread renderer ({record.get('gl_unread')})"
        return (
            f"{record['side']} runs its policy on {record['device']}{gpu}, renders with "
            f"{renderer}, {record.get('children')} suite process(es) × "
            f"{record.get('threads_per_child')} thread(s)"
        )
    if record["event"] == "heartbeat":
        limit = record.get("max_steps")
        return (
            f"{record['side']} {record.get('suite')} task {record.get('task_id')} ep "
            f"{record.get('episode_index')}: {record['steps']}"
            f"{'' if limit is None else f'/{limit}'} steps, {record['seconds']:.1f} s"
        )
    if record["event"] == "make_env":
        return (
            f"{record['side']} built the envs for {', '.join(record['suites'])} in "
            f"{record['seconds']:.1f} s"
        )
    limit = record.get("max_steps")
    steps = f"{record['steps']}/{limit}" if limit is not None else f"{record['steps']}"
    return (
        f"{record['side']} {record.get('suite')} task {record.get('task_id')} ep "
        f"{record.get('episode_index')}: {'success' if record['success'] else 'failure'}, "
        f"{steps} steps, {record['seconds']:.1f} s ({done} episode(s) done)"
    )


class EpisodeWatcher:
    """Tails one side's progress file from a thread and emits a `progress` event per line.

    `progress.ProgressWatcher`'s pattern for these records, which it does not parse (it reads
    training epochs and steps): a context manager around the blocking `StageEnv.run`, the file
    read once more when the block ends, a line that does not parse counted and skipped (the first
    one logged), and `progress_end` after the last record. Progress is commentary: anything a
    subscriber raises ends progress for this watcher and never the run.
    """

    def __init__(self, path: Path, events: EventStream, poll_s: float = POLL_S) -> None:
        self._path = path
        self._events = events
        self._poll_s = poll_s
        self._offset = 0
        self._pending = ""
        self._failed = False
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="litetune-vla-progress", daemon=True)
        self.episodes = 0
        self.records = 0
        self.malformed = 0

    def __enter__(self) -> EpisodeWatcher:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()
        self._guarded(self.read_new)
        if self.records:
            self._guarded(self._events.progress_end)

    def _guarded(self, step: Callable[[], None]) -> None:
        if self._failed:
            return
        try:
            step()
        except Exception:  # noqa: BLE001 - progress is commentary; it must never end the run
            self._failed = True
            logger.exception("closed-loop progress stopped; the run continues without it")

    def _run(self) -> None:
        while not self._stop.wait(self._poll_s) and not self._failed:
            self._guarded(self.read_new)

    def read_new(self) -> None:
        """Emit every complete line appended since the last read."""
        with self._lock:
            try:
                with containers.open_plain(self._path) as handle:
                    handle.seek(self._offset)
                    chunk = handle.read()
                    self._offset = handle.tell()
            except FileNotFoundError:
                return
            *lines, self._pending = (self._pending + chunk).split("\n")
            for line in lines:
                if not line.strip():
                    continue
                try:
                    record = progress_line(line)
                except ValueError as exc:
                    self.malformed += 1
                    if self.malformed == 1:
                        logger.warning("skipping a progress line that does not parse: %s", exc)
                    continue
                self.records += 1
                self.episodes += record["event"] == "episode"
                self._events.progress(
                    describe_episode(record, self.episodes), **record, label=record["side"]
                )


def floor_reason(reference: Proportion) -> str | None:
    """`verify._attribute`'s rule for a float twin at NEAR_ZERO, read on task success."""
    if reference.value <= NEAR_ZERO:
        return FLOORED.format(value=reference.value)
    return None


def gate(cost: Difference, threshold: float | None) -> tuple[Status, Check | None, dict[str, Any]]:
    """`verify._gate`'s reading of the success drop: the interval against the threshold.

    Failed when the whole interval lies above the threshold, passed when it lies at or under it,
    inconclusive when it straddles. No threshold: passed with the gate recorded as unchecked, as
    `verify._gate` does for a measured cost. Returns the status, the check (None without a
    threshold) and the manifest's gate entry.

    With no discordant episode the interval is not zero-wide, so 400 agreeing episodes do not
    pass `--max-conversion-cost 0` as if they proved no cost at all: `metrics.paired_difference`
    gives an interval that reaches z²/(n + z²) with no discordant pair, which the LLM,
    decision and embedding paths share.
    """
    if threshold is None:
        return (
            Status.PASSED,
            None,
            {"name": "conversion_cost", "outcome": Outcome.UNCHECKED.value, "detail": NO_THRESHOLD},
        )
    low, high = cost.lower, cost.upper
    observed: dict[str, Any] = {
        "threshold": threshold,
        "value": cost.value,
        "ci95": cost.ci95,
        "low": low,
        "high": high,
    }
    if cost.ci95_rule is not None:
        observed["ci95_rule"] = cost.ci95_rule
    shown = f"success drop {cost.value:+.4f} (95 % interval {low:+.4f}..{high:+.4f})"
    if low > threshold:
        status, check = (
            Status.FAILED_GATE,
            Check.failed(
                GATE_CHECK, f"{shown} is entirely above {threshold:.4f}", observed=observed
            ),
        )
    elif high <= threshold:
        status, check = (
            Status.PASSED,
            Check.passed(GATE_CHECK, f"{shown} is within {threshold:.4f}", observed=observed),
        )
    else:
        status, check = (
            Status.INCONCLUSIVE,
            Check.unchecked(
                GATE_CHECK,
                f"the interval {low:+.4f}..{high:+.4f} straddles the threshold {threshold:.4f}; "
                "these episodes cannot resolve the gate"
                f"{rows_short_of(threshold, cost.n_a, 'episodes')}",
                observed=observed,
            ),
        )
    entry = {"name": "conversion_cost", "outcome": check.outcome.value, "detail": check.detail}
    return status, check, entry | observed


def is_libero(split: VlaSplit) -> tuple[str | None, str]:
    """How the split's dataset reads as LIBERO, and why.

    "repo" for a LIBERO Hub id; "features" when its shapes and cameras are LIBERO's, which then
    still needs its tasks to be LIBERO's (checked against the listing run); None otherwise.
    """
    if split.repo_id in LIBERO_REPOS:
        return "repo", f"repo id {split.repo_id}"
    features = split.dataset.get("features")
    features = features if isinstance(features, dict) else {}

    def shape(name: str) -> Any:
        feature = features.get(name)
        return feature.get("shape") if isinstance(feature, dict) else None

    state, action = shape("observation.state"), shape("action")
    cameras = [c for c in LIBERO_CAMERAS if c in features]
    named = next(
        (pair for pair in LIBERO_DATASET_CAMERAS if all(c in features for c in pair)), None
    )
    if state == [LIBERO_STATE_DIM] and action == [LIBERO_ACTION_DIM] and named is not None:
        return "features", (
            f"features: state {LIBERO_STATE_DIM}, action {LIBERO_ACTION_DIM}, cameras "
            + ", ".join(named)
        )
    return None, (
        f"repo id {split.repo_id or 'none (a local dataset)'}, state shape {state}, action shape "
        f"{action}, cameras {cameras or 'none of ' + ', '.join(LIBERO_CAMERAS)}"
    )


def declared_camera_shapes(config: Any, skip: Sequence[str] = ()) -> list[Any] | None:
    """The cameras the policy's config.json declares (`input_features` of type VISUAL), each as
    (channels, height, width) whichever order it is listed in: SmolVLA lists channels first
    (`lerobot/smolvla_libero`: [3, 256, 256]), a GR00T checkpoint height x width x channels
    ([256, 256, 3]). `skip` names cameras no environment renders (a π0.5 policy's empty
    cameras, which LeRobot fills itself). None when the config declares no camera."""
    if not isinstance(config, Mapping):
        return None
    features = config.get("input_features")
    if not isinstance(features, Mapping):
        return None
    shapes: list[Any] = []
    for key, feature in features.items():
        if key in skip or not isinstance(feature, Mapping) or feature.get("type") != "VISUAL":
            continue
        shape = feature.get("shape")
        if (
            isinstance(shape, list)
            and len(shape) == 3
            and shape[-1] in (1, 3)
            and shape[0] not in (1, 3)
        ):
            shape = [shape[2], shape[0], shape[1]]
        shapes.append(shape)
    return shapes or None


def observation_hw(camera_shapes: Any) -> list[int] | None:
    """The (height, width) every camera takes, from channels-first `camera_shapes`; None when
    they are missing or not all one size."""
    if not isinstance(camera_shapes, list) or not camera_shapes:
        return None
    sizes = set()
    for shape in camera_shapes:
        if not (
            isinstance(shape, list)
            and len(shape) == 3
            and all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in shape)
        ):
            return None
        sizes.add((shape[1], shape[2]))
    if len(sizes) != 1:
        return None
    (size,) = sizes
    return list(size)


# Which LIBERO camera each policy camera key that names one is fed: LIBERO's own (`image`, the
# agent view, and `image2`, the wrist: lerobot 0.7.0 `sim/integrations/libero.py:194-195` names
# agentview_image image and the wrist camera image2), the IPEC-COMMUNITY conversions' (`image`,
# `wrist_image`, `LIBERO_DATASET_CAMERAS`), and SmolVLA's slots as lerobot/smolvla_libero was
# trained into them (its train_config.json `rename_map`: `image` -> `camera1`, `image2` ->
# `camera2`).
_LIBERO_CAMERA_FOR: Final = {
    "observation.images.image": LIBERO_CAMERAS[0],
    "observation.images.image2": LIBERO_CAMERAS[1],
    "observation.images.wrist_image": LIBERO_CAMERAS[1],
    "observation.images.camera1": LIBERO_CAMERAS[0],
    "observation.images.camera2": LIBERO_CAMERAS[1],
}


class CameraNamesError(ValueError):
    """The policy's camera keys do not say which is LIBERO's agent view and which its wrist."""


def camera_rename_map(camera_keys: Any) -> dict[str, str]:
    """LIBERO's camera observations onto the policy's camera keys, for lerobot-eval's --rename_map.

    By name, never by position (`_LIBERO_CAMERA_FOR`): a policy trained on the IPEC-COMMUNITY
    LIBERO data lists `wrist_image` before `image`, and its order says nothing about which camera
    is which. A key that is LIBERO's own needs no entry. `CameraNamesError` when a key names no
    LIBERO camera, or two keys name the same one; `ValueError` for no cameras or more than LIBERO
    has.
    """
    if not isinstance(camera_keys, list) or not all(isinstance(k, str) for k in camera_keys):
        raise ValueError("the export's interface lists no camera keys")
    if not camera_keys:
        raise ValueError("the export's interface lists no camera keys")
    if len(camera_keys) > len(LIBERO_CAMERAS):
        raise ValueError(
            f"the policy takes {len(camera_keys)} cameras ({', '.join(camera_keys)}); LIBERO "
            f"gives {len(LIBERO_CAMERAS)}"
        )
    unknown = [key for key in camera_keys if key not in _LIBERO_CAMERA_FOR]
    if unknown:
        raise CameraNamesError(
            f"the policy's camera key(s) {', '.join(unknown)} name neither of LIBERO's cameras "
            f"(the agent view and the wrist: {', '.join(sorted(_LIBERO_CAMERA_FOR))}), so which "
            "camera feeds which cannot be told, and the order they are listed in does not say"
        )
    fed = [_LIBERO_CAMERA_FOR[key] for key in camera_keys]
    if len(set(fed)) != len(fed):
        raise CameraNamesError(
            f"the policy's camera keys {', '.join(camera_keys)} name one LIBERO camera twice "
            f"({', '.join(fed)})"
        )
    return {libero: key for key, libero in zip(camera_keys, fed, strict=True) if libero != key}


# ---------------------------------------------------------------------------
# The files
# ---------------------------------------------------------------------------


def policy_dir(reference: Path) -> Path | None:
    """The LeRobot policy directory of a reference: tune's `T/policy`, or the directory itself."""
    for candidate in (reference / POLICY_DIR_NAME, reference):
        config = _json_object(candidate / POLICY_CONFIG)
        if config is not None and config.get("type") in POLICY_TYPES:
            return candidate
    return None


def resolve_reference(reference: Path) -> tuple[Path, str | None]:
    """`T/policy` given for a tune output `T` is read as `T`, so its record is checked too."""
    parent = reference.parent
    record = _json_object(parent / RECORD_NAME)
    if (
        reference.name == POLICY_DIR_NAME
        and record is not None
        and record.get("direction") == DIRECTION
    ):
        return parent, (
            f"--reference {reference} is the policy folder of the tune output {parent}; read as "
            f"{parent}, so its {RECORD_NAME} is checked too"
        )
    return reference, None


def _hex(digest: str) -> str:
    """A sha256 as bare hex: `storage.hash_file` spells it `sha256:<hex>`, convert.json bare."""
    return digest.removeprefix("sha256:")


def binding_problem(source: Any, policy: Path) -> str | None:
    """Whether convert.json names this policy's config and weights by digest, or why not."""
    if not isinstance(source, dict):
        return f"{CONVERT_RECORD_NAME} has no source block naming what was converted"
    for key, name in (
        ("policy_config_sha256", POLICY_CONFIG),
        ("policy_weights_sha256", POLICY_WEIGHTS),
    ):
        recorded = source.get(key)
        if not isinstance(recorded, str):
            return f"{CONVERT_RECORD_NAME} records no source.{key}: what was converted is unknown"
        path = policy / name
        if not path.is_file():
            return f"the reference has no {name} at {path}"
        actual = _hex(hash_file(path))
        if actual != _hex(recorded):
            return (
                f"{CONVERT_RECORD_NAME} records the converted policy's {name} as {recorded}; "
                f"{path} hashes to {actual}: another policy"
            )
    return None


def files_problem(folder: Path, recorded: Any, graph: str = ONNX_NAME) -> str | None:
    """Whether every file convert.json lists is in `folder` with the bytes it recorded; `graph`
    is the export's own file, which it must list."""
    if not isinstance(recorded, dict) or not recorded:
        return f"its {CONVERT_RECORD_NAME} lists no files"
    if graph not in recorded:
        return f"its {CONVERT_RECORD_NAME} does not list {graph}"
    for name, entry in sorted(recorded.items()):
        digest = entry.get("sha256") if isinstance(entry, dict) else None
        if not isinstance(digest, str):
            return f"{CONVERT_RECORD_NAME} records no sha256 for {name}"
        path = folder / name
        if Path(name).is_absolute() or ".." in Path(name).parts:
            return f"{CONVERT_RECORD_NAME} lists {name!r}, which is not inside the folder"
        if not path.is_file():
            return f"{name} is listed in {CONVERT_RECORD_NAME} and missing"
        try:
            actual = _hex(hash_file(path))
        except OSError as exc:
            logger.exception("could not hash %s", path)
            return f"{name} could not be read: {type(exc).__name__}: {exc}"
        if actual != _hex(digest):
            return f"{name} hashes to {actual}, {CONVERT_RECORD_NAME} recorded {digest}"
    return None


LITERT_ROLES = ("image_mask", "lang_tokens", "lang_mask", "state", "noise")


def litert_graph(model: Path, interface: Mapping[str, Any], backend: str) -> dict[str, Any] | str:
    """What the scripts need to serve a `convert litertlm` folder (`CANDIDATE_SOURCE`), read off
    its convert.json interface (`vla_litert.litert_interface_block`), or why it cannot be.

    `threads` is None here: the offline run sets it (`run_vla_verify`), the closed loop's
    children use their own share."""
    inputs, outputs = interface.get("inputs"), interface.get("outputs")
    if not (isinstance(inputs, list) and isinstance(outputs, list) and len(outputs) == 1):
        return f"its {CONVERT_RECORD_NAME} interface lists no inputs or not one output"
    entries: list[dict[str, Any]] = []
    for entry in inputs:
        name = entry.get("name") if isinstance(entry, dict) else None
        role = entry.get("role") if isinstance(entry, dict) else None
        shape = entry.get("shape") if isinstance(entry, dict) else None
        if not (isinstance(name, str) and isinstance(role, str) and isinstance(shape, list)):
            return f"its {CONVERT_RECORD_NAME} interface has an input without name, role or shape"
        entries.append({"name": name, "role": role, "shape": shape})
    roles = [e["role"] for e in entries]
    images = [r for r in roles if r.startswith("image") and r[5:].isdigit()]
    missing = [r for r in LITERT_ROLES if r not in roles]
    if missing or not images or len(set(roles)) != len(roles):
        return (
            f"its {CONVERT_RECORD_NAME} interface roles are {roles}: it needs image0 ... and "
            f"{', '.join(LITERT_ROLES)}, each once"
        )
    output = outputs[0].get("name") if isinstance(outputs[0], dict) else None
    if not isinstance(output, str):
        return f"its {CONVERT_RECORD_NAME} interface names no output"
    return {
        "path": str(model / LITERT_NAME),
        "accelerator": backend,
        "threads": None,
        "inputs": entries,
        "output": output,
    }


def runtime_problem(runtime: Mapping[str, Any], backend: str) -> str | None:
    """Whether a script's `runtime` record says LiteRT ran on the accelerator asked for. On the
    GPU or the NPU every op must have run there: the accelerator set holds no CPU, and a record
    that says otherwise is not the run that was asked for. The CPU accelerator's own
    `is_fully_accelerated` is not read (ai-edge-litert 2.3.0 reports False for a model that ran
    whole on it, 2026-12-10)."""
    if runtime.get("name") != "ai-edge-litert":
        return f"the script does not say LiteRT served the export (runtime {dict(runtime)!r})"
    if runtime.get("accelerator") != backend:
        return (
            f"--backend {backend} was asked for and the script reports the "
            f"{runtime.get('accelerator')!r} accelerator"
        )
    if backend != "cpu" and runtime.get("fully_accelerated") is not True:
        return (
            f"LiteRT compiled the export for {backend} and reports it not fully accelerated "
            f"(is_fully_accelerated {runtime.get('fully_accelerated')!r}): some of it would run "
            "elsewhere"
        )
    return None


# The execution provider a π0.5 ONNX run names for each `provider` its spec asks for.
ONNX_PROVIDERS: Final[Mapping[str, str]] = {
    "cpu": "CPUExecutionProvider",
    "webgpu": "WebGpuExecutionProvider",
    "cuda": "CUDAExecutionProvider",
}

# The provider options a π0.5 ONNX run must report it held, by provider: the offline script's
# `PI05_PROVIDER_OPTIONS` (`vla_pi05_verify`), CUDA's TF32 off.
ONNX_PROVIDER_OPTIONS: Final[Mapping[str, Mapping[str, str]]] = {
    "CUDAExecutionProvider": {"use_tf32": "0"},
}


def on_cuda(candidate: Mapping[str, Any]) -> bool:
    """Whether `candidate` is a π0.5 ONNX folder on onnxruntime's CUDA execution provider."""
    family = candidate.get("pi05")
    return isinstance(family, Mapping) and family.get("provider") == "cuda"


def onnx_runtime_problem(runtime: Mapping[str, Any], family: Mapping[str, Any]) -> str | None:
    """Whether a π0.5 ONNX run's `runtime` record says ONNX Runtime ran it on the execution
    provider its spec (`family`, `vla_pi05_onnx.pi05_onnx_graphs`) asked for. Off the CPU the
    record holds, for every graph, the providers its first run's kernels ran on, read from
    onnxruntime's profile, and the provider asked ran in each."""
    if runtime.get("name") != "onnxruntime":
        return f"the script does not say ONNX Runtime served the export (runtime {dict(runtime)!r})"
    asked = ONNX_PROVIDERS.get(str(family.get("provider")))
    if asked is None:
        return f"the run's spec names no ONNX Runtime provider ({family.get('provider')!r})"
    if runtime.get("accelerator") != family.get("accelerator") or runtime.get("provider") != asked:
        return (
            f"{asked} on the {family.get('accelerator')} was asked for and the script reports "
            f"{runtime.get('provider')!r} on {runtime.get('accelerator')!r}"
        )
    if family.get("accelerator") == "cpu":
        return None
    held = ONNX_PROVIDER_OPTIONS.get(asked)
    if held is not None and runtime.get("provider_options") != held:
        return (
            f"{asked} was to run with {dict(held)} and the script reports "
            f"{runtime.get('provider_options')!r}"
        )
    placement = runtime.get("placement")
    paths = family.get("paths")
    graphs = sorted(paths) if isinstance(paths, Mapping) else []
    if not isinstance(placement, Mapping):
        return f"the script records no placement of the export's kernels on {asked}"
    unplaced = [g for g in graphs if not _mapping(placement.get(g)).get(asked)]
    if unplaced:
        return f"the script's profile shows no kernel of the {', '.join(unplaced)} graph on {asked}"
    return None


def describe_runtime(runtime: Mapping[str, Any]) -> str:
    if runtime.get("name") == "onnxruntime" and runtime.get("provider"):
        placement = _mapping(runtime.get("placement"))
        provider = str(runtime["provider"])
        ran = sum(
            int(n) for g in placement.values() for n in _mapping(_mapping(g).get(provider)).values()
        )
        tf32 = _mapping(runtime.get("provider_options")).get("use_tf32") == "0"
        return (
            f"ONNX Runtime {runtime.get('version')}, {provider}"
            + (", TF32 off" if tf32 else "")
            + (f", {ran} kernels of the graphs' first runs on it" if placement else "")
        )
    if runtime.get("name") == "ai-edge-litert":
        return (
            f"ai-edge-litert CompiledModel, {runtime.get('accelerator')} accelerator only, "
            f"{runtime.get('threads')} CPU thread(s)"
            + (", fully accelerated" if runtime.get("fully_accelerated") is True else "")
        )
    providers = runtime.get("providers")
    return f"ONNX Runtime {', '.join(providers) if isinstance(providers, list) else ''}".strip()


def processor_problem(folder: Path, policy: Path) -> tuple[str | None, list[str]]:
    """Why the processor files beside the export are not the reference's, or None.

    Both sides' files are `vla_dataset.processor_files` (the two configs, their state files and
    every declared artifact, a `tokenizer/` directory included); a side whose processors are
    incomplete, a file on one side only, or a file whose bytes differ is a problem.

    Returns (problem, the relative paths compared)."""
    compared: list[str] = []
    sides: dict[str, list[str]] = {}
    for side, root in (("export", folder), ("reference", policy)):
        try:
            sides[side] = processor_files(root)
        except VlaError as exc:
            return f"the {side}'s processors are incomplete: {exc}", compared
    only_export = sorted(set(sides["export"]) - set(sides["reference"]))
    only_reference = sorted(set(sides["reference"]) - set(sides["export"]))
    if only_export or only_reference:
        return (
            "the export's processor files are not the reference's: "
            f"only beside the export {only_export}, only in the reference {only_reference}",
            compared,
        )
    for name in sides["export"]:
        if hash_file(folder / name) != hash_file(policy / name):
            return f"{name} beside the export differs from the reference's", compared
        compared.append(name)
    return None, compared


# ---------------------------------------------------------------------------
# The closed loop's reference side, kept for reuse
# ---------------------------------------------------------------------------
#
# The reference side of the closed loop is the float policy in LIBERO, and it does not depend on
# the candidate: every recipe of one policy is paired against the same 400 reference episodes. A
# complete reference side is written to `reference_cache_dir()` under a key of everything that
# decides its per-episode outcomes (`reference_key_fields`), before the candidate side starts,
# and a later verify with the same key reuses it instead of running it again. Copying the cache
# folder to another machine (LITETUNE_CACHE_DIR) is how a GPU machine's reference is paired with
# candidates run on CPU-only machines. Nothing in the cache is ever deleted here.

REFERENCE_CACHE_SCHEMA = "litetune.vla.closed-loop-reference/1"
REFERENCE_CACHE_FOLDER = "vla-reference"
# Changes when what the cache key leaves out changes the reference's outcome.
REFERENCE_KEY_VERSION = 2
REFERENCE_PRECISION = "float32, --policy.use_amp=false --tf32=false"
REUSED_REFERENCE = (
    "the reference side was not run now: its {episodes} episodes were reused from a complete "
    "reference run made at {at} on {host} with the same key ({key}). A float policy on CUDA can "
    "give different episodes from one run to the next, so a rerun could pair differently; and "
    "the candidate's random draws are not the reference run's (another run, possibly another "
    "machine, device or packing of tasks into processes), so the pairing is on the start state"
)


# Where π0.5's offline verify keeps its staged intermediates, under litetune's cache root.
PI05_STAGES_FOLDER = "vla-pi05-stages"


def reference_cache_dir() -> Path:
    """Where complete reference sides are kept: `vla-reference` under litetune's cache root
    (`envs.litetune_cache_root`, LITETUNE_CACHE_DIR when set)."""
    return envs.litetune_cache_root() / REFERENCE_CACHE_FOLDER


def _digests(root: Path, names: Sequence[str]) -> dict[str, str]:
    return {name: _hex(hash_file(root / name)) for name in sorted(names)}


def render_backend(variables: Any) -> dict[str, Any]:
    """The rendering variables without MUJOCO_EGL_DEVICE_ID: which backend, not which device."""
    return {
        k: v for k, v in sorted(dict(_mapping(variables)).items()) if k != "MUJOCO_EGL_DEVICE_ID"
    }


def reference_key_fields(
    *,
    policy: Path,
    processors: Sequence[str],
    protocol: Mapping[str, Any],
    listed: LiberoTasks,
    listing_versions: Any,
    render: Mapping[str, Any],
    sim_env: StageEnvLike,
    device: str,
    threads_per_child: int | None,
    listing_gl: Mapping[str, Any],
    assets_sha256: str | None,
    script: str | None = None,
) -> dict[str, Any]:
    """Everything that decides the reference side's per-episode outcomes, as a JSON object:
    the policy's config and weights and its processor files by digest; the protocol (suites,
    episodes per task, init states, hard reset, batch size, start seed and its rule, the camera
    rename map, every task and its language, each suite's step limit, the precision); the
    simulation environment (its name, pinned identity and the versions the listing read); the
    rendering backend the listing chose (not its EGL device number) and the GL renderer it read;
    the digest of LIBERO's asset tree; the reference's device, and on the CPU the threads each of
    its processes runs with; and the closed-loop code (litetune's version, the script's digest,
    `REFERENCE_KEY_VERSION`; the script carries `NOISE_RULE`). `script` is the closed-loop script
    that runs, `CLOSED_LOOP_SCRIPT` unless given (a GR00T folder's is `GROOT_CLOSED_LOOP_SCRIPT`,
    whose reference side differs: GR00T's loader, no bfloat16). Not the candidate, and not the
    machine's name or size."""
    keep: tuple[str, ...] = (
        "suites",
        "episodes_per_task",
        "init_states",
        "hard_reset",
        "batch_size",
        "start_seed",
        "seed_source",
        "rename_map",
        # The rendered camera size, None where the run renders at LeRobot's default.
        "observation_hw",
        "noise_rule",
        # GR00T's processor model and the commit both sides built it from; None for SmolVLA,
        # whose processor files are the policy's own (`processors`).
        "groot_processor",
    )
    # π0.5's action horizon and its tokenizer at the commit both sides pinned (`_closed_loop`),
    # present only in its protocol, so that SmolVLA's and GR00T's keys are what they were.
    horizon = {k: protocol[k] for k in ("n_action_steps", "pi05_tokenizer") if k in protocol}
    return {
        "policy": _digests(policy, (POLICY_CONFIG, POLICY_WEIGHTS)),
        "processors": _digests(policy, processors),
        "protocol": {
            **{k: protocol.get(k) for k in keep},
            **horizon,
            # Only where it is not the full protocol, so the full protocol's keys stay as they were.
            **({"name": protocol["protocol"]} if "protocol" in protocol else {}),
            "tasks": {
                suite: [[task_id, language] for task_id, language, _ in rows]
                for suite, rows in sorted(listed.tasks.items())
            },
            "step_limits": dict(sorted(listed.step_limits.items())),
            "precision": REFERENCE_PRECISION,
        },
        "sim_env": {
            "name": sim_env.name,
            "identity": getattr(sim_env, "identity", None),
            "versions": listing_versions,
        },
        # The backend, not which EGL device carries it: the device number differs between
        # machines. The GL renderer the listing read on this host is keyed too, so a host that
        # would render differently (llvmpipe against a GPU's driver) misses the entry.
        "render": render_backend(render.get("variables")),
        "renderer": {k: listing_gl.get(k) for k in ("gl_vendor", "gl_renderer")},
        "libero_assets_sha256": assets_sha256,
        "device": {
            "device": device,
            "threads_per_child": threads_per_child if device == "cpu" else None,
        },
        "code": {
            "litetune": __version__,
            "closed_loop_script_sha256": hashlib.sha256(
                (script if script is not None else CLOSED_LOOP_SCRIPT).encode("utf-8")
            ).hexdigest(),
            "key_version": REFERENCE_KEY_VERSION,
        },
    }


def planned_threads(listing: Mapping[str, Any], listed: LiberoTasks) -> Any:
    """The threads each reference process runs with for the tasks the closed loop runs
    (`listed`, after `covered_suites`), as the listing planned them for that many tasks; the
    listing's whole-set figure only when it plans no other."""
    units = sum(len(rows) for rows in listed.tasks.values())
    by_units = listing.get("threads_per_child_by_units")
    if isinstance(by_units, Mapping):
        return by_units.get(str(units))
    return listing.get("threads_per_child")


def reference_key(fields: Mapping[str, Any]) -> str:
    text = json.dumps(fields, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def reference_cache_path(key: str, root: Path | None = None) -> Path:
    return (root if root is not None else reference_cache_dir()) / f"{key}.json"


def load_reference(
    fields: Mapping[str, Any], root: Path | None = None
) -> tuple[dict[str, Any] | None, str | None]:
    """The cached reference side for these key fields, or (None, why not) -- `why` is None for a
    plain miss and a reason for an entry that is there and unusable."""
    key = reference_key(fields)
    path = reference_cache_path(key, root)
    if not path.is_file():
        return None, None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        return None, f"{path} could not be read ({type(exc).__name__}: {exc})"
    if not isinstance(record, dict) or record.get("schema") != REFERENCE_CACHE_SCHEMA:
        return None, f"{path} is not a {REFERENCE_CACHE_SCHEMA} record"
    if record.get("key") != key or record.get("fields") != json.loads(json.dumps(fields)):
        return None, f"{path} was written for other key fields"
    report = record.get("report")
    if not isinstance(report, dict) or not isinstance(report.get("episodes"), list):
        return None, f"{path} holds no reference episodes"
    if not isinstance(record.get("side_start"), dict) or not isinstance(
        record.get("produced"), dict
    ):
        return None, f"{path} does not say where and how the reference ran"
    return record, None


def store_reference(
    fields: Mapping[str, Any],
    report: Mapping[str, Any],
    timings: Any,
    side_start: Mapping[str, Any],
    root: Path | None = None,
) -> tuple[Path | None, str | None]:
    """Write a complete reference side under its key; never over an entry already there.
    Returns (the path, None) or (None, why it was not written)."""
    import datetime
    import socket

    key = reference_key(fields)
    path = reference_cache_path(key, root)
    # `lexists`: a link at the name, dangling or not, is something there and is left.
    if _os.path.lexists(path):
        return None, f"{path} already holds this key; left as it is"
    record = {
        "schema": REFERENCE_CACHE_SCHEMA,
        "key": key,
        "fields": fields,
        "produced": {
            "at": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
            "host": socket.gethostname(),
            "litetune": __version__,
        },
        "side_start": dict(side_start),
        "timings": timings,
        "report": dict(report),
    }
    partial: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # A new file of this run's own (O_CREAT | O_EXCL), never one already at a name.
        handle, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".partial")
        partial = Path(name)
        with _os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(json.dumps(record))
        if _os.path.lexists(path):
            partial.unlink()
            return None, f"{path} appeared while this run wrote it; left as it is"
        _os.replace(partial, path)
    except OSError as exc:
        logger.exception("could not write the reference cache entry %s", path)
        # A half-written file is not left beside the entries for a later run to trip on.
        try:
            if partial is not None:
                partial.unlink(missing_ok=True)
        except OSError:
            logger.exception("could not remove %s", partial)
        return None, f"{path} could not be written: {type(exc).__name__}: {exc}"
    return path, None


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


@dataclass
class _State:
    events: EventStream
    checks: CheckSet = field(default_factory=lambda: CheckSet(name="verify:vla"))
    limitations: list[str] = field(default_factory=list)

    def add(self, check: Check) -> Check:
        self.checks.add(check)
        self.events.check(check)
        return check


def _sha256_text(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        logger.exception("could not read %s", path)
        return None


def _ensure(env: StageEnvLike, request: VlaVerifyRequest, events: EventStream) -> str | None:
    if request.auto_provision:
        try:
            env.provision(events=events)
        except (RuntimeError, OSError, ValueError) as exc:
            # Masked (`envs._masked`): what a build or docker said may carry a credential.
            said = envs._masked(f"{type(exc).__name__}: {exc}")
            logger.warning("could not provision environment %r: %s", env.name, said)
            return f"environment {env.name!r} unavailable: {said}"
    elif isinstance(env, SimInContainer):
        # Its readiness is inside the container, asked without building anything.
        env.check(events)
    if not env.ready:
        return f"environment {env.name!r} {env.unready_detail}"
    return None


def _mapping(value: object) -> dict[str, Any]:
    """A mapping, whatever arrived: `summarise` reads a document it did not build."""
    return value if isinstance(value, dict) else {}


def run_threads(given: int | None, cpus: int | None) -> tuple[dict[str, Any], dict[str, Any]]:
    """The CPU threads of the offline run and of the closed loop: ({count, from}, {count, from}).

    `--threads` sets both. Without it the closed loop gets every CPU (`cpus`, `os.cpu_count()`),
    which it shares among its child processes, and the offline run, one process, gets
    OFFLINE_THREADS, or every CPU where there are fewer.
    """
    if given is not None:
        return {"count": given, "from": "--threads"}, {"count": given, "from": "--threads"}
    every = cpus or 1
    offline = (
        {"count": OFFLINE_THREADS, "from": "default"}
        if every > OFFLINE_THREADS
        else {"count": every, "from": "os.cpu_count()"}
    )
    return offline, {"count": every, "from": "os.cpu_count()"}


def run_vla_verify(request: VlaVerifyRequest, events: EventStream | None = None) -> VlaVerifyResult:
    """Verify one VLA ONNX folder against its reference policy. Returns a status and a manifest.

    Nothing about the model raises: a refusal, a missing environment or a failed script is a
    check and a status. `envs.StageInterrupted` passes through, as in `verify.run_verify`.
    """
    events = events or EventStream(echo_json=False)
    state = _State(events=events)
    offline_threads, closed_loop_threads = run_threads(request.threads, _os.cpu_count())
    request = replace(request, threads=closed_loop_threads["count"])
    manifest: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "tool_version": __version__,
        "status": None,
        "model": {"path": str(request.model), "kind": "vla-onnx"},
        "reference": {"ref": str(request.reference), "role": request.reference_role},
        "scorer": {"name": SCORER, "means": SCORER_MEANS},
        "data": {"path": str(request.data)},
        "checks": [],
        "offline": {"status": "not_run", "reason": "verification did not reach it"},
        "closed_loop": {"status": "not_run", "reason": "verification did not reach it"},
        "gates": [],
        "versions": {"litetune": __version__},
        "limitations": state.limitations,
        # What each half was given: the offline run is one process, the closed loop's count is
        # shared among its children (`threads_per_child`, in closed_loop.devices).
        "threads": {"offline": offline_threads, "closed_loop": closed_loop_threads},
    }

    def finish(status: Status) -> VlaVerifyResult:
        manifest["checks"] = state.checks.as_dict()["checks"]
        manifest["status"] = status.value
        events.stage_finished(status.value)
        return VlaVerifyResult(status=status, manifest=manifest)

    def refuse(name: str, detail: str, observed: Any = None) -> VlaVerifyResult:
        state.add(Check.failed(name, detail, observed=observed))
        return finish(Status.FAILED_HARNESS)

    # -- the request -------------------------------------------------------------
    if request.not_applicable:
        return refuse(
            REQUEST_CHECK,
            f"{', '.join(request.not_applicable)} do(es) not apply to a VLA policy, which is "
            "measured by its actions and its task success; refused rather than ignored",
        )
    if request.reference_role != "float_twin":
        return refuse(
            REQUEST_CHECK,
            f"--reference-role {request.reference_role}: a VLA export is measured against the "
            "policy it was converted from, the role float_twin",
        )
    threshold = request.max_conversion_cost
    if threshold is not None and not 0.0 <= threshold < 1.0:
        return refuse(GATE_CHECK, f"--max-conversion-cost {threshold} is not in [0, 1)")
    if request.threads is None or request.threads < 1:
        return refuse(REQUEST_CHECK, f"--threads {request.threads} is not a positive count")

    # -- the candidate -------------------------------------------------------------
    # Absolute: a container starts in its own working folder, where a relative path names nothing.
    model = Path(_os.path.abspath(request.model))
    litert = is_vla_litert_folder(model)
    if not (litert or is_vla_onnx_folder(model)):
        return refuse(
            MODEL_CHECK,
            f"{model} is not a folder `convert litertlm` or `convert onnx` wrote for a VLA "
            f"checkpoint: it needs {LITERT_NAME} or {ONNX_NAME} and a {CONVERT_RECORD_NAME} "
            f"whose direction is {DIRECTION!r}",
        )
    convert = _json_object(model / CONVERT_RECORD_NAME) or {}
    # A π0.5 ONNX folder also runs on a GPU execution provider (`vla_pi05_onnx.gpu_provider`).
    onnx_gpu = convert.get("policy") == "pi05"
    if request.backend not in ACCELERATORS or (
        not litert and request.backend != "cpu" and not onnx_gpu
    ):
        return refuse(
            REQUEST_CHECK,
            f"--backend {request.backend}: a LiteRT folder runs on {', '.join(ACCELERATORS)}, "
            "an ONNX folder on ONNX Runtime's CPU execution provider only, a π0.5 one also "
            "on a GPU provider",
        )
    npu = _mapping(convert.get("npu"))
    if npu.get("soc"):
        return refuse(
            REQUEST_CHECK,
            f"{model} was compiled for the {npu['soc']} NPU (`convert litertlm --npu`): it runs on "
            "that board only, and verify does not run a policy there. Measure the same policy's "
            "fp16 folder, `convert litertlm --recipe fp16`, on the CPU",
        )
    interface = _mapping(convert.get("interface"))
    candidate: dict[str, Any] = {"onnx": str(model / ONNX_NAME)}
    # A GR00T N1.7 folder: four LiteRT graphs (`vla_groot`) or five ONNX graphs
    # (`vla_groot_onnx`) chained by the host.
    groot = convert.get("policy") == "groot"
    # A π0.5 folder: four LiteRT graphs (`vla_pi05`) or four ONNX graphs, the last one step of
    # the denoising loop (`vla_pi05_onnx`), chained by the host.
    pi05 = convert.get("policy") == "pi05"
    if groot:
        graphs = (
            groot_graphs(model, interface, request.backend)
            if litert
            else groot_onnx_graphs(model, interface, request.backend)
        )
        if isinstance(graphs, str):
            return refuse(MODEL_CHECK, f"{model}: {graphs}")
        candidate = {"groot": graphs}
        manifest["model"]["kind"] = "vla-litert-groot" if litert else "vla-onnx-groot"
    elif pi05:
        graphs = (
            pi05_graphs(model, interface, request.backend)
            if litert
            else pi05_onnx_graphs(model, interface, request.backend, request.platform)
        )
        if isinstance(graphs, str):
            return refuse(MODEL_CHECK, f"{model}: {graphs}")
        candidate = {"pi05": graphs}
        manifest["model"]["kind"] = "vla-litert-pi05" if litert else "vla-onnx-pi05"
    elif litert:
        graph = litert_graph(model, interface, request.backend)
        if isinstance(graph, str):
            return refuse(MODEL_CHECK, f"{model}: {graph}")
        candidate = {"litert": graph}
        manifest["model"]["kind"] = "vla-litert"
    manifest["model"]["backend"] = request.backend
    manifest["model"].update(
        {
            "format": "litert" if litert else "onnx",
            "recipe": convert.get("recipe"),
            "recipe_name": convert.get("recipe_name"),
            "interface": convert.get("interface"),
            "parity": convert.get("parity"),
            "dtype_audit": convert.get("dtype_audit"),
            "files": convert.get("files"),
            "convert_json_sha256": _sha256_text(model / CONVERT_RECORD_NAME),
        }
    )
    if groot or pi05:
        family = "pi05" if pi05 else "groot"
        names = sorted(Path(path).name for path in candidate[family]["paths"].values())
        if not litert:
            names = sorted(groot_onnx_files(convert))
        recorded = convert.get("files")
        unlisted = [n for n in names if not isinstance(recorded, dict) or n not in recorded]
        if not names:
            problem: str | None = f"its {CONVERT_RECORD_NAME} names no graph files"
        elif unlisted:
            problem = f"its {CONVERT_RECORD_NAME} does not list {unlisted[0]}"
        else:
            # Every recorded file hashed once, the graphs among them.
            problem = files_problem(model, recorded, names[0])
    else:
        problem = files_problem(model, convert.get("files"), LITERT_NAME if litert else ONNX_NAME)
    if problem is not None:
        return refuse(FILES_CHECK, f"{model}: {problem}")
    state.add(
        Check.passed(FILES_CHECK, f"every file {CONVERT_RECORD_NAME} lists hashes as recorded")
    )

    # -- the reference ---------------------------------------------------------------
    reference, resolved_note = resolve_reference(Path(request.reference))
    if resolved_note is not None:
        state.limitations.append(resolved_note)
        manifest["reference"]["resolved"] = str(reference)
    found = policy_dir(reference) if is_vla_policy(reference) else None
    policy = Path(_os.path.abspath(found)) if found is not None else None
    if policy is None:
        return refuse(
            REFERENCE_CHECK,
            f"{reference} is not a VLA policy: neither it nor its {POLICY_DIR_NAME}/ holds a "
            f"{POLICY_CONFIG} of type {' or '.join(POLICY_TYPES)}",
        )
    manifest["reference"]["policy_dir"] = str(policy)
    try:
        bound = binding_problem(convert.get("source"), policy)
    except OSError as exc:
        logger.exception("could not hash the reference policy")
        return refuse(TIED_CHECK, f"the reference policy's files could not be read: {exc}")
    if bound is not None:
        return refuse(TIED_CHECK, bound)
    state.add(
        Check.passed(
            TIED_CHECK,
            f"{CONVERT_RECORD_NAME} names this policy's {POLICY_CONFIG} and {POLICY_WEIGHTS}",
        )
    )
    record_path = reference / RECORD_NAME
    record = _json_object(record_path)
    record_sha = _sha256_text(record_path) if record is not None else None
    manifest["reference"]["litetune_json_sha256"] = record_sha
    source = _mapping(convert.get("source"))
    recorded_sha = source.get("litetune_json_sha256")
    if isinstance(recorded_sha, str) and record_sha is not None and recorded_sha != record_sha:
        return refuse(
            TIED_CHECK,
            f"{CONVERT_RECORD_NAME} records the converted checkpoint's {RECORD_NAME} as "
            f"{recorded_sha}; {record_path} hashes to {record_sha}: another tune run",
        )

    # -- the split -------------------------------------------------------------------
    try:
        split = read_split(Path(request.data))
    except VlaError as exc:
        return refuse(SPLIT_CHECK, str(exc))
    split_sha = _sha256_text(Path(request.data))
    dataset_spec = split_dataset_spec(split)
    manifest["data"].update(
        {
            "sha256": split_sha,
            "seed": split.seed,
            "repo_id": split.repo_id,
            "local_path": split.local_path,
            "revision": split.revision,
            "digests": {
                key: dataset_spec[key]
                for key in (
                    "info_sha256",
                    "episodes_meta_sha256",
                    "task_source",
                    "task_source_sha256",
                )
            },
            "heldout_episodes": len(split.heldout_episodes),
        }
    )
    trained_on = record.get("split") if record is not None else None
    trained_sha = trained_on.get("sha256") if isinstance(trained_on, dict) else None
    if isinstance(trained_sha, str):
        if trained_sha != split_sha:
            return refuse(
                SPLIT_CHECK,
                f"the reference was tuned on a split hashing to {trained_sha}; {request.data} "
                f"hashes to {split_sha}, so its held-out episodes may be training episodes",
            )
        state.add(Check.passed(SPLIT_CHECK, "the reference was tuned on this split"))
    else:
        state.limitations.append(
            f"the reference records no split ({RECORD_NAME} absent or without split.sha256): "
            "that the held-out episodes were not trained on is not shown"
        )
    if split.repo_id is not None and split.revision is None:
        return refuse(
            SPLIT_CHECK,
            f"the split names Hub dataset {split.repo_id} without a revision; prepare pins a "
            "commit so verify reads the episodes tune split",
        )

    try:
        processors, compared = processor_problem(model, policy)
    except OSError as exc:
        logger.exception("could not compare processor files")
        return refuse(PROCESSOR_CHECK, f"the processor files could not be read: {exc}")
    if processors is not None:
        return refuse(PROCESSOR_CHECK, processors)
    state.add(Check.passed(PROCESSOR_CHECK, f"{len(compared)} file(s) identical"))

    episodes = list(split.heldout_episodes)
    if request.limit is not None:
        episodes = episodes[: request.limit]
    selected = set(episodes)
    # Each task text once: split.json keys `tasks` by the real task text (vla_prepare).
    tasks = sorted(
        t for t, sides in split.tasks.items() if selected & set(sides.get("heldout", ()))
    )

    # -- offline ---------------------------------------------------------------------
    offline_env = request.resolved_offline_env(groot, pi05, on_cuda(candidate))
    blocked = _ensure(offline_env, request, events)
    if blocked is not None:
        state.add(Check.unchecked(ENV_CHECK, blocked))
        return finish(Status.FAILED_HARNESS)
    offline_candidate = dict(candidate)
    if litert and request.backend == "cpu":
        # As convert's parity runs: one thread on a CPU with SME2 or where that is unknown.
        cpu = cpu_devices.runtime_cpu_threads(offline_threads["count"])
        key = "pi05" if pi05 else "groot" if groot else "litert"
        offline_candidate[key] = {**candidate[key], "threads": cpu.used}
        said = cpu.limitation("the offline run's export")
        if said:
            state.limitations.append(said.replace("LiteRT-LM", "LiteRT"))
    if pi05:
        # The offline run's peak, before it starts: the policy, then the graphs once it is freed.
        try:
            held = policy_held(policy / POLICY_WEIGHTS, OFFLINE_POLICY_OVERHEAD)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.exception("could not read the policy's parameter count")
            return refuse(
                OFFLINE_CHECK, f"the offline memory plan reads the policy's parameter count: {exc}"
            )
        served = _mapping(candidate["pi05"])
        on_linux_gpu = (
            litert and served.get("accelerator") == "gpu" and request.platform.startswith("linux")
        )
        memory = memory_bytes()
        plan = offline_plan(
            held,
            model,
            linux_litert_gpu_plan(convert.get("recipe"), held, memory, pi05_files(model))
            if on_linux_gpu
            else None,
            memory,
        )
        manifest["offline_memory_plan"] = plan
        if not plan["fits"]:
            graphs = (
                f"the graphs estimated from their files at {plan['graphs'] / 1e9:.1f} GB"
                if plan["graphs_estimated"]
                else f"the graphs {plan['graphs'] / 1e9:.1f} GB as measured on Linux's GPU"
            )
            return refuse(
                OFFLINE_CHECK,
                f"offline verify is planned to hold {plan['need'] / 1e9:.1f} GB at its peak (the "
                f"policy {plan['policy'] / 1e9:.1f} GB, then {graphs}) and this machine has "
                f"{plan['memory'] / 1e9:.1f} GB",
            )
    with contextlib.ExitStack() as scope:
        tmp = scope.enter_context(tempfile.TemporaryDirectory(prefix="litetune-vla-verify-"))
        stages: str | None = None
        if pi05:
            # π0.5's staged run keeps every observation's intermediates (tens of MB each) until
            # its next graph has read them: under litetune's cache root (LITETUNE_CACHE_DIR),
            # where the reference cache goes too, not the system temporary directory, which on
            # many machines is a small disk or memory. Removed on every exit of this block.
            root = envs.litetune_cache_root() / PI05_STAGES_FOLDER
            root.mkdir(parents=True, exist_ok=True)
            stages = scope.enter_context(tempfile.TemporaryDirectory(prefix="run-", dir=root))
        offline = run_script(
            offline_env,
            PI05_OFFLINE_SCRIPT if pi05 else GROOT_OFFLINE_SCRIPT if groot else OFFLINE_SCRIPT,
            {
                "policy": str(policy),
                **offline_candidate,
                "dataset": dataset_spec,
                "episodes": episodes,
                "tasks": tasks,
                "seed": split.seed,
                "threads": offline_threads["count"],
                **({"stage_dir": stages} if stages is not None else {}),
            },
            Path(tmp),
            "vla_offline",
            request.timeout_s or OFFLINE_TIMEOUT_S,
        )
    adapter = pi05_adapter_problem(
        candidate, offline.adapters, request.platform, finished=offline.failure is None
    )
    if pi05 and adapter is not None:
        # A software adapter is said first, whatever else failed: it answers with success. A
        # missing adapter line only of a run that finished, so a refusal stays a refusal.
        manifest["offline"] = {"status": "failed", "reason": adapter, "adapters": offline.adapters}
        state.add(Check.unchecked(ACCELERATOR_CHECK, adapter))
        return finish(Status.FAILED_HARNESS)
    if offline.failure is not None:
        if offline.refused:
            manifest["offline"] = {"status": "refused", "refusal": offline.refusal}
            return refuse(refusal_check(offline.refusal), offline.failure, observed=offline.refusal)
        manifest["offline"] = {"status": "failed", "reason": offline.failure}
        state.add(Check.unchecked(OFFLINE_CHECK, offline.failure))
        return finish(Status.FAILED_HARNESS)
    report = offline.report
    nonfinite = _mapping(report.get("nonfinite"))
    for side in ("reference", "candidate"):
        bad = nonfinite.get(side) or []
        if not isinstance(bad, list):
            return refuse(FINITE_CHECK, f"the offline report's nonfinite.{side} is not a list")
        if bad and side == "reference":
            return refuse(
                FINITE_CHECK,
                f"the reference produced non-finite actions on {len(bad)} sample(s), first "
                f"{bad[:3]}: a broken reference cannot measure a conversion",
            )
        if bad:
            manifest["offline"] = {"status": "measured", "nonfinite": nonfinite}
            state.add(
                Check.failed(
                    FINITE_CHECK,
                    f"the candidate produced non-finite actions on {len(bad)} sample(s), first "
                    f"{bad[:3]}, where the reference's were finite",
                )
            )
            return finish(Status.FAILED_SMOKE)
    unserved = served_problem(report)
    if unserved is not None:
        manifest["offline"] = {"status": "failed", "reason": unserved}
        state.add(Check.unchecked(SERVED_CHECK, unserved))
        return finish(Status.FAILED_HARNESS)
    runtime = _mapping(report.get("runtime"))
    if pi05 and not litert:
        ran = onnx_runtime_problem(runtime, candidate["pi05"])
        if ran is not None:
            manifest["offline"] = {"status": "failed", "reason": ran, "runtime": runtime or None}
            state.add(Check.unchecked(ACCELERATOR_CHECK, ran))
            return finish(Status.FAILED_HARNESS)
        state.add(Check.passed(ACCELERATOR_CHECK, describe_runtime(runtime)))
    if litert:
        ran = runtime_problem(runtime, request.backend)
        if ran is not None:
            manifest["offline"] = {"status": "failed", "reason": ran, "runtime": runtime or None}
            state.add(Check.unchecked(ACCELERATOR_CHECK, ran))
            return finish(Status.FAILED_HARNESS)
        state.add(Check.passed(ACCELERATOR_CHECK, describe_runtime(runtime)))
    state.add(
        Check.passed(
            SERVED_CHECK,
            f"{report.get('onnx_calls')} samples, each through the export "
            f"({describe_runtime(runtime) if runtime else 'ONNX Runtime CPU'})",
        )
    )
    loaded = _mapping(report.get("dataset"))
    state.add(
        Check.passed(
            DATASET_CHECK,
            f"the dataset at {report.get('metadata_root')} has the split's digests"
            + (
                "; its data/ files were fetched into the revision's snapshot first"
                if loaded.get("data_fetched") is True
                else ""
            ),
            observed=loaded or None,
        )
    )
    try:
        summary = offline_summary(report)
    except ValueError as exc:
        manifest["offline"] = {"status": "failed", "reason": f"malformed report: {exc}"}
        state.add(Check.unchecked(OFFLINE_CHECK, f"the offline report is malformed: {exc}"))
        return finish(Status.FAILED_HARNESS)
    manifest["offline"] = {
        "status": "measured",
        "episodes_requested": len(episodes),
        "limit": request.limit,
        "seed": split.seed,
        "noise": "one tensor per sample, seeded by sha256('{seed}:{episode}:{frame}'), both sides",
        "device": report.get("device"),
        "dtype": report.get("dtype"),
        # The script's: torch's set_num_threads for the reference; for the candidate LiteRT's
        # count as its runtime record gives it (one on a CPU with SME2), else ONNX Runtime's
        # intra_op_num_threads, which the script sets to torch's. None for a candidate on the
        # GPU or the NPU, where no CPU thread count governs the graph.
        "threads": {
            "reference": report.get("threads"),
            "candidate": (
                runtime.get("threads", report.get("threads"))
                if runtime.get("accelerator", "cpu") == "cpu"
                else None
            ),
        },
        "metadata_root": report.get("metadata_root"),
        "dataset": report.get("dataset"),
        "export_width": report.get("width"),
        "tokenizer_max_length": report.get("max_length"),
        "chunk_size": report.get("chunk_size"),
        "num_steps": report.get("num_steps"),
        "camera_inputs": report.get("camera_inputs"),
        "instruction_tokens": report.get("tokens"),
        # The candidate's calls, whichever runtime served them (LiteRT or ONNX Runtime).
        "candidate_policy_calls": report.get("onnx_calls"),
        "runtime": runtime or None,
        "seconds": report.get("seconds"),
        # π0.5's: the loaded tokenizer's fingerprint against the export's (`pi05_tokenizer_held`).
        **({"tokenizer": report["tokenizer"]} if "tokenizer" in report else {}),
        **summary,
    }
    manifest["versions"]["offline"] = report.get("versions")
    state.add(
        Check.passed(
            WIDTH_CHECK,
            f"{len(report.get('tokens') or {})} instruction(s) within width "
            f"{report.get('width')}",
        )
    )
    normalized = summary["normalized"]
    state.add(
        Check.passed(
            OFFLINE_CHECK,
            f"{summary['samples']} chunk(s) over {summary['episodes']} episode(s): mean |Δ| "
            f"{normalized['mean_abs']:.3g}, max {normalized['max_abs']:.3g} (normalized)",
        )
    )

    # -- closed loop -------------------------------------------------------------------
    return _closed_loop(
        request, state, manifest, finish, refuse, split, model, policy, interface, candidate
    )


def memory_bytes() -> int | None:
    """The closed-loop script's `memory_bytes`, run here: the machine's physical memory, or its
    cgroup's lower limit, which the sides' children share. One source, so that the host's plan and
    the children's read memory alike."""
    import ast

    tree = ast.parse(_CLOSED_LOOP_SOURCE)
    wanted = {"CGROUP_MEMORY_LIMITS", "cgroup_limit_files", "windows_memory_bytes", "memory_bytes"}
    nodes: list[ast.stmt] = [
        n
        for n in tree.body
        if (isinstance(n, ast.FunctionDef) and n.name in wanted)
        or (
            isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id in wanted for t in n.targets)
        )
    ]
    if len(nodes) != len(wanted):
        raise RuntimeError("the closed-loop script no longer defines memory_bytes as it did")
    names: dict[str, Any] = {"os": _os, "sys": sys}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<memory_bytes>", "exec"), names)
    found = names["memory_bytes"]()
    return int(found) if found is not None else None


def _not_closed(
    state: _State,
    manifest: dict[str, Any],
    finish: Callable[[Status], VlaVerifyResult],
    status: str,
    why: str,
    memory_plan: Mapping[str, Any] | None = None,
) -> VlaVerifyResult:
    manifest["closed_loop"] = {"status": status, "reason": why}
    if memory_plan is not None:
        manifest["closed_loop"]["memory_plan"] = dict(memory_plan)
    manifest["gates"].append(
        {
            "name": "conversion_cost",
            "outcome": Outcome.UNCHECKED.value,
            "detail": f"nothing to gate: {why}",
        }
    )
    state.limitations.append(NO_CLOSED_LOOP.format(why=why))
    state.limitations.extend(LIMITATIONS[2:])
    return finish(Status.UNMEASURED)


def _cache_reference(
    run: ScriptRun,
    timings: Any,
    start: Mapping[str, Any] | None,
    expected: set[EpisodeKey],
    key_fields: Callable[[str], dict[str, Any]],
    reference_run: dict[str, Any],
    per_suite: int = FULL_PROTOCOL.per_suite,
) -> None:
    """Write the reference side just run to the cache when it is complete: it finished, said
    where it ran, and holds every episode of the protocol. A partial side is never written."""
    if start is None:
        reference_run["cache_note"] = "not cached: the reference side wrote no side_start line"
        return
    problem = protocol_problem(run.report, "reference", expected, per_suite)
    if problem is not None:
        reference_run["cache_note"] = f"not cached: {problem}"
        return
    try:
        fields = key_fields(str(run.report.get("device")))
    except (OSError, VlaError) as exc:
        logger.exception("could not compute the reference's cache key")
        reference_run["cache_note"] = f"not cached: no cache key: {type(exc).__name__}: {exc}"
        return
    path, why = store_reference(fields, run.report, timings, start)
    reference_run["cache_key"] = reference_key(fields)
    if path is None:
        reference_run["cache_note"] = f"not cached: {why}"
        return
    reference_run["cache_path"] = str(path)


def _closed_loop(
    request: VlaVerifyRequest,
    state: _State,
    manifest: dict[str, Any],
    finish: Callable[[Status], VlaVerifyResult],
    refuse: Callable[..., VlaVerifyResult],
    split: VlaSplit,
    model: Path,
    policy: Path,
    interface: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> VlaVerifyResult:
    events = state.events
    libero, libero_why = is_libero(split)
    if libero is None:
        return _not_closed(
            state, manifest, finish, "not_applicable", NOT_LIBERO.format(why=libero_why)
        )
    groot = "groot" in candidate
    pi05 = "pi05" in candidate
    reference_device = reference_device_for(request.backend)
    # A GR00T or π0.5 candidate's torch half only preprocesses; its model is the graphs.
    expected_devices = {
        "reference": reference_device,
        "candidate": "cpu" if groot or pi05 else reference_device,
    }
    unmatched: CameraNamesError | None = None
    try:
        # A π0.5 policy's empty cameras are LeRobot's to fill: LIBERO renders the others.
        rename_map = camera_rename_map(interface.get("cameras" if pi05 else "camera_keys"))
    except CameraNamesError as exc:
        unmatched = exc
    except ValueError as exc:
        return _not_closed(
            state, manifest, finish, "not_applicable", f"{exc}; LIBERO cannot feed this policy"
        )
    plan: containers.Plan | None = None
    if pi05:
        unrunnable = closed_loop_refusal(_json_object(policy / POLICY_CONFIG) or {})
        if unrunnable is not None:
            return _not_closed(
                state, manifest, finish, "not_applicable", f"{unrunnable}; LIBERO cannot run it"
            )
    if not request.platform.startswith("linux"):
        # A closed loop that cannot run here stays unmeasured, whatever its cameras are named,
        # unless it can run in a Linux container on this machine (`container`).
        not_linux = NOT_LINUX.format(platform=request.platform)
        if groot or pi05:
            return _not_closed(state, manifest, finish, "not_run", not_linux + SMOLVLA_CONTAINER)
        sim = request.resolved_sim_env()
        planned = (
            containers.plan(sim, docker=request.docker)
            if isinstance(sim, envs.StageEnv)
            else "the simulator's environment is not one litetune defines"
        )
        if isinstance(planned, str):
            why = NO_CONTAINER.format(why=planned)
            return _not_closed(state, manifest, finish, "not_run", not_linux + why)
        if request.backend == "gpu":
            return _not_closed(state, manifest, finish, "not_run", CONTAINER_GPU)
        plan = planned
    served = _mapping(candidate.get("pi05"))
    # Offline verify opens a π0.5 LiteRT folder's graphs one at a time (`Pi05Candidate.run_all`);
    # the closed loop holds all four, which on Linux's GPU each take their own weights.
    linux_gpu: dict[str, Any] | None = None
    if pi05 and served.get("runtime", "litert") == "litert" and served.get("accelerator") == "gpu":
        try:
            held = policy_held(policy / POLICY_WEIGHTS)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.exception("could not read the policy's parameter count")
            return _not_closed(
                state,
                manifest,
                finish,
                "not_run",
                f"the closed loop's memory plan reads the policy's parameter count, and {exc}",
            )
        linux_gpu = linux_litert_gpu_plan(
            _mapping(manifest.get("model")).get("recipe"), held, memory_bytes(), pi05_files(model)
        )
        too_big = linux_litert_gpu_refusal(linux_gpu)
        if too_big is not None:
            return _not_closed(state, manifest, finish, "not_run", too_big, linux_gpu)
    if unmatched is not None:
        manifest["closed_loop"] = {"status": "could_not_check", "reason": str(unmatched)}
        manifest["gates"].append(
            {
                "name": "conversion_cost",
                "outcome": Outcome.UNCHECKED.value,
                "detail": f"nothing to gate: {unmatched}",
            }
        )
        state.limitations.append(NO_CLOSED_LOOP.format(why=unmatched))
        state.limitations.extend(LIMITATIONS[2:])
        state.add(Check.unchecked(CAMERA_CHECK, str(unmatched)))
        return finish(Status.FAILED_HARNESS)
    run_protocol = FULL_PROTOCOL if plan is None else SMOKE_PROTOCOL
    work_root: Path | None = None
    sim_env: StageEnvLike
    in_container: SimInContainer | None = None
    if plan is None:
        sim_env = request.resolved_sim_env(groot, pi05, on_cuda(candidate))
    else:
        # The closed loop's temporary folder is in one docker shares (`Plan.work_root`; the
        # system's temporary folder on macOS is not), beside and not holding litetune's
        # environments. Each run mounts its own (below). The reference cache stays the host's;
        # the hub cache is only read, where a policy is a snapshot in it.
        # A snapshot's files are links into its repository's blobs (`../../blobs/...`): a
        # policy in the hub cache is read as its repository's folder, and nothing else of the
        # cache is.
        hub = Path(_os.path.abspath(hub_cache()))
        reads = sorted(
            {
                hub / p.relative_to(hub).parts[0] if p.is_relative_to(hub) and p != hub else p
                for p in (policy, model)
            },
            key=str,
        )
        # Before any docker call: without auto-provisioning nothing builds the image.
        plan.build = request.auto_provision
        try:
            # Before the environment, the long half: a folder docker cannot see is named now.
            work_root = plan.work_root(events)
            plan.mounts(reads, [])
        except containers.ContainerError as exc:
            # The container before its first episode: the closed loop did not run, and the
            # offline result stands, as on a Mac without Docker.
            return _not_closed(state, manifest, finish, "not_run", str(exc))
        in_container = sim_env = SimInContainer(plan, reads, [], request.auto_provision)
        if request.threads is not None and request.threads > plan.runtime.cpus:
            # Every CPU of this machine is not what the container has: its VM's are.
            request = replace(request, threads=plan.runtime.cpus)
            manifest["threads"]["closed_loop"] = {"count": plan.runtime.cpus, "from": "docker info"}
    script = CLOSED_LOOP_SCRIPT
    if pi05:
        script = PI05_CLOSED_LOOP_SCRIPT
    elif groot:
        script = GROOT_CLOSED_LOOP_SCRIPT
    host_refusal = sim_env.refusal()
    if host_refusal is not None:
        return _not_closed(
            state, manifest, finish, "not_run", f"environment {sim_env.name!r} {host_refusal}"
        )
    blocked = _ensure(sim_env, request, events)
    if blocked is not None and in_container is not None:
        # The container's environment before the first episode: the loop did not run.
        return _not_closed(state, manifest, finish, "not_run", blocked)
    if blocked is not None:
        manifest["closed_loop"] = {"status": "failed", "reason": blocked}
        state.add(Check.unchecked(ENV_CHECK, blocked))
        return finish(Status.FAILED_HARNESS)
    protocol: dict[str, Any] = {
        "suites": list(LIBERO_SUITES),
        "episodes_per_task": run_protocol.episodes_per_task,
        "init_states": True,
        "hard_reset": True,
        "batch_size": 1,
        "start_seed": split.seed,
        "seed_source": SEED_SOURCE,
        "noise_rule": NOISE_RULE,
        "rename_map": rename_map,
        "libero_why": libero_why,
        # The actions of each chunk both sides run, keyed into the reference (π0.5 only, so that
        # the other policies' cached references keep their keys).
        **({"n_action_steps": PI05_ACTION_STEPS} if pi05 else {}),
        # What the Linux GPU plan said, with the numbers it used (not in the reference's key).
        **({"memory_plan": linux_gpu} if linux_gpu is not None else {}),
    }
    memory: dict[str, int] | None = None
    if pi05:
        try:
            memory = pi05_memory(
                policy / POLICY_WEIGHTS,
                model,
                on_gpu=_mapping(candidate.get("pi05")).get("accelerator") == "gpu",
                compiled=linux_gpu["graphs"] if linux_gpu is not None else None,
                compiled_gpu=linux_gpu["gpu_graphs"] if linux_gpu is not None else None,
                recipe=(_json_object(model / CONVERT_RECORD_NAME) or {}).get("recipe"),
            )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.exception("could not read the policy's parameter count")
            return _not_closed(
                state,
                manifest,
                finish,
                "not_run",
                f"the closed loop's memory plan reads the policy's parameter count, and {exc}",
            )
    common = {
        "policy": str(policy),
        **candidate,
        "suites": list(LIBERO_SUITES),
        # What one GR00T child holds (`memory_children`), for the listing's plan and the sides'.
        **({"groot_memory": groot_memory(policy, model)} if groot else {}),
        # π0.5's from its parameter count and the measured candidate peaks (`pi05_memory`).
        **({"groot_memory": memory} if memory is not None else {}),
        # π0.5 runs LeRobot's LIBERO n_action_steps on both sides (`vla_pi05_verify`).
        **({"pi05_action_steps": PI05_ACTION_STEPS} if pi05 else {}),
        # The tokenizer π0.5's config names; the listing resolves its commit.
        **({"pi05_tokenizer_model": pi05_tokenizer(policy)} if pi05 else {}),
        # The processor model GR00T's preprocessor names; the listing resolves its commit.
        **({"groot_processor_model": groot_processor_model(policy)} if groot else {}),
        # Where each side's torch policy runs: the reference on the candidate's device class.
        "reference_device": reference_device,
        "candidate_device": expected_devices["candidate"],
    }
    if groot and common["groot_processor_model"] is None:
        return _not_closed(
            state,
            manifest,
            finish,
            "not_applicable",
            "the policy's policy_preprocessor.json names no processor model "
            "(groot_n1_7_vlm_encode_v1 model_name): which processor both sides would build is "
            "not known",
        )
    if pi05 and common["pi05_tokenizer_model"] is None:
        return _not_closed(
            state,
            manifest,
            finish,
            "not_applicable",
            "the policy's config.json names no tokenizer (text_tokenizer_name): which tokenizer "
            "both sides would load is not known",
        )
    # The cameras rendered at the size the checkpoint declares and was trained on; LeRobot's
    # LIBERO env renders 360x360 unless told (LiberoEnvConfig), and lerobot-eval's
    # validate_checkpoint compares only the channels of a channels-first camera.
    empty = interface.get("empty_cameras") if pi05 else None
    declared = declared_camera_shapes(
        _json_object(policy / POLICY_CONFIG), empty if isinstance(empty, list) else ()
    )
    hw = observation_hw(declared)
    if hw is not None:
        protocol["observation_hw"] = hw
        common["observation_hw"] = hw
    else:
        state.limitations.append(
            f"the policy's {POLICY_CONFIG} declares no single camera size ({declared}); LIBERO "
            "rendered at LeRobot's default"
        )
    timeout = request.timeout_s or CLOSED_LOOP_TIMEOUT_S
    sides: dict[str, ScriptRun] = {}
    timings: dict[str, Any] = {}
    starts: dict[str, dict[str, Any] | None] = {}
    devices: dict[str, Any] = {}
    renderers: dict[str, Any] = {}
    # Whether the reference side ran now or came from the cache (`reference_cache_dir`).
    reference_run: dict[str, Any] = {"source": "run", "cache_dir": str(reference_cache_dir())}

    def closed_failed(**extra: Any) -> dict[str, Any]:
        """The closed-loop block of a run that stopped: everything known so far."""
        block = {
            "status": "failed",
            "protocol": protocol,
            "reference_run": reference_run,
            "timings": timings,
            "devices": devices,
            "renderer": renderers,
            "stopped_by": None,
        }
        return block | {key: value for key, value in extra.items() if value is not None}

    if plan is not None:
        protocol["protocol"] = run_protocol.name
        protocol["tasks_per_suite"] = run_protocol.tasks_per_suite
        manifest["container"] = plan.record()
    with tempfile.TemporaryDirectory(prefix="litetune-vla-sim-", dir=work_root) as tmp:
        work = Path(tmp)
        if in_container is not None:
            in_container.writes = [work]
        listing = run_script(
            sim_env,
            script,
            {
                **common,
                "mode": "tasks",
                "threads": request.threads,
                "libero_config_dir": str(work / "libero-config-tasks"),
            },
            work,
            "vla_libero_tasks",
            request.timeout_s or LISTING_TIMEOUT_S,
        )
        if listing.failure is not None and listing.container_failed:
            return _not_closed(
                state, manifest, finish, "not_run", f"listing LIBERO's tasks: {listing.failure}"
            )
        if listing.failure is not None:
            manifest["closed_loop"] = {"status": "failed", "protocol": protocol}
            manifest["closed_loop"]["reason"] = f"listing LIBERO's tasks: {listing.failure}"
            state.add(Check.unchecked(CLOSED_LOOP_CHECK, manifest["closed_loop"]["reason"]))
            return finish(Status.FAILED_HARNESS)
        try:
            listed = libero_tasks(listing.report)
        except ValueError as exc:
            manifest["closed_loop"] = {"status": "failed", "protocol": protocol, "reason": str(exc)}
            state.add(Check.unchecked(PROTOCOL_CHECK, f"listing LIBERO's tasks: {exc}"))
            return finish(Status.FAILED_HARNESS)
        if groot:
            processor = _mapping(listing.report.get("groot_processor"))
            if not (
                processor.get("model") == common.get("groot_processor_model")
                and isinstance(processor.get("revision"), str)
                and processor["revision"]
            ):
                reason = (
                    "listing LIBERO's tasks: the listing did not say which commit of GR00T's "
                    f"processor model it resolved ({dict(processor)!r})"
                )
                manifest["closed_loop"] = {"status": "failed", "protocol": protocol}
                manifest["closed_loop"]["reason"] = reason
                state.add(Check.unchecked(CLOSED_LOOP_CHECK, reason))
                return finish(Status.FAILED_HARNESS)
            common["groot_processor"] = dict(processor)
            protocol["groot_processor"] = dict(processor)
        if pi05:
            tokenizer = _mapping(listing.report.get("pi05_tokenizer"))
            unpinned = pi05_listed_tokenizer_problem(
                tokenizer, common.get("pi05_tokenizer_model"), interface
            )
            if unpinned is not None:
                manifest["closed_loop"] = {"status": "failed", "protocol": protocol}
                manifest["closed_loop"]["reason"] = unpinned
                state.add(Check.unchecked(CLOSED_LOOP_CHECK, unpinned))
                return finish(Status.FAILED_HARNESS)
            # Every side loads what the listing loaded; the reference is keyed on what that
            # computes, so a tune output's own copy of the Hub's tokenizer keys as the Hub's does.
            common["pi05_tokenizer"] = dict(tokenizer)
            protocol["pi05_tokenizer"] = {"fingerprint": tokenizer["fingerprint"]}
        render = _mapping(listing.report.get("render"))
        cuda_seen = listing.report.get("cuda_available") is True
        if reference_device == "cuda" and not cuda_seen:
            return _not_closed(
                state,
                manifest,
                finish,
                "not_run",
                f"--backend {request.backend}: the float reference runs on the candidate's "
                "device class, a CUDA GPU here, and this environment's torch sees none; run the "
                "closed loop on a machine with one",
            )
        protocol["listing_cuda_available"] = listing.report.get("cuda_available")
        protocol["render_backend"] = render.get("variables")
        protocol["listing_gl_renderer"] = _mapping(listing.report.get("gl")).get("gl_renderer")
        protocol["libero_assets_sha256"] = listing.report.get("libero_assets_sha256")
        protocol["render_probe"] = render.get("probe")
        protocol["libero_assets"] = listing.report.get("libero_assets")
        if libero == "features":
            foreign = sorted(set(split.tasks) - listed.languages)
            if foreign:
                return _not_closed(
                    state,
                    manifest,
                    finish,
                    "not_applicable",
                    NOT_LIBERO.format(
                        why=f"{libero_why}, but {len(foreign)} of its tasks are not LIBERO's, "
                        f"first {foreign[:3]}"
                    ),
                )
        # The suites the split's dataset covers: all four for a LIBERO Hub dataset (LIBERO_REPOS
        # hold every suite), else those its tasks are from, so a policy tuned on one suite's data
        # is measured on that suite (`covered_suites`).
        suites = list(LIBERO_SUITES) if libero == "repo" else covered_suites(split.tasks, listed)
        if not suites:
            return _not_closed(
                state,
                manifest,
                finish,
                "not_applicable",
                NOT_LIBERO.format(why=f"{libero_why}, but none of its tasks is a LIBERO task"),
            )
        listed = listed.only(suites)
        protocol["suites"] = list(suites)
        common["suites"] = list(suites)
        too_long = listed.too_long()
        if too_long:
            refusal = {
                "kind": "width",
                "width": listed.width,
                "max_length": listed.max_length,
                "over": too_long,
            }
            manifest["closed_loop"] = {
                "status": "refused",
                "protocol": protocol,
                "refusal": refusal,
            }
            return refuse(
                WIDTH_CHECK,
                f"{len(too_long)} LIBERO task instruction(s) tokenize longer than the export "
                f"width {listed.width} or the preprocessor's max_length {listed.max_length}",
                observed=refusal,
            )
        state.add(
            Check.passed(
                WIDTH_CHECK,
                f"every one of LIBERO's {len(listed.languages)} task instructions fits width "
                f"{listed.width}",
            )
        )
        listed = listed.first(run_protocol.tasks_per_suite)
        expected = listed.expected_episodes(split.seed, run_protocol.episodes_per_task)
        if plan is not None:
            steps = sum(listed.step_limits.get(suite, 0) for suite in listed.tasks)
            events.note(
                f"the closed loop runs the smoke protocol in a {plan.platform} container: "
                f"{len(expected)} episode(s) per side, at most {steps} simulator steps each side "
                "(one 80-step episode took 490 s in such a container on an Apple Silicon Mac "
                "under load, 2026-12-28)"
            )

        def key_fields(device: str) -> dict[str, Any]:
            return reference_key_fields(
                policy=policy,
                processors=processor_files(policy),
                protocol=protocol,
                listed=listed,
                listing_versions=listing.report.get("versions"),
                render=render,
                sim_env=sim_env,
                device=device,
                threads_per_child=planned_threads(listing.report, listed),
                listing_gl=_mapping(listing.report.get("gl")),
                assets_sha256=listing.report.get("libero_assets_sha256"),
                # π0.5's key hashes the script without the candidate's serving code.
                script=PI05_REFERENCE_KEY_SCRIPT if pi05 else script,
            )

        # Only a reference made on the candidate's device class answers for it: the key holds
        # the device, and a reference cached on the other one is said and never taken.
        cached: dict[str, Any] | None = None
        try:
            record, unusable = load_reference(key_fields(reference_device))
            if unusable is not None:
                state.limitations.append(f"a cached reference was not used: {unusable}")
            cached = record
            other = other_device(reference_device)
            if cached is None and reference_cache_path(reference_key(key_fields(other))).is_file():
                not_taken = (
                    f"a reference cached on {other} for this policy and protocol was not used: "
                    f"the reference runs on the candidate's device class, {reference_device} "
                    f"for --backend {request.backend}, so it runs on this host"
                )
                state.limitations.append(not_taken)
                events.note(not_taken)
        except (OSError, VlaError) as exc:
            logger.exception("could not compute the reference's cache key")
            reference_run["cache_note"] = f"no cache key: {type(exc).__name__}: {exc}"
        if cached is not None:
            reference_run.update(
                {
                    "source": "reused",
                    "cache_key": cached["key"],
                    "cache_path": str(reference_cache_path(cached["key"])),
                    "produced": cached["produced"],
                    "key_fields": cached["fields"],
                }
            )
            events.note(f"reference reused from {reference_run['cache_path']}")
        else:
            # Said before the side starts, so whoever split the run across machines can stop a
            # host that was meant to reuse a reference and is about to run it.
            events.note("no cached reference for this key: the reference side runs here")
        # Whether a side ran its episodes in this run: until one did, docker failing to run a
        # side's container is the closed loop not run (`_not_closed`), as any failure before
        # the first episode is.
        began = False
        for side in ("reference", "candidate"):
            if side == "reference" and cached is not None:
                sides[side] = ScriptRun(report=dict(cached["report"]))
                timings[side] = cached.get("timings")
                starts[side] = dict(cached["side_start"])
                devices[side] = _picked(starts[side], DEVICE_FIELDS)
                renderers[side] = _picked(starts[side], RENDERER_FIELDS)
                devices[side] = {
                    **(devices[side] or {}),
                    "device": sides[side].report.get("device"),
                    "requested_device": sides[side].report.get("requested_device"),
                }
                wrong_device = device_problem(expected_devices, sides[side].report, side)
                if wrong_device is not None:
                    manifest["closed_loop"] = closed_failed(side=side, reason=wrong_device)
                    state.add(Check.failed(DEVICE_CHECK, f"{side}: {wrong_device}"))
                    return finish(Status.FAILED_HARNESS)
                events.note(
                    f"reference reused from {reference_run['cache_path']} (made "
                    f"{cached['produced'].get('at')} on {cached['produced'].get('host')})"
                )
                continue
            progress_out = work / f"progress-{side}.jsonl"
            with EpisodeWatcher(progress_out, events):
                sides[side] = run_script(
                    sim_env,
                    script,
                    {
                        **common,
                        "mode": "rollouts",
                        "side": side,
                        "episodes_per_task": run_protocol.episodes_per_task,
                        "seed": split.seed,
                        "threads": request.threads,
                        "rename_map": rename_map,
                        "render": render or None,
                        "output_dir": str(work / f"eval-{side}"),
                        "libero_config_dir": str(work / f"libero-config-{side}"),
                        "progress_out": str(progress_out),
                        "tasks_per_suite": {
                            suite: len(rows) for suite, rows in listed.tasks.items()
                        },
                        "step_limits": dict(listed.step_limits),
                    },
                    work,
                    f"vla_closed_loop_{side}",
                    timeout,
                )
            # Read whether or not the side finished: a side stopped by its timeout still
            # shows how far it got, and where it ran.
            read = read_progress(progress_out)
            timings[side] = side_timings(read)
            starts[side] = side_start_of(read)
            devices[side] = _picked(starts[side], DEVICE_FIELDS)
            renderers[side] = _picked(starts[side], RENDERER_FIELDS)
            run = sides[side]
            wrong_device = None
            if run.failure is None:
                # Where the policy LeRobot built ran, as the children read it, not as asked.
                devices[side] = {
                    **(devices[side] or {}),
                    "device": run.report.get("device"),
                    "requested_device": run.report.get("requested_device"),
                }
                wrong_device = device_problem(expected_devices, run.report, side)
            if wrong_device is not None:
                manifest["closed_loop"] = closed_failed(
                    side=side, reason=wrong_device, run_failure=run.failure
                )
                state.add(Check.failed(DEVICE_CHECK, f"{side}: {wrong_device}"))
                return finish(Status.FAILED_HARNESS)
            failure = run.failure
            if failure is not None and run.container_failed and not began:
                return _not_closed(state, manifest, finish, "not_run", f"{side}: {failure}")
            began = began or not run.container_failed
            if failure is not None:
                manifest["closed_loop"] = closed_failed(side=side)
                if run.refused:
                    refusal = run.refusal
                    manifest["closed_loop"]["refusal"] = refusal
                    return refuse(WIDTH_CHECK, f"closed loop, {side}: {failure}", observed=refusal)
                so_far = progress_so_far(timings[side])
                if run.report.get("error") == "deadline":
                    manifest["closed_loop"]["stopped_by"] = "deadline"
                    manifest["closed_loop"]["deadline"] = run.report.get("deadline")
                    reason = deadline_reason(_mapping(run.report.get("deadline")))
                elif run.timed_out:
                    manifest["closed_loop"]["stopped_by"] = "outer_timeout"
                    reason = (
                        f"the outer cap of {timeout} s fired, not the script's deadline: "
                        f"{failure}; before it stopped, {so_far}"
                    )
                else:
                    reason = f"{failure}; before it stopped, {so_far}"
                manifest["closed_loop"]["reason"] = reason
                state.add(Check.unchecked(CLOSED_LOOP_CHECK, f"{side}: {reason}"))
                return finish(Status.FAILED_HARNESS)
            if side == "reference":
                _cache_reference(
                    run,
                    timings[side],
                    starts[side],
                    expected,
                    key_fields,
                    reference_run,
                    run_protocol.per_suite,
                )
                if reference_run.get("cache_path"):
                    events.note(f"reference cached at {reference_run['cache_path']}")

    def failed(name: str, detail: str) -> VlaVerifyResult:
        manifest["closed_loop"] = closed_failed(reason=detail)
        state.add(Check.unchecked(name, detail))
        return finish(Status.FAILED_HARNESS)

    missing = [side for side, start in starts.items() if start is None]
    if missing:
        return failed(
            DEVICE_CHECK,
            f"the {', '.join(missing)} side wrote no side_start line: where its policy ran and "
            "what it rendered with are not on record",
        )
    state.add(Check.passed(DEVICE_CHECK, f"both sides ran their policies on {devices}"))
    gl = {side: _mapping(r).get("gl_renderer") for side, r in renderers.items()}
    if None not in gl.values() and len(set(gl.values())) > 1:
        return failed(RENDER_CHECK, f"the two sides rendered with different GL renderers: {gl}")
    for side, renderer in renderers.items():
        unread = _mapping(renderer).get("gl_unread")
        if unread:
            state.limitations.append(f"the {side} side's GL renderer was not read: {unread}")
    shown = gl.get("reference")
    if software_renderer(shown):
        state.limitations.append(SOFTWARE_RENDERING.format(renderer=shown))
    state.limitations.append(
        PARALLEL_SUITES.format(
            ref_children=_mapping(devices.get("reference")).get("children"),
            ref_threads=_mapping(devices.get("reference")).get("threads_per_child"),
            cand_children=_mapping(devices.get("candidate")).get("children"),
            cand_threads=_mapping(devices.get("candidate")).get("threads_per_child"),
        )
    )

    used = {
        side: _mapping(run.report.get("render")).get("variables") for side, run in sides.items()
    }
    # The backend, as the key has it: a reused reference made on another machine opened its own
    # EGL device number.
    chosen = render_backend(render.get("variables"))
    if any(render_backend(variables) != chosen for variables in used.values()):
        return failed(
            RENDER_CHECK, f"the listing chose {render.get('variables')}; sides used {used}"
        )
    state.add(Check.passed(RENDER_CHECK, f"{render.get('variables')} on both sides"))
    calls = sides["candidate"].report.get("onnx_calls")
    if not isinstance(calls, int) or isinstance(calls, bool) or calls <= 0:
        return failed(
            SERVED_CHECK,
            f"the candidate side reports {calls!r} calls to the export: its episodes were not "
            "the export's",
        )
    for side, run in sides.items():
        draws = run.report.get("noise_draws")
        if not isinstance(draws, int) or isinstance(draws, bool) or draws <= 0:
            return failed(
                NOISE_CHECK,
                f"the {side} side reports {draws!r} noise draws through the per-episode sampler: "
                "its policy did not draw its noise per episode",
            )
    state.add(
        Check.passed(
            NOISE_CHECK,
            ", ".join(f"{side} {run.report['noise_draws']}" for side, run in sides.items())
            + " draws, each from its episode's generator",
        )
    )
    runtime = _mapping(sides["candidate"].report.get("runtime"))
    if "pi05" in candidate:
        children_ran = child_problem(sides["candidate"].report, candidate, request.platform)
        if children_ran is not None:
            return failed(ACCELERATOR_CHECK, f"closed loop: {children_ran}")
    family = candidate.get("groot") or candidate.get("pi05")
    onnx_groot = isinstance(family, Mapping) and family.get("runtime") == "onnx"
    if onnx_groot and "pi05" in candidate:
        ran = onnx_runtime_problem(runtime, candidate["pi05"])
        if ran is not None:
            return failed(ACCELERATOR_CHECK, f"closed loop: {ran}")
    elif onnx_groot and runtime.get("name") != "onnxruntime":
        return failed(
            ACCELERATOR_CHECK,
            f"closed loop: the script does not say ONNX Runtime served the export (runtime "
            f"{dict(runtime)!r})",
        )
    if ("litert" in candidate or family is not None) and not onnx_groot:
        ran = runtime_problem(runtime, request.backend)
        if ran is not None:
            return failed(ACCELERATOR_CHECK, f"closed loop: {ran}")
    expected = listed.expected_episodes(split.seed, run_protocol.episodes_per_task)
    for side, run in sides.items():
        problem = protocol_problem(run.report, side, expected, run_protocol.per_suite)
        if problem is not None:
            return failed(PROTOCOL_CHECK, problem)
    state.add(Check.passed(PROTOCOL_CHECK, f"{len(expected)} episodes on each side"))
    try:
        keys, ref_success, cand_success = pair_episodes(
            sides["reference"].report, sides["candidate"].report
        )
    except ValueError as exc:
        manifest["closed_loop"] = closed_failed(reason=str(exc))
        return refuse(PAIRING_CHECK, str(exc))
    state.add(Check.passed(PAIRING_CHECK, f"{len(keys)} episodes, the same keys on both sides"))
    per_episode = [
        {
            "suite": k[0],
            "task_id": k[1],
            "episode_index": k[2],
            "seed": k[3],
            "reference": r,
            "candidate": c,
        }
        for k, r, c in zip(keys, ref_success, cand_success, strict=True)
    ]
    if run_protocol is SMOKE_PROTOCOL:
        manifest["closed_loop"] = {
            "status": "smoke",
            "protocol": protocol,
            "episodes": len(keys),
            "finished": {"reference": sum(ref_success), "candidate": sum(cand_success)},
            "reference_device": reference_device,
            "candidate_policy_calls": calls,
            "reference_run": reference_run,
            "candidate_runtime_record": runtime or None,
            "assignment": {side: run.report.get("assignment") for side, run in sides.items()},
            "cpu_count": {side: run.report.get("cpu_count") for side, run in sides.items()},
            "timings": timings,
            "devices": devices,
            "renderer": renderers,
            "stopped_by": None,
            "seconds": {side: run.report.get("seconds") for side, run in sides.items()},
            "libero_config": {side: run.report.get("libero_config") for side, run in sides.items()},
            "per_episode": per_episode,
        }
        manifest["versions"]["closed_loop"] = sides["reference"].report.get("versions")
        manifest["gates"].append(
            {"name": "conversion_cost", "outcome": Outcome.UNCHECKED.value, "detail": SMOKE_GATE}
        )
        state.limitations.append(SMOKE_LIMITATION)
        if request.max_conversion_cost is not None:
            state.add(
                Check.unchecked(
                    GATE_CHECK,
                    f"threshold {request.max_conversion_cost} could not be applied: {SMOKE_GATE}",
                )
            )
            return finish(Status.FAILED_HARNESS)
        return finish(Status.UNMEASURED)
    ref_rate = Proportion.of(sum(ref_success), len(keys))
    cand_rate = Proportion.of(sum(cand_success), len(keys))
    cost = paired_difference(ref_success, cand_success)
    per_suite = {}
    for suite in sorted({k[0] for k in keys}):
        idx = [i for i, k in enumerate(keys) if k[0] == suite]
        per_suite[suite] = {
            "reference": Proportion.of(sum(ref_success[i] for i in idx), len(idx)).as_dict(),
            "candidate": Proportion.of(sum(cand_success[i] for i in idx), len(idx)).as_dict(),
        }
    manifest["closed_loop"] = {
        "status": "measured",
        "protocol": protocol,
        "episodes": len(keys),
        "success": {"reference": ref_rate.as_dict(), "candidate": cand_rate.as_dict()},
        "per_suite": per_suite,
        "success_drop": cost.as_dict(),
        "reference_device": reference_device,
        "candidate_policy_calls": calls,
        "reference_run": reference_run,
        "candidate_runtime_record": runtime or None,
        "assignment": {side: run.report.get("assignment") for side, run in sides.items()},
        "cpu_count": {side: run.report.get("cpu_count") for side, run in sides.items()},
        "timings": timings,
        "devices": devices,
        "renderer": renderers,
        "stopped_by": None,
        "precision": "float32, --policy.use_amp=false --tf32=false",
        "candidate_runtime": (
            f"{describe_runtime(runtime) if runtime else 'ONNX Runtime CPU'} serves "
            "sample_actions; the rest is LeRobot's"
        ),
        "seconds": {side: run.report.get("seconds") for side, run in sides.items()},
        # Files in this run's temporary directory, gone after the run; recorded so the
        # manifest says LIBERO read litetune's config and not the host's ~/.libero.
        "libero_config": {side: run.report.get("libero_config") for side, run in sides.items()},
        "per_episode": per_episode,
    }
    manifest["versions"]["closed_loop"] = sides["reference"].report.get("versions")
    for label, rate in (("reference", ref_rate), ("candidate", cand_rate)):
        events.metric(f"{label}.success", rate.value, ci95=rate.ci95, n=rate.n)
    events.metric(
        "conversion_cost",
        cost.value,
        ci95=cost.ci95,
        low=cost.lower,
        high=cost.upper,
        resolved=cost.resolved,
    )
    state.limitations.extend(LIMITATIONS)
    if reference_run["source"] == "reused":
        produced = _mapping(reference_run.get("produced"))
        state.limitations.append(
            REUSED_REFERENCE.format(
                episodes=len(keys),
                at=produced.get("at"),
                host=produced.get("host"),
                key=reference_run.get("cache_key"),
            )
        )
    if reference_device == "cuda":
        state.limitations.append(
            DEVICE_ARITHMETIC.format(
                runtime=describe_runtime(runtime) if runtime else "ONNX Runtime CPU"
            )
        )
    if request.limit is not None:
        state.limitations.append(
            f"--limit {request.limit} applies to the offline episodes; the closed loop runs its "
            "fixed protocol"
        )
    floored = floor_reason(ref_rate)
    if floored is not None:
        manifest["gates"].append(
            {
                "name": "conversion_cost",
                "outcome": Outcome.UNCHECKED.value,
                "detail": f"nothing to gate: {floored}",
            }
        )
        state.limitations.append(floored)
        if request.max_conversion_cost is not None:
            # As `verify._gate` does: a threshold that could not be applied to a cost that was
            # never established is a harness outcome, not an unmeasured pass of the gate.
            state.add(
                Check.unchecked(
                    GATE_CHECK,
                    f"threshold {request.max_conversion_cost} could not be applied: {floored}",
                )
            )
            return finish(Status.FAILED_HARNESS)
        return finish(Status.UNMEASURED)
    if min(ref_rate.value, cand_rate.value) >= 1 - NEAR_ZERO:
        state.limitations.append(CEILING.format(bound=1 - NEAR_ZERO))
    said = resolved_cost_limitation(
        cost, candidate=candidate_label(manifest["model"]), metric="LIBERO task success"
    )
    if said is not None:
        state.limitations.append(said)
    status, check, entry = gate(cost, request.max_conversion_cost)
    if check is not None:
        state.add(check)
    manifest["gates"].append(entry)
    return finish(status)


# ---------------------------------------------------------------------------
# The summary
# ---------------------------------------------------------------------------


def _fmt(value: Any, spec: str = ".4g") -> str:
    return (
        format(value, spec)
        if isinstance(value, int | float) and not isinstance(value, bool)
        else "?"
    )


def candidate_label(model: Any) -> str:
    """The candidate as a warning names it: its format and recipe ("LiteRT int4")."""
    model = _mapping(model)
    fmt = {"litert": "LiteRT", "onnx": "ONNX"}.get(model.get("format"), "the converted policy")
    return f"{fmt} {model.get('recipe') or 'of unknown recipe'}"


def summarise(manifest: dict[str, Any]) -> list[str]:
    """A VLA verification: offline |Δ|, closed-loop success on each side, the gate."""
    lines = [f"status: {manifest.get('status')}", *warning_lines(manifest.get("limitations"))]
    model = _mapping(manifest.get("model"))
    policy = {
        "vla-litert-groot": "GR00T N1.7 LiteRT",
        "vla-onnx-groot": "GR00T N1.7 ONNX",
        "vla-litert-pi05": "π0.5 LiteRT",
        "vla-onnx-pi05": "π0.5 ONNX",
        "vla-litert": "SmolVLA LiteRT",
    }.get(str(model.get("kind")), "SmolVLA ONNX")
    lines.append(f"  {policy}, recipe {model.get('recipe') or 'unknown'}")
    offline = _mapping(manifest.get("offline"))
    if offline.get("status") == "measured":
        for units in ("normalized", "raw"):
            block = _mapping(offline.get(units))
            interval = _mapping(block.get("per_episode"))
            ci = interval.get("ci95")
            lines.append(
                f"  offline {units}: mean |Δ| {_fmt(block.get('mean_abs'))}, max "
                f"{_fmt(block.get('max_abs'))}; per-episode {_fmt(interval.get('mean'))}"
                + (f" ±{_fmt(ci)}" if ci is not None else " (no interval)")
                + f" over {interval.get('n_episodes')} episode(s)"
            )
        truth = _mapping(offline.get("ground_truth_mae_raw"))
        if truth:
            lines.append(
                "  against recorded actions (raw MAE): reference "
                f"{_fmt(_mapping(truth.get('reference')).get('mean_abs'))}, candidate "
                f"{_fmt(_mapping(truth.get('candidate')).get('mean_abs'))}"
            )
    elif offline:
        lines.append(f"  offline: {offline.get('status')} — {offline.get('reason') or ''}".rstrip())
    closed = _mapping(manifest.get("closed_loop"))
    if closed.get("status") == "smoke":
        platform = _mapping(manifest.get("container")).get("platform")
        lines.append(
            f"  LIBERO smoke protocol in a {platform} container: one episode of task 0 of each "
            "suite per side"
        )
        for row in closed.get("per_episode") or []:
            row = _mapping(row)
            lines.append(
                f"    {row.get('suite')} task {row.get('task_id')} (seed {row.get('seed')}): "
                f"reference {'finished' if row.get('reference') else 'did not finish'}, "
                f"candidate {'finished' if row.get('candidate') else 'did not finish'}"
            )
    if closed.get("status") == "measured":
        success = _mapping(closed.get("success"))
        for side in ("reference", "candidate"):
            p = _mapping(success.get(side))
            lines.append(
                f"  LIBERO success, {side}: {_fmt(p.get('value'))} ±{_fmt(p.get('ci95'))} "
                f"(n={p.get('n')})"
            )
        drop = _mapping(closed.get("success_drop"))
        resolved = drop.get("resolved")
        lines.append(
            f"  success drop: {_fmt(drop.get('value'))} "
            f"{interval_text(drop) or '±' + _fmt(drop.get('ci95'))} "
            f"({drop.get('discordant')} discordant; "
            + (
                "resolved"
                if resolved is True
                else "not resolved"
                if resolved is False
                else "resolution unknown"
            )
            + ")"
        )
        reference_run = _mapping(closed.get("reference_run"))
        if reference_run.get("source") == "reused":
            produced = _mapping(reference_run.get("produced"))
            lines.append(
                f"  reference reused, not run: {reference_run.get('cache_path')} (made "
                f"{produced.get('at')} on {produced.get('host')})"
            )
    elif closed and closed.get("status") != "smoke":
        lines.append(
            f"  closed loop: {closed.get('status')} — {closed.get('reason') or ''}".rstrip()
        )
    gates = manifest.get("gates")
    for entry in gates if isinstance(gates, list) else []:
        entry = _mapping(entry)
        if entry:
            lines.append(
                f"  gate {entry.get('name')}: {entry.get('outcome')} — {entry.get('detail')}"
            )
    checks = manifest.get("checks")
    for check in checks if isinstance(checks, list) else []:
        check = _mapping(check)
        if check and check.get("outcome") != Outcome.PASSED.value:
            lines.append(f"  {check.get('outcome')}: {check.get('name')} — {check.get('detail')}")
    for text in cost_warnings(manifest.get("limitations"))[1]:
        lines.append(f"  note: {text}")
    return lines
