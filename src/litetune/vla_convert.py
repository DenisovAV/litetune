"""`convert onnx` for a VLA policy: SmolVLA's `sample_actions` as one ONNX graph per recipe.

What the graph is (docs/notes/vla.md, section 2): one `torch.onnx.export(..., dynamo=True,
opset_version=18, external_data=True)` of a wrapper around `VLAFlowMatching.sample_actions`, the
prefix pass and every flow-matching step unrolled, the noise an input. Its inputs are what
`SmolVLAPolicy._get_action_chunk` hands `sample_actions` (lerobot 0.7.0,
`policies/smolvla/modeling_smolvla.py:197-231`): each camera image already resized with padding
and scaled to [-1, 1] (`prepare_images`, `:385-430`), the state zero-padded to `max_state_dim`
(`prepare_state`, `:462-465`), and the language tokens and mask as the policy's preprocessor
writes them, `tokenizer_max_length` wide. The output is the action chunk in normalized units,
padded to `max_action_dim`, before the policy's postprocessor; its first `action_dim` columns
are the action. So the policy's processor files are copied beside the graph, for whoever
normalizes the inputs and unnormalizes the output (verify, an app).

The language width is `tokenizer_max_length` and never narrower. arXiv 2609.14146's export
traced language at 16 tokens and showed 56.7% → 33.0% LIBERO-Spatial success; its authors call
the width an important contributor, not the whole difference. On the float model here a
20-token instruction padded to 48 changed actions by at most 1.7e-6 while truncation to 16
changed them by up to 1.30 (docs/notes/vla.md, `probe_padding.py`).

Measured before this module existed (docs/notes/vla.md, 2026-12-08, `probe_export.py`):
`lerobot/smolvla_base` exported this way ran in ONNX Runtime's CPU provider within max |Δ|
5.7e-6 of torch fp32 on one random input with the same noise.

Recipes, each a rewrite of the fp32 export:

- `fp32`, the export as it is.
- `fp16`, weights in float16 and activations in float32, the meaning `fp16` has for a VLA policy
  in `convert litertlm` (`vla_litert.VLA_FP16`): every float32 initializer of at least
  `HALF_MIN_ELEMENTS` values is stored as float16 and read through a Cast to float32 under its
  own name, so every operator computes as in the fp32 graph. One float16 cannot hold stays
  float32 and is named.
- `int8`, 8-bit `MatMulNBits` weights. The export reads most linear weights through a
  `Transpose` of an initializer, which ONNX Runtime's weight quantizers do not take, so int8
  first folds each such Transpose into a constant weight (`fold_constant_transposes`) and checks
  the folded graph against the fp32 graph (`FOLD_TOLERANCE`); then `MatMulNBitsQuantizer` writes
  every MatMul with a constant weight as `MatMulNBits` (`INT8_NBITS`) with `accuracy_level` 4,
  which lets ONNX Runtime quantize each MatMulNBits' float32 input to int8, in the same blocks,
  to compute it; the graph's inputs, outputs and other operators stay float32.
- `int4`, weight-only int4 with some layers at 8 bits: every MatMul and Gemm that reads a constant
  weight (`weight_sites`, through a Transpose or not) becomes a com.microsoft `MatMulNBits` in
  symmetric blocks of `INT4_BLOCK` input columns (a width 32 does not divide, SmolVLA's 720-wide
  action expert, padded to whole blocks, as MatMulNBits stores it), one float32 scale per row and
  block, no zero points, `accuracy_level` unset, each weight packed once for all the flow-matching
  steps that read it. The layers `vla_litert.PROTECTED_INT8` names are 8 bits, the rest 4, and the
  other float32 initializers as `fp16` writes them. `convert litertlm` keeps the same layers at
  int8, and the 720-wide ones too, which its blocks do not divide. The 4-bit integers are
  computed by GPTQ, as `convert litertlm`'s int4 computes them for a SmolVLA policy
  (`vla_litert.GPTQ_CALIBRATION_SOURCE`, `gptq_core`): 256 frames of the training episodes of the
  split `tune` recorded, drawn evenly over the tasks, through the policy's own preprocessor and
  `predict_action_chunk`, give each linear layer's input Hessian, group by group, each group read
  with the ones before it already quantized (`sequential_gptq`).
  The graph's weights are the torch layers' own (the exporter folds nothing into them; each is
  matched to its layer by value), so GPTQ's integers are written as they are, with no readback.
  Where the environment sees a GPU, every weight is 4 bits instead, in blocks of
  `vla_int4_tune.TUNED_ONNX_BLOCK` with a zero point each and the token table int8 by rows, and
  the scales, biases and norms are tuned to the float policy's actions (`vla_int4_tune`,
  `int4_tuned`).
  Without a split (`convert onnx` takes no `--calibration-data`, so a policy that is not a tune
  output has none) or when GPTQ cannot run, the 4-bit weights are rounded to nearest, and the int4
  check says so with `!`.

Each recipe's graph is run in ONNX Runtime's CPU
provider against torch CPU fp32 on `PARITY_INPUTS` seeded random inputs with the same noise, and
the result is recorded with no threshold: a numeric bar for "the same policy" is verify's to
measure in task terms, not convert's to invent. What fails a recipe here is a graph whose
inputs or output are not the interface, an output that is not finite, and a written file whose
operators contradict the recipe: arXiv 2609.14146 found another tool's "int8" to be a
byte-identical fp32 graph, so an int8 file without MatMulNBits fails ("requested int8, wrote
float"), and so does one where any MatMul still reads a constant weight in float; an fp16
file without float16 weights, an fp16 or int4 file where a MatMul or Gemm weight is still read
as float32, and an int4 file that does not hold every packed weight as written fail too. Parity is
measured over the first `action_dim` columns, the action the policy emits; the numbers over the
whole padded output are kept beside them.

Publishing is `onnx_convert`'s: each recipe is assembled in a staging folder under the output
folder and moved to `<output>/<recipe>` in one rename that refuses an existing destination
(`onnx_convert.rename_no_replace`), after every file is hashed and searched for a local path.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import os
import re
import shutil
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePath, PureWindowsPath
from typing import TYPE_CHECKING, Any, Final, NoReturn, TypeGuard

from litetune import envs, int4_gptq, vla_int4_tune
from litetune.checks import Check, CheckSet, Outcome
from litetune.devices import DeviceSettingError
from litetune.events import EventStream
from litetune.exits import read_returncode
from litetune.onnx_convert import (
    FileDigest,
    FolderDigest,
    OnnxConvertError,
    digest_and_search,
    folder_digests,
    is_local_path,
    local_paths,
    rename_no_replace,
    shareable_name,
)
from litetune.onnx_convert import recipe_problem as onnx_recipe_problem
from litetune.owned import output_root
from litetune.vla_dataset import (
    CONVERT_RECORD_NAME,
    DIRECTION,
    POLICY_TYPES,
    RECORD_NAME,
    VlaError,
    is_vla_policy,
    processor_files,
)

if TYPE_CHECKING:
    from litetune.vla_litert import Calibration

logger = logging.getLogger(__name__)

VLA_ONNX_SCHEMA: Final = "litetune.convert.vla-onnx/1"
REPORT_NAME: Final = CONVERT_RECORD_NAME
SCRIPT_NAME: Final = "vla_onnx_export.py"
MODEL_FILE: Final = "model.onnx"
DATA_FILE: Final = "model.onnx.data"
POLICY_SUBDIR: Final = "policy"
RECIPES: Final = ("fp32", "fp16", "int8", "int4")
OPSET: Final = 18
# The probe export of smolvla_base took 243 s on an M5 Pro Mac mini (docs/notes/vla.md), and
# this module's export of it 914 s on the same machine while it was shared with other work
# (2026-12-08, fp32 and int8 together 980 s); the budget is for the whole script, and int4's
# GPTQ step is in it: 4798 s of a 5253 s convert on a Mac mini's CPU (MEASUREMENTS.md, "int4 with
# int8 layers"). A bound, as `vla_litert`'s.
DEFAULT_TIMEOUT_S: Final = 8 * 3600
# int4's MatMulNBits block: the block `convert litertlm`'s int4 and gptq_core.GROUP use.
INT4_BLOCK: Final = 32
# The least values an initializer holds for fp16 (and int4) to store it in float16: the weights,
# embedding tables and biases of a linear layer; not the scalars and small constants of the
# graph's arithmetic.
HALF_MIN_ELEMENTS: Final = 1024
PARITY_INPUTS: Final = 4
PARITY_SEED: Final = 0
# int8: com.microsoft MatMulNBits by onnxruntime's MatMulNBitsQuantizer, 8-bit weights,
# symmetric, blocks of 32 along K, `accuracy_level` 4: the operator may quantize its float32
# input A to int8 in the same blocks to compute (onnxruntime 1.32.0's description of the
# attribute). Unset, every call turns the weights back into float32. On a LoRA tune of
# lerobot/smolvla_libero (lora_project measurements/2026-12-17-smolvla-onnx-acc4), LIBERO over
# 400 episodes was 0.7825 at level 4 against the float policy's 0.785, a cost that did not
# resolve (+0.0025 ±0.026); one whole sample_actions call on ONNX Runtime's x86 CPU provider at 4
# threads took 2.97 s at level 4, 4.01 s unset and 2.56 s in fp32.
INT8_NBITS: Final[Mapping[str, Any]] = {
    "bits": 8,
    "block_size": 32,
    "symmetric": True,
    "accuracy_level": 4,
}
# The largest |Δ| allowed between the fp32 graph and the same graph with its Transposes of
# initializers folded, both in ONNX Runtime's CPU provider on the parity inputs. A transpose
# moves values and computes nothing; on lerobot/smolvla_libero the difference was 0.0 (M5 Pro,
# 2026-12-17). The bound leaves room for a kernel that sums in another order for a constant
# weight, and is a fortieth of int8's own mean |Δ| above.
FOLD_TOLERANCE: Final = 1e-4

REQUEST_CHECK: Final = "vla onnx request"
ENV_CHECK: Final = "vla onnx environment"
OUTPUT_CHECK: Final = "vla onnx output folder"
EXPORT_CHECK: Final = "vla onnx export"
INTERFACE_CHECK: Final = "vla onnx interface"
BUILD_CHECK: Final = "vla onnx build {recipe}"
PARITY_CHECK: Final = "vla onnx parity {recipe}"
AUDIT_CHECK: Final = "vla onnx dtype audit {recipe}"
FOLD_CHECK: Final = "vla onnx fold {recipe}"
FOLDER_CHECK: Final = "vla onnx folder {recipe}"
PUBLISH_CHECK: Final = "vla onnx publish {recipe}"
INT4_CHECK: Final = "vla onnx int4 weights {recipe}"

NOT_VERIFIED: Final = (
    "convert checks that the graph is the policy's function on random inputs; what it costs in "
    "task terms is measured by `litetune verify --model <folder> --reference <tune output> "
    "--data <split.json>`, scored by action"
)
CPU_ONLY: Final = (
    "the parity run used ONNX Runtime's CPU execution provider; other providers were not run"
)
RANDOM_INPUTS: Final = (
    "parity inputs are seeded random tensors (images in [-1, 1], token ids below 1000, a "
    "random language length), not observations from a dataset"
)
PATH_LEFT_OUT: Final = (
    "a note that named a local path was left out of this report; the run's own result has it"
)
PUBLISH_WHERE: Final = (
    "this report is written before the folder is published; the publish check is in the run's "
    "own result"
)

# Phases of the script, and which of them are statements about the policy or the graph rather
# than about the environment or the harness.
TOP_PHASES: Final = ("import", "load", "interface", "inputs", "reference", "export")
RECIPE_PHASES: Final = ("quantize", "session", "parity", "audit")
MODEL_PHASES: Final = frozenset({"export", "quantize", "session", "parity"})


class VlaConvertError(OnnxConvertError):
    """A VLA `convert onnx` request that cannot be run as asked; said before anything runs."""


def vla_recipe_problem(recipes: Sequence[str]) -> str | None:
    """Why `recipes` cannot be built for a VLA policy, or None. No default, as `convert onnx`."""
    if not recipes:
        return onnx_recipe_problem(recipes)
    for recipe in recipes:
        if recipe == "int4-tuned":
            return (
                "--recipe int4-tuned is for language models; a SmolVLA policy's int4 is tuned "
                "already where the export environment sees a GPU: --recipe int4"
            )
        if recipe not in RECIPES:
            return (
                f"convert onnx builds {', '.join(RECIPES)} for a VLA policy; {recipe!r} is not "
                "one of them"
            )
    return None


# -- the request ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class VlaOnnxExportRequest:
    model: str
    output_dir: Path
    recipes: tuple[str, ...]
    timeout_s: int = DEFAULT_TIMEOUT_S
    auto_provision: bool = True
    # None is `envs.VLA`; tests hand in an environment of their own.
    env: envs.StageEnv | None = None

    def __post_init__(self) -> None:
        cleaned: list[str] = []
        for recipe in self.recipes:
            name = recipe.strip()
            if name not in cleaned:
                cleaned.append(name)
        problem = vla_recipe_problem(cleaned)
        if problem:
            raise VlaConvertError(problem)
        if not isinstance(self.timeout_s, int) or isinstance(self.timeout_s, bool):
            raise VlaConvertError(f"--timeout-s must be a whole number, not {self.timeout_s!r}")
        if self.timeout_s <= 0:
            raise VlaConvertError(f"--timeout-s must be positive, not {self.timeout_s}")
        object.__setattr__(self, "recipes", tuple(cleaned))
        object.__setattr__(self, "output_dir", output_root(self.output_dir))

    @property
    def stage_env(self) -> envs.StageEnv:
        return self.env if self.env is not None else envs.VLA

    def dir_for(self, recipe: str) -> Path:
        assert recipe in self.recipes, recipe
        return self.output_dir / recipe

    def as_dict(self) -> dict[str, Any]:
        env = self.stage_env
        return {
            "model": self.model,
            "output_dir": str(self.output_dir),
            "recipes": list(self.recipes),
            "timeout_s": self.timeout_s,
            "environment": {"name": env.name, "identity": env.identity},
        }


# -- the result -----------------------------------------------------------------------------------


@dataclass
class VlaOnnxExport:
    """One recipe: its checks, and the folder when it was published."""

    recipe: str
    checks: CheckSet
    folder: Path | None = None
    files: FolderDigest | None = None
    parity: Mapping[str, Any] | None = None
    dtype_audit: Mapping[str, Any] | None = None
    # int4: how its integers were made (`vla_litert.int4_record`); None for the other recipes.
    int4: dict[str, Any] | None = None
    limitations: list[str] = field(default_factory=list)

    @property
    def outcome(self) -> Outcome:
        return self.checks.outcome

    @property
    def published(self) -> bool:
        return self.folder is not None

    def as_dict(self) -> dict[str, Any]:
        return {
            "recipe": self.recipe,
            "outcome": self.outcome.value,
            "published": self.published,
            "folder": str(self.folder) if self.folder is not None else None,
            "shipped_bytes": self.files.total_bytes if self.files is not None else None,
            "files": self.files.as_dict() if self.files is not None else None,
            "parity": dict(self.parity) if self.parity is not None else None,
            "dtype_audit": dict(self.dtype_audit) if self.dtype_audit is not None else None,
            "int4_weights": dict(self.int4) if self.int4 is not None else None,
            "checks": self.checks.as_dict(),
            "limitations": list(self.limitations),
            "verified": False,
        }


@dataclass
class VlaOnnxExportResult:
    request: VlaOnnxExportRequest
    checks: CheckSet = field(default_factory=lambda: CheckSet(name="convert:onnx:vla"))
    policy: str | None = None
    interface: dict[str, Any] | None = None
    versions: dict[str, Any] | None = None
    source: dict[str, Any] | None = None
    exports: list[VlaOnnxExport] = field(default_factory=list)
    not_attempted: tuple[str, ...] = ()
    limitations: list[str] = field(default_factory=list)
    seconds: dict[str, float] = field(default_factory=dict)
    # The split int4's GPTQ calibrates on, or why there is none; None without int4.
    calibration: Calibration | None = None

    @property
    def outcome(self) -> Outcome:
        every = CheckSet(name="all", checks=list(self.checks.checks))
        for export in self.exports:
            every.checks.extend(export.checks.checks)
        return every.outcome

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": VLA_ONNX_SCHEMA,
            "direction": DIRECTION,
            "kind": "onnx",
            "verified": False,
            "outcome": self.outcome.value,
            "policy": self.policy,
            "interface": self.interface,
            "source": self.source,
            "versions": self.versions,
            "exports": [e.as_dict() for e in self.exports],
            "not_attempted": list(self.not_attempted),
            "request": self.request.as_dict(),
            "checks": self.checks.as_dict(),
            "limitations": list(self.limitations),
            "seconds": dict(self.seconds),
            "calibration": self.calibration.as_dict() if self.calibration is not None else None,
        }


def _add(checks: CheckSet, events: EventStream, check: Check) -> Check:
    checks.add(check)
    events.check(check)
    return check


class _RecipeStopped(Exception):
    """One recipe stopped; its check is already recorded."""


def _stop(checks: CheckSet, events: EventStream, check: Check) -> NoReturn:
    _add(checks, events, check)
    raise _RecipeStopped(check.name)


def _refuse(result: VlaOnnxExportResult, events: EventStream, detail: str) -> VlaOnnxExportResult:
    """A refusal of the request: could-not-check, nothing attempted."""
    _add(result.checks, events, Check.unchecked(REQUEST_CHECK, detail))
    result.not_attempted = tuple(result.request.recipes)
    events.stage_finished(result.outcome.value, attempted=0)
    return result


def _stopped_before_recipes(
    result: VlaOnnxExportResult, events: EventStream, check: Check
) -> VlaOnnxExportResult:
    _add(result.checks, events, check)
    result.not_attempted = tuple(result.request.recipes)
    events.stage_finished(result.outcome.value, attempted=0)
    return result


# -- what the checkpoint is -----------------------------------------------------------------------


@dataclass(frozen=True)
class PolicySource:
    """Where the LeRobot policy directory is, and the record of the run that made it."""

    root: Path
    policy_dir: Path
    record: Mapping[str, Any] | None
    config: Mapping[str, Any]
    processor_files: tuple[str, ...]


def _json_object(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def config_refusal(config: Mapping[str, Any], command: str = "convert onnx") -> str | None:
    """Why a policy with this config.json is not exported here, or None.

    Each refused setting moves work into or out of what the graph covers in a way no run here
    has checked (lerobot 0.7.0, `policies/smolvla/modeling_smolvla.py`). `command` is the
    command a refusal names: `convert onnx`, or `convert litertlm` (`vla_litert`)."""
    kind = config.get("type")
    if kind == "groot":
        # GR00T N1.7 is exported by its own rules, the same for both formats (`vla_groot`,
        # `vla_groot_onnx`).
        from litetune import vla_groot

        return vla_groot.config_refusal(config)
    if kind == "pi05":
        # π0.5 likewise (`vla_pi05`, `vla_pi05_onnx`).
        from litetune import vla_pi05

        return vla_pi05.config_refusal(config)
    if kind not in POLICY_TYPES:
        return f"the policy's config.json says type {kind!r}; {command} exports {POLICY_TYPES}"
    width = config.get("tokenizer_max_length")
    if not isinstance(width, int) or isinstance(width, bool) or width <= 0:
        return f"the policy's config.json has no usable tokenizer_max_length ({width!r})"
    features = config.get("input_features")
    if not isinstance(features, dict) or not any(
        isinstance(f, dict) and f.get("type") == "VISUAL" for f in features.values()
    ):
        return "the policy's config.json lists no VISUAL input feature; SmolVLA needs a camera"
    if config.get("empty_cameras", 0) not in (0, None):
        return (
            f"the policy pads with {config.get('empty_cameras')} empty camera(s) "
            "(empty_cameras); `prepare_images` fills them outside sample_actions, and no export "
            "with them has been checked"
        )
    if config.get("adapt_to_pi_aloha"):
        return (
            "the policy sets adapt_to_pi_aloha: its state and actions are transformed outside "
            "sample_actions, and no export with that has been checked"
        )
    rtc = config.get("rtc_config")
    if isinstance(rtc, dict) and rtc.get("enabled"):
        return (
            "the policy enables real-time chunking (rtc_config.enabled); the graph would take "
            "no previous chunk, so it would not be the policy that runs"
        )
    return None


# What the exported folder names for itself. Compared casefolded: the file systems of macOS and
# Windows are case-insensitive by default, so `Model.onnx` there is `model.onnx`.
RESERVED_NAMES: Final = frozenset(n.casefold() for n in (MODEL_FILE, DATA_FILE, REPORT_NAME))


def reserved_clashes(files: Sequence[str], reserved: frozenset[str] = RESERVED_NAMES) -> list[str]:
    """The processor paths that are, or sit under a folder named like, a file the export writes:
    their first component, casefolded (no reserved name holds a `/`)."""
    return sorted(name for name in files if name.split("/", 1)[0].casefold() in reserved)


def copy_exclusive(source: Path, target: Path) -> None:
    """Copy `source` to `target`, refusing (`FileExistsError`) a `target` that already exists,
    rather than overwriting it: two processor paths that differ only in case land on one file on
    a case-insensitive file system."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as reader, target.open("xb") as writer:
        shutil.copyfileobj(reader, writer)


def resolve_policy(
    model: Path, command: str = "convert onnx", reserved: frozenset[str] = RESERVED_NAMES
) -> tuple[PolicySource | None, str | None]:
    """The policy directory `model` names, or why it is not a VLA policy this path exports.

    `tune`'s output keeps the LeRobot policy in `policy/` beside its litetune.json; a bare
    LeRobot policy directory is its own policy directory. `command` is the command a refusal
    names and `reserved` the casefolded names the exported folder uses for itself."""
    if not is_vla_policy(model):
        return None, (
            f"{shareable_name(str(model))} is not a VLA policy: it has no litetune.json with "
            f"direction {DIRECTION!r} and no config.json of type {', '.join(POLICY_TYPES)}"
        )
    record = _json_object(model / RECORD_NAME)
    if record is not None and record.get("direction") == DIRECTION:
        policy_dir = model / POLICY_SUBDIR
        if not policy_dir.is_dir():
            return None, (
                f"its {RECORD_NAME} says it is a VLA tune output, and it has no {POLICY_SUBDIR}/ "
                "folder, where tune writes the policy"
            )
        kind = record.get("policy")
        if kind is not None and kind not in POLICY_TYPES:
            return None, (
                f"its {RECORD_NAME} names policy {kind!r}; {command} exports "
                f"{', '.join(POLICY_TYPES)}"
            )
    else:
        record, policy_dir = None, model
    config = _json_object(policy_dir / "config.json")
    if config is None:
        return None, "the policy's config.json could not be read as a JSON object"
    refused = config_refusal(config, command)
    if refused:
        return None, refused
    if not (policy_dir / "model.safetensors").is_file():
        return None, "the policy folder holds no model.safetensors"
    try:
        files = processor_files(policy_dir)
    except VlaError as exc:
        return None, (
            f"the policy's processors are incomplete ({exc}): without them nothing can normalize "
            "the graph's inputs or unnormalize its actions"
        )
    taken = reserved_clashes(files, reserved)
    if taken:
        return None, (
            f"the policy's processors declare {', '.join(taken)}, a name the exported folder "
            "uses for itself"
        )
    return PolicySource(model, policy_dir, record, config, tuple(files)), None


# A snapshot folder of the Hugging Face Hub cache, `<cache>/models--<org>--<name>/snapshots/<rev>`
# (`huggingface_hub`'s layout: the repo id with each `/` written `--`).
_HUB_CACHE_DIR = re.compile(r"models--(?P<repo>[A-Za-z0-9][\w.-]*?(?:--[\w.-]+)?)")
_WINDOWS_PATH = re.compile(r"^[A-Za-z]:|\\")
_COMMIT = re.compile(r"[0-9a-f]{40}")
# A local path with no folder name of its own to publish: `/`, `.`, `..`, `C:\`, `\\server\share`.
LOCAL_DIRECTORY: Final = "<local directory>"


def shareable_base(name: Any) -> tuple[str | None, str | None]:
    """`(name, revision)` of a policy or base as a published report may carry them: a Hub id as
    it is, with no revision; a Hub cache snapshot folder (`.../models--<org>--<name>/snapshots/
    <40-hex commit>`) as its repo id and that commit; any other local path by its last folder
    name, or `LOCAL_DIRECTORY` where it has none, with no revision. A tune output records its
    base (`vla_tune`'s `base_model`), and every GR00T base is a local directory, so a report that
    copied it would name a path on the tuning machine."""
    if not isinstance(name, str) or not name:
        return None, None
    # A base tuned on Windows and converted elsewhere: read as a Windows path wherever this runs.
    windows = _WINDOWS_PATH.search(name) is not None
    path = PureWindowsPath(name) if windows else PurePath(name)
    parts = path.parts
    if len(parts) >= 3 and parts[-2] == "snapshots" and _COMMIT.fullmatch(parts[-1]):
        found = _HUB_CACHE_DIR.fullmatch(parts[-3])
        if found is not None:
            return found["repo"].replace("--", "/"), parts[-1]
    if not windows and not is_local_path(name):
        return name, None
    leaf = path.name
    return (leaf if leaf not in ("", ".", "..") else LOCAL_DIRECTORY), None


def _source_block(source: PolicySource) -> dict[str, Any]:
    """What the folder came from, by name and digest; no local path (the folder is shared)."""

    def digest(path: Path) -> str | None:
        return digest_and_search(path, ())[0].sha256 if path.is_file() else None

    record = source.record or {}
    model, model_revision = shareable_base(str(source.root.absolute()))
    base, snapshot = shareable_base(record.get("base_model"))
    recorded = record.get("base_revision")
    return {
        "model": model,
        "model_revision": model_revision,
        "kind": "tune output" if source.record is not None else "LeRobot policy directory",
        "litetune_json_sha256": digest(source.root / RECORD_NAME),
        "policy_config_sha256": digest(source.policy_dir / "config.json"),
        "policy_weights_sha256": digest(source.policy_dir / "model.safetensors"),
        "base_model": base,
        "base_revision": recorded if isinstance(recorded, str) else snapshot,
    }


# -- the interface --------------------------------------------------------------------------------


def interface_block(raw: Mapping[str, Any]) -> dict[str, Any]:
    """The graph's interface from the numbers the script read off the loaded policy's config:
    the inputs and output `sample_actions` is exported with, and what each one holds."""
    cams = list(raw["camera_keys"])
    height, width = raw["image_hw"]
    width_lang = raw["lang_width"]
    inputs = [
        {"name": f"image{i}", "dtype": "float32", "shape": [1, 3, height, width]}
        for i in range(len(cams))
    ]
    inputs += [
        {"name": "image_mask", "dtype": "bool", "shape": [1, len(cams)]},
        {"name": "lang_tokens", "dtype": "int64", "shape": [1, width_lang]},
        {"name": "lang_mask", "dtype": "bool", "shape": [1, width_lang]},
        {"name": "state", "dtype": "float32", "shape": [1, raw["max_state_dim"]]},
        {
            "name": "noise",
            "dtype": "float32",
            "shape": [1, raw["chunk_size"], raw["max_action_dim"]],
        },
    ]
    return {
        "inputs": inputs,
        "outputs": [
            {
                "name": "actions",
                "dtype": "float32",
                "shape": [1, raw["chunk_size"], raw["max_action_dim"]],
            }
        ],
        "camera_keys": cams,
        "image_hw": [height, width],
        "lang_width": width_lang,
        "tokenizer": raw.get("tokenizer"),
        "pad_language_to": raw.get("pad_language_to"),
        "state_dim": raw.get("state_dim"),
        "action_dim": raw.get("action_dim"),
        "max_state_dim": raw["max_state_dim"],
        "max_action_dim": raw["max_action_dim"],
        "chunk_size": raw["chunk_size"],
        "n_action_steps": raw.get("n_action_steps"),
        "num_steps": raw.get("num_steps"),
        "opset": OPSET,
        "images": (
            "image{i} is camera_keys[i], float32 in [-1, 1], resized with padding to image_hw "
            "(SmolVLAPolicy.prepare_images); image_mask is True for a present camera"
        ),
        "language": (
            "lang_tokens and lang_mask as the policy's preprocessor writes them, padded to "
            "lang_width; an instruction longer than lang_width would be truncated"
        ),
        "state": "normalized by the preprocessor, zero-padded to max_state_dim",
        "noise": "the flow-matching start, standard normal; the same noise gives the same actions",
        "actions": (
            "normalized, padded to max_action_dim, before the postprocessor; the first "
            "action_dim columns are the action"
        ),
    }


_RAW_INTEGERS: Final = ("lang_width", "max_state_dim", "max_action_dim", "chunk_size")


def raw_interface_problem(raw: Any) -> str | None:
    """Why the script's interface numbers are not usable, or None."""
    if not isinstance(raw, dict):
        return "the script's answer has no interface"
    cams = raw.get("camera_keys")
    if not (isinstance(cams, list) and cams and all(isinstance(c, str) for c in cams)):
        return "the script's interface lists no camera keys"
    hw = raw.get("image_hw")
    if not (
        isinstance(hw, list)
        and len(hw) == 2
        and all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in hw)
    ):
        return f"the script's interface has image_hw {hw!r}"
    for key in _RAW_INTEGERS:
        value = raw.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            return f"the script's interface has {key} {value!r}"
    return None


def interface_check(raw: Mapping[str, Any], config: Mapping[str, Any]) -> Check:
    """The exported language width against the policy's own `tokenizer_max_length`."""
    wanted = config.get("tokenizer_max_length")
    got = raw["lang_width"]
    if got != wanted:
        return Check.failed(
            INTERFACE_CHECK,
            f"the graph takes {got} language tokens and the policy's tokenizer_max_length is "
            f"{wanted}; a narrower export truncates instructions the policy reads whole",
        )
    return Check.passed(
        INTERFACE_CHECK,
        f"{len(raw['camera_keys'])} camera(s) at {raw['image_hw'][0]}x{raw['image_hw'][1]}, "
        f"language {got} tokens (tokenizer_max_length), state {raw['max_state_dim']}, actions "
        f"{raw['chunk_size']}x{raw['max_action_dim']}",
    )


# -- verdicts on the script's answer --------------------------------------------------------------


def _count(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def unquantized_limitation(recipe: str, audit: Any) -> str | None:
    """The sentence naming the weight initializers an int8 graph leaves unquantized, in
    float32, by the operator that reads them (`float_weights_by_op`, the script's
    `WEIGHT_READERS`), or None. MatMulNBitsQuantizer takes MatMul only (onnxruntime 1.32.0)."""
    by_op = audit.get("float_weights_by_op") if isinstance(audit, dict) else None
    if recipe != "int8" or not isinstance(by_op, dict) or not any(by_op.values()):
        return None
    shown = "; ".join(
        f"{op}: {', '.join(map(str, names[:5]))}" + (" ..." if len(names) > 5 else "")
        for op, names in sorted(by_op.items())
        if isinstance(names, list) and names
    )
    return (
        f"weight initializers left unquantized, in float32, in the int8 graph ({shown}); ONNX "
        "Runtime's MatMulNBitsQuantizer quantizes MatMul only"
    )


def _number(value: Any) -> TypeGuard[int | float]:
    return isinstance(value, int | float) and not isinstance(value, bool)


def parity_verdict(recipe: str, parity: Any, interface: Mapping[str, Any]) -> Check:
    """The parity block as a check. Failed for a graph whose inputs or output are not the
    interface, or whose output is not finite; could-not-check when the torch side itself is not
    finite or the block does not say what it compared. Otherwise passed, numbers recorded and
    no threshold applied."""
    name = PARITY_CHECK.format(recipe=recipe)
    if not isinstance(parity, dict):
        return Check.unchecked(name, "the script's answer has no parity block")
    observed_in, observed_out = parity.get("ort_inputs"), parity.get("ort_outputs")
    if not (isinstance(observed_in, list) and isinstance(observed_out, list)):
        return Check.unchecked(name, "the parity block does not say what the graph takes")
    if observed_in != interface["inputs"]:
        return Check.failed(
            name,
            "the graph's inputs are not the interface (names, dtypes or shapes differ)",
            observed={"graph": observed_in, "interface": interface["inputs"]},
        )
    if observed_out != interface["outputs"]:
        return Check.failed(
            name,
            "the graph's output is not the interface (name, dtype or shape differ)",
            observed={"graph": observed_out, "interface": interface["outputs"]},
        )
    if parity.get("shape") != interface["outputs"][0]["shape"]:
        return Check.failed(
            name,
            f"ONNX Runtime returned actions of shape {parity.get('shape')}, not "
            f"{interface['outputs'][0]['shape']}",
        )
    fields = ("probe_inputs", "max_abs", "mean_abs", "reference_mean_abs")
    if not all(_number(parity.get(k)) for k in fields) or not isinstance(
        parity.get("finite"), bool
    ):
        return Check.unchecked(name, "the parity block does not say what it compared")
    if parity.get("reference_finite") is not True:
        return Check.unchecked(name, "the torch reference's actions are not finite")
    if not parity["finite"] or not all(math.isfinite(parity[k]) for k in ("max_abs", "mean_abs")):
        return Check.failed(name, "ONNX Runtime returned actions that are not finite")
    return Check.passed(
        name,
        f"ONNX Runtime CPU against torch CPU fp32 on {parity['probe_inputs']} seeded random "
        f"inputs, same noise, over the first {parity.get('action_dims')} action columns: max "
        f"|Δ| {parity['max_abs']:.3g}, mean |Δ| {parity['mean_abs']:.3g} (mean |action| "
        f"{parity['reference_mean_abs']:.3g}, normalized units); recorded, no threshold",
    )


# Weights MatMuls of the int8 graph may still read in float: none. A weight MatMulNBitsQuantizer
# is shown not to take would be named here, with the reason.
FLOAT_WEIGHTS_ALLOWED: tuple[str, ...] = ()


def _int8_verdict(name: str, audit: Mapping[str, Any], quant: int, shown: str) -> Check | None:
    """int8's part of `audit_verdict`: None when the file is what the recipe writes."""
    by_type = audit["quant_ops_by_type"]
    nbits = by_type.get("MatMulNBits", 0)
    if nbits == 0:
        return Check.failed(
            name,
            f"requested int8, wrote float: 0 MatMulNBits node(s) in the written graph "
            f"(initializers: {shown}; {quant} quantization operator(s) in all)",
            observed=dict(audit),
        )
    if quant != nbits:
        others = ", ".join(f"{k} {v}" for k, v in sorted(by_type.items()) if k != "MatMulNBits")
        return Check.failed(
            name,
            f"requested int8, which is MatMulNBits alone, and the written graph also has {others}",
            observed=dict(audit),
        )
    eligible, written = audit.get("eligible_matmuls"), audit.get("matmul_nbits")
    left, by_bits = audit.get("float_matmuls"), audit.get("matmul_nbits_by_bits")
    by_block, by_op = audit.get("matmul_nbits_by_block"), audit.get("float_weights_by_op")
    by_level = audit.get("matmul_nbits_by_accuracy_level")
    if not (
        _count(eligible)
        and eligible > 0
        and _count(written)
        and isinstance(left, list)
        and isinstance(by_bits, dict)
        and isinstance(by_block, dict)
        and isinstance(by_level, dict)
        and isinstance(by_op, dict)
        and isinstance(audit.get("constant_gemms"), list)
        and _count(audit.get("subgraphs"))
    ):
        return Check.unchecked(
            name, "the dtype audit does not say which of the fp32 graph's MatMuls it quantized"
        )
    if audit["subgraphs"]:
        return Check.unchecked(
            name,
            f"the fp32 graph holds {audit['subgraphs']} subgraph(s) or local function(s), and the "
            "int8 audit counts the MatMuls of the main graph only, so it cannot say every one "
            "of them was quantized; int8 is not published for such a graph",
            observed=dict(audit),
        )
    left = [w for w in left if w not in FLOAT_WEIGHTS_ALLOWED]
    if left:
        shown_left = ", ".join(map(str, left[:5])) + (" ..." if len(left) > 5 else "")
        return Check.failed(
            name,
            f"requested int8, and MatMuls of the written graph still read {len(left)} constant "
            f"weight(s) in float: {shown_left}",
            observed=dict(audit),
        )
    bits, block = str(INT8_NBITS["bits"]), str(INT8_NBITS["block_size"])
    level = str(INT8_NBITS["accuracy_level"])
    if (
        written != eligible
        or by_bits != {bits: written}
        or by_block != {block: written}
        or by_level != {level: written}
    ):
        return Check.failed(
            name,
            f"requested int8, and the written graph has {written} MatMulNBits node(s) (by bits: "
            f"{by_bits}; by block size: {by_block}; by accuracy level: {by_level}) for the fp32 "
            f"graph's {eligible} MatMuls that read an initializer, directly or through a "
            f"Transpose, where each must be one {bits}-bit MatMulNBits in blocks of {block} at "
            f"accuracy level {level}",
            observed=dict(audit),
        )
    return None


def audit_verdict(recipe: str, audit: Any, tuned: bool = False) -> Check:
    """The written file's operators and weights against the recipe. int8 must be MatMulNBits
    alone, one 8-bit MatMulNBits for each of the fp32 graph's MatMuls that reads a constant
    weight, directly or through a Transpose (`eligible_matmuls`), and no MatMul of the written
    graph may still read a constant weight in float (`float_matmuls`) but those
    `FLOAT_WEIGHTS_ALLOWED` names; a file without them is the failure arXiv 2609.14146 found in
    another tool. fp32 with any quantization operator is the converse. `tuned`: int4 is every
    weight at 4 bits in blocks of `TUNED_ONNX_BLOCK` (`vla_int4_tune`)."""
    name = AUDIT_CHECK.format(recipe=recipe)
    if not isinstance(audit, dict):
        return Check.unchecked(name, "the script's answer has no dtype audit")
    quant, by_dtype = audit.get("quant_ops"), audit.get("initializers_by_dtype")
    by_type = audit.get("quant_ops_by_type")
    if not (
        _count(quant)
        and isinstance(by_dtype, dict)
        and isinstance(by_type, dict)
        and all(_count(v) for v in (*by_dtype.values(), *by_type.values()))
    ):
        return Check.unchecked(name, "the dtype audit does not say what the file holds")
    shown = ", ".join(f"{k} {v}" for k, v in sorted(by_dtype.items())) or "none"
    if recipe == "int8":
        wrong = _int8_verdict(name, audit, quant, shown)
        if wrong is not None:
            return wrong
        return Check.passed(
            name,
            f"{audit['matmul_nbits']} {INT8_NBITS['bits']}-bit MatMulNBits at accuracy level "
            f"{INT8_NBITS['accuracy_level']} for the fp32 graph's {audit['eligible_matmuls']} "
            "MatMuls that read an initializer, directly or through a Transpose; none of those "
            "left float; "
            f"initializers: {shown}",
        )
    if recipe == "fp32" and quant > 0:
        return Check.failed(
            name,
            f"requested fp32, wrote {quant} quantization operator(s) (initializers: {shown})",
            observed=dict(audit),
        )
    if recipe == "fp16" and (quant > 0 or by_dtype.get("FLOAT16", 0) == 0):
        return Check.failed(
            name,
            f"requested fp16, wrote {by_dtype.get('FLOAT16', 0)} FLOAT16 initializer(s) and "
            f"{quant} quantization operator(s) (initializers: {shown})",
            observed=dict(audit),
        )
    nbits = by_type.get("MatMulNBits", 0)
    if recipe == "int4" and (nbits == 0 or quant != nbits):
        return Check.failed(
            name,
            f"requested int4, wrote {nbits} MatMulNBits node(s) among {quant} quantization "
            f"operator(s), where int4 is MatMulNBits alone (initializers: {shown})",
            observed=dict(audit),
        )
    if recipe in ("fp16", "int4"):
        expected, left = audit.get("quantizable_weights"), audit.get("float_weights")
        if not (_count(expected) and expected > 0 and isinstance(left, list)):
            return Check.unchecked(
                name, f"the dtype audit does not say which MatMul/Gemm weights {recipe} holds"
            )
        if left:
            shown_left = ", ".join(map(str, left[:5])) + (" ..." if len(left) > 5 else "")
            return Check.failed(
                name,
                f"requested {recipe}, and {len(left)} of the fp32 graph's {expected} MatMul/Gemm "
                f"weights are still float32: {shown_left}",
                observed=dict(audit),
            )
    if recipe == "int4":
        by_bits = audit.get("matmul_nbits_by_bits")
        by_block = audit.get("matmul_nbits_by_block")
        if not (isinstance(by_bits, dict) and all(_count(v) for v in by_bits.values())):
            return Check.unchecked(
                name, "the dtype audit does not say the bit-widths of int4's MatMulNBits"
            )
        if not (isinstance(by_block, dict) and all(_count(v) for v in by_block.values())):
            return Check.unchecked(
                name, "the dtype audit does not say the block sizes of int4's MatMulNBits"
            )
        if (
            sum(by_bits.values()) != nbits
            or not set(by_bits) <= ({"4"} if tuned else {"4", "8"})
            or by_bits.get("4", 0) == 0
        ):
            return Check.failed(
                name,
                f"requested int4, and the written graph's {nbits} MatMulNBits node(s) have "
                f"unexpected bit-widths (by bits: {by_bits}), where int4 requires 4-bit nodes "
                f"{'only' if tuned else 'and 8-bit nodes only'}",
                observed=dict(audit),
            )
        block = vla_int4_tune.TUNED_ONNX_BLOCK if tuned else INT4_BLOCK
        if by_block != {str(block): nbits}:
            return Check.failed(
                name,
                f"requested int4 in blocks of {block}, and the written graph's MatMulNBits "
                f"node(s) have block sizes {by_block}",
                observed=dict(audit),
            )
        prot = f", {by_bits['8']} 8-bit" if by_bits.get("8") else ""
        return Check.passed(
            name,
            f"{by_bits['4']} 4-bit{prot} MatMulNBits in blocks of {block}; "
            f"initializers: {shown}",
        )
    return Check.passed(name, f"{quant} quantization operator(s); initializers: {shown}")


def fold_verdict(recipe: str, fold: Any) -> Check:
    """int8's fold as a check: the Transposes of initializers folded before quantizing, and the
    folded fp32 graph against the fp32 graph (the script's `fold_parity`). Failed when they
    differ by more than `FOLD_TOLERANCE` or are not finite; could-not-check when the answer does
    not say."""
    name = FOLD_CHECK.format(recipe=recipe)
    parity = fold.get("parity") if isinstance(fold, dict) else None
    if not isinstance(parity, dict):
        return Check.unchecked(name, "the script's answer does not say what folding did")
    count, probes, worst = (
        fold.get("transposes_folded"),
        parity.get("probe_inputs"),
        parity.get("max_abs"),
    )
    finite = parity.get("finite")
    if not (_count(count) and _count(probes) and _number(worst) and isinstance(finite, bool)):
        return Check.unchecked(name, "the fold's comparison does not say what it compared")
    if probes != PARITY_INPUTS:
        return Check.unchecked(
            name, f"the fold was compared on {probes} inputs, not the {PARITY_INPUTS} parity inputs"
        )
    if not finite or not math.isfinite(worst):
        return Check.failed(
            name,
            f"folding {count} Transpose(s) of initializers gave actions that are not finite",
            observed=dict(fold),
        )
    if parity.get("within") is not True or worst > FOLD_TOLERANCE:
        return Check.failed(
            name,
            f"folding {count} Transpose(s) of initializers changed the fp32 graph's actions by "
            f"up to {worst:.3g} on {probes} parity inputs, beyond {FOLD_TOLERANCE:.3g}",
            observed=dict(fold),
        )
    return Check.passed(
        name,
        f"{count} Transpose(s) of initializers folded into constant weights before quantizing; "
        f"the folded fp32 graph against the fp32 graph in ONNX Runtime CPU on {probes} parity "
        f"inputs: max |Δ| {worst:.3g} (bound {FOLD_TOLERANCE:.3g})" + _quantizer_notes(fold),
    )


def _quantizer_notes(fold: Mapping[str, Any]) -> str:
    """What the quantizer warned of or skipped (the script's `Notes`), for the fold's line: every
    warning and error, then the skip lines it kept and how many more there were."""
    warnings, skips = fold.get("quantizer_warnings"), fold.get("quantizer_skips")
    said = [
        *(warnings if isinstance(warnings, list) else []),
        *(skips if isinstance(skips, list) else []),
    ]
    if not said:
        return ""
    dropped = fold.get("quantizer_skips_dropped")
    more = f" ({dropped} more skip line(s) not kept)" if _count(dropped) and dropped else ""
    return "; the quantizer said: " + " | ".join(map(str, said)) + more


def int4_verdict(recipe: str, record: Mapping[str, Any]) -> Check:
    """The file must hold the packed integers and scales the script computed, every one (the
    script's `file_check`); a file that does not fails. Rounded to nearest passes, saying why,
    with the caveat that turns the check's line into `!`."""
    name = INT4_CHECK.format(recipe=recipe)
    held = record.get("file_check")
    if not isinstance(held, dict):
        return Check.unchecked(
            name, "the script did not compare the file with the weights it wrote"
        )
    weights, equal, differ = held.get("weights"), held.get("equal"), held.get("differ")
    if not (_count(weights) and _count(equal) and isinstance(differ, list)):
        return Check.unchecked(name, "the script's comparison does not say what it compared")
    if differ or equal != weights or weights == 0:
        shown = ", ".join(map(str, differ[:5])) + (" ..." if len(differ) > 5 else "")
        return Check.failed(
            name,
            f"{MODEL_FILE} holds {equal} of the {weights} packed weights the script wrote"
            + (f"; differ or missing: {shown}" if differ else ""),
        )
    without = record.get("weights_without_layer")
    if not isinstance(without, list):
        return Check.unchecked(name, "the script's account does not list the unmatched weights")
    from litetune.vla_litert import protected_missing

    lost = record.get("protected_missing")
    lost_note = protected_missing(lost) if isinstance(lost, list) and lost else None
    protected = record.get("protected_weights")
    kept_note = (
        f"; {len(protected)} weight(s) kept at 8 bits"
        if isinstance(protected, list) and protected
        else ""
    )
    unmatched = (
        f"; {len(without)} weight(s) no single torch layer equals, rounded to nearest"
        if without
        else ""
    )
    if record.get("method") != int4_gptq.GPTQ:
        reason = record.get("reason")
        return dataclasses.replace(
            Check.passed(
                name,
                f"{weights} weights in MatMulNBits, rounded to nearest, GPTQ skipped: {reason}"
                + kept_note
                + unmatched,
            ),
            caveat=_joined(
                int4_gptq.rounded_caveat(reason if isinstance(reason, str) else None), lost_note
            ),
        )
    rounded = record.get("weights_rounded")
    frames, episodes = record.get("frames"), record.get("episodes")
    if not (isinstance(rounded, list) and _count(frames) and _count(episodes)):
        return Check.unchecked(name, "the script's GPTQ account does not say what GPTQ ran on")
    passed = Check.passed(
        name,
        f"{weights} weights in MatMulNBits, the file holding each as written; by GPTQ on "
        f"{frames} frames of {episodes} training episodes of {record.get('tasks')} task(s)"
        + kept_note
        + (f"; {len(rounded)} rounded to nearest, never reached" if rounded else "")
        + unmatched
        + vla_int4_tune.tuning_note(record),
    )
    left = len(rounded) + len(without)
    some = int4_gptq.rounded_caveat(partly_rounded(left, weights)) if left else None
    if not (some or lost_note):
        return passed
    return dataclasses.replace(passed, caveat=_joined(some, lost_note))


def _joined(*said: str | None) -> str:
    return "; ".join(x for x in said if x)


def partly_rounded(left: int, weights: Any) -> str:
    return f"{left} of the {weights} weights, which GPTQ had no input statistics for"


def rounded_limitation(record: Mapping[str, Any]) -> str | None:
    """The limitation a recipe's report carries when any int4 weight was rounded to nearest:
    all of them (no GPTQ, with the reason) or some (never reached, or no single layer)."""
    if record.get("method") != int4_gptq.GPTQ:
        said = f"int4 weights were rounded to nearest, not computed by GPTQ: {record.get('reason')}"
    else:
        rounded, without = record.get("weights_rounded"), record.get("weights_without_layer")
        left = (len(rounded) if isinstance(rounded, list) else 0) + (
            len(without) if isinstance(without, list) else 0
        )
        if not left:
            return None
        weights = (record.get("file_check") or {}).get("weights")
        some = partly_rounded(left, weights)
        said = f"int4 weights rounded to nearest, not computed by GPTQ: {some}"
    return f"{said}. {ROUNDED_COST}"


# What GPTQ is for (MEASUREMENTS.md, "Task success in LIBERO" and "int4 with int8 layers").
ROUNDED_COST: Final = (
    "With every weight rounded to int4, lerobot/smolvla_libero lost 0.3725 of its LIBERO task "
    "success in convert litertlm's file; by GPTQ int4 costs nothing that resolves (MEASUREMENTS.md)"
)


def _reason(text: Any, tail: int = 900) -> str:
    """The script's reason, `<error>\\n<traceback>`, cut to its first line and the traceback's
    end: the error itself leads, and the frame that raised it stays."""
    text = str(text)
    head, _, rest = text.partition("\n")
    if len(text) <= len(head) + tail + 1:
        return text
    return f"{head[:600]}\n…{rest[-tail:]}"


def _phase_check(name: str, answer: Mapping[str, Any], what: str) -> Check:
    """A stopped phase as a check: failed when the phase is about the policy or the graph,
    could-not-check when it is about the environment or the harness."""
    phase = answer.get("phase")
    reason = _reason(answer.get("reason"))
    if phase in MODEL_PHASES:
        return Check.failed(name, f"{what} stopped at {phase}: {reason}")
    return Check.unchecked(name, f"{what} stopped at {phase!r}, not at the policy: {reason}")


# -- the run --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Staging:
    root: Path

    def out(self, recipe: str) -> Path:
        return self.root / recipe

    @property
    def script(self) -> Path:
        return self.root / SCRIPT_NAME

    @property
    def spec(self) -> Path:
        return self.root / "spec.json"

    @property
    def answer(self) -> Path:
        return self.root / "answer.json"


def run_vla_onnx_export(
    request: VlaOnnxExportRequest, events: EventStream | None = None
) -> VlaOnnxExportResult:
    """Export, check and publish every requested recipe. Raises nothing about the policy: every
    refusal and failure is a check in the result, and a recipe is published only when its own
    checks passed."""
    envs.forget_reported_drops()
    events = events or EventStream(echo_json=False)
    events.stage_started("convert-onnx-vla", model=request.model, recipes=list(request.recipes))
    result = VlaOnnxExportResult(request=request)
    env = request.stage_env

    if not env.ready:
        refusal = env.refusal()
        if refusal:
            return _refuse(result, events, refusal)
    model = Path(request.model)
    if not model.is_dir():
        return _refuse(
            result,
            events,
            f"convert onnx reads a local policy directory, and {shareable_name(request.model)} "
            "is not one (a Hub id is not downloaded here)",
        )
    source, refused = resolve_policy(model)
    if refused or source is None:
        return _refuse(result, events, refused or "not a VLA policy")
    result.policy = str(source.config["type"])
    for recipe in request.recipes:
        target = request.dir_for(recipe)
        if target.exists() or target.is_symlink():
            return _refuse(
                result,
                events,
                f"{target} already exists; nothing is written over it. Use another --output-dir",
            )
    if "int4" in request.recipes:
        try:
            vla_int4_tune.tuning_spec(request.timeout_s)
        except DeviceSettingError as exc:
            return _refuse(result, events, str(exc))
    _add(
        result.checks,
        events,
        Check.passed(
            REQUEST_CHECK,
            f"{result.policy} policy ({shareable_name(request.model)}), recipes "
            f"{', '.join(request.recipes)}",
        ),
    )
    try:
        result.source = _source_block(source)
    except OSError as exc:
        logger.exception("could not hash the policy files of %s", source.policy_dir)
        return _refuse(result, events, f"the policy's files could not be read: {exc}")
    if "int4" in request.recipes:
        # Here, not at the top: vla_litert imports this module.
        from litetune.vla_litert import calibration_of

        result.calibration = calibration_of(request.model, None, none_given="")

    try:
        if request.auto_provision:
            env.provision(events=events)
    except Exception as exc:  # noqa: BLE001 -- a provisioning failure is a check, not a crash
        logger.exception("provisioning %s failed", env.name)
        return _stopped_before_recipes(
            result, events, Check.unchecked(ENV_CHECK, f"{env.name}: {type(exc).__name__}: {exc}")
        )
    if not env.ready:
        return _stopped_before_recipes(
            result,
            events,
            Check.unchecked(ENV_CHECK, f"environment {env.name!r} {env.unready_detail}"),
        )
    _add(result.checks, events, Check.passed(ENV_CHECK, f"{env.name} ({env.identity}) ready"))
    try:
        request.output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.exception("could not make %s", request.output_dir)
        return _stopped_before_recipes(
            result,
            events,
            Check.unchecked(OUTPUT_CHECK, f"{request.output_dir} could not be made: {exc}"),
        )
    staging = _Staging(request.output_dir / f".vla.partial-{os.getpid()}")
    try:
        staging.root.mkdir()
    except OSError as exc:
        logger.exception("could not make the staging folder %s", staging.root)
        return _stopped_before_recipes(
            result,
            events,
            Check.unchecked(OUTPUT_CHECK, f"the staging folder could not be made: {exc}"),
        )
    try:
        answer = _run_script(request, result, source, staging, events)
        if answer is not None:
            for recipe in request.recipes:
                export = VlaOnnxExport(
                    recipe=recipe, checks=CheckSet(name=f"convert:onnx:vla:{recipe}")
                )
                result.exports.append(export)
                _finish_one(request, result, source, export, answer, staging, events)
        else:
            result.not_attempted = tuple(request.recipes)
    finally:
        _remove_staging(result, staging)
    events.stage_finished(result.outcome.value, attempted=len(result.exports))
    return result


def _remove_staging(result: VlaOnnxExportResult, staging: _Staging) -> None:
    if not staging.root.exists():
        return
    try:
        shutil.rmtree(staging.root)
    except OSError as exc:
        logger.exception("the staging folder %s was not removed", staging.root)
        result.limitations.append(f"the staging folder {staging.root} was not removed: {exc}")


def script_spec(
    request: VlaOnnxExportRequest,
    source: PolicySource,
    staging: _Staging,
    result_calibration: Calibration | None = None,
) -> dict[str, Any]:
    """What the script is told: the policy, where each recipe goes, the parity draw, int8's
    MatMulNBits settings and fold tolerance, and for int4 the frames GPTQ calibrates on
    (`vla_litert.calibration_spec`) or why there are none. The fp32 export is always written
    (every other recipe is made from it) and is discarded with the staging folder when fp32 was
    not asked for."""
    from litetune.vla_litert import PROTECTED_INT8, calibration_spec

    dirs = {r: str(staging.out(r)) for r in ("fp32", *request.recipes)}
    calibration = (
        calibration_spec(result_calibration, source.policy_dir, request.timeout_s)
        if result_calibration is not None
        else None
    )
    return {
        "policy": str(source.policy_dir.absolute()),
        "recipes": list(request.recipes),
        "dirs": dirs,
        "opset": OPSET,
        "probe_inputs": PARITY_INPUTS,
        "seed": PARITY_SEED,
        "int8": dict(INT8_NBITS),
        "fold_tolerance": FOLD_TOLERANCE,
        "block": INT4_BLOCK,
        "tuned_block": vla_int4_tune.TUNED_ONNX_BLOCK,
        "tuned_float": str(staging.out("_tuned_float")),
        "protected_layers": list(PROTECTED_INT8),
        "half_min_elements": HALF_MIN_ELEMENTS,
        "calibration": calibration,
        "calibration_reason": (
            result_calibration.detail if result_calibration is not None else None
        ),
        "answer": str(staging.answer),
    }


def _run_script(
    request: VlaOnnxExportRequest,
    result: VlaOnnxExportResult,
    source: PolicySource,
    staging: _Staging,
    events: EventStream,
) -> dict[str, Any] | None:
    """Run the export script; its answer when the export itself got through, else None with the
    reason recorded as a check on the result."""
    staging.script.write_text(export_script(), encoding="utf-8")
    # The GPTQ arithmetic, imported by the script from beside it (`int4_gptq.CORE_FILE`).
    shutil.copyfile(int4_gptq.CORE_FILE, staging.root / int4_gptq.CORE_FILE.name)
    staging.spec.write_text(
        json.dumps(script_spec(request, source, staging, result.calibration)), encoding="utf-8"
    )
    events.note(
        f"exporting {', '.join(request.recipes)} in {request.stage_env.name}",
        recipes=list(request.recipes),
    )
    started = time.monotonic()
    try:
        proc = request.stage_env.run(
            ["python", str(staging.script), str(staging.spec)], timeout=request.timeout_s
        )
    except subprocess.TimeoutExpired:
        _add(
            result.checks,
            events,
            Check.unchecked(EXPORT_CHECK, f"no result within {request.timeout_s}s"),
        )
        return None
    except OSError as exc:
        logger.exception("the export script could not be started")
        _add(
            result.checks,
            events,
            Check.unchecked(
                EXPORT_CHECK, f"the export script could not be started: {type(exc).__name__}: {exc}"
            ),
        )
        return None
    result.seconds["script"] = round(time.monotonic() - started, 3)
    said = (proc.stderr or "").strip()[-600:] or "no stderr"
    reading = read_returncode(proc.returncode)
    if not reading.conclusive:
        _add(
            result.checks,
            events,
            Check.unchecked(EXPORT_CHECK, f"{reading.describe('the export script')}: {said}"),
        )
        return None
    if proc.returncode != 0:
        _add(
            result.checks,
            events,
            Check.unchecked(EXPORT_CHECK, f"the export script exited {proc.returncode}: {said}"),
        )
        return None
    try:
        answer = json.loads(staging.answer.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        _add(
            result.checks,
            events,
            Check.unchecked(
                EXPORT_CHECK, f"the export script exited 0 with no readable answer ({exc}): {said}"
            ),
        )
        return None
    if not isinstance(answer, dict):
        _add(
            result.checks,
            events,
            Check.unchecked(EXPORT_CHECK, f"the export script's answer is not an object: {said}"),
        )
        return None
    versions = answer.get("versions")
    result.versions = dict(versions) if isinstance(versions, dict) else None
    if answer.get("ok") is not True:
        _add(result.checks, events, _phase_check(EXPORT_CHECK, answer, "the export"))
        return None
    raw = answer.get("interface")
    problem = raw_interface_problem(raw)
    if problem or not isinstance(raw, dict):
        _add(result.checks, events, Check.unchecked(EXPORT_CHECK, problem or "no interface"))
        return None
    seconds = answer.get("export_seconds")
    if _number(seconds):
        result.seconds["export_fp32"] = float(seconds)
    _add(
        result.checks,
        events,
        Check.passed(
            EXPORT_CHECK,
            f"torch.onnx.export (dynamo, opset {OPSET}) of sample_actions"
            + (f" in {seconds:.0f}s" if _number(seconds) else ""),
        ),
    )
    result.interface = interface_block(raw)
    checked = _add(result.checks, events, interface_check(raw, source.config))
    if checked.outcome is not Outcome.PASSED:
        return None
    return answer


def _finish_one(
    request: VlaOnnxExportRequest,
    result: VlaOnnxExportResult,
    source: PolicySource,
    export: VlaOnnxExport,
    answer: Mapping[str, Any],
    staging: _Staging,
    events: EventStream,
) -> None:
    """Check, assemble and publish one recipe. Every outcome is a check on `export`."""
    recipe = export.recipe
    try:
        out = _built(export, answer, staging, events)
        got = answer["recipes"][recipe]
        export.parity, export.dtype_audit = got.get("parity"), got.get("dtype_audit")
        if recipe == "int4":
            from litetune.vla_litert import int4_record

            export.int4 = int4_record(got, result.calibration)
            held = int4_verdict(recipe, export.int4)
            if held.outcome is not Outcome.PASSED:
                _stop(export.checks, events, held)
            _add(export.checks, events, held)
            from litetune.vla_litert import protected_missing

            missing = export.int4.get("protected_missing")
            if isinstance(missing, list) and missing:
                export.limitations.append(protected_missing(missing))
            said = rounded_limitation(export.int4)
            if said:
                export.limitations.append(said)
        assert result.interface is not None
        verdicts = [
            parity_verdict(recipe, export.parity, result.interface),
            audit_verdict(
                recipe, export.dtype_audit, tuned=vla_int4_tune.tuned(export.int4) is not None
            ),
        ]
        if recipe == "int8":
            verdicts.insert(0, fold_verdict(recipe, got.get("fold")))
        for check in verdicts:
            if check.outcome is not Outcome.PASSED:
                _stop(export.checks, events, check)
            _add(export.checks, events, check)
        left = unquantized_limitation(recipe, export.dtype_audit)
        if left:
            export.limitations.append(left)
        # Exactly the policy's processor files (`vla_dataset.processor_files`), in their layout:
        # a declared artifact directory such as `tokenizer/` is what `make_pre_post_processors`
        # requires next to the configs (lerobot 0.7.0 processor/pipeline.py:1088-1092).
        for name in source.processor_files:
            copy_exclusive(source.policy_dir / name, out / name)
        needles = local_paths(
            request.model,
            source.policy_dir,
            staging.root,
            request.output_dir,
            *(result.calibration.local() if result.calibration is not None else ()),
        )
        files = _checked_files(export, events, out, needles)
        report = folder_report(request, result, export, got, answer.get("scrubbed"), files, needles)
        _publish(request, export, events, out, files, report, needles)
    except _RecipeStopped:
        pass
    except Exception as exc:  # noqa: BLE001 -- one recipe's fault must not lose the others'
        logger.exception("finishing %s stopped", recipe)
        _add(
            export.checks,
            events,
            Check.unchecked(
                FOLDER_CHECK.format(recipe=recipe),
                f"{type(exc).__name__}: {exc}; nothing published",
            ),
        )


BUILT_HOW: Final[Mapping[str, str]] = {
    "fp32": "torch.onnx.export, dynamo, external data",
    "fp16": "the fp32 export with its float32 initializers of at least "
    f"{HALF_MIN_ELEMENTS} values in float16, each read through a Cast to float32, external data",
    "int8": "the fp32 export with its Transposes of initializers folded, every MatMul with a "
    "constant weight in MatMulNBits (8 bits, symmetric, blocks of "
    f"{INT8_NBITS['block_size']}, accuracy_level {INT8_NBITS['accuracy_level']}: int8 compute "
    "inside each MatMulNBits, float32 everywhere else), external data",
    "int4": "the fp32 export with every constant MatMul/Gemm weight in MatMulNBits (4 bits, "
    f"symmetric, blocks of {INT4_BLOCK}, the layers PROTECTED_INT8 "
    "names at 8 bits) and its other large initializers in float16, external data",
}
BUILT_TUNED_INT4: Final = (
    "the tuned policy's export with every constant MatMul/Gemm weight in MatMulNBits (4 bits, "
    f"blocks of {vla_int4_tune.TUNED_ONNX_BLOCK}, a zero point each), its token table in int8 by "
    "rows and its other large initializers in float16, external data"
)


def _built(
    export: VlaOnnxExport, answer: Mapping[str, Any], staging: _Staging, events: EventStream
) -> Path:
    name = BUILD_CHECK.format(recipe=export.recipe)
    recipes = answer.get("recipes")
    got = recipes.get(export.recipe) if isinstance(recipes, dict) else None
    if not isinstance(got, dict):
        _stop(
            export.checks,
            events,
            Check.unchecked(name, f"the export script's answer says nothing of {export.recipe}"),
        )
    if got.get("ok") is not True:
        _stop(export.checks, events, _phase_check(name, got, f"{export.recipe}"))
    out = staging.out(export.recipe)
    missing = [n for n in (MODEL_FILE, DATA_FILE) if not (out / n).is_file()]
    if missing:
        _stop(
            export.checks,
            events,
            Check.failed(name, f"the script reported {export.recipe} and wrote no {missing}"),
        )
    tuned = vla_int4_tune.tuned(got.get("int4_weights"))
    how = BUILT_TUNED_INT4 if export.recipe == "int4" and tuned else BUILT_HOW[export.recipe]
    _add(export.checks, events, Check.passed(name, how))
    return out


def _checked_files(
    export: VlaOnnxExport, events: EventStream, out: Path, needles: Sequence[bytes]
) -> FolderDigest:
    name = FOLDER_CHECK.format(recipe=export.recipe)
    files, leaks = folder_digests(out, needles)
    if leaks:
        # Which file, never which path: the path is what must not travel.
        _stop(
            export.checks,
            events,
            Check.failed(
                name,
                f"{', '.join(sorted(leaks))} name a local path (the policy's, the output "
                "folder's or the home folder's); nothing was published",
            ),
        )
    _add(export.checks, events, Check.passed(name, f"{len(files)} files, no local path in any"))
    return files


def folder_report(
    request: VlaOnnxExportRequest,
    result: VlaOnnxExportResult,
    export: VlaOnnxExport,
    got: Mapping[str, Any],
    scrubbed: Any,
    files: FolderDigest,
    needles: Sequence[bytes],
) -> dict[str, Any]:
    """The convert.json written into a recipe's folder, with no local path in it."""
    from litetune.vla_litert import PROTECTED_INT8, _no_local

    def local(text: str) -> bool:
        return any(n in text.encode("utf-8") for n in needles)

    tuned = vla_int4_tune.tuned(export.int4)
    shareable = [t for t in result.limitations if not local(t)]
    limitations = [
        NOT_VERIFIED,
        CPU_ONLY,
        RANDOM_INPUTS,
        *_no_local(export.limitations, needles),
        *shareable,
    ]
    if len(shareable) < len(result.limitations):
        limitations.append(PATH_LEFT_OUT)
    checks = [*result.checks.checks, *export.checks.checks]
    so_far = CheckSet(name="so far", checks=list(checks))
    parity = dict(export.parity or {})
    seconds = dict(result.seconds)
    if _number(got.get("seconds")):
        seconds["recipe"] = float(got["seconds"])
    return {
        "schema": VLA_ONNX_SCHEMA,
        "direction": DIRECTION,
        "kind": "onnx",
        "policy": result.policy,
        "recipe": export.recipe,
        "verified": False,
        "outcome": so_far.outcome.value,
        # A rounded int4's caveat carries its reason, which can name the split's dataset.
        "checks": [
            {
                k: PATH_LEFT_OUT
                if k in ("detail", "caveat") and isinstance(v, str) and local(v)
                else v
                for k, v in c.as_dict().items()
            }
            for c in checks
        ],
        "checks_note": PUBLISH_WHERE,
        "interface": result.interface,
        "source": result.source,
        "exporter": {
            "torch_onnx_export": {"dynamo": True, "opset_version": OPSET, "external_data": True},
            "matmul_nbits": (
                {
                    "quantizer": "onnxruntime MatMulNBitsQuantizer",
                    "domain": "com.microsoft",
                    **INT8_NBITS,
                    "op_types": ["MatMul"],
                    "fold": got.get("fold"),
                }
                if export.recipe == "int8"
                else {
                    "domain": "com.microsoft",
                    "bits": 4,
                    "protected_bits": None if tuned else 8,
                    "protected_layers": [] if tuned else list(PROTECTED_INT8),
                    "block_size": vla_int4_tune.TUNED_ONNX_BLOCK if tuned else INT4_BLOCK,
                    "symmetric": not tuned,
                    "zero_points": "uint4, one per row and block" if tuned else None,
                    "accuracy_level": None,
                    "scales": "float32",
                }
                if export.recipe == "int4"
                else None
            ),
            "float16": (
                {
                    "min_elements": HALF_MIN_ELEMENTS,
                    "activations": "float32",
                    "halved": (
                        got.get("halved")
                        if export.recipe == "fp16"
                        else (export.int4 or {}).get("halved")
                    ),
                }
                if export.recipe in ("fp16", "int4")
                else None
            ),
            "scrubbed": scrubbed,
        },
        "int4_weights": _no_local(export.int4, needles) if export.int4 is not None else None,
        "parity": {
            "probe_inputs": parity.get("probe_inputs"),
            "seed": parity.get("seed"),
            "max_abs": parity.get("max_abs"),
            "mean_abs": parity.get("mean_abs"),
            "reference_mean_abs": parity.get("reference_mean_abs"),
            "over": "the first action_dims columns of each chunk, the action the policy emits",
            "action_dims": parity.get("action_dims"),
            "padded": parity.get("padded"),
            "per_input": parity.get("per_input"),
            "runtime": "onnxruntime CPUExecutionProvider",
            "reference": "torch CPU fp32",
        },
        "dtype_audit": dict(export.dtype_audit or {}),
        "calibration": (
            _no_local(result.calibration.as_dict(), needles)
            if result.calibration is not None
            else None
        ),
        "files": files.as_dict(),
        "shipped_bytes": files.total_bytes,
        "versions": result.versions,
        "environment": {"name": request.stage_env.name, "identity": request.stage_env.identity},
        "request": {
            "model": shareable_name(request.model),
            "recipe": export.recipe,
            "timeout_s": request.timeout_s,
        },
        "seconds": seconds,
        "limitations": limitations,
    }


def _publish(
    request: VlaOnnxExportRequest,
    export: VlaOnnxExport,
    events: EventStream,
    out: Path,
    files: FolderDigest,
    report: Mapping[str, Any],
    needles: Sequence[bytes],
) -> None:
    name = PUBLISH_CHECK.format(recipe=export.recipe)
    text = json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n"
    if any(n in text.encode("utf-8") for n in needles):
        # A defect here, not in the policy: the report is built from names, not paths.
        _stop(export.checks, events, Check.unchecked(name, "the report would name a local path"))
    target = request.dir_for(export.recipe)
    (out / REPORT_NAME).write_text(text, encoding="utf-8")
    try:
        method = rename_no_replace(out, target)
    except OSError as exc:
        logger.exception("publishing %s failed", target)
        _stop(
            export.checks,
            events,
            Check.unchecked(name, f"{target} was not published: {exc}; nothing was published"),
        )
    export.folder, export.files = target, files
    _add(
        export.checks,
        events,
        Check.passed(
            name, f"{target} ({files.total_bytes:,} bytes in {len(files)} files), by {method}"
        ),
    )
    events.artifact(str(target), name=f"onnx vla {export.recipe}", verified=False)


def summarise(result: VlaOnnxExportResult) -> list[str]:
    lines = [
        f"outcome: {result.outcome.value}",
        f"  {result.request.model} ({result.policy or 'policy not read'}): ONNX of "
        f"sample_actions, {', '.join(result.request.recipes)}",
    ]
    if result.interface is not None:
        lines.append(
            f"  interface: {len(result.interface['camera_keys'])} camera(s) "
            f"{result.interface['image_hw'][0]}x{result.interface['image_hw'][1]}, language "
            f"{result.interface['lang_width']} tokens, actions "
            f"{result.interface['chunk_size']}x{result.interface['max_action_dim']}"
        )
    for check in result.checks.checks:
        if check.outcome is not Outcome.PASSED:
            lines.append(f"  {check.outcome.value}: {check.name} — {check.detail}")
    for export in result.exports:
        if export.files is not None:
            lines.append(f"  {export.recipe}: {export.files.total_bytes:,} bytes — {export.folder}")
        parity = export.parity
        if isinstance(parity, dict) and _number(parity.get("max_abs")):
            lines.append(
                f"  {export.recipe}: max |Δ| {parity['max_abs']:.3g}, mean |Δ| "
                f"{parity.get('mean_abs', float('nan')):.3g} against torch fp32"
            )
        for text in export.limitations:
            lines.append(f"  note: {export.recipe}: {text}")
        for check in export.checks.checks:
            if check.outcome is not Outcome.PASSED:
                lines.append(f"  {check.outcome.value}: {check.name} — {check.detail}")
            elif check.caveat:
                lines.append(f"  ! {check.name} — {check.caveat}")
    for text in result.limitations:
        lines.append(f"  note: {text}")
    if any(e.published for e in result.exports):
        lines.append(f"  note: {NOT_VERIFIED}")
    return lines


__all__ = [
    "DEFAULT_TIMEOUT_S",
    "RECIPES",
    "VLA_ONNX_SCHEMA",
    "FileDigest",
    "VlaConvertError",
    "VlaOnnxExport",
    "VlaOnnxExportRequest",
    "VlaOnnxExportResult",
    "audit_verdict",
    "interface_block",
    "parity_verdict",
    "resolve_policy",
    "run_vla_onnx_export",
    "summarise",
    "vla_recipe_problem",
]


def export_script() -> str:
    """The script `_run_script` runs: the dataset check tune and verify run
    (`vla_dataset.DATASET_CHECK_SOURCE`) and the GPTQ calibration `convert litertlm` runs
    (`vla_litert.GPTQ_CALIBRATION_SOURCE`) ahead of `_EXPORT_SCRIPT`, whose last lines run it."""
    from litetune.vla_dataset import DATASET_CHECK_SOURCE
    from litetune.vla_litert import GPTQ_CALIBRATION_SOURCE

    return (
        DATASET_CHECK_SOURCE + GPTQ_CALIBRATION_SOURCE + vla_int4_tune.TUNE_SOURCE + _EXPORT_SCRIPT
    )


# Runs inside envs.VLA. Spec: `script_spec`. Writes the answer:
#   {"ok": true, "versions", "interface", "export_seconds", "scrubbed",
#    "recipes": {recipe: {"ok": true, "parity", "dtype_audit", "seconds",
#                         fp16: "halved", int4: "int4_weights"}
#                       | {"ok": false, "phase", "reason"}}}
#   or {"ok": false, "phase": one of TOP_PHASES, "reason", "versions"}; exits 0 once written.
# The one Transpose fold every ONNX export of a VLA policy uses before a weight quantizer
# (int8 here, GR00T's int8 and int4 in `vla_groot_onnx`), pasted into each export script. It
# reads `all_nodes` from its host script.
FOLD_TRANSPOSES_SOURCE: Final = r'''

def fold_constant_transposes(np, model):
    """Fold each main-graph Transpose that reads an initializer into an initializer holding the
    transposed values under the Transpose's output name, and drop the initializers nothing reads
    any more. The dynamo export reads most linear weights through such a Transpose, and
    ONNX Runtime's weight quantizers take a MatMul only when its second input is an initializer.
    A Transpose whose output is a graph output, or whose initializer is also a graph input, is
    left as it is. Returns the number folded."""
    from onnx import numpy_helper

    graph = model.graph
    inits = {t.name: t for t in graph.initializer}
    graph_io = {v.name for v in (*graph.input, *graph.output)}
    nodes, made = [], []
    for node in graph.node:
        if (node.op_type == "Transpose" and node.input and node.input[0] in inits
                and node.input[0] not in graph_io and node.output[0] not in graph_io):
            perm = [list(a.ints) for a in node.attribute if a.name == "perm"]
            values = numpy_helper.to_array(inits[node.input[0]])
            values = np.transpose(values, perm[0] if perm and perm[0] else None)
            # A copy in C order that keeps the shape: np.ascontiguousarray makes a 0-d array 1-d.
            made.append(numpy_helper.from_array(np.array(values, copy=True, order="C"),
                                                node.output[0]))
        else:
            nodes.append(node)
    del graph.node[:]
    graph.node.extend(nodes)
    read = graph_io | {name for node in all_nodes(model) for name in node.input}
    kept = [t for t in graph.initializer if t.name in read]
    del graph.initializer[:]
    graph.initializer.extend(kept + made)
    return len(made)


'''


_EXPORT_SCRIPT = (
    r'''
"""Export a SmolVLA policy's sample_actions to ONNX, compare it with torch, quantize it."""
import importlib.metadata
import json
import logging
import sys
import time
import traceback

VERSIONED = ("lerobot", "torch", "transformers", "onnx", "onnxruntime", "onnxscript", "onnx-ir",
             "numpy", "peft")
QUANT_PREFIXES = ("QLinear", "DynamicQuantize")
QUANT_OPS = ("MatMulInteger", "MatMulNBits", "DequantizeLinear")
# Operators other than MatMul whose weight int8 leaves in float32 (`nbits_coverage`).
WEIGHT_READERS = ("Gemm", "Gather", "Conv", "ConvTranspose")
FIXED_INPUTS = ("image_mask", "lang_tokens", "lang_mask", "state", "noise")
# Token ids of the parity inputs are drawn below this, as the probe export drew them.
TOKEN_BOUND = 1000
ORT_TYPES = {"tensor(float)": "float32", "tensor(bool)": "bool", "tensor(int64)": "int64"}


class Stopped(Exception):
    def __init__(self, phase, exc):
        super().__init__(f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-1500:]}")
        self.phase = phase


def phase(name, fn):
    try:
        return fn()
    except Exception as exc:
        raise Stopped(name, exc) from exc


def versions():
    out = {}
    for name in VERSIONED:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def load(path):
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    # CPU before the weights load: from_pretrained moves the policy to config.device, which a
    # checkpoint trained on a GPU names, and which on a Mac resolves to mps.
    config = PreTrainedConfig.from_pretrained(path)
    config.device = "cpu"
    policy = SmolVLAPolicy.from_pretrained(path, config=config)
    policy = policy.eval().to("cpu", torch.float32)
    policy.config.device = "cpu"
    return policy


def interface(policy):
    cfg = policy.config
    # SmolVLA stores the target as (width, height) (modeling_smolvla.prepare_images).
    width, height = cfg.resize_imgs_with_padding
    state = cfg.robot_state_feature
    action = cfg.action_feature
    return {
        "camera_keys": list(cfg.image_features),
        "image_hw": [int(height), int(width)],
        "lang_width": int(cfg.tokenizer_max_length),
        "tokenizer": cfg.vlm_model_name,
        "pad_language_to": cfg.pad_language_to,
        "state_dim": int(state.shape[0]) if state is not None else None,
        "action_dim": int(action.shape[0]) if action is not None else None,
        "max_state_dim": int(cfg.max_state_dim),
        "max_action_dim": int(cfg.max_action_dim),
        "chunk_size": int(cfg.chunk_size),
        "n_action_steps": int(cfg.n_action_steps),
        "num_steps": int(cfg.num_steps),
    }


def input_names(n_cam):
    return [*[f"image{i}" for i in range(n_cam)], *FIXED_INPUTS]


def draw(torch, iface, generator, full_language):
    n_cam = len(iface["camera_keys"])
    height, width = iface["image_hw"]
    width_lang = iface["lang_width"]
    images = [torch.rand(1, 3, height, width, generator=generator) * 2 - 1 for _ in range(n_cam)]
    if full_language:
        n_tokens = width_lang
    else:
        n_tokens = int(torch.randint(1, width_lang + 1, (1,), generator=generator))
    tokens = torch.randint(0, TOKEN_BOUND, (1, width_lang), generator=generator)
    lang_mask = torch.arange(width_lang).unsqueeze(0) < n_tokens
    state = torch.randn(1, iface["max_state_dim"], generator=generator)
    noise = torch.randn(1, iface["chunk_size"], iface["max_action_dim"], generator=generator)
    return (*images, torch.ones(1, n_cam, dtype=torch.bool), tokens, lang_mask, state, noise)


def wrapper(torch, model, n_cam):
    class Whole(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.m = model

        def forward(self, *a):
            images = list(a[:n_cam])
            mask, lang, lang_mask, state, noise = a[n_cam:]
            return self.m.sample_actions(images, [mask[:, i] for i in range(n_cam)], lang,
                                         lang_mask, state, noise=noise)

    return Whole().eval()


def all_nodes(model):
    def walk(nodes):
        for node in nodes:
            yield node
            for attr in node.attribute:
                if attr.HasField("g"):
                    yield from walk(attr.g.node)
                for graph in attr.graphs:
                    yield from walk(graph.node)

    yield from walk(model.graph.node)
    for function in model.functions:
        yield from walk(function.node)


def scrub(path):
    """Drop the exporter's per-node debug records (metadata_props, doc_string): torch 2.15.0
    writes each node's fx node and Python stack trace there (torch/onnx/_internal/exporter/
    _core.py:343-348), and a stack trace names the files the traced code came from. The weights
    file is left as it is."""
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    props = docs = 0
    for node in all_nodes(model):
        props += len(node.metadata_props)
        del node.metadata_props[:]
        if node.doc_string:
            docs += 1
            node.doc_string = ""
    if model.graph.doc_string:
        docs += 1
        model.graph.doc_string = ""
    onnx.save(model, str(path))
    return {"node_metadata_props": props, "doc_strings": docs}


'''
    + FOLD_TRANSPOSES_SOURCE
    + r'''
def save_external(onnx, model, path):
    """`model` saved at `path` with its tensors in one external file beside it: what every
    recipe but fp32 writes (int8's folded copy, fp16 and int4 alike). A file already there goes
    first: onnx appends to a data file it finds, and the mix would carry the rejected tuned
    file's weights."""
    for old in (path, path.with_name(f"{path.name}.data")):
        old.unlink(missing_ok=True)
    onnx.save_model(model, str(path), save_as_external_data=True, all_tensors_to_one_file=True,
                    location=f"{path.name}.data", size_threshold=1024)


def fold_parity(np, src, folded, names, probes, tolerance):
    """The folded fp32 graph against the fp32 graph it came from, both in ONNX Runtime's CPU
    provider on the probe inputs: max |Δ| over the whole output, and whether it is within
    `tolerance`."""
    import onnxruntime as ort

    sessions = [ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
                for p in (src, folded)]
    worst, finite = 0.0, True
    for args in probes:
        feeds = dict(zip(names, (a.numpy() for a in args)))
        before, after = (s.run(["actions"], feeds)[0] for s in sessions)
        if before.shape != after.shape:
            raise ValueError(f"the folded graph returned {list(after.shape)}, the fp32 graph "
                             f"{list(before.shape)}")
        finite = finite and bool(np.isfinite(before).all() and np.isfinite(after).all())
        worst = max(worst, float(np.abs(after.astype(np.float64)
                                        - before.astype(np.float64)).max()))
    return {"probe_inputs": len(probes), "max_abs": worst, "finite": finite,
            "tolerance": tolerance, "within": finite and worst <= tolerance}


# The line the quantizer logs for a MatMul whose second input is no initializer: on SmolVLA the
# attention products of two activations, which have no weight to quantize. Counted, not kept.
NO_WEIGHT = "doesn't have const weight"
SKIPS_KEPT = 50


class Notes(logging.Handler):
    """Keeps the quantizer's warnings and errors, and the INFO lines in which it gives up on a
    node ("... Skip to quantize") for any reason but `NO_WEIGHT`, which it counts; the rest of
    its INFO lines, one or more per node it visits, are dropped."""

    def __init__(self):
        super().__init__(logging.INFO)
        self.warnings = []
        self.skips = []
        self.no_weight = 0

    def emit(self, record):
        message = record.getMessage()
        if record.levelno >= logging.WARNING:
            self.warnings.append(f"{record.levelname}: {message}")
        elif NO_WEIGHT in message:
            self.no_weight += 1
        elif "Skip to quantize" in message:
            self.skips.append(f"{record.levelname}: {message}"[:300])


def int8(np, spec, src, dst, names, probes):
    """int8: every Transpose of an initializer folded (`fold_constant_transposes`), the folded
    graph checked against the fp32 graph (`fold_parity`), then every MatMul with a constant
    weight in com.microsoft MatMulNBits by ONNX Runtime's MatMulNBitsQuantizer, as
    `spec["int8"]` says (8 bits, symmetric, blocks along K, the accuracy level that lets the
    operator compute in int8). Returns what the fold did."""
    import onnx
    from onnxruntime.quantization.matmul_nbits_quantizer import (
        DefaultWeightOnlyQuantConfig,
        MatMulNBitsQuantizer,
    )

    # The module sets the root logger to INFO on import (logging.basicConfig) and logs a line
    # for every node it visits. Its lines go to `Notes` instead, which keeps the ones that say
    # something went wrong or a node was skipped, and the answer carries them.
    notes = Notes()
    quant_log = logging.getLogger(MatMulNBitsQuantizer.__module__)
    quant_log.propagate = False
    quant_log.setLevel(logging.INFO)
    quant_log.addHandler(notes)
    nbits = spec["int8"]
    where = dst.parent.with_name(f"{dst.parent.name}-folded")
    where.mkdir(parents=True, exist_ok=True)
    folded = where / "model.onnx"
    model = onnx.load(str(src), load_external_data=True)
    count = fold_constant_transposes(np, model)
    save_external(onnx, model, folded)
    del model
    check = fold_parity(np, src, folded, names, probes, spec["fold_tolerance"])
    if not check["within"]:
        said = ("by up to " f"{check['max_abs']:.3g}, beyond {check['tolerance']:.3g}"
                if check["finite"] else "to values that are not finite")
        raise ValueError(f"folding {count} Transpose(s) of initializers changed the fp32 graph's "
                         f"actions {said}")
    config = DefaultWeightOnlyQuantConfig(block_size=nbits["block_size"],
                                          is_symmetric=nbits["symmetric"],
                                          accuracy_level=nbits["accuracy_level"],
                                          bits=nbits["bits"])
    quantizer = MatMulNBitsQuantizer(onnx.load(str(folded), load_external_data=True),
                                     algo_config=config)
    quantizer.process()
    quantizer.model.save_model_to_file(str(dst), use_external_data_format=True)
    # The folded copy goes now, not with the staging folder: it is as large as the fp32 graph.
    for name in (folded.name, f"{folded.name}.data"):
        (where / name).unlink(missing_ok=True)
    where.rmdir()
    # Every warning and error is kept; skip lines past SKIPS_KEPT are counted.
    return {"transposes_folded": count, "parity": check,
            "quantizer_warnings": notes.warnings,
            "quantizer_skips": notes.skips[:SKIPS_KEPT],
            "quantizer_skips_dropped": max(0, len(notes.skips) - SKIPS_KEPT),
            "matmuls_without_weight": notes.no_weight}


def signature(items):
    return [{"name": i.name, "dtype": ORT_TYPES.get(i.type, i.type),
             "shape": [d if isinstance(d, int) else str(d) for d in i.shape]} for i in items]


def stats(np, pairs):
    """max and mean |Δ| over every element of `pairs` (got, reference), and the reference's
    mean magnitude."""
    diffs = [np.abs(g.astype(np.float64) - r.astype(np.float64)) for g, r in pairs]
    count = sum(d.size for d in diffs)
    return {
        "max_abs": max(float(d.max()) for d in diffs) if diffs else 0.0,
        "mean_abs": sum(float(d.sum()) for d in diffs) / count if count else None,
        "reference_mean_abs": (float(np.mean([np.abs(r).mean() for _, r in pairs]))
                               if pairs else None),
    }


def parity(np, path, names, probes, refs, seed, action_dim):
    """ORT against torch on the probe inputs. The headline numbers are over the first
    `action_dim` columns, the action the policy emits (`_get_action_chunk` drops the rest);
    `padded` keeps the same numbers over the whole max_action_dim-wide output."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    block = {"ort_inputs": signature(session.get_inputs()),
             "ort_outputs": signature(session.get_outputs()),
             "probe_inputs": len(probes), "seed": seed, "action_dims": action_dim}
    if [i["name"] for i in block["ort_inputs"]] != names or [
            o["name"] for o in block["ort_outputs"]] != ["actions"]:
        return block
    pairs, per_input, finite, shape = [], [], True, None
    for args, ref in zip(probes, refs):
        got = session.run(["actions"], dict(zip(names, (a.numpy() for a in args))))[0]
        shape = list(got.shape)
        if got.shape != ref.shape:
            break
        finite = finite and bool(np.isfinite(got).all())
        pairs.append((got, ref))
        one = stats(np, [(got[..., :action_dim], ref[..., :action_dim])])
        per_input.append({"max_abs": one["max_abs"], "mean_abs": one["mean_abs"],
                          "language_tokens": int(args[len(names) - 3].sum())})
    block.update({
        "shape": shape,
        "finite": finite,
        "reference_finite": all(bool(np.isfinite(r).all()) for r in refs),
        **stats(np, [(g[..., :action_dim], r[..., :action_dim]) for g, r in pairs]),
        "padded": stats(np, pairs),
        "per_input": per_input,
    })
    return block


def audit(path):
    import collections

    import onnx

    model = onnx.load(str(path), load_external_data=False)
    by_dtype = collections.Counter(
        onnx.TensorProto.DataType.Name(t.data_type) for t in model.graph.initializer)
    ops = collections.Counter(n.op_type for n in all_nodes(model))
    quant = {op: n for op, n in sorted(ops.items())
             if op.startswith(QUANT_PREFIXES) or op in QUANT_OPS}
    return {"initializers_by_dtype": dict(sorted(by_dtype.items())),
            "quant_ops": sum(quant.values()), "quant_ops_by_type": quant,
            "unquantized_matmul_gemm": ops.get("MatMul", 0) + ops.get("Gemm", 0),
            "nodes": sum(ops.values())}


def constant_weight_reads(model, op_type):
    """The main graph's `op_type` nodes whose second input is a constant weight: an initializer,
    or a Transpose of one (which `fold_constant_transposes` makes an initializer). Each as
    (node name, the initializer it reads), in graph order."""
    inits = {t.name for t in model.graph.initializer}
    made = {o: n for n in model.graph.node for o in n.output}
    found = []
    for node in model.graph.node:
        if node.op_type != op_type or len(node.input) < 2:
            continue
        b = node.input[1]
        if b in inits:
            found.append((node.name, b))
        elif (b in made and made[b].op_type == "Transpose" and made[b].input
              and made[b].input[0] in inits):
            found.append((node.name, made[b].input[0]))
    return found


def subgraphs(model):
    """How many subgraphs (an If's, Loop's or Scan's body) and local functions `model` holds:
    `constant_weight_reads` walks the main graph only, so the int8 audit cannot vouch for them."""
    count = len(model.functions)
    for node in all_nodes(model):
        for attr in node.attribute:
            count += (1 if attr.HasField("g") else 0) + len(attr.graphs)
    return count


def nbits_coverage(src, path):
    """The int8 graph against the fp32 graph it was made from. `eligible_matmuls`: the fp32
    graph's MatMuls with a constant weight, read directly or through a Transpose
    (`constant_weight_reads`); `float_matmuls`: the weights MatMuls of the int8 graph still read
    as float that way, every one a failure; `matmul_nbits` and `matmul_nbits_by_bits`: what the
    int8 graph has in their place; `constant_gemms`: the fp32 graph's Gemm weights, which
    MatMulNBitsQuantizer does not take (onnxruntime 1.32.0 quantizes MatMul and Gather only)."""
    import collections

    import onnx

    fp32 = onnx.load(str(src), load_external_data=False)
    written = onnx.load(str(path), load_external_data=False)
    nbits = [n for n in all_nodes(written) if n.op_type == "MatMulNBits"]
    def attr(node, name):
        return str(next((a.i for a in node.attribute if a.name == name), None))

    by_bits = collections.Counter(attr(n, "bits") for n in nbits)
    by_block = collections.Counter(attr(n, "block_size") for n in nbits)
    by_level = collections.Counter(attr(n, "accuracy_level") for n in nbits)
    # The float32 weights of the other operators that read one (a Gemm's, an embedding table a
    # Gather reads, a convolution's): what weight-only MatMulNBits leaves in float.
    floats = {t.name for t in written.graph.initializer
              if t.data_type == onnx.TensorProto.FLOAT and len(t.dims) >= 2}
    others = collections.defaultdict(set)
    for node in written.graph.node:
        if node.op_type in WEIGHT_READERS:
            for name in node.input:
                if name in floats:
                    others[node.op_type].add(name)
    return {"eligible_matmuls": len(constant_weight_reads(fp32, "MatMul")),
            "matmul_nbits": len(nbits),
            "matmul_nbits_by_bits": dict(sorted(by_bits.items())),
            "matmul_nbits_by_block": dict(sorted(by_block.items())),
            "matmul_nbits_by_accuracy_level": dict(sorted(by_level.items())),
            "float_weights_by_op": {op: sorted(v) for op, v in sorted(others.items())},
            "subgraphs": subgraphs(fp32),
            "float_matmuls": sorted({w for _, w in constant_weight_reads(written, "MatMul")}),
            "constant_gemms": sorted({w for _, w in constant_weight_reads(fp32, "Gemm")})}


def attrs(node):
    import onnx

    return {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}


def weight_sites(model):
    """Every MatMul and Gemm of the main graph that reads its second input as a constant: as an
    initializer laid out (K, N) ("kn"), through a Transpose with perm (1, 0) of one laid out
    (N, K) as torch keeps a linear layer's weight ("nk"), or a Gemm's with transB. A Gemm is a
    site only with alpha 1, beta 1 and no transA. [(node, weight, layout, transpose or None)]."""
    inits = {t.name: t for t in model.graph.initializer}
    made = {o: n for n in model.graph.node for o in n.output}
    sites = []
    for node in model.graph.node:
        if node.op_type not in ("MatMul", "Gemm") or len(node.input) < 2:
            continue
        b = node.input[1]
        if node.op_type == "Gemm":
            a = attrs(node)
            if (a.get("alpha", 1.0) != 1.0 or a.get("beta", 1.0) != 1.0 or a.get("transA", 0)
                    or b not in inits or len(inits[b].dims) != 2):
                continue
            sites.append((node, b, "nk" if a.get("transB", 0) else "kn", None))
        elif b in inits and len(inits[b].dims) == 2:
            sites.append((node, b, "kn", None))
        elif b in made and made[b].op_type == "Transpose":
            t = made[b]
            if (t.input[0] in inits and len(inits[t.input[0]].dims) == 2
                    and list(attrs(t).get("perm", [1, 0])) == [1, 0]):
                sites.append((node, t.input[0], "nk", t))
    return sites


def constant_weights(model):
    """The initializers MatMul and Gemm read as weights (`weight_sites`), sorted."""
    return sorted({w for _, w, _, _ in weight_sites(model)})


def in_subgraphs(model):
    names = set()
    for node in all_nodes(model):
        for attr in node.attribute:
            for graph in ([attr.g] if attr.HasField("g") else []) + list(attr.graphs):
                for inner in graph.node:
                    names.update(inner.input)
    return names


def names_in(model):
    """Every initializer, graph input or output and node output name of `model`."""
    names = {t.name for t in model.graph.initializer}
    names |= {v.name for v in (*model.graph.input, *model.graph.output)}
    for node in all_nodes(model):
        names.update(node.output)
    return names


def fresh(taken, *names):
    """Claim `names` for a rewrite, refusing one the graph already uses."""
    for name in names:
        if name in taken:
            raise ValueError(f"the rewrite would reuse the name {name!r}")
        taken.add(name)


def half_initializers(np, model, min_elements, skip=()):
    """Store each float32 initializer of at least `min_elements` values as float16, read through
    a Cast back to float32 under its own name, so every consumer computes in float32 as before
    (weights in float16, activations in float32). An initializer with a value float16 cannot
    hold (not finite, or beyond 65504) stays float32 and is named; so does one a subgraph or a
    graph input or output names. A MatMul or Gemm weight kept so fails the recipe's audit
    (`float_weights`). Returns the record."""
    from onnx import TensorProto, helper, numpy_helper

    fp16_max = float(np.finfo(np.float16).max)
    taken = names_in(model)
    held = in_subgraphs(model) | {v.name for v in model.graph.input} | {
        v.name for v in model.graph.output}
    kept, inits, casts = [], [], []
    halved = before = 0
    for tensor in model.graph.initializer:
        count = 1
        for d in tensor.dims:
            count *= d
        if (tensor.data_type != TensorProto.FLOAT or count < min_elements
                or tensor.name in skip):
            inits.append(tensor)
            continue
        if tensor.name in held:
            kept.append(tensor.name)
            inits.append(tensor)
            continue
        values = numpy_helper.to_array(tensor)
        if not np.isfinite(values).all() or float(np.abs(values).max()) > fp16_max:
            kept.append(tensor.name)
            inits.append(tensor)
            continue
        fresh(taken, f"{tensor.name}_fp16")
        half = numpy_helper.from_array(values.astype(np.float16), f"{tensor.name}_fp16")
        inits.append(half)
        casts.append(helper.make_node("Cast", [half.name], [tensor.name], to=TensorProto.FLOAT,
                                      name=f"{tensor.name}_to_float"))
        halved += 1
        before += values.nbytes
    del model.graph.initializer[:]
    model.graph.initializer.extend(inits)
    nodes = list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(casts + nodes)
    return {"tensors": halved, "float32_bytes": before, "min_elements": min_elements,
            "kept_float32": kept}


def half(np, src, dst, min_elements):
    import onnx

    model = onnx.load(str(src))
    record = half_initializers(np, model, min_elements)
    save_external(onnx, model, dst)
    return record


def layer_of(np, torch, policy, model, layouts):
    """Each graph weight's linear layer in the torch policy: the one whose weight equals it, in
    torch's (N, K) layout, byte for byte. The exporter names a weight it reads through a
    Transpose after the parameter, and one it transposed itself `val_<n>`, so the match is by
    value, not by name. {weight: (layer name or None, (N, K) float32 array)}."""
    import hashlib

    from onnx import numpy_helper

    def key(array):
        a = np.ascontiguousarray(array, dtype=np.float32)
        return hashlib.sha256(a.tobytes()).hexdigest() + str(a.shape)

    by_key = {}
    for name, module in policy.model.named_modules():
        if isinstance(module, torch.nn.Linear):
            weight = module.weight.detach().to(torch.float32).numpy()
            by_key.setdefault(key(weight), []).append(name)
    inits = {t.name: t for t in model.graph.initializer}
    out = {}
    for weight, layout in layouts.items():
        values = numpy_helper.to_array(inits[weight]).astype(np.float32)
        nk = values if layout == "nk" else values.T
        names = by_key.get(key(nk), [])
        # Several layers with the same weight (tied, or still at one initial value): which one's
        # inputs the graph's weight sees is not known, so it is matched to none.
        out[weight] = (names[0] if len(names) == 1 else None, np.ascontiguousarray(nk))
    return out


def padded_hessian(np, core, h):
    """Pad Hessian `h` (K, K) to whole blocks of `core.GROUP` for MatMulNBits.
    The padded columns' diagonal is the real columns' mean: gptq_core damps by a share of the
    diagonal's mean, which zeros there would change, and it would set zero entries to 1.0.
    The padding stays uncorrelated with the weight's columns, so nothing is spread into it."""
    k = h.shape[0]
    kp = -(-k // core.GROUP) * core.GROUP
    if kp == k:
        return h
    hp = np.zeros((kp, kp), dtype=np.float64)
    hp[:k, :k] = h
    real = np.diag(h)
    live = real[real > 0]
    hp[np.arange(k, kp), np.arange(k, kp)] = float(live.mean()) if live.size else 1.0
    return hp


def on_grid(np, core, w, h, hinv=None):
    """GPTQ of `w` (N, K) on the block-32 int4 grid with the input Hessian `h`, or round to
    nearest without one. A K that 32 does not divide is padded with zero columns to whole
    blocks, as MatMulNBits stores it; a zero column of the Hessian is one GPTQ sets to zero and
    spreads nothing into. Returns (integers (N, Kp), scales (N, Kp/32), method)."""
    n, k = w.shape
    kp = -(-k // core.GROUP) * core.GROUP
    padded = np.zeros((n, kp), dtype=np.float32)
    padded[:, :k] = w
    if h is None or not np.any(np.diag(h)):
        q, s = core.rtn(padded)
        return q, s, "round_to_nearest"
    hp = padded_hessian(np, core, h)
    q, s = core.gptq(padded, hp, hinv=hinv)
    return q, s, "gptq"


def pack_nibbles(np, codes):
    """Codes 0..15 (..., n) two per byte, the lower index in the low nibble; an odd n is padded."""
    codes = codes.astype(np.uint8)
    if codes.shape[-1] % 2:
        codes = np.concatenate([codes, np.zeros((*codes.shape[:-1], 1), np.uint8)], axis=-1)
    return (codes[..., 0::2] | (codes[..., 1::2] << 4)).astype(np.uint8)


def pack_int4_zeros(np, codes, scales, zeros):
    """MatMulNBits' B, scales and zero_points for 4-bit codes (N, Kp) in 0..15 with a zero point
    per row and block: B and scales as `pack_int4`'s, the zero points two per byte, each row
    padded to whole bytes."""
    n, blocks = scales.shape
    return (pack_nibbles(np, codes.reshape(n, blocks, -1)),
            scales.astype(np.float32).reshape(-1), pack_nibbles(np, zeros).reshape(-1))


def pack_int4(np, q, scales, block):
    """MatMulNBits' B and scales for symmetric 4-bit integers q (N, Kp) in [-8, 7]: each stored
    as q + 8 (the default zero point, 2^(bits-1), with no zero_points input), two per byte, the
    lower K index in the low nibble; B is (N, Kp/block, block/2) uint8 and scales (N*Kp/block,)
    float32, row-major."""
    n, kp = q.shape
    u = (q.astype(np.int16) + 8).astype(np.uint8).reshape(n, kp // block, block)
    return (u[..., 0::2] | (u[..., 1::2] << 4)).astype(np.uint8), (
        scales.astype(np.float32).reshape(-1))


def unpack_int4(np, packed, n, kp):
    lo = (packed & 0x0F).astype(np.int16) - 8
    hi = (packed >> 4).astype(np.int16) - 8
    return np.stack([lo, hi], axis=-1).reshape(n, kp).astype(np.int8)


def on_grid_int8(np, w, block):
    """Symmetric 8-bit block-`block` quantization of `w` (N, K) for MatMulNBits: K padded with
    zeros to whole blocks, one float32 scale max(|block|)/127 per row and block, integers in
    [-128, 127]. Returns (integers (N, Kp) int8, scales (N, Kp/block) float32)."""
    n, k = w.shape
    kp = -(-k // block) * block
    padded = np.zeros((n, kp), dtype=np.float32)
    padded[:, :k] = w
    blocks = padded.reshape(n, kp // block, block)
    scales = (np.abs(blocks).max(axis=2) / np.float32(127.0)).astype(np.float32)
    safe = np.where(scales > 0, scales, np.float32(1.0))
    q = np.clip(
        np.where(scales[..., None] > 0, np.rint(blocks / safe[..., None]), 0), -128, 127
    ).astype(np.int8)
    return q.reshape(n, kp), scales


def pack_int8(np, q, scales, block):
    """MatMulNBits' B and scales for symmetric 8-bit integers q (N, Kp) in [-128, 127]: each
    stored as q + 128 (the default zero point, 2^(bits-1), with no zero_points input); B is
    (N, Kp/block, block) uint8 and scales (N*Kp/block,) float32, row-major."""
    n, kp = q.shape
    b = (q.astype(np.int16) + 128).astype(np.uint8).reshape(n, kp // block, block)
    return b, scales.astype(np.float32).reshape(-1)


def unpack_int8(np, packed, n, kp):
    return (packed.astype(np.int16) - 128).reshape(n, kp).astype(np.int8)


def digest(np, *arrays):
    import hashlib

    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def gptq_failed(exc):
    """A GPTQ step's exception as the reason int4 was rounded: the error first, as int4_by_gptq
    has it, then the end of its traceback, so a fault in the code shows the frame that raised it
    (the host keeps no stderr of a script that exits 0). Call inside the `except`."""
    head = f"the GPTQ step failed: {type(exc).__name__}: {exc}"
    return f"{head[:600]}\n…{traceback.format_exc()[-900:]}"


def place_on_grid(np, core, layers, hessians, protected=(), block=32):
    """Every weight on its grid: protected weights on symmetric 8-bit block-`block`
    (`on_grid_int8`), the rest on block-32 int4 by GPTQ where its layer has a Hessian, else
    rounded. Returns (grid {weight: (q, s, K)}, the non-protected weights of a layer that were
    rounded, the summed Hessian-weighted errors of GPTQ and of rounding over the GPTQ weights)."""
    prot = set(protected)
    grid, rounded = {}, []
    errors = {"gptq": 0.0, "round_to_nearest": 0.0}
    for weight, (layer, w) in sorted(layers.items()):
        if weight in prot:
            q, s = on_grid_int8(np, w, block)
            grid[weight] = (q, s, w.shape[1])
            continue
        h = hessians.get(layer) if layer else None
        q, s, how = on_grid(np, core, w, h)
        if how == "gptq":
            k = w.shape[1]
            rq, rs, _ = on_grid(np, core, w, None)
            errors["gptq"] += core.weighted_error(w, core.dequantize(q, s)[:, :k], h)
            errors["round_to_nearest"] += core.weighted_error(w, core.dequantize(rq, rs)[:, :k], h)
        elif layer:
            rounded.append(weight)
        grid[weight] = (q, s, w.shape[1])
    return grid, rounded, errors


def int4_weights(spec, torch, np, policy, model):
    """The MatMulNBits integers and scales of every graph weight, and how they were made:
    protected layers (`spec["protected_layers"]`) on symmetric 8-bit block-32, the remaining
    weights on 4-bit block-32 by sequential group-by-group GPTQ on the calibration frames when
    the spec has them (`calibration_batches`, `sequential_gptq`, shared with `convert litertlm`),
    else rounded to nearest, saying why. Target weights on `policy.model` are restored after
    sequential GPTQ finishes or fails. A weight no torch layer equals, or several do, is rounded
    to nearest at 4 bits and named. Returns ({weight: (q, s, K)}, record)."""
    core = gptq_core()
    block = spec.get("block", core.GROUP)
    layouts = {}
    for _, weight, layout, _ in weight_sites(model):
        if layouts.setdefault(weight, layout) != layout:
            raise ValueError(f"{weight} is read in two layouts")
    layers = layer_of(np, torch, policy, model, layouts)
    protected_names = set(protected_layers(torch, policy.model, spec["protected_layers"]))
    protected_weights = sorted(w for w, (n, _) in layers.items() if n in protected_names)
    gptq_layers = sorted({n for _, (n, _) in layers.items() if n and n not in protected_names})
    kept = sorted({n for n, _ in layers.values() if n in protected_names})
    record = {"layers": sorted({n for n, _ in layers.values() if n}),
              "protected_layers": kept,
              "protected_missing": sorted(protected_names - set(kept)),
              "protected_weights": protected_weights,
              "protected_bits": 8,
              "weights_without_layer": sorted(w for w, (n, _) in layers.items() if n is None),
              "weights": len(layers)}
    grid, rounded = None, []
    errors = {"gptq": 0.0, "round_to_nearest": 0.0}
    reason = None
    cal = spec.get("calibration")
    started = time.time()
    if cal is None:
        reason = spec.get("calibration_reason") or "no split to calibrate on"
    elif not record["layers"]:
        reason = f"none of the graph's {len(layers)} weights equals a linear layer of the policy"
    elif not gptq_layers:
        reason = f"every matched layer of the graph's {len(layers)} weights is protected at int8"
    else:
        modules = dict(policy.model.named_modules())
        targets = {n: modules[n] for n in gptq_layers}
        saved = {
            n: m.weight.detach().clone()
            for n, m in targets.items()
            if hasattr(m, "weight") and m.weight is not None
        }
        by_layer = {}
        for weight, (layer, w) in sorted(layers.items()):
            if layer in targets:
                by_layer.setdefault(layer, []).append((weight, w))
        progress = {}
        episodes = []
        try:
            episodes, tasks, rows, batches = calibration_batches(torch, policy, cal)
            if len(rows) < cal["min_frames"]:
                reason = (f"{len(rows)} frames in the {len(episodes)} training episodes drawn, "
                          f"fewer than {cal['min_frames']}")
            else:
                seq_grid = {}
                seq_rounded = []
                seq_errors = {"gptq": 0.0, "round_to_nearest": 0.0}

                def quantise_group(names, h):
                    hinv = None
                    if h is not None and np.any(np.diag(h)):
                        hinv = core.inverse_factor(padded_hessian(np, core, h))
                    for layer_name in names:
                        first_deq = None
                        for weight, w in by_layer[layer_name]:
                            q, s, how = on_grid(np, core, w, h, hinv=hinv)
                            k = w.shape[1]
                            deq = core.dequantize(q, s)[:, :k]
                            if first_deq is None:
                                first_deq = deq
                            if how == "gptq":
                                rq, rs, _ = on_grid(np, core, w, None)
                                seq_errors["gptq"] += core.weighted_error(w, deq, h)
                                seq_errors["round_to_nearest"] += core.weighted_error(
                                    w, core.dequantize(rq, rs)[:, :k], h)
                            else:
                                seq_rounded.append(weight)
                            seq_grid[weight] = (q, s, k)
                        mod = targets[layer_name]
                        if (first_deq is not None and hasattr(mod, "weight")
                                and mod.weight is not None):
                            mod.weight.data.copy_(torch.from_numpy(np.ascontiguousarray(first_deq)))

                frames, counts, mode = sequential_gptq(
                    torch, np, core, policy, targets, batches, cal["seed"], quantise_group,
                    progress=progress, batch_size=cal["batch"])
                reached = [n for n, c in counts.items() if c]
                record.update({"episodes": len(episodes), "tasks": tasks, "frames": frames,
                               "hessians": mode,
                               "rows": {"min": min(counts.values()),
                                        "max": max(counts.values())}})
                if not reached:
                    reason = ("no calibration frame reached any of the "
                              f"{len(targets)} layers GPTQ is for")
                else:
                    # Add protected (8-bit) and unmatched (4-bit RTN) weights beside GPTQ's.
                    for weight, (layer, w) in sorted(layers.items()):
                        if weight in seq_grid:
                            continue
                        if weight in protected_weights:
                            q, s = on_grid_int8(np, w, block)
                        else:
                            q, s, _ = on_grid(np, core, w, None)
                        seq_grid[weight] = (q, s, w.shape[1])
                    grid, rounded, errors = seq_grid, seq_rounded, seq_errors
        except Exception as exc:  # noqa: BLE001 -- as int4_by_gptq: round to nearest, said
            reason = gptq_failed(exc)
            if "frames" in progress and progress.get("counts"):
                vals = list(progress["counts"].values())
                if any(vals):
                    record["failed_attempt"] = {
                        "episodes": len(episodes),
                        "tasks": tasks,
                        "frames": progress["frames"],
                        "rows": {"min": min(vals), "max": max(vals)},
                    }
        finally:
            if saved:
                with torch.no_grad():
                    for n, w in saved.items():
                        targets[n].weight.data.copy_(w)
    if grid is None:
        grid, rounded, errors = place_on_grid(np, core, layers, {}, protected_weights, block)
    gptq_count = (len(grid) - len(protected_weights) - len(rounded)
                  - len(record["weights_without_layer"]))
    if reason is None and not gptq_count:
        reason = "GPTQ computed none of the weights"
    if reason is not None:
        return grid, {"method": "round_to_nearest", "reason": reason, **record,
                      "seconds": time.time() - started}
    return grid, {"method": "gptq", **record, "weights_gptq": gptq_count,
                  "weights_rounded": rounded, "weighted_error": errors,
                  "seconds": time.time() - started}


def packed_names(weight, bits, zeros):
    """The initializers a packed weight is written as, in MatMulNBits' input order."""
    base = f"{weight}_int{bits}"
    return [base, f"{base}_scales", *([f"{base}_zero_points"] if zeros else [])]


def int4_graph(np, model, grid, block, protected=()):
    """Every weight site as com.microsoft MatMulNBits (block `block`, no zero points,
    accuracy_level left unset; 8 bits for `protected` weights, 4 bits for the rest) reading one
    packed weight per graph weight; a Gemm's bias becomes an Add after it. A weight whose entry in
    `grid` has zero points, (codes, scales, K, zero points), is written with them, in the blocks
    its scales have. The Transposes and float weights nothing reads any more are dropped.
    Returns {weight: {"bits": 4|8, "digest": hex, "zero_points": bool}}."""
    from onnx import helper, numpy_helper

    taken = names_in(model)
    prot = set(protected)
    # By the node's first output, which no other node writes: a protobuf message's Python object
    # is not the same from one iteration of the repeated field to the next, so not by id().
    sites = {node.output[0]: weight for node, weight, _, _ in weight_sites(model)}
    packed, written = [], {}
    nodes = []
    for node in model.graph.node:
        weight = sites.get(node.output[0]) if node.op_type in ("MatMul", "Gemm") else None
        if weight is None:
            nodes.append(node)
            continue
        q, s, k, *zeros = grid[weight]
        n = q.shape[0]
        bits = 8 if weight in prot else 4
        reads = packed_names(weight, bits, bool(zeros))
        if weight not in written:
            fresh(taken, *reads)
            arrays = (pack_int4_zeros(np, q, s, zeros[0]) if zeros
                      else pack_int8(np, q, s, block) if bits == 8 else pack_int4(np, q, s, block))
            packed += [numpy_helper.from_array(a, name) for a, name in zip(arrays, reads)]
            written[weight] = {"bits": bits, "digest": digest(np, *arrays),
                               "zero_points": bool(zeros)}
        bias = node.input[2] if node.op_type == "Gemm" and len(node.input) > 2 else ""
        out = f"{node.output[0]}_nbits" if bias else node.output[0]
        if bias:
            fresh(taken, out)
        nodes.append(helper.make_node("MatMulNBits", [node.input[0], *reads], [out],
                                      domain="com.microsoft", name=node.name, K=k, N=n, bits=bits,
                                      block_size=q.shape[1] // s.shape[1]))
        if bias:
            nodes.append(helper.make_node("Add", [out, bias], [node.output[0]],
                                          name=f"{node.name}_bias"))
    # Drop what nothing reads any more, to a fixed point (a Transpose feeds only its MatMul).
    outputs = {v.name for v in model.graph.output}
    while True:
        read = {i for n in nodes for i in n.input} | in_subgraphs(model) | outputs
        kept = [n for n in nodes if n.op_type != "Transpose" or any(o in read for o in n.output)]
        if len(kept) == len(nodes):
            break
        nodes = kept
    read = {i for n in nodes for i in n.input} | in_subgraphs(model) | outputs
    inits = [t for t in model.graph.initializer if t.name in read] + packed
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.initializer[:]
    model.graph.initializer.extend(inits)
    if not any(o.domain == "com.microsoft" for o in model.opset_import):
        model.opset_import.append(helper.make_opsetid("com.microsoft", 1))
    return written


def table_rows_int8(np, model):
    """Each float32 table of at least `TABLE_VALUES` values that only Gathers along its rows read,
    as int8 with one scale a row (`rows_int8`): the gathered rows are scaled after the Gather, so
    the table is never float32 in memory. Returns the names of the new initializers."""
    from onnx import TensorProto, helper, numpy_helper

    taken = names_in(model)
    readers = {}
    for node in all_nodes(model):
        for name in node.input:
            readers.setdefault(name, []).append(node)
    made = {}
    for t in model.graph.initializer:
        read = readers.get(t.name, [])
        if (t.data_type == TensorProto.FLOAT and len(t.dims) == 2
                and t.dims[0] * t.dims[1] >= TABLE_VALUES and read
                and all(n.op_type == "Gather" and n.input[0] == t.name
                        and attrs(n).get("axis", 0) == 0 for n in read)):
            made[t.name] = rows_int8(np, numpy_helper.to_array(t))
    nodes = []
    for node in model.graph.node:
        if node.op_type != "Gather" or node.input[0] not in made:
            nodes.append(node)
            continue
        table, out = node.input[0], node.output[0]
        inner = [f"{out}_rows_int8", f"{out}_rows", f"{out}_row_scales"]
        fresh(taken, *inner)
        nodes += [
            helper.make_node("Gather", [f"{table}_int8_rows", node.input[1]], [inner[0]], axis=0),
            helper.make_node("Cast", [inner[0]], [inner[1]], to=TensorProto.FLOAT),
            helper.make_node("Gather", [f"{table}_row_scales", node.input[1]], [inner[2]], axis=0),
            helper.make_node("Mul", [inner[1], inner[2]], [out])]
    inits = [t for t in model.graph.initializer if t.name not in made]
    names = []
    for table, (q, s) in made.items():
        pair = [f"{table}_int8_rows", f"{table}_row_scales"]
        fresh(taken, *pair)
        inits += [numpy_helper.from_array(q, pair[0]), numpy_helper.from_array(s, pair[1])]
        names += pair
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.initializer[:]
    model.graph.initializer.extend(inits)
    return names


def tuned_weights(np, torch, policy, model, tuned, tuning):
    """`int4_weights` for the graph of the tuned policy: the codes, scales and zero points tuned
    for the layer each weight is, matched by value; a weight that is no layer's raises, for it may
    be a tuned one the exporter changed, and so does a layer no frame reached."""
    core = gptq_core()
    layouts = {}
    for _, weight, layout, _ in weight_sites(model):
        if layouts.setdefault(weight, layout) != layout:
            raise ValueError(f"{weight} is read in two layouts")
    layers = layer_of(np, torch, policy, model, layouts)
    without = sorted(w for w, (n, _) in layers.items() if n is None)
    if without:
        raise ValueError(f"{len(without)} weight(s) of the tuned policy's graph equal no single "
                         f"layer: {', '.join(without[:5])}")
    unreached = sorted({n for n, _ in layers.values()} - set(tuned["layers"]))
    if unreached:
        raise ValueError(f"{len(unreached)} layer(s) of the graph were not tuned: "
                         f"{', '.join(unreached[:5])}")
    grid = {}
    for weight, (layer, w) in layers.items():
        one = tuned["layers"][layer]
        grid[weight] = (one["q"], one["s"], w.shape[1], one["z"])
    return grid, {"method": "gptq", "layers": sorted({n for n, _ in layers.values() if n}),
                  "protected_layers": [], "protected_missing": [], "protected_weights": [],
                  "weights_without_layer": without, "weights": len(layers),
                  # Reached by a frame, with an output the actions do not depend on.
                  "layers_not_in_graph": sorted(
                      set(tuned["layers"]) - {n for n, _ in layers.values()}),
                  "weights_gptq": len(grid),
                  "weights_rounded": [], "episodes": tuning["hessian_episodes"],
                  "tasks": tuning["tasks"], "frames": tuning["hessian_frames"],
                  "hessians": "one pass over the float policy", "tuning": tuning,
                  "seconds": tuning["seconds"]}


def int4_tuned(spec, torch, np, policy, export, dst):
    """The int4 graph with every layer at 4 bits, tuned (`tuned_int4`), or None and why not. The
    tuned policy is exported again, so its biases and norms are the exporter's own; that float
    graph is left at `spec["tuned_float"]` for the audit, and the policy given back as it was."""
    import onnx
    from pathlib import Path

    tuned, tuning = tune_or_reason(torch, np, lambda: load(spec["policy"]), spec["calibration"],
                                   "onnx", spec["tuned_block"])
    if tuned is None:
        return None, tuning
    try:
        undo = put_tuned(torch, np, gptq_core(), policy, tuned)
        try:
            src = Path(spec["tuned_float"]) / "model.onnx"
            src.parent.mkdir(parents=True, exist_ok=True)
            export(src)
            scrub(src)
            model = onnx.load(str(src))
            grid, record = tuned_weights(np, torch, policy, model, tuned, tuning)
        finally:
            undo()
        written = int4_graph(np, model, grid, spec["block"])
        tables = table_rows_int8(np, model)
        skip = {n for w, i in written.items() for n in packed_names(w, i["bits"], i["zero_points"])}
        record["halved"] = half_initializers(np, model, spec["half_min_elements"],
                                             skip | set(tables))
        record["tables_int8"] = tables
        save_external(onnx, model, dst)
    except Exception as exc:  # noqa: BLE001 -- the mix is made instead, saying why
        return None, not_kept(tuning, f"the tuned policy was not written: {type(exc).__name__}: "
                                      f"{exc}")
    record["written"] = written
    return record, tuning


def int4(spec, torch, np, policy, src, dst):
    """The int4 graph: MatMulNBits weights (`int4_weights`, `int4_graph`), then every other
    float32 initializer of at least `half_min_elements` values in float16 as fp16 does it."""
    import onnx

    model = onnx.load(str(src))
    if spec["block"] != gptq_core().GROUP:
        raise ValueError(f"block {spec['block']} is not gptq_core's {gptq_core().GROUP}")
    grid, record = int4_weights(spec, torch, np, policy, model)
    written = int4_graph(np, model, grid, spec["block"], record.get("protected_weights", ()))
    skip = {f"{w}_int{info['bits']}_scales" for w, info in written.items()}
    record["halved"] = half_initializers(np, model, spec["half_min_elements"], skip)
    save_external(onnx, model, dst)
    record["written"] = written
    return record


def int4_held(np, path, written):
    """The packed weights the written file holds, against the ones `int4_graph` wrote: each
    weight's MatMulNBits initializers read back from the file and digested, with its MatMulNBits
    nodes checked for the written bit-width. A weight missing or different is named."""
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(path))
    inits = {t.name: t for t in model.graph.initializer}
    node_bits, reads = {}, {}
    for node in all_nodes(model):
        if node.op_type == "MatMulNBits" and len(node.input) >= 2:
            node_bits.setdefault(node.input[1], set()).add(attrs(node).get("bits"))
            reads.setdefault(node.input[1], set()).add(tuple(node.input[1:]))
    equal, differ = 0, []
    for weight, wanted in sorted(written.items()):
        if isinstance(wanted, dict):
            bits, expected = wanted["bits"], wanted["digest"]
            names = packed_names(weight, bits, wanted.get("zero_points"))
        else:
            bits, expected = 4, wanted
            names = packed_names(weight, bits, False)
        held = [inits.get(n) for n in names]
        if (None in held or node_bits.get(names[0]) != {bits} or reads[names[0]] != {tuple(names)}
                or digest(np, *map(numpy_helper.to_array, held)) != expected):
            differ.append(weight)
        else:
            equal += 1
    return {"weights": len(written), "equal": equal, "differ": differ}


def nbits_summary(path):
    """MatMulNBits counts of `path` by bit-width and block size, plus distinct packed weights
    by bit-width."""
    import collections

    import onnx

    written = onnx.load(str(path), load_external_data=False)
    nbits = [n for n in all_nodes(written) if n.op_type == "MatMulNBits"]

    def attr(node, name):
        return str(next((a.i for a in node.attribute if a.name == name), None))

    by_bits = collections.Counter(attr(n, "bits") for n in nbits)
    by_block = collections.Counter(attr(n, "block_size") for n in nbits)
    weights_seen = collections.defaultdict(set)
    for node in nbits:
        if len(node.input) >= 2:
            weights_seen[attr(node, "bits")].add(node.input[1])
    return {
        "matmul_nbits": len(nbits),
        "matmul_nbits_by_bits": dict(sorted(by_bits.items())),
        "matmul_nbits_by_block": dict(sorted(by_block.items())),
        "weights_by_bits": {k: len(v) for k, v in sorted(weights_seen.items())},
    }


def float_weights(src, path, recipe):
    """The fp32 graph's constant MatMul and Gemm weights (`constant_weights`) the written graph
    still reads as float32: for fp16, each must be the output of a Cast of a FLOAT16
    initializer; for int4, no MatMul or Gemm may read it any more, directly or through a
    Transpose, and its packed initializer (`_int4` or `_int8`) must be read by a MatMulNBits."""
    import onnx

    fp32 = onnx.load(str(src), load_external_data=False)
    out = onnx.load(str(path), load_external_data=False)
    weights = constant_weights(fp32)
    dtypes = {t.name: t.data_type for t in out.graph.initializer}
    made = {o: n for n in out.graph.node for o in n.output}
    readers = {}
    for node in all_nodes(out):
        for name in node.input:
            readers.setdefault(name, set()).add(node.op_type)
    still = set(constant_weights(out))
    left = []
    for weight in weights:
        if recipe == "fp16":
            cast = made.get(weight)
            ok = (cast is not None and cast.op_type == "Cast"
                  and dtypes.get(cast.input[0]) == onnx.TensorProto.FLOAT16)
        else:
            packed = next(
                (f"{weight}{sfx}" for sfx in ("_int4", "_int8")
                 if dtypes.get(f"{weight}{sfx}") == onnx.TensorProto.UINT8
                 and "MatMulNBits" in readers.get(f"{weight}{sfx}", ())),
                None,
            )
            ok = (weight not in still and packed is not None
                  and not readers.get(weight, set()) & {"MatMul", "Gemm"})
        if not ok:
            left.append(weight)
    if recipe == "int4":
        # Not only the sites `weight_sites` knows: any MatMul or Gemm still fed a constant,
        # through Cast and shape-only operators, is a float weight int4 left behind.
        for node, constant in constant_fed(out):
            if constant not in left:
                left.append(constant)
    return {"quantizable_weights": len(weights), "float_weights": left}


PASS_THROUGH = ("Transpose", "Cast", "Reshape", "Identity", "Unsqueeze", "Squeeze", "Flatten")


def constant_fed(model):
    """Each MatMul and Gemm, in any graph of `model`, one of whose inputs is an initializer or a
    Constant reached through `PASS_THROUGH` operators: [(node, initializer or Constant output)]."""
    nodes = list(all_nodes(model))
    made = {o: n for n in nodes for o in n.output}
    inits = {t.name for t in model.graph.initializer}

    def source(name, depth=0):
        if name in inits:
            return name
        node = made.get(name)
        if node is None or depth > 16:
            return None
        if node.op_type == "Constant":
            return name
        if node.op_type in PASS_THROUGH and node.input:
            return source(node.input[0], depth + 1)
        return None

    found = []
    for node in nodes:
        if node.op_type in ("MatMul", "Gemm"):
            for name in node.input[:2]:
                constant = source(name)
                if constant is not None:
                    found.append((node, constant))
    return found


def tuned_file_problem(answer):
    """What is wrong with the tuned int4 file by the script's own reading of it, or None: what the
    host would refuse it for, where the int4/int8 mix can still be made."""
    audit, held = answer["dtype_audit"], answer["int4_weights"]["file_check"]
    if held["differ"]:
        return f"{len(held['differ'])} packed weight(s) are not in the file as written"
    if audit["float_weights"]:
        return f"{len(audit['float_weights'])} weight(s) are still float"
    if set(audit["matmul_nbits_by_bits"]) != {"4"} or len(audit["matmul_nbits_by_block"]) != 1:
        return "its MatMulNBits are not all 4 bits in blocks of one size"
    return parity_problem(answer["parity"])


def int4_answer(spec, *args, export):
    """int4's `recipe_answer`: the tuned file's, or, where that cannot be made or is not sound, the
    int4/int8 mix's with the reason."""
    tuning = None
    if spec.get("calibration"):
        got = {}
        try:
            answer = recipe_answer(spec, "int4", *args, export=export, tuning=got)
            problem = tuned_file_problem(answer) if answer else None
            if answer and problem is None:
                return answer
        except Stopped as exc:
            problem = f"{exc.phase}: {exc}"
        tuning = got
        if problem is not None:
            tuning = not_kept(got, f"the tuned file was not kept: {problem}")
    return recipe_answer(spec, "int4", *args, tuning=tuning)


def recipe_answer(spec, recipe, torch, np, policy, names, probes, refs, action_dim, export=None,
                  tuning=None):
    """One recipe's file and what was read of it. int4 with `export` is the tuned one, whose
    account goes into `tuning`; None when there is none. Without, the mix, recording `tuning`."""
    from pathlib import Path

    started = time.time()
    src = Path(spec["dirs"]["fp32"]) / "model.onnx"
    made = {}
    if recipe == "fp32":
        path = src
    else:
        out = Path(spec["dirs"][recipe])
        out.mkdir(parents=True, exist_ok=True)
        path = out / "model.onnx"
        if recipe == "int8":
            made["fold"] = phase("quantize", lambda: int8(np, spec, src, path, names, probes))
        elif recipe == "fp16":
            made["halved"] = phase("quantize", lambda: half(np, src, path,
                                                           spec["half_min_elements"]))
        elif recipe == "int4":
            if export is not None:
                tuned, account = phase("quantize", lambda: int4_tuned(spec, torch, np, policy,
                                                                      export, path))
                tuning.update(account)
                if tuned is None:
                    return None
                src = Path(spec["tuned_float"]) / "model.onnx"
                made["int4_weights"] = tuned
            else:
                made["int4_weights"] = phase("quantize", lambda: int4(spec, torch, np, policy, src,
                                                                      path))
                made["int4_weights"]["tuning"] = tuning
        else:
            raise ValueError(f"no quantizer for recipe {recipe!r}")
    block = phase("parity", lambda: parity(np, path, names, probes, refs, spec["seed"],
                                           action_dim))

    def audited():
        found = audit(path)
        if recipe == "int8":
            found.update(nbits_coverage(src, path))
        elif recipe in ("fp16", "int4"):
            found.update(float_weights(src, path, recipe))
        if recipe == "int4":
            found.update(nbits_summary(path))
            written = made["int4_weights"].pop("written")
            made["int4_weights"]["file_check"] = int4_held(np, path, written)
        return found

    found = phase("audit", audited)
    return {"ok": True, "parity": block, "dtype_audit": found, **made,
            "seconds": time.time() - started}


def main(spec):
    from pathlib import Path

    answer = {"ok": True, "versions": versions(), "recipes": {}}
    torch = phase("import", lambda: __import__("torch"))
    np = phase("import", lambda: __import__("numpy"))
    phase("import", lambda: __import__("onnx"))
    phase("import", lambda: __import__("onnxruntime"))
    policy = phase("load", lambda: load(spec["policy"]))
    iface = phase("interface", lambda: interface(policy))
    answer["interface"] = iface
    n_cam = len(iface["camera_keys"])
    names = input_names(n_cam)
    generator = torch.Generator().manual_seed(spec["seed"])
    trace = phase("inputs", lambda: draw(torch, iface, generator, True))
    probes = phase("inputs", lambda: [draw(torch, iface, generator, False)
                                      for _ in range(spec["probe_inputs"])])
    whole = wrapper(torch, policy.model, n_cam)

    def reference():
        with torch.no_grad():
            return [whole(*args).numpy() for args in probes]

    refs = phase("reference", reference)
    fp32 = Path(spec["dirs"]["fp32"])
    fp32.mkdir(parents=True, exist_ok=True)

    def export(path):
        with torch.no_grad():
            torch.onnx.export(whole, trace, str(path), dynamo=True,
                              opset_version=spec["opset"], external_data=True,
                              input_names=names, output_names=["actions"])

    started = time.time()
    phase("export", lambda: export(fp32 / "model.onnx"))
    answer["export_seconds"] = time.time() - started
    answer["scrubbed"] = phase("export", lambda: scrub(fp32 / "model.onnx"))
    for recipe in spec["recipes"]:
        try:
            args = (torch, np, policy, names, probes, refs,
                    iface["action_dim"] or iface["max_action_dim"])
            answer["recipes"][recipe] = (int4_answer(spec, *args, export=export)
                                         if recipe == "int4"
                                         else recipe_answer(spec, recipe, *args))
        except Stopped as exc:
            answer["recipes"][recipe] = {"ok": False, "phase": exc.phase, "reason": str(exc)}
    return answer


if __name__ == "__main__":
    spec = json.load(open(sys.argv[1], encoding="utf-8"))
    try:
        answer = main(spec)
    except Stopped as exc:
        answer = {"ok": False, "phase": exc.phase, "reason": str(exc), "versions": versions()}
    with open(spec["answer"], "w", encoding="utf-8") as f:
        json.dump(answer, f)
'''
)
