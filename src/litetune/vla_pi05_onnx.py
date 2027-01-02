"""`convert onnx` for a π0.5 policy (LeRobot's `pi05`): four ONNX graphs per recipe, the denoising
loop on the host.

`convert onnx --model <π0.5 policy>` lands here, chosen by what the checkpoint is
(`vla_pi05.is_pi05_policy`), with no flag of its own. The cut is the LiteRT path's (`vla_pi05`)
but for the action head, which is one denoising step here:

- `embed.onnx`, `vision.onnx`, `prefix.onnx`: the LiteRT path's modules (the language embedding,
  the SigLIP tower and projector on one camera, Gemma 2B on the prefix to every layer's keys and
  values).
- `step.onnx`, once per denoising step: the action expert on the noisy chunk, the step's timestep
  and the prefix's keys and values, to the velocity (LeRobot's denoise_step). The host integrates
  it with LeRobot's Euler loop, so the step count is the host's choice. The timestep's sinusoidal
  embedding is computed in the graph in float32, its frequencies computed in float64 at export;
  LeRobot computes the whole embedding in float64 (`patches.effect` step measures the difference).

The host glue is the LiteRT folder's; `convert.json`'s `interface` writes it, with the Euler loop.
Each graph is compared with what it replaces (embed, vision and prefix against what LeRobot
computed; step against the torch step module at every step of the torch loop; the step with the
host loop against LeRobot's sample_actions) and the four chained against `predict_action_chunk`
with the same noise. Every graph carries its weights as external data (`<graph>.onnx.data`): the
prefix's is 7.5 GB in float32 on `lerobot/pi05_libero_finetuned_v044`, over protobuf's 2 GB.
Recipes are GR00T's (`vla_groot_onnx.RECIPE_RULES`): fp32; fp16 weights read through a Cast;
int8 and int4 as MatMulNBits in blocks of 32 (ONNX Runtime 1.32.0's quantizer pads an input
dimension a block does not divide, SigLIP's 4304 included: `matmul_nbits_quantizer.py`, the
`k_blocks` padding) with the embedding table 8-bit, one scale per hidden column (`TABLE_WHAT`;
GR00T's one scale for the whole table moves this table too far). int4's integers are GPTQ's, as
GR00T's (`vla_groot_onnx.ONNX_INT4_SOURCE`), over the vision, prefix and step graphs
(`pi05_onnx_stages`), the step graph at every step of the host's Euler loop. The export runs in
`envs.VLA_PI05`.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, NoReturn, TypeGuard

from litetune import devices, envs, int4_gptq
from litetune import vla_groot_onnx as vgo
from litetune import vla_litert as vl
from litetune import vla_pi05 as vp
from litetune import vla_pi05_script as ps
from litetune.checks import Check, CheckSet, Outcome
from litetune.events import EventStream
from litetune.exits import read_returncode
from litetune.onnx_convert import (
    FolderDigest,
    OnnxConvertError,
    folder_digests,
    local_paths,
    rename_no_replace,
    shareable_name,
)
from litetune.owned import output_root
from litetune.vla_convert import PolicySource, copy_exclusive, resolve_policy
from litetune.vla_convert import _source_block as source_block
from litetune.vla_dataset import CONVERT_RECORD_NAME, DIRECTION

logger = logging.getLogger(__name__)

POLICY_TYPE: Final = vp.POLICY_TYPE
SCHEMA: Final = "litetune.convert.vla-onnx-pi05/1"
FORMAT: Final = "onnx"
COMMAND: Final = "convert onnx"
SCRIPT_NAME: Final = "vla_pi05_onnx_export.py"
GRAPHS: Final = ("embed", "vision", "prefix", "step")
GRAPH_FILES: Final[Mapping[str, str]] = {g: f"{g}.onnx" for g in GRAPHS}
DATA_FILES: Final[Mapping[str, str]] = {g: f"{g}.onnx.data" for g in GRAPHS}
FLOAT_DIR: Final = "_float"
RESERVED: Final = frozenset(
    n.casefold() for n in (*GRAPH_FILES.values(), *DATA_FILES.values(), CONVERT_RECORD_NAME)
)
RECIPES: Final = vgo.RECIPES
# What int8 and int4 write for the embed graph's table. GR00T's (quantize_dynamic of the Gather) is
# one scale for the whole table; on v044's Gemma table (257,152 x 2,048, |w| up to 11.6, a row's
# peak 1.35 at the median) that moved the looked-up embedding by 14% of its mean |w| and the int8
# chain to a cosine of 0.60 against the policy (2026-12-24, docs/notes/vla.md,
# *π0.5*). One scale per hidden column moved it by 1.0% on 20,000 random rows of the same table.
TABLE_WHAT: Final = (
    "the embedding table 8-bit with one scale per hidden column (symmetric, stored uint8 with "
    "zero point 128), read through a DequantizeLinear after the Gather"
)


def _pi05_rule(recipe: str, rule: Mapping[str, Any]) -> dict[str, Any]:
    if recipe not in ("int8", "int4"):
        return dict(rule)
    head, sep, _ = str(rule["what"]).partition("; the embedding table")
    if not sep:
        raise RuntimeError(f"vla_groot_onnx's {recipe} rule no longer names its embedding table")
    return {**rule, "what": f"{head}; {TABLE_WHAT}"}


RECIPE_RULES: Final[Mapping[str, Mapping[str, Any]]] = {
    r: _pi05_rule(r, rule) for r, rule in vgo.RECIPE_RULES.items()
}
OPSET: Final = vgo.OPSET
PARITY_INPUTS: Final = vp.PARITY_INPUTS
PARITY_SEED: Final = vp.PARITY_SEED
INT4_BLOCK: Final = vgo.INT4_BLOCK
# A bound on the whole script, not a measurement of it.
DEFAULT_TIMEOUT_S: Final = 8 * 3600

REQUEST_CHECK: Final = vgo.REQUEST_CHECK
ENV_CHECK: Final = vgo.ENV_CHECK
OUTPUT_CHECK: Final = vgo.OUTPUT_CHECK
EXPORT_CHECK: Final = vgo.EXPORT_CHECK
INTERFACE_CHECK: Final = vgo.INTERFACE_CHECK
BUILD_CHECK: Final = vgo.BUILD_CHECK
HEAD_CHECK: Final = vgo.HEAD_CHECK
E2E_CHECK: Final = vgo.E2E_CHECK
FOLDER_CHECK: Final = vgo.FOLDER_CHECK
PUBLISH_CHECK: Final = vgo.PUBLISH_CHECK
TABLE_CHECK: Final = "vla onnx embed table {recipe}"


def table_verdict(recipe: str, audit: Any, hidden: Any) -> Check:
    """int8 and int4's embed table as the written graph holds it (the script's `table_scales`):
    one DequantizeLinear after the Gather, its scale one value per hidden column read on the last
    axis (`TABLE_WHAT`). One scale for the whole table is GR00T's, which took v044's int8 chain to
    a cosine of 0.60; it fails here rather than publishing."""
    name = TABLE_CHECK.format(recipe=recipe)
    table = audit.get("embed_table") if isinstance(audit, dict) else None
    if not isinstance(table, list):
        return Check.unchecked(name, "the dtype audit does not say how the embedding table is read")
    want = {"scale_shape": [hidden], "axis": -1}
    if table != [want]:
        return Check.failed(
            name,
            f"the embedding table is read through {table!r}; {recipe} writes one DequantizeLinear "
            f"with a scale of {hidden} values, one per hidden column, on axis -1",
        )
    return Check.passed(name, f"{TABLE_WHAT}: scale {want['scale_shape']}, axis -1")


MODEL_PHASES: Final = vgo.MODEL_PHASES

NOT_VERIFIED: Final = vp.NOT_VERIFIED
# Where convert's parity ran, and where verify runs the graphs.
CPU_ONLY: Final = (
    "the parity runs used ONNX Runtime's CPU execution provider; verify --backend gpu runs the "
    "graphs on CUDA or WebGPU"
)
RANDOM_INPUTS: Final = vp.RANDOM_INPUTS
TOKENIZER_MODEL: Final = vp.TOKENIZER_MODEL

ROLES: Final[Mapping[str, tuple[str, ...]]] = {
    "embed": ("input_ids",),
    "vision": ("image",),
    "prefix": ("prefix_embs", "pad_mask", "position_ids"),
    "step": ("x", "time", "keys", "values", "pad_mask", "offset"),
}
OUT_ROLES: Final[Mapping[str, tuple[str, ...]]] = {
    "embed": ("lang_embs",),
    "vision": ("image_embs",),
    "prefix": ("keys", "values"),
    "step": ("velocity",),
}

# The LiteRT path's rewrites the ONNX graphs keep (`vla_pi05.PATCHES`), and the step's own.
ONNX_PATCHES: Final = frozenset(
    {
        "pi05_strict_load",
        "prefix_cache_as_tensors",
        "masks_from_the_pad_mask",
        "attention_3d",
        "empty_camera_not_encoded",
    }
)
STEP_PATCHES: Final = (
    {
        "name": "step_per_call",
        "where": "PI05Pytorch.denoise_step and lerobot policies/common/flow_matching.py "
        "euler_integrate",
        "why": "the expert runs once per denoising step, everything before it once per "
        "observation; one graph with the steps unrolled fixes their count at export",
        "how": "step: the suffix embedding, the expert's layers on the prefix's keys and values "
        "and the action projection, to the velocity; the host runs LeRobot's Euler loop",
        "effect": "measured on every run: the step with the host loop against LeRobot's "
        "sample_actions (`patches.effect` head)",
    },
    {
        "name": "time_embedding_float32",
        "where": "PI05Pytorch.embed_suffix (create_sinusoidal_pos_embedding, float64)",
        "why": "the embedding is computed in float64; the step takes the timestep as an input "
        "so the host chooses the steps",
        "how": "its frequencies computed in float64 at export and kept as float32 constants; "
        "the timestep times them, sin and cos in float32",
        "effect": "measured on every run (`patches.effect` step and head)",
    },
)


class Pi05OnnxConvertError(OnnxConvertError):
    """A π0.5 `convert onnx` request that cannot be run as asked; said before anything runs."""


def recipe_problem(recipes: Sequence[str]) -> str | None:
    if not recipes:
        return "convert onnx needs at least one --recipe; for a π0.5 policy: " + ", ".join(RECIPES)
    for recipe in recipes:
        if recipe not in RECIPES:
            return (
                f"convert onnx builds {', '.join(RECIPES)} for a π0.5 policy; {recipe!r} is not "
                "one of them"
            )
    return None


@dataclass(frozen=True)
class Pi05OnnxExportRequest:
    model: str
    output_dir: Path
    recipes: tuple[str, ...]
    timeout_s: int = DEFAULT_TIMEOUT_S
    auto_provision: bool = True
    # None is `os.cpu_count()` for the parity runs.
    threads: int | None = None
    # None is `envs.VLA_PI05`; tests hand in an environment of their own.
    env: envs.StageEnv | None = None

    def __post_init__(self) -> None:
        cleaned: list[str] = []
        for recipe in self.recipes:
            name = recipe.strip()
            if name not in cleaned:
                cleaned.append(name)
        problem = recipe_problem(cleaned)
        if problem:
            raise Pi05OnnxConvertError(problem)
        if not isinstance(self.timeout_s, int) or isinstance(self.timeout_s, bool):
            raise Pi05OnnxConvertError(
                f"--timeout-s must be a whole number, not {self.timeout_s!r}"
            )
        if self.timeout_s <= 0:
            raise Pi05OnnxConvertError(f"--timeout-s must be positive, not {self.timeout_s}")
        object.__setattr__(self, "recipes", tuple(cleaned))
        object.__setattr__(self, "output_dir", output_root(self.output_dir))

    @property
    def stage_env(self) -> envs.StageEnv:
        return self.env if self.env is not None else envs.VLA_PI05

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


@dataclass
class Pi05OnnxExport:
    """One recipe: its checks, and the folder when it was published."""

    recipe: str
    checks: CheckSet
    folder: Path | None = None
    files: FolderDigest | None = None
    graphs: Mapping[str, Any] | None = None
    head: Mapping[str, Any] | None = None
    e2e: Mapping[str, Any] | None = None
    # How the int4 recipe's weights were made (`vl.int4_record`); None for any other recipe.
    int4: dict[str, Any] | None = None
    limitations: list[str] = field(default_factory=list)

    @property
    def published(self) -> bool:
        return self.folder is not None

    def as_dict(self) -> dict[str, Any]:
        return {
            "recipe": self.recipe,
            "recipe_name": RECIPE_RULES[self.recipe]["name"],
            "outcome": self.checks.outcome.value,
            "published": self.published,
            "folder": str(self.folder) if self.folder is not None else None,
            "shipped_bytes": self.files.total_bytes if self.files is not None else None,
            "files": self.files.as_dict() if self.files is not None else None,
            "graphs": dict(self.graphs) if self.graphs is not None else None,
            "head": dict(self.head) if self.head is not None else None,
            "e2e": dict(self.e2e) if self.e2e is not None else None,
            "int4_weights": self.int4,
            "checks": self.checks.as_dict(),
            "limitations": list(self.limitations),
            "verified": False,
        }


@dataclass
class Pi05OnnxExportResult:
    request: Pi05OnnxExportRequest
    checks: CheckSet = field(default_factory=lambda: CheckSet(name="convert:onnx:vla:pi05"))
    interface: dict[str, Any] | None = None
    versions: dict[str, Any] | None = None
    source: dict[str, Any] | None = None
    patches: dict[str, Any] | None = None
    probes: list[Any] | None = None
    threads: devices.CpuThreads | None = None
    exports: list[Pi05OnnxExport] = field(default_factory=list)
    not_attempted: tuple[str, ...] = ()
    limitations: list[str] = field(default_factory=list)
    seconds: dict[str, Any] = field(default_factory=dict)
    float_bytes: dict[str, Any] | None = None
    peak_rss_bytes: int | None = None
    policy: str = POLICY_TYPE
    # The split GPTQ calibrates the int4 recipe on, or why there is none (`vgo.int4_calibration`).
    calibration: vl.Calibration | None = None

    @property
    def outcome(self) -> Outcome:
        every = CheckSet(name="all", checks=list(self.checks.checks))
        for export in self.exports:
            every.checks.extend(export.checks.checks)
        return every.outcome

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "direction": DIRECTION,
            "format": FORMAT,
            "kind": FORMAT,
            "verified": False,
            "outcome": self.outcome.value,
            "policy": self.policy,
            "interface": self.interface,
            "source": self.source,
            "versions": self.versions,
            "patches": self.patches,
            "probes": self.probes,
            "parity_threads": self.threads.as_dict() if self.threads is not None else None,
            "float_bytes": self.float_bytes,
            "peak_rss_bytes": self.peak_rss_bytes,
            "calibration": self.calibration.as_dict() if self.calibration is not None else None,
            "exports": [e.as_dict() for e in self.exports],
            "not_attempted": list(self.not_attempted),
            "request": self.request.as_dict(),
            "checks": self.checks.as_dict(),
            "limitations": list(self.limitations),
            "seconds": dict(self.seconds),
        }


# -- the interface --------------------------------------------------------------------------------


def _positive(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _number(value: Any) -> TypeGuard[int | float]:
    return isinstance(value, int | float) and not isinstance(value, bool)


def graph_signature_problem(signatures: Any) -> str | None:
    """Why the float graphs' signatures are not the four graphs with their roles, or None."""
    if not isinstance(signatures, dict) or set(signatures) != set(GRAPHS):
        shown = sorted(signatures) if isinstance(signatures, dict) else signatures
        return f"the script reports graphs {shown!r}"
    for g in GRAPHS:
        entry = signatures[g]
        ins = entry.get("inputs") if isinstance(entry, dict) else None
        outs = entry.get("outputs") if isinstance(entry, dict) else None
        if not (isinstance(ins, list) and isinstance(outs, list)):
            return f"the script reports no signature for {g}"
        names = [e.get("name") if isinstance(e, dict) else None for e in ins]
        out_names = [e.get("name") if isinstance(e, dict) else None for e in outs]
        if names != list(ROLES[g]) or out_names != list(OUT_ROLES[g]):
            return (
                f"{g} takes {names} and returns {out_names}; the interface has {list(ROLES[g])} "
                f"and {list(OUT_ROLES[g])}"
            )
    return None


def interface_block(raw: Mapping[str, Any], signatures: Mapping[str, Any]) -> dict[str, Any]:
    """convert.json's `interface`: each graph's files, inputs and outputs by role, and the host
    glue that joins them, the Euler loop included."""
    graphs = {
        g: {
            "file": GRAPH_FILES[g],
            "data": DATA_FILES[g],
            "inputs": [{**e, "role": e["name"]} for e in signatures[g]["inputs"]],
            "outputs": [{**e, "role": e["name"]} for e in signatures[g]["outputs"]],
            "calls": {
                "vision": "once per present camera",
                "step": "once per denoising step",
            }.get(g, "once per observation"),
        }
        for g in GRAPHS
    }
    steps = raw["num_inference_steps"]
    host = vp.host_block(raw)
    host.pop("noise", None)
    host.update(
        {
            "input_ids": f"the prompt's ids, right-padded to {raw['width']}, int64",
            "denoising": "x = noise, standard normal (1, chunk_size, max_action_dim), at t = 1; "
            "for k in 0 .. N-1: time = float32(1 + k * (-1 / N)); x = x + (-1 / N) * step(x, "
            "time, keys, values, pad_mask, offset), in float32. N is num_inference_steps "
            f"({steps}) for the policy as trained; another N is the host's choice and was not "
            "measured. The same noise gives the same actions",
            "actions": "x[:, :, :action_dim] after the loop is the chunk LeRobot's "
            "predict_action_chunk returns, before the postprocessor (policy_postprocessor.json). "
            "How many of its actions a robot runs before the next chunk is the host's: "
            "n_action_steps is the checkpoint's own value, closed_loop_n_action_steps the one "
            "verify's LIBERO closed loop runs (LeRobot's LIBERO setting for π0.5)",
        }
    )
    return {
        "policy": POLICY_TYPE,
        "runtime": "onnxruntime",
        "graphs": graphs,
        "order": list(GRAPHS),
        **{k: raw.get(k) for k in vp.INTERFACE_FIELDS},
        "closed_loop_n_action_steps": vp.CLOSED_LOOP_ACTION_STEPS,
        "host": host,
    }


def interface_check(raw: Mapping[str, Any]) -> Check:
    check = vp.interface_check(raw)
    return Check.passed(
        INTERFACE_CHECK,
        check.detail.replace("after", "from").replace("Euler steps", "calls of step"),
    )


def _phase_check(name: str, answer: Mapping[str, Any], what: str) -> Check:
    phase = answer.get("phase")
    reason = vl._reason(answer.get("reason"))
    if phase in MODEL_PHASES:
        return Check.failed(name, f"{what} stopped at {phase}: {reason}")
    return Check.unchecked(name, f"{what} stopped at {phase!r}, not at the policy: {reason}")


# -- the run --------------------------------------------------------------------------------------


def _add(checks: CheckSet, events: EventStream, check: Check) -> Check:
    checks.add(check)
    events.check(check)
    return check


class _RecipeStopped(Exception):
    """One recipe stopped; its check is already recorded."""


def _stop(checks: CheckSet, events: EventStream, check: Check) -> NoReturn:
    _add(checks, events, check)
    raise _RecipeStopped(check.name)


def _stopped(
    result: Pi05OnnxExportResult, events: EventStream, check: Check
) -> Pi05OnnxExportResult:
    _add(result.checks, events, check)
    result.not_attempted = tuple(result.request.recipes)
    events.stage_finished(result.outcome.value, attempted=0)
    return result


@dataclass(frozen=True)
class _Staging:
    root: Path

    @property
    def gptq_dir(self) -> Path:
        return self.root / vgo.GPTQ_DIR

    def out(self, recipe: str) -> Path:
        return self.root / recipe

    @property
    def float_dir(self) -> Path:
        return self.root / FLOAT_DIR

    @property
    def script(self) -> Path:
        return self.root / SCRIPT_NAME

    @property
    def spec(self) -> Path:
        return self.root / "spec.json"

    @property
    def answer(self) -> Path:
        return self.root / "answer.json"


def script_spec(
    request: Pi05OnnxExportRequest,
    source: PolicySource,
    staging: _Staging,
    threads: int,
    calibration: vl.Calibration | None = None,
) -> dict[str, Any]:
    return {
        "policy": str(source.policy_dir.absolute()),
        "float_dir": str(staging.float_dir),
        "gptq_dir": str(staging.gptq_dir),
        **vgo.calibration_block(calibration, source.policy_dir, request.timeout_s),
        "recipes": [
            {"name": recipe, "out_dir": str(staging.out(recipe))} for recipe in request.recipes
        ],
        "probe_inputs": PARITY_INPUTS,
        "seed": PARITY_SEED,
        "threads": threads,
        "opset": OPSET,
        "int4_block": INT4_BLOCK,
        "accuracy_levels": {r: RECIPE_RULES[r]["accuracy_level"] for r in ("int8", "int4")},
        "answer": str(staging.answer),
    }


def run_pi05_onnx_export(
    request: Pi05OnnxExportRequest, events: EventStream | None = None
) -> Pi05OnnxExportResult:
    """Export, check and publish every requested recipe of a π0.5 policy as ONNX. Raises nothing
    about the policy: every refusal and failure is a check in the result, and a recipe is
    published only when its own checks passed."""
    envs.forget_reported_drops()
    events = events or EventStream(echo_json=False)
    events.stage_started(
        "convert-onnx-vla-pi05", model=request.model, recipes=list(request.recipes)
    )
    result = Pi05OnnxExportResult(request=request)
    env = request.stage_env
    if not env.ready:
        refusal = env.refusal()
        if refusal:
            return _stopped(result, events, Check.unchecked(REQUEST_CHECK, refusal))
    source, refused = resolve_policy(Path(request.model), COMMAND, RESERVED)
    if refused or source is None:
        return _stopped(result, events, Check.unchecked(REQUEST_CHECK, refused or "not π0.5"))
    result.calibration, refused = vgo.int4_calibration(
        request.model, request.recipes, request.timeout_s
    )
    if refused:
        return _stopped(result, events, Check.unchecked(REQUEST_CHECK, refused))
    for recipe in request.recipes:
        target = request.dir_for(recipe)
        if target.exists() or target.is_symlink():
            return _stopped(
                result,
                events,
                Check.unchecked(
                    REQUEST_CHECK,
                    f"{target} already exists; nothing is written over it. Use another "
                    "--output-dir",
                ),
            )
    _add(
        result.checks,
        events,
        Check.passed(
            REQUEST_CHECK,
            f"{vp.LABEL} policy ({shareable_name(request.model)}), recipes "
            + ", ".join(request.recipes),
        ),
    )
    try:
        result.source = source_block(source)
    except OSError as exc:
        logger.exception("could not hash the policy files of %s", source.policy_dir)
        return _stopped(
            result,
            events,
            Check.unchecked(REQUEST_CHECK, f"the policy's files could not be read: {exc}"),
        )
    try:
        if request.auto_provision:
            env.provision(events=events)
    except Exception as exc:  # noqa: BLE001 -- a provisioning failure is a check, not a crash
        logger.exception("provisioning %s failed", env.name)
        return _stopped(
            result, events, Check.unchecked(ENV_CHECK, f"{env.name}: {type(exc).__name__}: {exc}")
        )
    if not env.ready:
        return _stopped(
            result,
            events,
            Check.unchecked(ENV_CHECK, f"environment {env.name!r} {env.unready_detail}"),
        )
    _add(result.checks, events, Check.passed(ENV_CHECK, f"{env.name} ({env.identity}) ready"))
    int4_stop: Check | None = None
    dropped: tuple[str, ...] = ()
    if result.calibration is not None:
        result.calibration = vl.training_calibration(
            result.calibration,
            source.policy_dir,
            request.output_dir,
            events,
            request.auto_provision,
        )
        int4_stop = vl.int4_refusal(result.calibration, flag=False)
        if int4_stop is not None:
            # int4 alone is dropped: the run's other recipes are converted as usual.
            kept = vl.without_int4(request.recipes, int4_stop)
            if not kept:
                return _stopped(result, events, int4_stop)
            dropped = tuple(r for r in request.recipes if r not in kept)
            request = dataclasses.replace(request, recipes=kept)
    # ONNX Runtime has no SME2 rule (that is LiteRT's): the count asked for, or every CPU.
    count = request.threads or os.cpu_count() or 1
    result.threads = devices.CpuThreads(used=count, requested=count)
    try:
        request.output_dir.mkdir(parents=True, exist_ok=True)
        staging = _Staging(request.output_dir / f".vla-onnx-pi05.partial-{os.getpid()}")
        staging.root.mkdir()
    except OSError as exc:
        logger.exception("could not make the output folder %s", request.output_dir)
        return _stopped(
            result,
            events,
            Check.unchecked(OUTPUT_CHECK, f"{request.output_dir} could not be made: {exc}"),
        )
    try:
        answer = _run_script(request, result, source, staging, events)
        if answer is not None:
            for recipe in request.recipes:
                export = Pi05OnnxExport(
                    recipe=recipe, checks=CheckSet(name=f"convert:onnx:vla:pi05:{recipe}")
                )
                result.exports.append(export)
                _finish_one(request, result, source, export, answer, staging, events)
        else:
            result.not_attempted = tuple(request.recipes)
    finally:
        if staging.root.exists():
            try:
                shutil.rmtree(staging.root)
            except OSError as exc:
                logger.exception("the staging folder %s was not removed", staging.root)
                result.limitations.append(
                    f"the staging folder {staging.root} was not removed: {exc}"
                )
    for recipe in dropped:
        export = Pi05OnnxExport(
            recipe=recipe, checks=CheckSet(name=f"convert:onnx:vla:pi05:{recipe}")
        )
        assert int4_stop is not None
        _add(export.checks, events, int4_stop)
        result.exports.append(export)
    events.stage_finished(result.outcome.value, attempted=len(result.exports))
    return result


def _run_script(
    request: Pi05OnnxExportRequest,
    result: Pi05OnnxExportResult,
    source: PolicySource,
    staging: _Staging,
    events: EventStream,
) -> dict[str, Any] | None:
    assert result.threads is not None
    env = request.stage_env
    staging.script.write_text(PI05_ONNX_EXPORT_SCRIPT, encoding="utf-8")
    # The GPTQ arithmetic, imported by the script from beside it (`int4_gptq.CORE_FILE`).
    shutil.copyfile(int4_gptq.CORE_FILE, staging.root / int4_gptq.CORE_FILE.name)
    spec = script_spec(request, source, staging, result.threads.used or 1, result.calibration)
    staging.spec.write_text(json.dumps(spec), encoding="utf-8")
    events.note(
        f"exporting {', '.join(request.recipes)} to ONNX (four graphs) in {env.name}",
        recipes=list(request.recipes),
    )
    started = time.monotonic()

    said = "no stderr"

    def unchecked(detail: str) -> None:
        _add(result.checks, events, Check.unchecked(EXPORT_CHECK, detail))

    def ended(detail: str) -> dict[str, Any] | None:
        # A script that ended during a recipe leaves the answer it wrote after the one before:
        # the recipes answered are kept, the others not built. One that ended after its final
        # answer was in place leaves that answer (`vl.answer_before_gptq`). Either is checked as
        # usual.
        kept = vl.answer_before_gptq(staging.answer, detail, [e["name"] for e in spec["recipes"]])
        if kept is None:
            unchecked(detail)
        else:
            events.note(f"the export script did not end normally ({detail}); its answer is checked")
        return kept

    try:
        proc = env.run(
            ["python", str(staging.script), str(staging.spec)], timeout=request.timeout_s
        )
    except subprocess.TimeoutExpired:
        result.seconds["script"] = round(time.monotonic() - started, 3)
        answer = ended(f"no result within {request.timeout_s}s")
    except OSError as exc:
        logger.exception("the export script could not be started")
        unchecked(f"the export script could not be started: {type(exc).__name__}: {exc}")
        return None
    else:
        result.seconds["script"] = round(time.monotonic() - started, 3)
        said = envs.masked_tail((proc.stderr or "").strip(), 600) or "no stderr"
        reading = read_returncode(proc.returncode)
        if not reading.conclusive:
            answer = ended(f"{reading.describe('the export script')}: {said}")
        elif proc.returncode != 0:
            answer = ended(f"the export script exited {proc.returncode}: {said}")
        else:
            try:
                answer = json.loads(staging.answer.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                unchecked(f"the export script exited 0 with no readable answer ({exc}): {said}")
                return None
            if not isinstance(answer, dict):
                # JSON null included: it is no answer, and no `ended` said why.
                unchecked(f"the export script's answer is not an object: {said}")
                return None
    if answer is None:
        # `ended` recorded why there is none.
        return None
    versions = answer.get("versions")
    result.versions = dict(versions) if isinstance(versions, dict) else None
    patches = answer.get("patches")
    if isinstance(patches, dict):
        result.patches = {
            "applied": [dict(p) for p in vp.PATCHES if p["name"] in ONNX_PATCHES]
            + [dict(p) for p in STEP_PATCHES],
            "counts": patches.get("counts"),
            "effect": patches.get("effect"),
        }
    probes = answer.get("probes")
    result.probes = list(probes) if isinstance(probes, list) else None
    if _positive(answer.get("peak_rss_bytes")):
        result.peak_rss_bytes = answer["peak_rss_bytes"]
    if answer.get("ok") is not True:
        _add(result.checks, events, _phase_check(EXPORT_CHECK, answer, "the export"))
        return None
    raw = answer.get("interface")
    problem = (
        vp.raw_interface_problem(raw)
        or graph_signature_problem(answer.get("signatures"))
        or vp.tokenizer_problem(raw, source.processor_files)
        or vp.state_problem(raw)
    )
    if problem or not isinstance(raw, dict):
        unchecked(problem or "no interface")
        return None
    seconds = answer.get("export_seconds")
    if isinstance(seconds, dict):
        result.seconds["export_float"] = {k: v for k, v in seconds.items() if _number(v)}
    floats = answer.get("float_bytes")
    result.float_bytes = dict(floats) if isinstance(floats, dict) else None
    _add(
        result.checks,
        events,
        Check.passed(
            EXPORT_CHECK,
            f"torch.onnx.export (dynamo, opset {OPSET}, external data) of {', '.join(GRAPHS)}"
            + (
                f" in {sum(seconds.values()):.0f}s"
                if isinstance(seconds, dict) and all(_number(v) for v in seconds.values())
                else ""
            ),
        ),
    )
    result.interface = interface_block(raw, answer["signatures"])
    _add(result.checks, events, interface_check(raw))
    return answer


def _finish_one(
    request: Pi05OnnxExportRequest,
    result: Pi05OnnxExportResult,
    source: PolicySource,
    export: Pi05OnnxExport,
    answer: Mapping[str, Any],
    staging: _Staging,
    events: EventStream,
) -> None:
    recipe = export.recipe
    try:
        out, got = _built(export, answer, staging, events)
        graphs = got.get("graphs")
        if not isinstance(graphs, dict):
            _stop(
                export.checks,
                events,
                Check.unchecked(BUILD_CHECK.format(recipe=recipe), "no per-graph answer"),
            )
        export.graphs = graphs
        export.head = got.get("head") if isinstance(got.get("head"), dict) else None
        export.e2e = got.get("e2e") if isinstance(got.get("e2e"), dict) else None
        if recipe == "int4":
            export.int4, held, said = vgo.int4_outcome(
                recipe, got, result.calibration, list(GRAPH_FILES.values())
            )
            if held.outcome is not Outcome.PASSED:
                _stop(export.checks, events, held)
            _add(export.checks, events, held)
            if said:
                export.limitations.append(said)
        assert result.interface is not None
        verdicts = []
        for g in GRAPHS:
            entry = graphs.get(g)
            block: dict[str, Any] = entry if isinstance(entry, dict) else {}
            if "bits" in RECIPE_RULES[recipe] and g != "embed":
                verdicts.append(vgo.fold_verdict(recipe, g, block.get("fold")))
            verdicts.append(vgo.audit_verdict(recipe, g, block.get("dtype_audit")))
            if g == "embed" and recipe in ("int8", "int4"):
                hidden = result.interface.get("hidden")
                verdicts.append(table_verdict(recipe, block.get("dtype_audit"), hidden))
            verdicts.append(vgo.graph_parity_verdict(recipe, g, block, result.interface))
        verdicts.append(
            vgo.chained_verdict(
                HEAD_CHECK.format(recipe=recipe),
                export.head,
                "step in ONNX Runtime with the host's Euler loop against LeRobot's "
                "sample_actions on its own keys and values",
            )
        )
        chained = vgo.chained_verdict(
            E2E_CHECK.format(recipe=recipe),
            export.e2e,
            "the four graphs chained in ONNX Runtime on the CPU against LeRobot's "
            "predict_action_chunk, over the normalized chunk",
        )
        if chained.outcome is Outcome.PASSED and export.e2e is not None:
            stopped = vp.raw_check(chained.name, export.e2e)
            off = vp.fp32_problem(recipe, export.e2e, cosine_required=True)
            if stopped is not None:
                chained = stopped
            elif off is not None:
                chained = Check.failed(chained.name, off)
        verdicts.append(chained)
        for check in verdicts:
            if check.outcome is not Outcome.PASSED:
                _stop(export.checks, events, check)
            _add(export.checks, events, check)
        for name in source.processor_files:
            copy_exclusive(source.policy_dir / name, out / name)
        needles = local_paths(
            request.model,
            source.policy_dir,
            staging.root,
            request.output_dir,
            *(result.calibration.local() if result.calibration is not None else ()),
        )
        files, leaks = folder_digests(out, needles)
        if leaks:
            _stop(
                export.checks,
                events,
                Check.failed(
                    FOLDER_CHECK.format(recipe=recipe),
                    f"{', '.join(sorted(leaks))} name a local path; nothing was published",
                ),
            )
        _add(
            export.checks,
            events,
            Check.passed(
                FOLDER_CHECK.format(recipe=recipe), f"{len(files)} files, no local path in any"
            ),
        )
        report = folder_report(request, result, export, got, files, needles)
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


def _built(
    export: Pi05OnnxExport, answer: Mapping[str, Any], staging: _Staging, events: EventStream
) -> tuple[Path, Mapping[str, Any]]:
    name = BUILD_CHECK.format(recipe=export.recipe)
    built = answer.get("recipes")
    got = built.get(export.recipe) if isinstance(built, dict) else None
    if not isinstance(got, dict):
        _stop(
            export.checks,
            events,
            Check.unchecked(name, f"the export script's answer says nothing of {export.recipe}"),
        )
    if got.get("ok") is not True:
        _stop(export.checks, events, _phase_check(name, got, export.recipe))
    out = staging.out(export.recipe)
    missing = [
        f for g in GRAPHS for f in (GRAPH_FILES[g], DATA_FILES[g]) if not (out / f).is_file()
    ]
    if missing:
        _stop(
            export.checks,
            events,
            Check.failed(name, f"the script reported {export.recipe} and wrote no {missing}"),
        )
    _add(export.checks, events, Check.passed(name, RECIPE_RULES[export.recipe]["what"]))
    return out, got


def folder_report(
    request: Pi05OnnxExportRequest,
    result: Pi05OnnxExportResult,
    export: Pi05OnnxExport,
    got: Mapping[str, Any],
    files: FolderDigest,
    needles: Sequence[bytes],
) -> dict[str, Any]:
    """The convert.json written into a recipe's folder, with no local path in it."""

    def local(text: str) -> bool:
        return any(n in text.encode("utf-8") for n in needles)

    shareable = [t for t in result.limitations if not local(t)]
    limitations = [
        NOT_VERIFIED,
        CPU_ONLY,
        RANDOM_INPUTS,
        vp.tokenizer_limitation(result.interface or {}),
        *vl._no_local(export.limitations, needles),
        *shareable,
    ]
    if len(shareable) < len(result.limitations):
        limitations.append(vl.PATH_LEFT_OUT)
    checks = [*result.checks.checks, *export.checks.checks]
    so_far = CheckSet(name="so far", checks=list(checks))
    given = got.get("graphs")
    graphs: dict[str, Any] = given if isinstance(given, dict) else {}
    seconds = dict(result.seconds)
    if _number(got.get("seconds")):
        seconds["recipe"] = float(got["seconds"])
    env = request.stage_env
    return {
        "schema": SCHEMA,
        "direction": DIRECTION,
        "format": FORMAT,
        "kind": FORMAT,
        "policy": POLICY_TYPE,
        "recipe": export.recipe,
        "recipe_name": RECIPE_RULES[export.recipe]["name"],
        "recipe_what": RECIPE_RULES[export.recipe]["what"],
        "verified": False,
        "outcome": so_far.outcome.value,
        # A rounded int4's caveat carries its reason, which can name a local path.
        "checks": [
            {
                k: vl.PATH_LEFT_OUT
                if k in ("detail", "caveat") and isinstance(v, str) and local(v)
                else v
                for k, v in c.as_dict().items()
            }
            for c in checks
        ],
        "checks_note": vl.PUBLISH_WHERE,
        "interface": result.interface,
        "source": result.source,
        "exporter": {
            "torch_onnx_export": {"dynamo": True, "opset": OPSET, "external_data": True},
            "quantizer": vgo.quantizer_of(export.recipe, RECIPE_RULES),
        },
        "patches": result.patches,
        "parity": {
            "graphs": {g: (graphs.get(g) or {}).get("parity") for g in GRAPHS},
            "head": got.get("head"),
            "e2e": got.get("e2e"),
            "probes": result.probes,
            "seed": PARITY_SEED,
            "threads": got.get("threads"),
            "runtime": "onnxruntime InferenceSession, CPUExecutionProvider",
            "reference": "LeRobot's own modules, sample_actions and predict_action_chunk, torch "
            "CPU float32; step against its torch module",
        },
        "dtype_audit": {g: (graphs.get(g) or {}).get("dtype_audit") for g in GRAPHS},
        "int4_weights": vl._no_local(export.int4, needles) if export.int4 is not None else None,
        "calibration": (
            vl._no_local(result.calibration.as_dict(), needles)
            if result.calibration is not None and export.recipe == "int4"
            else None
        ),
        "files": files.as_dict(),
        "shipped_bytes": files.total_bytes,
        "versions": result.versions,
        "environment": {"name": env.name, "identity": env.identity},
        "request": {
            "model": shareable_name(request.model),
            "recipe": export.recipe,
            "timeout_s": request.timeout_s,
        },
        "seconds": seconds,
        "peak_rss_bytes": result.peak_rss_bytes,
        "limitations": limitations,
    }


def _publish(
    request: Pi05OnnxExportRequest,
    export: Pi05OnnxExport,
    events: EventStream,
    out: Path,
    files: FolderDigest,
    report: Mapping[str, Any],
    needles: Sequence[bytes],
) -> None:
    name = PUBLISH_CHECK.format(recipe=export.recipe)
    text = json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n"
    if any(n in text.encode("utf-8") for n in needles):
        _stop(export.checks, events, Check.unchecked(name, "the report would name a local path"))
    target = request.dir_for(export.recipe)
    (out / CONVERT_RECORD_NAME).write_text(text, encoding="utf-8")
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
    events.artifact(str(target), name=f"onnx vla pi05 {export.recipe}", verified=False)


def summarise(result: Pi05OnnxExportResult) -> list[str]:
    lines = [
        f"outcome: {result.outcome.value}",
        f"  {result.request.model} ({vp.LABEL}): ONNX {', '.join(GRAPHS)}, "
        f"{', '.join(result.request.recipes)}",
    ]
    if result.interface is not None:
        lines.append(
            f"  interface: {len(result.interface['cameras'])} camera(s), prompt "
            f"{result.interface['width']} tokens, prefix {result.interface['prefix_length']}, "
            f"actions {result.interface['chunk_size']}x{result.interface['action_dim']}, "
            f"{result.interface['num_inference_steps']} step calls"
        )
    for check in result.checks.checks:
        if check.outcome is not Outcome.PASSED:
            lines.append(f"  {check.outcome.value}: {check.name} — {check.detail}")
    for export in result.exports:
        if export.files is not None:
            lines.append(f"  {export.recipe}: {export.files.total_bytes:,} bytes — {export.folder}")
        e2e = export.e2e
        if isinstance(e2e, dict) and _number(e2e.get("max_abs")):
            cosine = e2e.get("cosine")
            lines.append(
                f"  {export.recipe}: end to end max |Δ| {e2e['max_abs']:.3g}, mean |Δ| "
                f"{e2e.get('mean_abs', float('nan')):.3g}"
                + (f", cosine {cosine:.6f}" if _number(cosine) else "")
                + " against LeRobot fp32"
            )
        for check in export.checks.checks:
            if check.outcome is not Outcome.PASSED:
                lines.append(f"  {check.outcome.value}: {check.name} — {check.detail}")
    for text in result.limitations:
        lines.append(f"  note: {text}")
    if any(e.published for e in result.exports):
        lines.append(f"  note: {NOT_VERIFIED}")
    return lines


# -- verify ---------------------------------------------------------------------------------------


def is_pi05_onnx_record(record: Mapping[str, Any]) -> bool:
    return record.get("policy") == POLICY_TYPE and record.get("format") == FORMAT


def gpu_provider(platform: str) -> str:
    """The ONNX Runtime execution provider a π0.5 ONNX folder runs on the GPU with on `platform`
    (`sys.platform`): CUDA on Linux, where the NVIDIA GPUs litetune runs on are, WebGPU (the
    onnxruntime-ep-webgpu plugin) elsewhere. The folder itself is the same for every provider."""
    return "cuda" if platform.startswith("linux") else "webgpu"


def pi05_onnx_graphs(
    model: Path, interface: Mapping[str, Any], backend: str, platform: str = sys.platform
) -> dict[str, Any] | str:
    """What the verify scripts need to serve a π0.5 ONNX folder (`Pi05Candidate`), read off
    its convert.json interface, or why it cannot be."""
    if backend not in vp.ACCELERATORS:
        return (
            f"--backend {backend}: a {vp.LABEL} ONNX folder runs on ONNX Runtime's CPU "
            "execution provider or on a GPU one (CUDA on Linux, WebGPU elsewhere)"
        )
    graphs = interface.get("graphs")
    if not isinstance(graphs, dict) or set(graphs) != set(GRAPHS):
        return f"its {CONVERT_RECORD_NAME} interface does not name the graphs {', '.join(GRAPHS)}"
    paths: dict[str, str] = {}
    names: dict[str, list[str]] = {}
    for g in GRAPHS:
        entry = graphs[g]
        file = entry.get("file") if isinstance(entry, dict) else None
        data = entry.get("data") if isinstance(entry, dict) else None
        ins = entry.get("inputs") if isinstance(entry, dict) else None
        if file != GRAPH_FILES[g] or data != DATA_FILES[g] or not isinstance(ins, list):
            return (
                f"its {CONVERT_RECORD_NAME} interface entry for {g} is not {GRAPH_FILES[g]} "
                f"with {DATA_FILES[g]}"
            )
        if [e.get("role") if isinstance(e, dict) else None for e in ins] != list(ROLES[g]):
            return f"its {CONVERT_RECORD_NAME} interface gives {g} inputs other than {ROLES[g]}"
        paths[g] = str(model / file)
        names[g] = [str(e.get("name")) for e in ins]
    problem = vp.raw_interface_problem(dict(interface)) or vp.unfingerprinted(interface)
    if problem:
        return f"its {CONVERT_RECORD_NAME} interface: {problem.replace('the script', 'it')}"
    return {
        "runtime": "onnx",
        "paths": paths,
        # Each graph's input names, in the order the host feeds them (`Pi05Candidate._run`).
        "inputs": names,
        "accelerator": backend,
        "provider": "cpu" if backend == "cpu" else gpu_provider(platform),
        "threads": None,
        "interface": vp.candidate_interface(interface),
    }


data_files = vgo.data_files

__all__ = [
    "DEFAULT_TIMEOUT_S",
    "GRAPHS",
    "RECIPES",
    "SCHEMA",
    "Pi05OnnxExportRequest",
    "Pi05OnnxExportResult",
    "data_files",
    "gpu_provider",
    "interface_block",
    "is_pi05_onnx_record",
    "pi05_onnx_graphs",
    "run_pi05_onnx_export",
    "summarise",
]


# From GR00T's ONNX script: the exporter's scrub and external data, ONNX Runtime sessions, every
# recipe's writer and audit, the fold and its parity. `export_graph` reads ROLES and OUT_ROLES,
# `build` reads NBITS, `audit` reads QUANT_OPS: the π0.5 script defines its own.
ONNX_HELPERS: Final = ps.script_functions(
    vgo._ONNX_BODY,
    (
        "all_nodes",
        "scrub",
        "save_with_data",
        "external_locations",
        "signature",
        "session",
        "Ort",
        "cosine",
        "one_data_file",
        "export_graph",
        "fp16_weights",
        "int8_dynamic",
        "constant_weights",
        "fold_constant_transposes",
        "gemms_as_matmuls",
        "folded",
        "nbits",
        "copy_graph",
        "build",
        "weights_of",
        "matmul_forms",
        "accuracy_levels",
        "audit",
        "run_parity",
        "fold_parity",
    ),
)

# Runs inside envs.VLA_PI05. Spec: `script_spec`. Writes the answer:
#   {"ok": true, "versions", "interface", "signatures": {graph: {inputs, outputs}}, "probes",
#    "patches": {"counts", "effect"}, "export_seconds", "float_bytes", "peak_rss_bytes",
#    "recipes": {name: {"ok": true, "graphs": {graph: {"parity", "dtype_audit", "fold",
#                       "ort_inputs", "ort_outputs"}}, "head", "e2e", "seconds"}
#                     | {"ok": false, "phase", "reason"}}}
#   or {"ok": false, "phase", "reason", "versions"}; exits 0 once written.
_ONNX_BODY: Final = r'''
# -- π0.5 to ONNX --------------------------------------------------------------------------------
VERSIONED = ("lerobot", "torch", "transformers", "onnx", "onnxruntime", "onnxscript", "onnx-ir",
             "numpy")
ONNX_GRAPHS = ("embed", "vision", "prefix", "step")
# GR00T's LiteRT helpers in this script read it; none of them runs here.
SIGNATURE = "serving_default"
# So does the LiteRT int4 writer the GPTQ sources carry (`int4_from_gptq`), which never runs here.
GRAPHS = ONNX_GRAPHS


def table_columns_int8(np, table):
    """`table` (vocabulary x hidden, float32) as int8 with one scale per hidden column, the int8
    stored uint8 with zero point 128 (a symmetric scheme in DequantizeLinear's uint8 form):
    (quantized uint8, scale float32 per column, zero point uint8 per column). A column that is
    all zeros gets scale 1, so the division is defined; its values quantize to 0 either way."""
    peak = np.abs(table).max(axis=0)
    scale = np.where(peak > 0, peak / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(table / scale), -127, 127).astype(np.int16) + 128
    return q.astype(np.uint8), scale, np.full(table.shape[1], 128, dtype=np.uint8)


def table_int8(np, src, dst):
    """The embed graph with its one Gather's table written by `table_columns_int8`, and a
    DequantizeLinear on the gathered rows (axis -1, the hidden columns), so only the looked-up
    rows are dequantized."""
    import onnx
    from onnx import helper, numpy_helper

    model = onnx.load(str(src), load_external_data=True)
    inits = {t.name: t for t in model.graph.initializer}
    gathers = [i for i, n in enumerate(model.graph.node)
               if n.op_type == "Gather" and n.input and n.input[0] in inits]
    if len(gathers) != 1:
        raise RuntimeError(f"the embed graph has {len(gathers)} Gathers of an initializer, not 1")
    index = gathers[0]
    node = model.graph.node[index]
    axis = next((helper.get_attribute_value(a) for a in node.attribute if a.name == "axis"), 0)
    if axis != 0:
        raise RuntimeError(f"the embed graph's Gather reads its table on axis {axis}, not 0")
    name = node.input[0]
    table = numpy_helper.to_array(inits[name]).astype(np.float32)
    if table.ndim != 2:
        raise RuntimeError(f"the embed graph's table has shape {table.shape}, not 2-D")
    q, scale, zero = table_columns_int8(np, table)
    del table
    model.graph.initializer.remove(inits[name])
    model.graph.initializer.extend([
        numpy_helper.from_array(q, name),
        numpy_helper.from_array(scale, f"{name}_scale"),
        numpy_helper.from_array(zero, f"{name}_zero_point"),
    ])
    out = node.output[0]
    node.output[0] = f"{out}_quantized"
    dequantize = helper.make_node(
        "DequantizeLinear", [f"{out}_quantized", f"{name}_scale", f"{name}_zero_point"], [out],
        name=f"{node.name or 'gather'}_dequantize", axis=-1)
    model.graph.node.insert(index + 1, dequantize)
    save_with_data(model, dst)


def table_scales(path):
    """Each DequantizeLinear reading a Gather's output in the written graph: its scale's shape
    (from the initializer's dims, so the weights file is not read) and its axis (ONNX's
    default, 1, when the node sets none)."""
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    dims = {t.name: [int(d) for d in t.dims] for t in model.graph.initializer}
    gathered = {o for n in model.graph.node if n.op_type == "Gather" for o in n.output}
    found = []
    for n in model.graph.node:
        if n.op_type != "DequantizeLinear" or n.input[0] not in gathered:
            continue
        axis = next((a.i for a in n.attribute if a.name == "axis"), 1)
        found.append({"scale_shape": dims.get(n.input[1]), "axis": int(axis)})
    return found


def pi05_build(np, recipe, g, src, dst, block, level, compare):
    """GR00T's `build`, but for the embed graph's table in int8 and int4, `table_int8`."""
    if g == "embed" and recipe in NBITS:
        table_int8(np, src, dst)
        return None
    return build(np, recipe, g, src, dst, block, level, compare)
ROLES = {
    "embed": ["input_ids"],
    "vision": ["image"],
    "prefix": ["prefix_embs", "pad_mask", "position_ids"],
    "step": ["x", "time", "keys", "values", "pad_mask", "offset"],
}
OUT_ROLES = {
    "embed": ["lang_embs"],
    "vision": ["image_embs"],
    "prefix": ["keys", "values"],
    "step": ["velocity"],
}
ORT_TYPES = {"tensor(float)": "float32", "tensor(bool)": "bool", "tensor(int64)": "int64",
             "tensor(int32)": "int32", "tensor(float16)": "float16"}
QUANT_OPS = ("MatMulInteger", "MatMulNBits", "DynamicQuantizeLinear", "DequantizeLinear",
             "GatherBlockQuantized")
NBITS = {"int8": 8, "int4": 4}
AGAINST = {"embed": "LeRobot's language embedding", "vision": "LeRobot's vision tower",
           "prefix": "LeRobot's cached keys and values",
           "step": "the torch step module, at every Euler step of the torch loop"}


def peak_rss():
    try:
        import resource
    except ImportError:  # Windows
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def time_frequencies(torch, width, low, high):
    """create_sinusoidal_pos_embedding's (lerobot/policies/common/vla_utils.py:41) frequencies,
    computed in float64 as it does and kept in float32 for the graph."""
    import math

    fraction = torch.linspace(0.0, 1.0, width // 2, dtype=torch.float64)
    period = low * (high / low) ** fraction
    return (1.0 / period * 2 * math.pi).to(torch.float32)


def time_embedding(torch, time, freqs):
    """The timestep's sine-cosine embedding, [1, width], from `time_frequencies`."""
    arg = time.reshape(1, 1) * freqs.reshape(1, -1)
    return torch.cat([torch.sin(arg), torch.cos(arg)], dim=-1)


def step_graph(torch, model, length):
    """One denoising step: the noisy chunk x, the timestep, the prefix's keys and values, its pad
    mask and offset, to the velocity. The timestep's sinusoidal embedding in float32 from
    frequencies computed in float64 (vla_pi05_onnx STEP_PATCHES time_embedding_float32)."""
    nn = torch.nn
    expert_step = ExpertStep(torch, model, length)
    rot = model.paligemma_with_expert.gemma_expert.model.rotary_emb
    freqs = time_frequencies(torch, model.action_in_proj.out_features, model.config.min_period,
                             model.config.max_period)

    class Step(nn.Module):
        def __init__(self):
            super().__init__()
            self.m = model
            self.register_buffer("freqs", freqs.reshape(1, -1))
            self.register_buffer("inv", rot.inv_freq.detach().float().clone())
            self.scale = float(rot.attention_scaling)

        def forward(self, x, time, keys, values, pad, offset):
            temb = time_embedding(torch, time, self.freqs)
            cos, sin = expert_step.tables(offset, self.inv, self.scale)
            bias = expert_step.bias(pad)
            return expert_step.velocity(x, temb, keys, values, bias, cos, sin)

    return Step().eval()


def integrate(np, step_fn, noise, steps, seen=None):
    """LeRobot's Euler loop (euler_integrate, NOISE_AT_ONE, uniform, no RTC) in float32: x from
    the noise at t = 1, x + dt * v with dt = -1 / steps. `seen` collects each step's (x, t)."""
    times, dt = step_times(steps)
    x = np.asarray(noise, np.float32)
    for t in times:
        tt = np.full((1,), t, np.float32)
        if seen is not None:
            seen.append((x.copy(), tt))
        v = np.asarray(step_fn(x, tt), np.float32)
        # A narrower velocity would broadcast over the chunk and still read as an answer.
        if v.shape != x.shape:
            raise ValueError(
                f"the step gave a velocity of shape {v.shape} for an action chunk of {x.shape}"
            )
        x = (x + np.float32(dt) * v).astype(np.float32)
    return x


def onnx_inputs(torch, np, records, lay, step):
    """Per graph, per probe: the inputs and what each is compared with. embed, vision, prefix:
    `graph_inputs`' (ids int64); step: every Euler step's inputs of the torch step on that probe
    with the host loop, against the torch step; `head` keeps, per probe, the step's constant
    inputs, the noise and LeRobot's sample_actions output. Also the torch step with the host loop
    against LeRobot: what the step rewrite changes."""
    base = graph_inputs(torch, np, records, lay)
    out = {g: [] for g in ONNX_GRAPHS}
    out["head"] = []
    for g in ("embed", "vision", "prefix"):
        for entry in base[g]:
            if g == "embed":
                entry = {**entry, "inputs": (entry["inputs"][0].astype(np.int64),)}
            out[g].append(entry)
    effect = []
    for entry in base["head"]:
        keys, values, pad, offset, noise = entry["inputs"]
        fixed = (keys, values, pad, offset)

        def torch_step(x, t, fixed=fixed):
            with torch.no_grad():
                return step(torch.from_numpy(x), torch.from_numpy(t),
                            *[torch.from_numpy(a) for a in fixed]).numpy()

        seen = []
        got = integrate(np, torch_step, noise, lay["num_inference_steps"], seen)
        for x, t in seen:
            out["step"].append({"inputs": (x, t, *fixed), "golden": [torch_step(x, t)],
                                "n": None})
        out["head"].append({"fixed": fixed, "noise": noise, "golden": entry["golden"][0]})
        effect.append(compare(np, [got], entry["golden"]))
    return out, effect


def head_parity(np, graphs, entries, steps):
    """step in ONNX Runtime with the host loop against LeRobot's sample_actions, same noise."""
    pairs = []
    for entry in entries:
        got = integrate(np, lambda x, t, e=entry: graphs["step"](x, t, *e["fixed"])[0],
                        entry["noise"], steps)
        pairs.append(compare(np, [got], [entry["golden"]]))
    block = summary(np, pairs)
    block["cosine"] = cosine(np, [p for ps in pairs for p in ps])
    block["probe_inputs"] = len(entries)
    return block


def onnx_chain(np, graphs, r, lay):
    """The four graphs end to end on one LeRobot-preprocessed observation, the host glue as
    convert.json describes it."""
    times = {}
    images, masks = camera_feeds(r)
    started = time.perf_counter()
    (lang,) = graphs["embed"](r["tokens"].numpy().astype(np.int64))
    times["embed"] = time.perf_counter() - started
    started = time.perf_counter()
    embs = [graphs["vision"](img)[0] if keep else None for img, keep in zip(images, masks)]
    times["vision"] = time.perf_counter() - started
    embs, pad, pos, offset = prefix_of(np, embs, masks, lang, r["masks"].numpy(),
                                       lay["tokens_per_image"], lay["hidden"])
    started = time.perf_counter()
    keys, values = graphs["prefix"](embs, pad, pos)
    times["prefix"] = time.perf_counter() - started
    started = time.perf_counter()
    steps = lay["num_inference_steps"]
    pred = integrate(np, lambda x, t: graphs["step"](x, t, keys, values, pad, offset)[0],
                     r["noise"].numpy(), steps)
    times["step"] = (time.perf_counter() - started) / steps
    return pred, times


def onnx_e2e(torch, np, graphs, records, lay, post):
    chunks, preds, raws, times = [], [], [], []
    for r in records:
        pred, t = onnx_chain(np, graphs, r, lay)
        times.append(t)
        dims = int(r["chunk"].shape[2])
        chunk = pred[:, :, :dims]
        chunks.append(compare(np, [chunk], [r["chunk"].numpy()]))
        preds.append(compare(np, [pred], [r["action_pred"].numpy()]))
        raw = post(torch.from_numpy(chunk.copy()))
        raw_ref = post(r["chunk"].clone())
        raws.append(compare(np, [np.asarray(raw)], [np.asarray(raw_ref)]))
    block = summary(np, chunks)
    block["cosine"] = cosine(np, [p for ps in chunks for p in ps])
    block["over"] = "the chunk predict_action_chunk returns: normalized, chunk x action columns"
    block["prediction"] = summary(np, preds)
    block["raw"] = summary(np, raws)
    block["raw"]["cosine"] = cosine(np, [p for ps in raws for p in ps])
    block["probe_inputs"] = len(records)
    block["seconds_median"] = {g: float(np.median([t[g] for t in times])) for g in ONNX_GRAPHS}
    return block


def pi05_onnx_stages(torch, np, modules, records, lay, embed, store):
    """GPTQ's stages for π0.5's ONNX graphs (`graphs_gptq`): the prefix fed the quantized embed
    graph's rows (`embed`), vision and prefix as `pi05_stages` has them, then the step at every
    step of the host's Euler loop (`integrate`) on the quantized prefix's keys and values, each
    step's chunk computed by the step graph before it is quantized. The keys and values are kept
    in `store`, read back once a frame."""
    step = modules["step"]
    steps = lay["num_inference_steps"]
    for r in records:
        r["lang"] = embed(r["tokens"].numpy())

    def heads(items, cache):
        def step_items():
            out = []
            for i in items():
                fixed = [a.numpy() for a in cache(i)]
                seen = []

                def before(x, t, fixed=fixed):
                    with torch.no_grad():
                        return step(torch.from_numpy(x), torch.from_numpy(t),
                                    *[torch.from_numpy(a) for a in fixed]).numpy()

                integrate(np, before, records[i]["noise"].numpy(), steps, seen)
                out += [(i, x, t) for x, t in seen]
            return out

        held = {}

        def step_run(item):
            i, x, t = item
            if held.get("frame") != i:
                held.clear()
                held.update(frame=i, fixed=cache(i))
            return step(torch.from_numpy(x), torch.from_numpy(t), *held["fixed"])

        return [{"name": "step", "modules": [step], "items": step_items, "run": step_run}]

    return pi05_stages(torch, np, {"vision": modules["vision"], "prefix": modules["prefix"]},
                       records, lay, store, heads=heads)


def pi05_calibration_guard(pre):
    """`pi05_refuse_truncation` on the preprocessor the calibration frames are read with, as
    the export's own carries it: a frame whose prompt the tokenizer would cut is left out
    (`calibration_frames`), not calibrated on cut. Returns the exception that says so."""
    pi05_refuse_truncation(pre)
    return Pi05Truncated


def pi05_int4_by_gptq(spec, torch, np, policy, modules, lay):
    """`onnx_int4_by_gptq` over π0.5's graphs (`pi05_onnx_stages`), the prefix fed by the int4
    recipe's own embed graph."""
    from pathlib import Path

    work = Path(spec["gptq_dir"])
    work.mkdir(parents=True, exist_ok=True)
    try:
        embed = quantized_embed(np, torch, lambda src, dst: table_int8(np, src, dst),
                                Path(spec["float_dir"]) / "embed.onnx", work / "embed.onnx",
                                spec["threads"])
    except Exception as exc:  # noqa: BLE001 -- as any GPTQ step: GPTQ unfinished, said
        return {"method": "gptq_unfinished", "reason": gptq_failed(exc)}
    return onnx_int4_by_gptq(
        spec, torch, np, policy, modules, calibration_record(torch, policy), fits_layout(lay),
        lambda records, store: pi05_onnx_stages(torch, np, modules, records, lay, embed, store),
        guard=pi05_calibration_guard)


def onnx_recipe(spec, entry, np, torch, inputs, records, lay, post, gptq=None):
    """One recipe's four graphs, audited and compared, then chained. int4 writes each graph but
    embed with `int4_onnx` from GPTQ's account `gptq` (or rounded to nearest, its reason in
    `gptq`), and answers the account over the graphs (`int4_account`)."""
    from pathlib import Path

    started = time.time()
    out_dir = Path(entry["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    recipe = entry["name"]
    answer = {}
    parts = {}
    for g in ONNX_GRAPHS:
        src = Path(spec["float_dir"]) / f"{g}.onnx"
        dst = out_dir / f"{g}.onnx"
        began = time.time()

        def compare_fold(path, g=g, src=src):
            return fold_parity(np, src, path, inputs[g], spec["threads"])

        if recipe == "int4" and g != "embed":
            fold, parts[g] = phase("quantize", lambda: int4_onnx(
                np, g, src, dst, gptq, spec["int4_block"], compare_fold))
        else:
            fold = phase("quantize", lambda: pi05_build(np, recipe, g, src, dst,
                                                         spec["int4_block"],
                                                         spec["accuracy_levels"].get(recipe),
                                                         compare_fold))
        block = {"quantize_seconds": time.time() - began, "fold": fold}
        block["dtype_audit"] = phase("audit", lambda: audit(src, dst, recipe, g))
        if g == "embed" and recipe in NBITS:
            block["dtype_audit"]["embed_table"] = phase("audit", lambda: table_scales(dst))
        block["external_data"] = phase("audit", lambda: external_locations(dst))
        graph = phase("session", lambda: Ort(dst, spec["threads"]))
        block["ort_inputs"], block["ort_outputs"] = graph.signature()
        block["parity"] = phase("parity", lambda: run_parity(np, graph, inputs[g], AGAINST[g]))
        del graph
        gc.collect()
        answer[g] = block
    graphs = {g: phase("session", lambda g=g: Ort(out_dir / f"{g}.onnx", spec["threads"]))
              for g in ONNX_GRAPHS}
    head = phase("parity", lambda: head_parity(np, graphs, inputs["head"],
                                               lay["num_inference_steps"]))
    e2e = phase("parity", lambda: onnx_e2e(torch, np, graphs, records, lay, post))
    del graphs
    gc.collect()
    done = {"ok": True, "graphs": answer, "head": head, "e2e": e2e, "threads": spec["threads"],
            "seconds": time.time() - started}
    if recipe == "int4":
        done["int4_weights"] = int4_account(gptq, parts)
    return done


def main(spec, answer):
    from pathlib import Path

    torch = phase("import", lambda: __import__("torch"))
    np = phase("import", lambda: __import__("numpy"))
    phase("import", lambda: __import__("onnx"))
    phase("import", lambda: __import__("onnxruntime"))
    phase("import", lambda: __import__("onnxscript"))
    torch.set_num_threads(spec["threads"])
    policy = phase("load", lambda: load(spec["policy"]))
    pre, post = phase("load", lambda: processors(policy, spec["policy"]))
    phase("load", lambda: pi05_refuse_truncation(pre))
    generator = torch.Generator().manual_seed(spec["seed"])
    probes, noises = [], []
    cfg = policy.config

    def draw_all():
        for _ in range(spec["probe_inputs"]):
            probes.append(draw(torch, policy, generator))
            noises.append(torch.randn(1, cfg.chunk_size, cfg.max_action_dim,
                                      generator=generator))

    phase("inputs", draw_all)
    records = phase("reference", lambda: record(torch, policy, pre, probes, noises))
    lay = phase("interface", lambda: layout(policy, records))
    iface = phase("interface", lambda: pi05_interface(policy, pre, lay, post, spec["policy"]))
    lay["hidden"] = iface["hidden"]
    answer["interface"] = iface
    answer["probes"] = [{"task": p["task"][0], "prompt_tokens": int(r["masks"].sum())}
                        for p, r in zip(probes, records)]
    model = policy.model
    pwe = model.paligemma_with_expert
    lm = pwe.paligemma.model.language_model
    # The expert's language-model head is stored and never read (its embed_tokens is None).
    pwe.gemma_expert.lm_head = None
    gc.collect()

    def build_modules():
        return {"embed": embed_graph(torch, lm.embed_tokens),
                "vision": vision_graph(torch, pwe),
                "prefix": prefix_graph(torch, lm, lay["prefix_length"]),
                "step": step_graph(torch, model, lay["prefix_length"])}

    modules = phase("patch", build_modules)
    inputs, head_effect = phase("patch", lambda: onnx_inputs(torch, np, records, lay,
                                                             modules["step"]))
    answer["patches"] = {"counts": {"vision_parity_inputs": len(inputs["vision"]),
                                    "step_parity_inputs": len(inputs["step"])}}
    effect = phase("patch", lambda: torch_effect(torch, np, modules, inputs,
                                                 ("embed", "vision", "prefix")))
    effect["head"] = summary(np, head_effect)
    answer["patches"]["effect"] = effect
    float_dir = Path(spec["float_dir"])
    float_dir.mkdir(parents=True, exist_ok=True)
    answer["export_seconds"], answer["float_bytes"], answer["scrubbed"] = {}, {}, {}
    for g in ONNX_GRAPHS:
        sample = tuple(torch.from_numpy(np.asarray(a)) for a in inputs[g][0]["inputs"])
        started = time.time()
        answer["scrubbed"][g] = phase("export", lambda g=g, sample=sample: export_graph(
            torch, modules[g], sample, float_dir / f"{g}.onnx", spec["opset"]))
        answer["export_seconds"][g] = time.time() - started
        answer["float_bytes"][g] = sum(
            os.path.getsize(float_dir / name) for name in (f"{g}.onnx", f"{g}.onnx.data"))
        gc.collect()
    signatures = {}
    for g in ONNX_GRAPHS:
        graph = phase("export", lambda g=g: Ort(float_dir / f"{g}.onnx", 1))
        ins, outs = graph.signature()
        signatures[g] = {"inputs": ins, "outputs": outs}
        del graph
    answer["signatures"] = signatures
    gptq = None
    if any(e["name"] == "int4" for e in spec["recipes"]):
        # After the float graphs: the other recipes never see GPTQ's weights.
        gptq = ({"method": "round_to_nearest",
                 "reason": spec.get("calibration_reason") or "no split to calibrate on"}
                if not spec.get("calibration")
                else pi05_int4_by_gptq(spec, torch, np, policy, modules, lay))
    del modules, policy, model, pwe, lm
    gc.collect()
    return recipes_in_turn(spec, answer, lambda entry: onnx_recipe(
        spec, entry, np, torch, inputs, records, lay, post, gptq))


if __name__ == "__main__":
    spec = json.load(open(sys.argv[1], encoding="utf-8"))
    answer = {"ok": True, "versions": versions(), "recipes": {}}
    try:
        answer = main(spec, answer)
    except Stopped as exc:
        answer.update({"ok": False, "phase": exc.phase, "reason": str(exc)})
    answer["peak_rss_bytes"] = peak_rss()
    write_answer(spec, answer)
'''

# From π0.5's LiteRT script: GPTQ's calibration record of a frame, the frames the graphs were cut
# for, and its stages (`pi05_stages`), whose head the ONNX script replaces by its step.
LITERT_GPTQ: Final = ps.script_functions(
    vp._LITERT_BODY,
    ("noise_shape", "CALIBRATION_KEEPS", "calibration_record", "fits_layout", "pi05_stages"),
)

PI05_ONNX_EXPORT_SCRIPT: Final = (
    ps.SCRIPT_HEAD
    + vl.SCRIPT_TOOLS
    + ps.GROOT_HELPERS
    + ps.LOADER_SOURCE
    + ps.GRAPHS_SOURCE
    + ONNX_HELPERS
    + vl.graphs_int4_sources()
    + LITERT_GPTQ
    + vgo.ONNX_INT4_SOURCE
    + _ONNX_BODY
)
