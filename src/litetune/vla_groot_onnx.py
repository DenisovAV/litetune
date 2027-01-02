"""`convert onnx` for a GR00T N1.7 policy (LeRobot's `groot`): five ONNX graphs per recipe, split
by how often a runtime calls them.

`convert onnx --model <GR00T N1.7 policy>` lands here, chosen by what the checkpoint is
(`vla_groot.is_groot_policy`), with no flag of its own. The cut follows NVIDIA's own N1.7 export
(Isaac-GR00T `scripts/deployment/trt/export_onnx_n1d7.py`: ViT, the first `select_layer` LLM
layers, the action head per denoising step with the cross-attention keys and values computed once),
taken from LeRobot's policy rather than an Isaac-GR00T checkpoint:

- `embed.onnx`: the language model's token embedding, ids (1, W) int64 to (1, W, 2048).
- `vision.onnx`: the Qwen3-VL vision tower on one observation's patches, to the merged image
  features and the three deepstack features (the LiteRT path's `vision_graph`).
- `llm.onnx`: the language model's first 16 layers on the prompt right-padded to W, the image
  features at the image tokens' positions, to the 16th layer's output before the final norm (the
  LiteRT path's `llm_graph`).
- `head_prefix.onnx`, once per observation: vlln, the VL self-attention with the key mask, the
  embodiment's state encoder, and for every cross-attention block of the DiT its keys and values
  over the VL features and its additive key bias (text or image tokens, as AlternateVLDiT
  alternates them).
- `head_step.onnx`, once per denoising step: the action encoder at the step's timestep bucket,
  the position embedding, the DiT reading the hoisted keys and values, the action decoder: the
  velocity of the chunk. The host integrates it (LeRobot's Euler loop), so the step count is the
  host's choice; NVIDIA precomputes the timestep modulations for four steps instead.

The host glue before the head is the LiteRT folder's (`vla_groot`): the preprocessor, the ids
padded to W with the pad token, the three M-RoPE rows continued past the prompt, the key mask.
`convert.json`'s `interface` writes it, with the Euler loop. Each graph is compared with what it
replaces (embed, vision, llm against LeRobot's modules; the two head graphs against the rewritten
torch modules, and the head they make, with the host loop, against LeRobot's `get_action`), and
the five chained against `predict_action_chunk` with the same noise, by max and mean |Δ| and by
the cosine NVIDIA reports. Every graph carries its weights as external data (`<graph>.onnx.data`):
the head is 4.6 GB in float32, over protobuf's 2 GB.

Recipes, each made from the float32 graphs: `fp32`; `fp16`, float16 weights
read through a Cast to float32 (the LiteRT `weight_only_wf16_fc_afp32` meaning); `int8` and `int4`,
`MatMulNBits` (8- and 4-bit weights, symmetric, blocks of 32) of every MatMul and Gemm weight, int8
at `accuracy_level` 4 (ONNX Runtime may quantize each MatMulNBits' float32 input to int8 to compute
it), int4 with the level unset (float32 compute), after each graph's Transposes of initializers are
folded into constant weights and its constant Gemms made MatMuls (ONNX Runtime's weight quantizers
take a MatMul only, and only when its weight is an initializer), the folded graph checked against
the float graph first; the embedding table 8-bit in both (`quantize_dynamic` of a Gather writes it
uint8 behind a DequantizeLinear). int4's MatMulNBits are written by litetune itself
(`ONNX_INT4_SOURCE`): each weight's integers computed by GPTQ graph by graph on the calibration
frames, every graph calibrated on the quantized graphs before it, the head_step graph at every
step of the host's Euler loop; a K 32 does not divide padded with zero columns; each graph weight
matched to its torch layer by value; the written file read back (`int4_verdict`). Without a split
int4 is not written and the run's other recipes are; where GPTQ does not apply or fails, no int4
is published; a weight no single layer equals is rounded to nearest on the same grid and its
check says so with `!`. Each written graph is audited against its
recipe: a MatMul or Gemm that still reads a constant weight in float, directly or through a
Transpose, fails it. The export runs in
`envs.VLA_GROOT`.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import os
import shutil
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, NoReturn, TypeGuard

from litetune import devices, envs, int4_gptq, vla_int4_tune
from litetune import vla_groot as vg
from litetune import vla_litert as vl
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
from litetune.vla_convert import (
    _EXPORT_SCRIPT as SMOLVLA_EXPORT_SCRIPT,
)
from litetune.vla_convert import (
    FOLD_TRANSPOSES_SOURCE,
    PolicySource,
    copy_exclusive,
    int4_verdict,
    resolve_policy,
    rounded_limitation,
)
from litetune.vla_convert import _source_block as source_block
from litetune.vla_dataset import CONVERT_RECORD_NAME, DIRECTION

logger = logging.getLogger(__name__)

POLICY_TYPE: Final = vg.POLICY_TYPE
SCHEMA: Final = "litetune.convert.vla-onnx-groot/1"
FORMAT: Final = "onnx"
COMMAND: Final = "convert onnx"
SCRIPT_NAME: Final = "vla_groot_onnx_export.py"
GRAPHS: Final = ("embed", "vision", "llm", "head_prefix", "head_step")
GRAPH_FILES: Final[Mapping[str, str]] = {g: f"{g}.onnx" for g in GRAPHS}
DATA_FILES: Final[Mapping[str, str]] = {g: f"{g}.onnx.data" for g in GRAPHS}
FLOAT_DIR: Final = "_float"
RESERVED: Final = frozenset(
    n.casefold() for n in (*GRAPH_FILES.values(), *DATA_FILES.values(), CONVERT_RECORD_NAME)
)
RECIPES: Final = ("fp32", "fp16", "int8", "int4")
OPSET: Final = 18
WIDTH: Final = vg.WIDTH
PARITY_INPUTS: Final = 4
PARITY_SEED: Final = 0
# MatMulNBits' block, as the LiteRT int4's blocks.
INT4_BLOCK: Final = 32
# A bound on the whole script, not a measurement of it.
DEFAULT_TIMEOUT_S: Final = 8 * 3600

REQUEST_CHECK: Final = "vla onnx request"
ENV_CHECK: Final = "vla onnx environment"
OUTPUT_CHECK: Final = "vla onnx output folder"
EXPORT_CHECK: Final = "vla onnx export"
INTERFACE_CHECK: Final = "vla onnx interface"
BUILD_CHECK: Final = "vla onnx build {recipe}"
PARITY_CHECK: Final = "vla onnx parity {recipe} {graph}"
HEAD_CHECK: Final = "vla onnx parity {recipe} head"
E2E_CHECK: Final = "vla onnx parity {recipe} end to end"
AUDIT_CHECK: Final = "vla onnx dtype audit {recipe} {graph}"
FOLD_CHECK: Final = "vla onnx fold {recipe} {graph}"
FOLDER_CHECK: Final = "vla onnx folder {recipe}"
PUBLISH_CHECK: Final = "vla onnx publish {recipe}"
MODEL_PHASES: Final = frozenset({"patch", "export", "quantize", "session", "parity", "interface"})

NOT_VERIFIED: Final = vg.NOT_VERIFIED
CPU_ONLY: Final = (
    "the parity runs used ONNX Runtime's CPU execution provider; other providers were not run"
)
RANDOM_INPUTS: Final = vg.RANDOM_INPUTS
PROCESSOR_MODEL: Final = vg.PROCESSOR_MODEL
PATH_LEFT_OUT: Final = vl.PATH_LEFT_OUT
PUBLISH_WHERE: Final = vl.PUBLISH_WHERE

# Each recipe: what it writes, the op it must leave in the graphs whose weights it covers, the
# initializer type those weights must be, and for int8 and int4 the MatMulNBits bits and
# accuracy_level. int8 at level 4 (lora_project measurements/2026-12-17-groot-onnx/acc4): LIBERO
# 0.94 at both levels, unresolved over 100 episodes; one observation on ONNX Runtime's x86 CPU
# provider at 4 threads took 3.10 s at level 4, 10.17 s unset and 2.95 s in fp32. int4 at level
# 4 was neither faster nor more accurate there, so int4 leaves it unset.
RECIPE_RULES: Final[Mapping[str, Mapping[str, Any]]] = {
    "fp32": {"name": "none", "what": "the float32 export, no quantization"},
    "fp16": {
        "name": "weight_only_fp16",
        "what": "float16 weights, each read through a Cast to float32; float32 compute",
        "weight_dtype": "FLOAT16",
        "op": "Cast",
    },
    "int8": {
        "name": f"matmul_nbits_int8_b{INT4_BLOCK}",
        "what": "onnxruntime MatMulNBitsQuantizer: every MatMul and Gemm weight 8-bit "
        f"symmetric in blocks of {INT4_BLOCK}, accuracy_level 4 (int8 compute inside each "
        "MatMulNBits, float32 everywhere else), after constant Transposes are folded and "
        "constant Gemms made MatMuls; the embedding table 8-bit (uint8, as quantize_dynamic "
        "writes a Gather's table, read through DequantizeLinear)",
        "weight_dtype": "UINT8",
        "op": "MatMulNBits",
        "bits": 8,
        "accuracy_level": 4,
    },
    "int4": {
        "name": f"matmul_nbits_int4_b{INT4_BLOCK}",
        "what": "weight-only MatMulNBits written by litetune: every MatMul and Gemm weight 4-bit "
        f"symmetric in blocks of {INT4_BLOCK} (an input width {INT4_BLOCK} does not divide "
        "padded with zero columns), its integers computed by GPTQ graph by graph on the "
        "training episodes of a split, each graph calibrated on what the quantized graphs "
        "before it give, rounded to nearest without one; accuracy_level unset (activations "
        "float32), after constant Transposes are folded and constant Gemms made MatMuls; the "
        "embedding table 8-bit as in int8",
        "weight_dtype": "UINT8",
        "op": "MatMulNBits",
        "bits": 4,
        "accuracy_level": None,
    },
}

# The graphs' inputs and outputs by role, in the order the export names them.
ROLES: Final[Mapping[str, tuple[str, ...]]] = {
    "embed": ("input_ids",),
    "vision": ("pixel_values",),
    "llm": (
        "inputs_embeds",
        "position_ids",
        "image_features",
        "deepstack_0",
        "deepstack_1",
        "deepstack_2",
    ),
    "head_prefix": ("features", "key_mask", "state"),
    "head_step": ("actions", "timestep", "state_features", "cross_k", "cross_v", "cross_bias"),
}
OUT_ROLES: Final[Mapping[str, tuple[str, ...]]] = {
    "embed": ("inputs_embeds",),
    "vision": ("image_features", "deepstack_0", "deepstack_1", "deepstack_2"),
    "llm": ("features",),
    "head_prefix": ("state_features", "cross_k", "cross_v", "cross_bias"),
    "head_step": ("velocity",),
}


class GrootOnnxConvertError(OnnxConvertError):
    """A GR00T `convert onnx` request that cannot be run as asked; said before anything runs."""


def recipe_problem(recipes: Sequence[str]) -> str | None:
    if not recipes:
        return "convert onnx needs at least one --recipe; for a GR00T policy: " + ", ".join(RECIPES)
    for recipe in recipes:
        if recipe not in RECIPES:
            return (
                f"convert onnx builds {', '.join(RECIPES)} for a GR00T N1.7 policy; {recipe!r} "
                "is not one of them"
            )
    return None


@dataclass(frozen=True)
class GrootOnnxExportRequest:
    model: str
    output_dir: Path
    recipes: tuple[str, ...]
    timeout_s: int = DEFAULT_TIMEOUT_S
    auto_provision: bool = True
    # None is `os.cpu_count()` for the parity runs.
    threads: int | None = None
    # None is `envs.VLA_GROOT`; tests hand in an environment of their own.
    env: envs.StageEnv | None = None

    def __post_init__(self) -> None:
        cleaned: list[str] = []
        for recipe in self.recipes:
            name = recipe.strip()
            if name not in cleaned:
                cleaned.append(name)
        problem = recipe_problem(cleaned)
        if problem:
            raise GrootOnnxConvertError(problem)
        if not isinstance(self.timeout_s, int) or isinstance(self.timeout_s, bool):
            raise GrootOnnxConvertError(
                f"--timeout-s must be a whole number, not {self.timeout_s!r}"
            )
        if self.timeout_s <= 0:
            raise GrootOnnxConvertError(f"--timeout-s must be positive, not {self.timeout_s}")
        object.__setattr__(self, "recipes", tuple(cleaned))
        object.__setattr__(self, "output_dir", output_root(self.output_dir))

    @property
    def stage_env(self) -> envs.StageEnv:
        return self.env if self.env is not None else envs.VLA_GROOT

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
class GrootOnnxExport:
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
class GrootOnnxExportResult:
    request: GrootOnnxExportRequest
    checks: CheckSet = field(default_factory=lambda: CheckSet(name="convert:onnx:vla:groot"))
    interface: dict[str, Any] | None = None
    versions: dict[str, Any] | None = None
    source: dict[str, Any] | None = None
    patches: dict[str, Any] | None = None
    probes: list[Any] | None = None
    threads: devices.CpuThreads | None = None
    exports: list[GrootOnnxExport] = field(default_factory=list)
    not_attempted: tuple[str, ...] = ()
    limitations: list[str] = field(default_factory=list)
    seconds: dict[str, Any] = field(default_factory=dict)
    float_bytes: dict[str, Any] | None = None
    peak_rss_bytes: int | None = None
    policy: str = POLICY_TYPE
    # The split GPTQ calibrates the int4 recipe on, or why there is none (`int4_calibration`).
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


def raw_interface_problem(raw: Any) -> str | None:
    """Why the script's interface is not usable, or None: the LiteRT path's fields, and the
    timestep buckets the host loop needs."""
    problem = vg.raw_interface_problem(raw)
    if problem:
        return problem
    assert isinstance(raw, dict)
    if not _positive(raw.get("num_timestep_buckets")):
        return (
            f"the script's interface has num_timestep_buckets {raw.get('num_timestep_buckets')!r}"
        )
    return None


def graph_signature_problem(signatures: Any) -> str | None:
    """Why the float graphs' signatures are not the five graphs with their roles, or None."""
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
            "calls": "once per denoising step" if g == "head_step" else "once per observation",
        }
        for g in GRAPHS
    }
    width = raw["width"]
    steps = raw["num_inference_timesteps"]
    buckets = raw["num_timestep_buckets"]
    host = dict(vg.interface_block(raw, _litert_shaped(raw))["host"])
    host.pop("noise", None)
    host.update(
        {
            "input_ids": f"the prompt's ids, right-padded to {width} with pad_token_id, int64; a "
            f"prompt longer than {width} is refused; its image tokens must sit at "
            "image_positions",
            "state": "the preprocessor's state, (1, 1, max_state_dim), into head_prefix",
            "denoising": f"x = noise, standard normal (1, action_horizon, max_action_dim); for k "
            f"in 0 .. N-1: timestep = float32(int(k / N * {buckets})); x = x + (1 / N) * "
            "head_step(x, timestep, head_prefix's outputs). N is num_inference_timesteps "
            f"({steps}) for the policy as trained; another N is the host's choice and was not "
            "measured. The same noise gives the same actions",
            "actions": "x[:, :chunk_size, :action_dim] after the loop is the chunk LeRobot's "
            "predict_action_chunk returns, before the postprocessor (policy_postprocessor.json)",
        }
    )
    return {
        "policy": POLICY_TYPE,
        "runtime": "onnxruntime",
        "graphs": graphs,
        "order": list(GRAPHS),
        "width": width,
        "num_timestep_buckets": buckets,
        **{
            k: raw.get(k)
            for k in (
                "camera_keys",
                "camera_shapes",
                "state_dim",
                "action_dim",
                "max_state_dim",
                "max_action_dim",
                "action_horizon",
                "chunk_size",
                "n_action_steps",
                "num_inference_timesteps",
                "embodiment_tag",
                "embodiment_id",
                "processor_model",
                "template",
                "pad_token_id",
                "image_token_id",
                "grid",
                "image_positions",
                "image_runs",
                "patches_per_image",
                "tokens_per_image",
                "cross_attention_blocks",
            )
        },
        "host": host,
    }


def _litert_shaped(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Placeholder signatures in the LiteRT path's shape, for `vla_groot.interface_block`'s host
    text, which reads only the interface's numbers."""
    return {
        g: {"inputs": [{} for _ in vg._ROLES[g]], "outputs": [{} for _ in vg._OUT_ROLES[g]]}
        for g in vg.GRAPHS
    }


def interface_check(raw: Mapping[str, Any]) -> Check:
    runs = raw["image_runs"]
    return Check.passed(
        INTERFACE_CHECK,
        f"{len(raw['camera_keys'])} camera(s), {sum(b - a for a, b in runs)} image tokens at "
        f"fixed positions {runs}, prompts padded to {raw['width']} tokens, embodiment "
        f"{raw.get('embodiment_tag')!r} (id {raw['embodiment_id']}), actions "
        f"{raw['chunk_size']}x{raw.get('action_dim')} of {raw['action_horizon']}x"
        f"{raw['max_action_dim']}, {raw['num_inference_timesteps']} denoising steps of "
        "head_step",
    )


# -- verdicts on the script's answer --------------------------------------------------------------

_STATS: Final = ("max_abs", "mean_abs", "reference_mean_abs")


def _stats_problem(block: Any) -> str | None:
    if not isinstance(block, dict) or not all(_number(block.get(k)) for k in _STATS):
        return "the parity block does not say what it compared"
    if not isinstance(block.get("finite"), bool):
        return "the parity block does not say whether ONNX Runtime's outputs are finite"
    return None


def _finite(block: Mapping[str, Any]) -> bool:
    return bool(block["finite"]) and all(math.isfinite(block[k]) for k in ("max_abs", "mean_abs"))


def graph_parity_verdict(recipe: str, graph: str, got: Any, interface: Mapping[str, Any]) -> Check:
    """One graph of one recipe in ONNX Runtime on the CPU against what it replaces. Failed for a
    graph whose signature is not the interface's or whose outputs are not finite; could-not-check
    when the block does not say what it compared or the reference is not finite."""
    name = PARITY_CHECK.format(recipe=recipe, graph=graph)
    if not isinstance(got, dict):
        return Check.unchecked(name, f"the script's answer has nothing for {graph}")
    wanted = interface["graphs"][graph]
    strip = [{k: e[k] for k in ("name", "dtype", "shape")} for e in wanted["inputs"]]
    strip_out = [{k: e[k] for k in ("name", "dtype", "shape")} for e in wanted["outputs"]]
    if got.get("ort_inputs") != strip or got.get("ort_outputs") != strip_out:
        return Check.failed(
            name,
            f"{graph}'s signature is not the interface's (names, dtypes or shapes differ)",
            observed={
                "graph": [got.get("ort_inputs"), got.get("ort_outputs")],
                "interface": [strip, strip_out],
            },
        )
    parity = got.get("parity")
    problem = _stats_problem(parity)
    if problem:
        return Check.unchecked(name, problem)
    assert isinstance(parity, dict)
    if parity.get("reference_finite") is not True:
        return Check.unchecked(name, f"the reference outputs of {graph} are not finite")
    if not _finite(parity):
        return Check.failed(name, f"ONNX Runtime's {graph} returned values that are not finite")
    against = parity.get("against") or "the reference"
    return Check.passed(
        name,
        f"ONNX Runtime CPU against {against} on {parity.get('probe_inputs')} input(s): max |Δ| "
        f"{parity['max_abs']:.3g}, mean |Δ| {parity['mean_abs']:.3g} (mean |reference| "
        f"{parity['reference_mean_abs']:.3g}); recorded, no threshold",
    )


def chained_verdict(name: str, block: Any, what: str) -> Check:
    """The head (prefix, the host's Euler loop over step) against LeRobot's get_action, or the
    five graphs against predict_action_chunk: recorded, failed only when not finite."""
    problem = _stats_problem(block)
    if problem:
        return Check.unchecked(name, problem)
    assert isinstance(block, dict)
    if block.get("reference_finite") is not True:
        return Check.unchecked(name, "LeRobot's actions are not finite")
    if not _finite(block):
        return Check.failed(name, f"{what} returned actions that are not finite")
    cosine = block.get("cosine")
    said = f", cosine {cosine:.6f}" if _number(cosine) else ""
    return Check.passed(
        name,
        f"{what}, same noise, {block.get('probe_inputs')} seeded observations: max |Δ| "
        f"{block['max_abs']:.3g}, mean |Δ| {block['mean_abs']:.3g}{said} (mean |action| "
        f"{block['reference_mean_abs']:.3g}); recorded, no threshold",
    )


# What int8 and int4 write for the embed graph's table: `quantize_dynamic` of a Gather writes the
# table uint8 and a DequantizeLinear before the Gather (onnxruntime 1.32.0, measured on a random
# GR00T policy, 2026-12-17).
EMBED_RULE: Final[Mapping[str, str]] = {"op": "DequantizeLinear", "weight_dtype": "UINT8"}


def audit_verdict(recipe: str, graph: str, audit: Any) -> Check:
    """A written graph against its recipe: fp32 holds no narrow weight; fp16, int8 and int4 hold
    the op their rule writes (the embed graph's table its own, `EMBED_RULE`) and leave no
    quantizable weight float32 ("requested int8, wrote float" is a failure, not a pass). A graph
    in which the audit found no weight to cover could not be checked: every graph holds
    weights, so none found means the audit did not see them."""
    name = AUDIT_CHECK.format(recipe=recipe, graph=graph)
    if not isinstance(audit, dict):
        return Check.unchecked(name, "no dtype audit")
    by_dtype = audit.get("initializers_by_dtype")
    ops = audit.get("ops")
    left = audit.get("float_weights")
    weights = audit.get("quantizable_weights")
    if not isinstance(by_dtype, dict) or not isinstance(ops, dict) or not isinstance(left, list):
        return Check.unchecked(name, "the dtype audit does not say what the graph holds")
    if not _number(weights):
        return Check.unchecked(name, "the dtype audit does not count the weights")
    rule = RECIPE_RULES[recipe]
    if recipe == "fp32":
        narrow = {k: v for k, v in by_dtype.items() if k in ("FLOAT16", "INT8", "UINT8", "INT4")}
        if narrow:
            return Check.failed(name, f"requested fp32 and the graph holds {narrow}")
        return Check.passed(name, f"float32: {by_dtype}")
    want_op, want_dtype = rule["op"], rule["weight_dtype"]
    if graph == "embed" and recipe in ("int8", "int4"):
        want_op, want_dtype = EMBED_RULE["op"], EMBED_RULE["weight_dtype"]
    if weights == 0:
        return Check.unchecked(
            name, f"the audit found no weight a {recipe} rule covers in {graph}; {by_dtype}"
        )
    if not ops.get(want_op) or not by_dtype.get(want_dtype):
        return Check.failed(
            name,
            f"requested {recipe} ({rule['name']}) and the graph holds no {want_op} reading "
            f"{want_dtype} weights: {by_dtype}",
            observed=dict(audit),
        )
    if left:
        return Check.failed(
            name,
            f"requested {recipe}: {len(left)} of {weights} weight(s) are still read in float, "
            f"directly or through a Transpose ({', '.join(map(str, left[:5]))}"
            f"{'...' if len(left) > 5 else ''})",
            observed=dict(audit),
        )
    if "bits" in rule and graph != "embed":
        written, bits = audit.get("matmul_nbits"), audit.get("matmul_nbits_bits")
        levels = audit.get("matmul_nbits_accuracy_levels")
        others = {k: v for k, v in ops.items() if k in ("MatMulInteger", "DynamicQuantizeLinear")}
        if (
            written != weights
            or bits != [rule["bits"]]
            or levels != [rule["accuracy_level"]]
            or others
        ):
            return Check.failed(
                name,
                f"requested {recipe}: the written graph has {written!r} MatMulNBits of bits "
                f"{bits!r} at accuracy levels {levels!r} for the float graph's {weights} constant "
                f"weights, and {others or 'no'} dynamic quantization ops; each weight must be one "
                f"{rule['bits']}-bit MatMulNBits at accuracy level {rule['accuracy_level']}",
                observed=dict(audit),
            )
    return Check.passed(
        name, f"{weights} weight(s) written as {want_dtype}, read by {want_op}: {by_dtype}"
    )


# The largest |Δ| allowed between a float graph and the same graph with its constant Transposes
# folded and its constant Gemms made MatMuls, both in ONNX Runtime's CPU provider on the graph's
# parity inputs. A transpose moves values; a MatMul plus Add for a Gemm sums in another order.
# The SmolVLA path holds its fold to the same bound (fix/vla-onnx-int8).
FOLD_TOLERANCE: Final = 1e-4


def fold_verdict(recipe: str, graph: str, fold: Any) -> Check:
    """int8 and int4's fold of one graph, before quantizing: what was folded, and the folded
    float graph against the float graph. Failed beyond `FOLD_TOLERANCE` or not finite."""
    name = FOLD_CHECK.format(recipe=recipe, graph=graph)
    parity = fold.get("parity") if isinstance(fold, dict) else None
    if not isinstance(parity, dict) or not _number(parity.get("max_abs")):
        return Check.unchecked(name, "the script's answer does not say what folding did")
    worst = parity["max_abs"]
    if parity.get("finite") is not True or not math.isfinite(worst):
        return Check.failed(name, f"the folded {graph} graph returned values that are not finite")
    if worst > FOLD_TOLERANCE:
        return Check.failed(
            name,
            f"folding changed {graph}'s outputs by up to {worst:.3g}, beyond "
            f"{FOLD_TOLERANCE:.3g}",
            observed=dict(fold),
        )
    return Check.passed(
        name,
        f"{fold.get('transposes_folded')} Transpose(s) of initializers folded and "
        f"{fold.get('gemms_as_matmuls')} Gemm(s) made MatMuls before quantizing; the folded "
        f"graph against the float graph on {parity.get('probe_inputs')} input(s): max |Δ| "
        f"{worst:.3g} (bound {FOLD_TOLERANCE:.3g})",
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
    result: GrootOnnxExportResult, events: EventStream, check: Check
) -> GrootOnnxExportResult:
    _add(result.checks, events, check)
    result.not_attempted = tuple(result.request.recipes)
    events.stage_finished(result.outcome.value, attempted=0)
    return result


@dataclass(frozen=True)
class _Staging:
    root: Path

    @property
    def gptq_dir(self) -> Path:
        return self.root / GPTQ_DIR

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


# -- int4 by GPTQ ---------------------------------------------------------------------------------

# Where the script keeps GPTQ's work: the int4 embed graph it feeds the language model, the stages'
# items it keeps on disk.
GPTQ_DIR: Final = "_gptq"


def int4_calibration(
    model: str, recipes: Sequence[str], timeout_s: int
) -> tuple[vl.Calibration | None, str | None]:
    """The split int4's GPTQ calibrates on, as `convert onnx` finds it for SmolVLA
    (`vl.calibration_of`: the split `tune` recorded, else none, to be made from the training
    dataset by `vl.training_calibration` once the environment is ready), and None; or None and
    why the request is refused: a LITETUNE_DEVICE that is not one."""
    if "int4" not in recipes:
        return None, None
    try:
        vla_int4_tune.tuning_spec(timeout_s)
    except devices.DeviceSettingError as exc:
        return None, str(exc)
    return vl.calibration_of(model, None, none_given=""), None


def calibration_block(
    calibration: vl.Calibration | None, policy_dir: Path, timeout_s: int
) -> dict[str, Any]:
    """What the script is told of the split: the frames to draw (`vl.calibration_spec`), or why
    there are none."""
    return {
        "calibration": (
            vl.calibration_spec(calibration, policy_dir, timeout_s)
            if calibration is not None
            else None
        ),
        "calibration_reason": calibration.detail if calibration is not None else None,
    }


def int4_outcome(
    recipe: str,
    got: Mapping[str, Any],
    calibration: vl.Calibration | None,
    files: Sequence[str],
) -> tuple[dict[str, Any], Check, str | None]:
    """int4's account (`vl.int4_record`), its check (`int4_verdict` over the graph files: they
    must hold the packed weights the script wrote; a weight no single layer equals, rounded to
    nearest, passes with its `!` caveat) and the limitation a folder with rounded weights
    carries."""
    record = vl.int4_record(got, calibration)
    check = int4_verdict(recipe, record, ", ".join(files))
    return record, check, rounded_limitation(record)


def script_spec(
    request: GrootOnnxExportRequest,
    source: PolicySource,
    staging: _Staging,
    threads: int,
    calibration: vl.Calibration | None = None,
) -> dict[str, Any]:
    return {
        "policy": str(source.policy_dir.absolute()),
        "float_dir": str(staging.float_dir),
        "gptq_dir": str(staging.gptq_dir),
        **calibration_block(calibration, source.policy_dir, request.timeout_s),
        "recipes": [
            {"name": recipe, "out_dir": str(staging.out(recipe))} for recipe in request.recipes
        ],
        "probe_inputs": PARITY_INPUTS,
        "seed": PARITY_SEED,
        "threads": threads,
        "width": WIDTH,
        "opset": OPSET,
        "int4_block": INT4_BLOCK,
        "accuracy_levels": {r: RECIPE_RULES[r]["accuracy_level"] for r in ("int8", "int4")},
        "answer": str(staging.answer),
    }


def run_groot_onnx_export(
    request: GrootOnnxExportRequest, events: EventStream | None = None
) -> GrootOnnxExportResult:
    """Export, check and publish every requested recipe of a GR00T N1.7 policy as ONNX. Raises
    nothing about the policy: every refusal and failure is a check in the result, and a recipe
    is published only when its own checks passed."""
    envs.forget_reported_drops()
    events = events or EventStream(echo_json=False)
    events.stage_started(
        "convert-onnx-vla-groot", model=request.model, recipes=list(request.recipes)
    )
    result = GrootOnnxExportResult(request=request)
    env = request.stage_env
    if not env.ready:
        refusal = env.refusal()
        if refusal:
            return _stopped(result, events, Check.unchecked(REQUEST_CHECK, refusal))
    source, refused = resolve_policy(Path(request.model), COMMAND, RESERVED)
    if refused or source is None:
        return _stopped(result, events, Check.unchecked(REQUEST_CHECK, refused or "not GR00T"))
    result.calibration, refused = int4_calibration(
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
            f"GR00T N1.7 policy ({shareable_name(request.model)}), recipes "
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
        staging = _Staging(request.output_dir / f".vla-onnx-groot.partial-{os.getpid()}")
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
                export = GrootOnnxExport(
                    recipe=recipe, checks=CheckSet(name=f"convert:onnx:vla:groot:{recipe}")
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
        export = GrootOnnxExport(
            recipe=recipe, checks=CheckSet(name=f"convert:onnx:vla:groot:{recipe}")
        )
        assert int4_stop is not None
        _add(export.checks, events, int4_stop)
        result.exports.append(export)
    events.stage_finished(result.outcome.value, attempted=len(result.exports))
    return result


def _run_script(
    request: GrootOnnxExportRequest,
    result: GrootOnnxExportResult,
    source: PolicySource,
    staging: _Staging,
    events: EventStream,
) -> dict[str, Any] | None:
    assert result.threads is not None
    env = request.stage_env
    staging.script.write_text(GROOT_ONNX_EXPORT_SCRIPT, encoding="utf-8")
    # The GPTQ arithmetic, imported by the script from beside it (`int4_gptq.CORE_FILE`).
    shutil.copyfile(int4_gptq.CORE_FILE, staging.root / int4_gptq.CORE_FILE.name)
    spec = script_spec(request, source, staging, result.threads.used or 1, result.calibration)
    staging.spec.write_text(json.dumps(spec), encoding="utf-8")
    events.note(
        f"exporting {', '.join(request.recipes)} to ONNX (five graphs) in {env.name}",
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
            "applied": [dict(p) for p in vg.PATCHES if p["name"] in ONNX_PATCHES]
            + [dict(p) for p in HEAD_PATCHES],
            "counts": patches.get("counts"),
            "effect": patches.get("effect"),
        }
    probes = answer.get("probes")
    result.probes = list(probes) if isinstance(probes, list) else None
    if answer.get("ok") is not True:
        _add(result.checks, events, _phase_check(EXPORT_CHECK, answer, "the export"))
        return None
    raw = answer.get("interface")
    problem = raw_interface_problem(raw) or graph_signature_problem(answer.get("signatures"))
    if problem or not isinstance(raw, dict):
        unchecked(problem or "no interface")
        return None
    seconds = answer.get("export_seconds")
    if isinstance(seconds, dict):
        result.seconds["export_float"] = {k: v for k, v in seconds.items() if _number(v)}
    floats = answer.get("float_bytes")
    result.float_bytes = dict(floats) if isinstance(floats, dict) else None
    peak = answer.get("peak_rss_bytes")
    result.peak_rss_bytes = peak if isinstance(peak, int) and not isinstance(peak, bool) else None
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
    request: GrootOnnxExportRequest,
    result: GrootOnnxExportResult,
    source: PolicySource,
    export: GrootOnnxExport,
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
            export.int4, held, said = int4_outcome(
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
                verdicts.append(fold_verdict(recipe, g, block.get("fold")))
            verdicts.append(audit_verdict(recipe, g, block.get("dtype_audit")))
            verdicts.append(graph_parity_verdict(recipe, g, block, result.interface))
        verdicts.append(
            chained_verdict(
                HEAD_CHECK.format(recipe=recipe),
                export.head,
                "head_prefix and head_step in ONNX Runtime with the host's Euler loop against "
                "LeRobot's get_action",
            )
        )
        verdicts.append(
            chained_verdict(
                E2E_CHECK.format(recipe=recipe),
                export.e2e,
                "the five graphs chained in ONNX Runtime on the CPU against LeRobot's "
                "predict_action_chunk, over the normalized chunk",
            )
        )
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
    export: GrootOnnxExport, answer: Mapping[str, Any], staging: _Staging, events: EventStream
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
    request: GrootOnnxExportRequest,
    result: GrootOnnxExportResult,
    export: GrootOnnxExport,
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
        PROCESSOR_MODEL,
        *vl._no_local(export.limitations, needles),
        *shareable,
    ]
    if len(shareable) < len(result.limitations):
        limitations.append(PATH_LEFT_OUT)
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
            "torch_onnx_export": {"dynamo": True, "opset": OPSET, "external_data": True},
            "quantizer": quantizer_of(export.recipe, RECIPE_RULES),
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
            "reference": "LeRobot's own modules, get_action and predict_action_chunk, torch CPU "
            "float32, bfloat16 autocast off; head_prefix and head_step against their torch "
            "modules",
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
        "limitations": limitations,
    }


def quantizer_of(recipe: str, rules: Mapping[str, Mapping[str, Any]]) -> dict[str, Any] | None:
    """Who wrote a recipe's narrow weights: none for fp32, ONNX Runtime's tools for fp16 and
    int8, litetune's own MatMulNBits writer for int4 (`ONNX_INT4_SOURCE`)."""
    if recipe == "fp32":
        return None
    return {
        "package": "litetune" if recipe == "int4" else "onnxruntime",
        "recipe": rules[recipe]["name"],
    }


def _publish(
    request: GrootOnnxExportRequest,
    export: GrootOnnxExport,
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
    events.artifact(str(target), name=f"onnx vla groot {export.recipe}", verified=False)


def summarise(result: GrootOnnxExportResult) -> list[str]:
    lines = [
        f"outcome: {result.outcome.value}",
        f"  {result.request.model} (GR00T N1.7): ONNX {', '.join(GRAPHS)}, "
        f"{', '.join(result.request.recipes)}",
    ]
    if result.interface is not None:
        lines.append(
            f"  interface: {len(result.interface['camera_keys'])} camera(s), prompt "
            f"{result.interface['width']} tokens, actions {result.interface['chunk_size']}x"
            f"{result.interface['action_dim']}, {result.interface['num_inference_timesteps']} "
            "head_step calls"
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


def is_groot_onnx_record(record: Mapping[str, Any]) -> bool:
    return record.get("policy") == POLICY_TYPE and record.get("format") == FORMAT


def groot_onnx_graphs(
    model: Path, interface: Mapping[str, Any], backend: str
) -> dict[str, Any] | str:
    """What the verify scripts need to serve a GR00T ONNX folder (`GROOT_ONNX_CANDIDATE`), read
    off its convert.json interface, or why it cannot be."""
    if backend != "cpu":
        return (
            f"a GR00T ONNX folder runs on ONNX Runtime's CPU execution provider; --backend "
            f"{backend} is not offered for it"
        )
    graphs = interface.get("graphs")
    if not isinstance(graphs, dict) or set(graphs) != set(GRAPHS):
        return f"its {CONVERT_RECORD_NAME} interface does not name the graphs {', '.join(GRAPHS)}"
    paths: dict[str, str] = {}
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
    problem = raw_interface_problem(dict(interface))
    if problem:
        return f"its {CONVERT_RECORD_NAME} interface: {problem.replace('the script', 'it')}"
    positions = interface.get("image_positions")
    if not (isinstance(positions, list) and all(isinstance(p, int) for p in positions)):
        return f"its {CONVERT_RECORD_NAME} interface has no image_positions"
    return {
        "runtime": "onnx",
        "paths": paths,
        "accelerator": "cpu",
        "threads": None,
        "interface": {
            k: interface[k]
            for k in (
                "width",
                "pad_token_id",
                "image_token_id",
                "image_positions",
                "embodiment_id",
                "num_inference_timesteps",
                "num_timestep_buckets",
            )
        },
    }


def data_files(record: Mapping[str, Any]) -> list[str]:
    """Every graph and weights file a GR00T ONNX convert.json's interface names; [] when it
    names none or one that is not a plain file name."""
    interface = record.get("interface")
    graphs = interface.get("graphs") if isinstance(interface, dict) else None
    if not isinstance(graphs, dict) or not graphs:
        return []
    names: list[str] = []
    for entry in graphs.values():
        for key in ("file", "data"):
            name = entry.get(key) if isinstance(entry, dict) else None
            if not isinstance(name, str) or not name or Path(name).name != name:
                return []
            names.append(name)
    return names


__all__ = [
    "DEFAULT_TIMEOUT_S",
    "GRAPHS",
    "RECIPES",
    "SCHEMA",
    "GrootOnnxExportRequest",
    "GrootOnnxExportResult",
    "audit_verdict",
    "chained_verdict",
    "data_files",
    "graph_parity_verdict",
    "groot_onnx_graphs",
    "interface_block",
    "is_groot_onnx_record",
    "run_groot_onnx_export",
    "summarise",
]


# The LiteRT path's rewrites the ONNX graphs keep (`vla_groot.PATCHES`): the vision and language
# graphs are the LiteRT path's modules; the head is rewritten as `HEAD_PATCHES` say.
ONNX_PATCHES: Final = frozenset(
    {
        "groot_base_from_defaults",
        "vision_static_chunks",
        "vision_host_tables",
        "patch_embed_as_matmul",
        "vision_3d",
        "llm_causal_mask_constant",
        "grouped_query_attention_along_sequence",
        "mrope_channel_masks",
        "attention_3d",
        "image_features_at_fixed_positions",
        "head_embodiment_slice",
        "vl_self_attention_key_mask",
    }
)
HEAD_PATCHES: Final = (
    {
        "name": "head_split_by_call",
        "where": "GR00TN17ActionHead.get_action (lerobot 0.7.0 groot_n1_7.py) and AlternateVLDiT",
        "why": "the DiT runs once per denoising step, everything before it once per observation; "
        "one graph with the steps unrolled fixes their count at export",
        "how": "head_prefix: vlln, the VL self-attention, the state encoder and every cross-"
        "attention block's keys and values over the VL features with its additive key bias; "
        "head_step: the action encoder, the position embedding, the DiT reading those keys and "
        "values, the action decoder; the host runs LeRobot's Euler loop",
        "effect": "measured on every run: the head with the host loop against LeRobot's "
        "get_action (`patches.effect` head)",
    },
)


# Runs inside envs.VLA_GROOT. Spec: `script_spec`. Writes the answer:
#   {"ok": true, "versions", "interface", "signatures": {graph: {inputs, outputs}}, "probes",
#    "patches": {"counts", "effect"}, "export_seconds", "float_bytes",
#    "recipes": {name: {"ok": true, "graphs": {graph: {"parity", "dtype_audit", "ort_inputs",
#                       "ort_outputs"}}, "head", "e2e", "seconds"} | {"ok": false, "phase",
#                       "reason"}}}
#   or {"ok": false, "phase", "reason", "versions"}; exits 0 once written.
_MAIN_MARK: Final = '\nif __name__ == "__main__":'
if vg._GROOT_SCRIPT_BODY.count(_MAIN_MARK) != 1:
    raise ImportError("vla_groot's export script no longer ends in one __main__ block")
# The LiteRT script's loading, reference recording, layout, interface and its vision and language
# graphs, without its main: the ONNX script defines its own below.
_SHARED_BODY: Final = vg._GROOT_SCRIPT_BODY.split(_MAIN_MARK)[0]

HEAD_SPLIT_SOURCE: Final = r'''
# -- the action head split by call frequency (vla_groot_onnx HEAD_PATCHES) ------------------------


def _attend(torch, q, k, v, bias):
    """softmax(q k^T / sqrt(d) + bias) v over (heads, n, d) tensors, float32."""
    sc = torch.matmul(q, k.transpose(-1, -2)) * (q.shape[-1] ** -0.5)
    if bias is not None:
        sc = sc + bias
    return torch.matmul(torch.softmax(sc, dim=-1), v)


def _heads(x, heads):
    n = x.shape[1]
    return x.reshape(n, heads, -1).transpose(0, 1)


def _merge(x):
    h, n, d = x.shape
    return x.transpose(0, 1).reshape(1, n, h * d)


def head_split(torch, head, eid, width, image_positions):
    """GR00T N1.7's action head as head_prefix (once per observation) and head_step (once per
    denoising step), the embodiment's tables cut to `eid`. Raises on a configuration the split
    does not cover rather than export something else."""
    nn = torch.nn
    cfg = head.config
    if not cfg.use_alternate_vl_dit:
        raise ValueError("the split is written for AlternateVLDiT (use_alternate_vl_dit)")
    dit = head.model
    if not dit.config.interleave_self_attention:
        raise ValueError("AlternateVLDiT without interleave_self_attention")
    every = int(dit.attend_text_every_n_blocks)
    blocks = list(dit.transformer_blocks)
    cross = [i for i in range(len(blocks)) if i % 2 == 0]
    text_blocks = [i for i in cross if i % (2 * every) == 0]

    def table(m):
        """Embodiment `eid`'s x W + b of a CategorySpecificLinear, as a module (`matmul_layer`)."""
        return matmul_layer(torch, m.W.data[eid].clone(), m.b.data[eid].clone())

    def check_attention(attn):
        if (attn.spatial_norm is not None or attn.group_norm is not None
                or attn.norm_q is not None or attn.norm_k is not None
                or attn.residual_connection or attn.rescale_output_factor != 1.0
                or attn.norm_cross):
            raise ValueError("an Attention configuration the split does not cover")

    for b in blocks:
        check_attention(b.attn1)
        if b.pos_embed is not None or b.norm_type != "ada_norm":
            raise ValueError("a DiT block the split does not cover")
    vl_blocks = (list(head.vl_self_attention.transformer_blocks)
                 if hasattr(head.vl_self_attention, "transformer_blocks") else [])
    for b in vl_blocks:
        check_attention(b.attn1)
        if b.pos_embed is not None or b.norm_type == "ada_norm":
            raise ValueError("a VL self-attention block the split does not cover")
    image = torch.zeros(1, width, dtype=torch.bool)
    image[0, image_positions] = True

    class Prefix(nn.Module):
        def __init__(self):
            super().__init__()
            self.vlln = head.vlln
            self.vl = nn.ModuleList(vl_blocks)
            self.dit = nn.ModuleList(blocks)
            self.s1 = table(head.state_encoder.layer1)
            self.s2 = table(head.state_encoder.layer2)
            self.register_buffer("img", image.to(torch.float32))

        def vl_block(self, b, h, bias):
            x = b.norm1(h)
            a = b.attn1
            o = _attend(torch, _heads(a.to_q(x), a.heads), _heads(a.to_k(x), a.heads),
                        _heads(a.to_v(x), a.heads), bias)
            h = a.to_out[1](a.to_out[0](_merge(o))) + h
            return b.ff(b.norm3(h)) + h

        def forward(self, features, key_mask, state):
            keep = key_mask.to(torch.float32).reshape(1, 1, -1)
            bias = (keep - 1.0) * 1e9
            h = self.vlln(features)
            for b in self.vl:
                h = self.vl_block(b, h, bias)
            s = self.s2(torch.relu(self.s1(state)))
            text = keep * (1.0 - self.img).reshape(1, 1, -1)
            img = keep * self.img.reshape(1, 1, -1)
            ks, vs, biases = [], [], []
            for i in cross:
                a = self.dit[i].attn1
                ks.append(_heads(a.to_k(h), a.heads))
                vs.append(_heads(a.to_v(h), a.heads))
                biases.append(((text if i in text_blocks else img) - 1.0) * 1e9)
            return s, torch.stack(ks), torch.stack(vs), torch.stack(biases)

    enc = head.action_encoder

    class Step(nn.Module):
        def __init__(self):
            super().__init__()
            self.dit = nn.ModuleList(blocks)
            self.t_enc = dit.timestep_encoder
            self.norm_out = dit.norm_out
            self.proj_out_1, self.proj_out_2 = dit.proj_out_1, dit.proj_out_2
            for name, m in (("e1", enc.W1), ("e2", enc.W2), ("e3", enc.W3),
                            ("d1", head.action_decoder.layer1),
                            ("d2", head.action_decoder.layer2)):
                setattr(self, name, table(m))
            self.half = enc.pos_encoding.embedding_dim // 2
            self.horizon = head.action_horizon
            if cfg.add_pos_embed:
                self.register_buffer("pos", head.position_embedding.weight.data[
                    :self.horizon].clone()[None])
            else:
                self.pos = None

        def ada(self, norm, x, temb):
            scale, shift = norm.linear(norm.silu(temb)).chunk(2, dim=1)
            return norm.norm(x) * (1 + scale[:, None]) + shift[:, None]

        def forward(self, actions, timestep, state_features, cross_k, cross_v, cross_bias):
            # The action encoder's sinusoidal time encoding, as LeRobot computes it
            # (groot_n1_7.SinusoidalPositionalEncoding).
            exponent = -torch.arange(self.half, dtype=torch.float32) * (
                torch.log(torch.tensor(10000.0)) / self.half)
            freqs = timestep.reshape(1, 1, 1) * exponent.exp()
            time_emb = torch.cat([torch.sin(freqs), torch.cos(freqs)], dim=-1)
            time_emb = time_emb * torch.ones(1, self.horizon, 1)
            a = self.e1(actions)
            x = torch.cat([a, time_emb], dim=-1)
            x = self.e2(x)
            x = x * torch.sigmoid(x)
            x = self.e3(x)
            if self.pos is not None:
                x = x + self.pos
            h = torch.cat([state_features, x], dim=1)
            temb = self.t_enc(timestep.reshape(1))
            c = 0
            for i, b in enumerate(self.dit):
                y = self.ada(b.norm1, h, temb)
                attn = b.attn1
                q = _heads(attn.to_q(y), attn.heads)
                if i % 2 == 0:
                    o = _attend(torch, q, cross_k[c], cross_v[c], cross_bias[c])
                    c += 1
                else:
                    o = _attend(torch, q, _heads(attn.to_k(y), attn.heads),
                                _heads(attn.to_v(y), attn.heads), None)
                h = attn.to_out[1](attn.to_out[0](_merge(o))) + h
                h = b.ff(b.norm3(h)) + h
            shift, scale = self.proj_out_1(torch.nn.functional.silu(temb)).chunk(2, dim=1)
            h = self.norm_out(h) * (1 + scale[:, None]) + shift[:, None]
            h = self.proj_out_2(h)
            h = self.d2(torch.relu(self.d1(h)))
            return h[:, -self.horizon:]

    counts = {"dit_blocks": len(blocks), "cross_attention_blocks": len(cross),
              "text_blocks": len(text_blocks), "vl_self_attention_blocks": len(vl_blocks),
              "image_tokens": len(image_positions)}
    return Prefix().eval(), Step().eval(), counts


def step_buckets(num_steps, buckets):
    """The timestep bucket of each Euler step, as LeRobot computes it (groot_n1_7
    denoise_step: int(step / num_steps * num_timestep_buckets))."""
    return [int((k / float(num_steps)) * buckets) for k in range(num_steps)]


def integrate(np, step_fn, noise, num_steps, buckets, seen=None):
    """LeRobot's Euler loop (flow_matching.euler_integrate, NOISE_AT_ZERO, step-aware, no RTC):
    x starts at the noise and moves by dt * v, dt = 1 / num_steps, in float32. `seen` collects
    each step's (x, timestep) when given."""
    x = np.asarray(noise, np.float32)
    dt = 1.0 / num_steps
    for bucket in step_buckets(num_steps, buckets):
        t = np.full((1,), bucket, np.float32)
        if seen is not None:
            seen.append((x.copy(), t))
        v = np.asarray(step_fn(x, t), np.float32)
        x = (x + dt * v).astype(np.float32)
    return x
'''

# int4 of a policy cut into ONNX graphs, shared by GR00T's and π0.5's `convert onnx` scripts:
# SmolVLA's MatMulNBits writer (`int4_graph`, its packing and its read-back `int4_held`), its
# grid (`on_grid`: symmetric blocks of 32, a K 32 does not divide padded with zero columns) and
# its match of a graph weight to a torch layer by value (`layers_by_key`, `each_layer`); then
# GPTQ graph by graph on that grid (`vla_litert.GRAPHS_GPTQ_SOURCE`'s `graphs_gptq` with
# `onnx_group`) and each graph written from its float file with GPTQ's integers. Reads `folded`,
# `save_with_data`, `Ort`, `all_nodes` and the GPTQ sources, which each script defines.
ONNX_INT4_SOURCE: Final = (
    "import traceback\n\n\n"
    + vl.script_functions(
        SMOLVLA_EXPORT_SCRIPT,
        (
            "attrs",
            "weight_sites",
            "in_subgraphs",
            "names_in",
            "fresh",
            "weight_key",
            "layers_by_key",
            "each_layer",
            "padded_hessian",
            "on_grid",
            "pack_nibbles",
            "pack_int4_zeros",
            "pack_int4",
            "unpack_int4",
            "digest",
            "packed_names",
            "int4_graph",
            "int4_held",
            "gptq_failed",
        ),
    )
    + r'''
# -- int4 by GPTQ over the ONNX graphs (vla_groot_onnx ONNX_INT4_SOURCE) -------------------------


def onnx_group(torch, np, core, linears, report, grid):
    """`graphs_gptq`'s quantise_group on the ONNX int4 grid (`on_grid`): each weight of the group
    by GPTQ from the group's Hessian, padded to whole blocks (`padded_hessian`, one inverse a
    group), or rounded to nearest where no frame reached it. The layer's float weight becomes
    its dequantized values; `grid` gets (MatMulNBits' B and scales, `pack_int4`, K, and
    whether GPTQ computed it)."""
    def quantise_group(names, h):
        live = h is not None and bool(np.any(np.diag(h)))
        hinv = core.inverse_factor(padded_hessian(np, core, h)) if live else None
        for name in names:
            module = linears[name]
            w = weight_of(torch, module)
            k = w.shape[1]
            q, s, how = on_grid(np, core, w, h if live else None, hinv=hinv)
            values = np.ascontiguousarray(core.dequantize(q, s)[:, :k])
            if how == "gptq":
                rq, rs, _ = on_grid(np, core, w, None)
                report["layers_gptq"] += 1
                report["weighted_error"]["gptq"] += core.weighted_error(w, values, h)
                report["weighted_error"]["round_to_nearest"] += core.weighted_error(
                    w, core.dequantize(rq, rs)[:, :k], h)
            else:
                report["layers_rounded"].append(name)
            set_weight(torch, module, values)
            grid[name] = (*pack_int4(np, q, s, core.GROUP), k, how == "gptq")
    return quantise_group


def quantized_embed(np, torch, build_embed, src, dst, threads):
    """The int4 recipe's embed graph (`build_embed(src, dst)`: its table 8-bit) in ONNX Runtime,
    as a function of the ids ((1, W), cast by `Ort` to the graph's int64) to their rows (a
    tensor): what the graph after it is fed in the chain."""
    build_embed(src, dst)
    graph = Ort(dst, threads)

    def embed(ids):
        return torch.from_numpy(np.asarray(graph(ids)[0], np.float32))
    return embed


def onnx_int4_by_gptq(spec, torch, np, policy, modules, record_one, fits, stages_of, guard=None):
    """GPTQ for the int4 recipe, once, after the float graphs are written: the calibration frames
    through LeRobot (`calibration_frames` with `record_one` and `fits`), every linear layer the
    graphs read put on the ONNX int4 grid stage by stage (`graphs_gptq` with `onnx_group` over
    `stages_of(records, store)`). Each layer is keyed by its float weight first
    (`layers_by_key`), so that a graph's weight finds its layer by value. Returns the account
    with "grid" and "keys", or rounded to nearest with the reason where GPTQ does not apply; a
    step that fails is "gptq_unfinished", saying why. The layers keep GPTQ's values; the graphs
    are written from the float files, so the other recipes never see them."""
    from pathlib import Path

    started = time.time()
    cal = spec["calibration"]
    store = ArrayStore(Path(spec["gptq_dir"]) / "_items")
    try:
        core = gptq_core()
        if cal["block"] != core.GROUP:
            raise ValueError(f"block {cal['block']} is not gptq_core's {core.GROUP}")
        linears = graph_linears(torch, policy, modules)
        keys = layers_by_key(np, ((n, weight_of(torch, m)) for n, m in linears.items()))
        records, frames = calibration_frames(torch, policy, cal, record_one, fits, guard)
        if len(records) < cal["min_frames"]:
            return {"method": "round_to_nearest",
                    "reason": f"{frames['frames']} usable frames ({frames['left_out']} of "
                              f"{frames['drawn']} drawn left out: not the graphs' layout, or "
                              f"{frames.get('too_long', 0)} a prompt the tokenizer would cut) in "
                              f"the {frames['episodes']} training episodes drawn, fewer than "
                              f"{cal['min_frames']}"}
        grid, report = {}, fresh_report()
        account = graphs_gptq(torch, np, core, stages_of(records, store), linears, cal["seed"],
                              cal["block"], report, grid,
                              onnx_group(torch, np, core, linears, report, grid))
        del records
        gc.collect()
        if not report["layers_gptq"]:
            return {"method": "round_to_nearest",
                    "reason": "no calibration frame reached any of the linear layers the graphs "
                              "read, so every one would be rounded to nearest"}
    except Exception as exc:  # noqa: BLE001 -- a step that fails is GPTQ unfinished, said
        return {"method": "gptq_unfinished", "reason": gptq_failed(exc)}
    finally:
        store.clear()
    record = graphs_gptq_record(started, frames, account, report, grid)
    # LiteRT's grid repairs (`gptq_one`); the ONNX grid stores every scale as it is.
    for key in ("repaired_blocks", "repaired_rows", "rows_for_vanishing"):
        record.pop(key, None)
    record["keys"] = keys
    return record


def int4_onnx(np, g, src, dst, gptq, block, compare):
    """int4 of graph `g`: its float graph folded (`folded`, the folded graph checked by
    `compare` before anything is quantized), every constant MatMul weight a 4-bit MatMulNBits
    (`int4_graph`) holding GPTQ's integers for the layer it equals by value (`each_layer` on
    `gptq["keys"]`), rounded to nearest on the same grid where GPTQ did not run, the weight
    equals no single layer, or no frame reached its layer; then the written graph read back
    (`int4_held`). Returns (the fold's record, the graph's int4 account)."""
    import onnx

    core = gptq_core()
    if block != core.GROUP:
        raise ValueError(f"block {block} is not gptq_core's {core.GROUP}")
    stage = dst.parent / (dst.stem + ".folded.onnx")
    fold = folded(np, src, stage)
    fold["parity"] = compare(stage)
    model = onnx.load(str(stage), load_external_data=True)
    layouts = {}
    for _, weight, layout, _ in weight_sites(model):
        if layouts.setdefault(weight, layout) != layout:
            raise ValueError(f"{weight} is read in two layouts")
    by_gptq = gptq.get("method") == "gptq"
    computed = gptq.get("grid") or {}
    grid, without, rounded = {}, [], []
    for weight, layer, w in each_layer(np, model, layouts, gptq.get("keys") or {}):
        n, k = w.shape
        if by_gptq and layer in computed:
            packed, scales, _, solved = computed[layer]
            kp = packed.size * 2 // n
            grid[weight] = (unpack_int4(np, packed, n, kp), scales.reshape(n, -1), k)
            if not solved:
                rounded.append(f"{g}:{weight}")
            continue
        q, s, _ = on_grid(np, core, w, None)
        grid[weight] = (q, s, k)
        if by_gptq:
            (without if layer is None else rounded).append(f"{g}:{weight}")
    written = int4_graph(np, model, grid, block)
    del grid
    save_with_data(model, dst)
    del model
    gc.collect()
    for name in (stage.name, stage.name + ".data"):
        if (stage.parent / name).exists():
            (stage.parent / name).unlink()
    held = int4_held(np, dst, written)
    return fold, {"weights": len(written), "weights_without_layer": without,
                  "weights_rounded": rounded,
                  "file_check": {**held, "differ": [f"{g}:{w}" for w in held["differ"]]}}


def int4_account(gptq, parts):
    """The int4 recipe's account over its graphs: how GPTQ ran (`onnx_int4_by_gptq`, or why it
    did not) and, summed over the graphs (`int4_onnx`), the weights written, the ones rounded and
    the file's read-back."""
    record = {k: v for k, v in gptq.items() if k not in ("grid", "keys")}
    record.update({
        "weights": sum(p["weights"] for p in parts.values()),
        "weights_without_layer": [w for p in parts.values() for w in p["weights_without_layer"]],
        "weights_rounded": [w for p in parts.values() for w in p["weights_rounded"]],
        "file_check": {
            "weights": sum(p["file_check"]["weights"] for p in parts.values()),
            "equal": sum(p["file_check"]["equal"] for p in parts.values()),
            "differ": [w for p in parts.values() for w in p["file_check"]["differ"]],
        },
        "graphs": {
            g: {
                "weights": p["weights"],
                "weights_without_layer": len(p["weights_without_layer"]),
                "weights_rounded": len(p["weights_rounded"]),
            }
            for g, p in parts.items()
        },
    })
    return record


'''
)

_ONNX_BODY: Final = (
    r'''
# -- ONNX ----------------------------------------------------------------------------------------
ONNX_GRAPHS = ("embed", "vision", "llm", "head_prefix", "head_step")
ROLES = {
    "embed": ["input_ids"],
    "vision": ["pixel_values"],
    "llm": ["inputs_embeds", "position_ids", "image_features", "deepstack_0", "deepstack_1",
            "deepstack_2"],
    "head_prefix": ["features", "key_mask", "state"],
    "head_step": ["actions", "timestep", "state_features", "cross_k", "cross_v", "cross_bias"],
}
OUT_ROLES = {
    "embed": ["inputs_embeds"],
    "vision": ["image_features", "deepstack_0", "deepstack_1", "deepstack_2"],
    "llm": ["features"],
    "head_prefix": ["state_features", "cross_k", "cross_v", "cross_bias"],
    "head_step": ["velocity"],
}
VERSIONED = ("lerobot", "torch", "transformers", "diffusers", "onnx", "onnxruntime",
             "onnxscript", "onnx-ir", "numpy")
ORT_TYPES = {"tensor(float)": "float32", "tensor(bool)": "bool", "tensor(int64)": "int64",
             "tensor(int32)": "int32", "tensor(float16)": "float16"}
QUANT_OPS = ("MatMulInteger", "MatMulNBits", "DynamicQuantizeLinear", "DequantizeLinear",
             "GatherBlockQuantized")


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
    """Drop the exporter's per-node debug records (metadata_props, doc_string), which name the
    files the traced code came from. The weights file is left as it is."""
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


def save_with_data(model, path):
    """One graph file and one weights file beside it, `<graph>.onnx.data`."""
    import onnx

    data = path.name + ".data"
    if (path.parent / data).exists():
        (path.parent / data).unlink()
    # The default threshold (1 KiB) keeps small constants (a Slice's starts, say) in the graph,
    # where ONNX Runtime's shape inference reads them; it cannot read them from external data.
    onnx.save(model, str(path), save_as_external_data=True, all_tensors_to_one_file=True,
              location=data)


def external_locations(path):
    """The external-data files a graph names."""
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    found = set()
    for t in model.graph.initializer:
        if t.data_location == onnx.TensorProto.EXTERNAL:
            for entry in t.external_data:
                if entry.key == "location":
                    found.add(entry.value)
    return sorted(found)


def signature(items):
    return [{"name": i.name, "dtype": ORT_TYPES.get(i.type, i.type),
             "shape": [d if isinstance(d, int) else str(d) for d in i.shape]} for i in items]


def session(path, threads):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class Ort:
    """One graph in ONNX Runtime, called with its inputs in the interface's order."""

    def __init__(self, path, threads):
        self.s = session(path, threads)
        self.names = [i.name for i in self.s.get_inputs()]
        self.outputs = [o.name for o in self.s.get_outputs()]
        self.types = {i.name: i.type for i in self.s.get_inputs()}

    def signature(self):
        return signature(self.s.get_inputs()), signature(self.s.get_outputs())

    def __call__(self, *arrays):
        import numpy as np

        dtypes = {"tensor(float)": np.float32, "tensor(int64)": np.int64,
                  "tensor(bool)": np.bool_, "tensor(int32)": np.int32}
        feeds = {n: np.ascontiguousarray(np.asarray(a).astype(dtypes[self.types[n]]))
                 for n, a in zip(self.names, arrays)}
        return self.s.run(self.outputs, feeds)


def cosine(np, pairs):
    got = np.concatenate([np.asarray(g, np.float64).ravel() for g, _ in pairs])
    ref = np.concatenate([np.asarray(r, np.float64).ravel() for _, r in pairs])
    denom = float(np.linalg.norm(got) * np.linalg.norm(ref))
    return float(np.dot(got, ref) / denom) if denom > 0 else None


def onnx_inputs(torch, np, records, lay, width, pad, embed_table, prefix, step, buckets):
    """Per graph, per probe: the inputs and what each is compared with. embed, vision, llm: the
    LiteRT path's (`graph_inputs`), the ids int64; head_prefix: LeRobot's backbone features
    padded with zeros, the key mask and state, against the torch prefix; head_step: every Euler
    step's inputs of the torch head on that probe, against the torch step. `head` keeps, per
    probe, the prefix inputs, the noise and LeRobot's action_pred."""
    base = graph_inputs(torch, np, records, lay, width, pad, embed_table)
    out = {g: [] for g in ONNX_GRAPHS}
    out["head"] = []
    for g in ("embed", "vision", "llm"):
        for entry in base[g]:
            if g == "embed":
                entry = {**entry, "inputs": (entry["inputs"][0].astype(np.int64),)}
            out[g].append(entry)
    effect = []
    for r, entry in zip(records, base["head"]):
        feats, mask, state, noise = entry["inputs"]
        with torch.no_grad():
            pre = [t.numpy() for t in prefix(torch.from_numpy(feats), torch.from_numpy(mask),
                                             torch.from_numpy(state))]
        out["head_prefix"].append({"inputs": (feats, mask, state), "golden": pre, "n": None})
        seen = []

        def torch_step(x, t, pre=pre):
            with torch.no_grad():
                return step(torch.from_numpy(x), torch.from_numpy(t),
                            *[torch.from_numpy(p) for p in pre]).numpy()

        got = integrate(np, torch_step, noise, int(lay["num_inference_timesteps"]), buckets,
                        seen)
        for x, t in seen:
            out["head_step"].append({"inputs": (x, t, *pre), "golden": [torch_step(x, t)],
                                     "n": None})
        out["head"].append({"inputs": (feats, mask, state), "noise": noise,
                            "golden": entry["golden"][0]})
        effect.append(compare(np, [got], entry["golden"]))
    return out, effect


def onnx_effect(torch, np, modules, inputs):
    """embed, vision and llm in torch, as exported, against LeRobot on the same inputs: what the
    rewrites changed (the head's is measured with its host loop, `onnx_inputs`)."""
    effect = {}
    for g in ("embed", "vision", "llm"):
        per = []
        for entry in inputs[g]:
            args = [torch.from_numpy(np.asarray(a)) for a in entry["inputs"]]
            with torch.no_grad():
                out = modules[g](*args)
            out = [o.numpy() for o in (out if isinstance(out, (tuple, list)) else [out])]
            per.append(compare(np, out, entry["golden"], entry["n"]))
        effect[g] = summary(np, per)
    return effect


def one_data_file(path):
    """The graph's weights in one file beside it, `<graph>.onnx.data`, whatever the writer chose;
    left as it is when it already is."""
    import onnx

    wanted = path.name + ".data"
    if external_locations(path) == [wanted]:
        return
    stray = [loc for loc in external_locations(path) if loc != wanted]
    model = onnx.load(str(path), load_external_data=True)
    save_with_data(model, path)
    for loc in stray:
        if (path.parent / loc).exists():
            (path.parent / loc).unlink()


def export_graph(torch, module, sample, path, opset):
    names = ROLES[path.stem]
    with torch.no_grad():
        torch.onnx.export(module, sample, str(path), dynamo=True, opset_version=opset,
                          external_data=True, input_names=names, output_names=OUT_ROLES[path.stem])
    scrubbed = scrub(path)
    one_data_file(path)
    return scrubbed


# -- recipes ---------------------------------------------------------------------------------------


def fp16_weights(src, dst, ops):
    """Every float32 weight `ops` read (`weights_of`: the MatMul and Gemm weights, or the
    embedding table) stored as float16 and read through a Cast to float32 under its old name:
    float16 weights, float32 compute, as the LiteRT fp16 writes only its fully connected
    weights. Other constants (position tables, norms, biases) stay float32."""
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper

    model = onnx.load(str(src), load_external_data=True)
    if "MatMul" in ops:
        # A weight read through a Transpose is a weight too (`fold_constant_transposes`).
        fold_constant_transposes(np, model)
    graph = model.graph
    chosen = set(weights_of(model, ops))
    kept, casts = [], []
    for t in list(graph.initializer):
        if t.data_type != onnx.TensorProto.FLOAT or t.name not in chosen:
            kept.append(t)
            continue
        a = numpy_helper.to_array(t)
        half = numpy_helper.from_array(a.astype(np.float16), t.name + "__fp16")
        kept.append(half)
        casts.append(helper.make_node("Cast", [half.name], [t.name], to=onnx.TensorProto.FLOAT,
                                      name=t.name + "__cast"))
    del graph.initializer[:]
    graph.initializer.extend(kept)
    nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(casts + nodes)
    save_with_data(model, dst)


def int8_dynamic(src, dst, ops):
    """quantize_dynamic of `ops`: used for the embed graph's Gather only, whose table it writes
    uint8 behind a DequantizeLinear (a weight-only lookup, no activation is quantized)."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(src), str(dst), op_types_to_quantize=list(ops),
                     weight_type=QuantType.QInt8, use_external_data_format=True)
    one_data_file(dst)


def constant_weights(model):
    """(initializer names, outputs of a main-graph Transpose that reads an initializer)."""
    inits = {t.name for t in model.graph.initializer}
    transposed = {n.output[0] for n in model.graph.node
                  if n.op_type == "Transpose" and n.input and n.input[0] in inits}
    return inits, transposed


'''
    + FOLD_TRANSPOSES_SOURCE
    + r'''
def gemms_as_matmuls(np, model):
    """Each main-graph Gemm with a constant B, alpha and beta 1 and no transA rewritten as
    MatMul(A, B or B^T as a new initializer) plus Add(C): MatMulNBitsQuantizer takes MatMul only
    (onnxruntime 1.32.0), and GR00T's head_step holds Gemms (its timestep and AdaLN linears on a
    (1, 1536) input). The same arithmetic. Returns the number rewritten."""
    from onnx import helper, numpy_helper

    graph = model.graph
    inits = {t.name: t for t in graph.initializer}
    nodes, made, count = [], [], 0
    for node in graph.node:
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        if (node.op_type != "Gemm" or len(node.input) < 2 or node.input[1] not in inits
                or attrs.get("transA", 0) or attrs.get("alpha", 1.0) != 1.0
                or attrs.get("beta", 1.0) != 1.0):
            nodes.append(node)
            continue
        weight = numpy_helper.to_array(inits[node.input[1]])
        if attrs.get("transB", 0):
            weight = weight.T
        name = f"{node.input[1]}__matmul_{count}"
        made.append(numpy_helper.from_array(np.ascontiguousarray(weight), name))
        out = node.output[0]
        if len(node.input) > 2 and node.input[2]:
            mid = f"{out}__matmul"
            nodes.append(helper.make_node("MatMul", [node.input[0], name], [mid],
                                          name=f"{node.name}__matmul"))
            nodes.append(helper.make_node("Add", [mid, node.input[2]], [out],
                                          name=f"{node.name}__add"))
        else:
            nodes.append(helper.make_node("MatMul", [node.input[0], name], [out],
                                          name=f"{node.name}__matmul"))
        count += 1
    del graph.node[:]
    graph.node.extend(nodes)
    read = {v.name for v in (*graph.input, *graph.output)} | {
        name for node in all_nodes(model) for name in node.input}
    kept = [t for t in graph.initializer if t.name in read]
    del graph.initializer[:]
    graph.initializer.extend(kept + made)
    return count


def folded(np, src, dst):
    """The float graph at `src` with its constant Transposes folded and its constant Gemms made
    MatMuls, written to `dst`; what was done."""
    import onnx

    model = onnx.load(str(src), load_external_data=True)
    done = {"transposes_folded": fold_constant_transposes(np, model),
            "gemms_as_matmuls": gemms_as_matmuls(np, model)}
    save_with_data(model, dst)
    return done


def nbits(np, src, dst, bits, block, level, compare):
    """com.microsoft MatMulNBits (onnxruntime's MatMulNBitsQuantizer, `bits`-bit weights,
    symmetric, blocks of `block` along K, accuracy_level `level`: 4 lets the operator quantize its
    float32 input to int8 to compute, None leaves it float32) of the float graph after `folded`.
    `compare(path)` checks the folded float graph against the float graph before anything is
    quantized. Returns the fold's record."""
    import onnx
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    stage = dst.parent / (dst.stem + ".folded.onnx")
    fold = folded(np, src, stage)
    fold["parity"] = compare(stage)
    model = onnx.load(str(stage), load_external_data=True)
    quantizer = MatMulNBitsQuantizer(model, bits=bits, block_size=block, is_symmetric=True,
                                     accuracy_level=level, op_types_to_quantize=("MatMul",))
    quantizer.process()
    save_with_data(quantizer.model.model, dst)
    del quantizer, model
    for name in (stage.name, stage.name + ".data"):
        if (stage.parent / name).exists():
            (stage.parent / name).unlink()
    return fold


def copy_graph(src, dst):
    """A copy, not a hard link: onnx refuses external data with more than one link (\\"a
    potential hardlink attack\\"), so a published folder must not share its files."""
    import shutil

    for name in (src.name, src.name + ".data"):
        shutil.copyfile(src.parent / name, dst.parent / name)


NBITS = {"int8": 8, "int4": 4}


def build(np, recipe, g, src, dst, block, level, compare):
    """Write `recipe` of graph `g`; the fold's record for int8 and int4 (None otherwise). The
    embed graph's table is 8-bit in both (quantize_dynamic of its Gather); every other graph is
    MatMulNBits, 8- or 4-bit weights at accuracy_level `level`, on the folded graph."""
    if recipe == "fp32":
        copy_graph(src, dst)
    elif recipe == "fp16":
        fp16_weights(src, dst, ["Gather"] if g == "embed" else ["MatMul"])
    elif recipe in NBITS:
        if g == "embed":
            int8_dynamic(src, dst, ["Gather"])
            return None
        return nbits(np, src, dst, NBITS[recipe], block, level, compare)
    else:
        raise ValueError(f"no recipe {recipe!r}")
    return None


def weights_of(model, ops):
    """The initializer weights the recipe's ops read: a MatMul's or Gemm's second input, a
    Gather's table."""
    initializers = {t.name for t in model.graph.initializer}
    found = set()
    for n in all_nodes(model):
        if n.op_type in ("MatMul", "Gemm") and "MatMul" in ops and len(n.input) > 1:
            if n.input[1] in initializers:
                found.add(n.input[1])
        if n.op_type == "Gather" and "Gather" in ops and n.input and n.input[0] in initializers:
            found.add(n.input[0])
    return sorted(found)


def matmul_forms(model):
    """Every MatMul and Gemm of the main graph by what its second input is: an initializer, a
    Transpose of one, or an activation; and the MatMulNBits by bits."""
    import collections

    from onnx import helper

    inits, transposed = constant_weights(model)
    forms = collections.Counter()
    constant = []
    for n in model.graph.node:
        if n.op_type in ("MatMul", "Gemm") and len(n.input) > 1:
            b = n.input[1]
            kind = "initializer" if b in inits else "transpose" if b in transposed else "activation"
            forms[f"{n.op_type}:{kind}"] += 1
            if kind != "activation":
                constant.append(b)
        elif n.op_type == "MatMulNBits":
            bits = next((helper.get_attribute_value(a) for a in n.attribute if a.name == "bits"), 4)
            forms[f"MatMulNBits:{bits}"] += 1
    return dict(sorted(forms.items())), sorted(constant)


def accuracy_levels(model):
    """The accuracy_level of the main graph's MatMulNBits, each level once, unset as None."""
    from onnx import helper

    found = {next((helper.get_attribute_value(a) for a in n.attribute
                   if a.name == "accuracy_level"), None)
             for n in model.graph.node if n.op_type == "MatMulNBits"}
    return sorted(found, key=str)


def audit(src, path, recipe, g):
    """What the written graph holds. `quantizable_weights`: the float graph's weights the recipe
    covers (every MatMul or Gemm reading an initializer directly or through a Transpose; the
    embed graph's table). `float_weights`: weights the written graph still reads in float32 by a
    MatMul, Gemm or Gather, a Transpose of an initializer included. `forms`: both graphs'
    MatMuls and Gemms by what they read."""
    import collections

    import onnx

    model = onnx.load(str(path), load_external_data=False)
    by_dtype = collections.Counter(
        onnx.TensorProto.DataType.Name(t.data_type) for t in model.graph.initializer)
    ops = collections.Counter(n.op_type for n in all_nodes(model))
    fp32 = onnx.load(str(src), load_external_data=False)
    before, eligible = matmul_forms(fp32)
    after, left_matmul = matmul_forms(model)
    block = {"initializers_by_dtype": dict(sorted(by_dtype.items())),
             "ops": {k: v for k, v in sorted(ops.items())
                     if k in QUANT_OPS or k in ("MatMul", "Gemm", "Gather", "Cast")},
             "nodes": sum(ops.values()), "quantizable_weights": 0, "float_weights": [],
             "forms": {"fp32": before, "written": after}}
    if recipe == "fp32":
        return block
    if g == "embed":
        weights = weights_of(fp32, ["Gather"])
        floats = {t.name for t in model.graph.initializer
                  if t.data_type == onnx.TensorProto.FLOAT}
        left = [w for w in weights_of(model, ["Gather"]) if w in floats]
    elif recipe == "fp16":
        weights = eligible
        floats = {t.name for t in model.graph.initializer
                  if t.data_type == onnx.TensorProto.FLOAT}
        inits, transposed = constant_weights(model)
        # A Transpose of an initializer reads it in float whatever its type: fp16 does not fold.
        left = [w for w in left_matmul if w in floats or w in transposed]
    else:
        weights = eligible
        left = left_matmul
        block["matmul_nbits"] = sum(v for k, v in after.items() if k.startswith("MatMulNBits:"))
        block["matmul_nbits_bits"] = sorted(
            int(k.split(":")[1]) for k in after if k.startswith("MatMulNBits:"))
        block["matmul_nbits_accuracy_levels"] = accuracy_levels(model)
    block.update({"quantizable_weights": len(weights), "float_weights": left})
    return block


# -- parity ----------------------------------------------------------------------------------------


def run_parity(np, graph, entries, against):
    per, times = [], []
    for entry in entries:
        started = time.perf_counter()
        out = graph(*entry["inputs"])
        times.append(time.perf_counter() - started)
        per.append(compare(np, out, entry["golden"], entry["n"]))
    block = summary(np, per)
    block["seconds_median"] = float(np.median(times)) if times else None
    block["probe_inputs"] = len(entries)
    block["against"] = against
    return block


AGAINST = {"embed": "LeRobot's embedding rows", "vision": "LeRobot's vision tower",
           "llm": "LeRobot's backbone features (the prompt's positions)",
           "head_prefix": "the torch head_prefix module",
           "head_step": "the torch head_step module, at every Euler step of the torch head"}


def head_parity(np, graphs, entries, steps, buckets):
    """head_prefix and head_step in ONNX Runtime with the host loop against LeRobot's
    action_pred, same noise."""
    pairs = []
    for entry in entries:
        pre = graphs["head_prefix"](*entry["inputs"])
        got = integrate(np, lambda x, t, pre=pre: graphs["head_step"](x, t, *pre)[0],
                        entry["noise"], steps, buckets)
        pairs.append(compare(np, [got], [entry["golden"]]))
    block = summary(np, pairs)
    block["cosine"] = cosine(np, [p for ps in pairs for p in ps])
    block["probe_inputs"] = len(entries)
    return block


def onnx_chain(np, graphs, record, width, pad, steps, buckets):
    """The five graphs end to end on one LeRobot-preprocessed observation, the host glue as
    convert.json describes it."""
    n = int(record["input_ids"].shape[1])
    times = {}
    started = time.perf_counter()
    ids = padded_ids(np, record["input_ids"], width, pad).astype(np.int64)
    (emb,) = graphs["embed"](ids)
    times["embed"] = time.perf_counter() - started
    started = time.perf_counter()
    pv = record["pixel_values"].reshape(1, *record["pixel_values"].shape[-2:]).numpy()
    vis = graphs["vision"](pv)
    times["vision"] = time.perf_counter() - started
    started = time.perf_counter()
    pos = padded_positions(np, record["position_ids"], width)
    (feats,) = graphs["llm"](emb, pos, *vis)
    times["llm"] = time.perf_counter() - started
    started = time.perf_counter()
    mask = np.zeros((1, width), bool)
    mask[0, :n] = True
    pre = graphs["head_prefix"](feats, mask, record["state"].numpy())
    times["head_prefix"] = time.perf_counter() - started
    started = time.perf_counter()
    pred = integrate(np, lambda x, t: graphs["head_step"](x, t, *pre)[0],
                     record["noise"].numpy(), steps, buckets)
    times["head_step"] = (time.perf_counter() - started) / steps
    return pred, times


def onnx_e2e(torch, np, graphs, records, width, pad, steps, buckets, post):
    chunks, preds, raws, times = [], [], [], []
    for r in records:
        pred, t = onnx_chain(np, graphs, r, width, pad, steps, buckets)
        times.append(t)
        horizon, dims = int(r["chunk"].shape[1]), int(r["chunk"].shape[2])
        chunk = pred[:, :horizon, :dims]
        chunks.append(compare(np, [chunk], [r["chunk"].numpy()]))
        preds.append(compare(np, [pred], [r["action_pred"].numpy()]))
        raw = post(torch.from_numpy(chunk.copy()))
        raw_ref = post(r["chunk"].clone())
        raws.append(compare(np, [np.asarray(raw)], [np.asarray(raw_ref)]))
    block = summary(np, chunks)
    block["cosine"] = cosine(np, [p for ps in chunks for p in ps])
    block["over"] = "the chunk predict_action_chunk returns: normalized, horizon x action columns"
    block["prediction"] = summary(np, preds)
    block["raw"] = summary(np, raws)
    block["raw"]["cosine"] = cosine(np, [p for ps in raws for p in ps])
    block["probe_inputs"] = len(records)
    block["seconds_median"] = {g: float(np.median([t[g] for t in times])) for g in ONNX_GRAPHS}
    return block


def fold_parity(np, src, path, entries, threads):
    """The folded float graph against the float graph it came from, both in ONNX Runtime's CPU
    provider on the graph's parity inputs: max |Δ| over every output."""
    before, after = Ort(src, threads), Ort(path, threads)
    worst, finite = 0.0, True
    for entry in entries:
        for x, y in zip(before(*entry["inputs"]), after(*entry["inputs"]), strict=True):
            finite = finite and bool(np.isfinite(x).all() and np.isfinite(y).all())
            worst = max(worst, float(np.abs(np.asarray(x, np.float64) - y).max()))
    return {"probe_inputs": len(entries), "max_abs": worst, "finite": finite}


def groot_onnx_stages(torch, np, modules, records, lay, table, embed, store):
    """GPTQ's stages for GR00T's ONNX graphs (`graphs_gptq`): the language model fed the
    quantized embed graph's rows (`embed`), vision and llm as `groot_stages` has them, then
    head_prefix on the quantized language model's features with the frame's state, and head_step
    at every step of the host's Euler loop (`integrate`) on the quantized head_prefix's outputs,
    each step's chunk computed by head_step before it is quantized. head_prefix's outputs are
    kept in `store`, read back once a frame."""
    prefix, step = modules["head_prefix"], modules["head_step"]
    steps, buckets = int(lay["num_inference_timesteps"]), int(lay["num_timestep_buckets"])

    def heads(items, features):
        def prefix_run(i):
            padded, mask = features(i)
            return prefix(padded, mask, records[i]["state"])

        def step_items():
            # After head_prefix's stage, whose items() computed every frame's features.
            out = []
            for i in range(len(records)):
                with torch.no_grad():
                    pre = [p.numpy() for p in prefix_run(i)]
                store.put(i, *pre)
                seen = []

                def before(x, t, pre=pre):
                    with torch.no_grad():
                        return step(torch.from_numpy(x), torch.from_numpy(t),
                                    *[torch.from_numpy(p) for p in pre]).numpy()

                integrate(np, before, records[i]["noise"].numpy(), steps, buckets, seen)
                out += [(i, x, t) for x, t in seen]
            return out

        held = {}

        def step_run(item):
            i, x, t = item
            if held.get("frame") != i:
                held.clear()
                held.update(frame=i, pre=[torch.from_numpy(a) for a in store.get(i, 4)])
            return step(torch.from_numpy(x), torch.from_numpy(t), *held["pre"])

        return [{"name": "head_prefix", "modules": [prefix], "items": items, "run": prefix_run},
                {"name": "head_step", "modules": [step], "items": step_items, "run": step_run}]

    return groot_stages(torch, np, {"vision": modules["vision"], "llm": modules["llm"]}, records,
                        lay, table, embed=embed, heads=heads)


def groot_int4_by_gptq(spec, torch, np, policy, modules, lay, table):
    """`onnx_int4_by_gptq` over GR00T's graphs (`groot_onnx_stages`), the language model fed by
    the int4 recipe's own embed graph."""
    from pathlib import Path

    work = Path(spec["gptq_dir"])
    work.mkdir(parents=True, exist_ok=True)
    try:
        embed = quantized_embed(np, torch, lambda src, dst: int8_dynamic(src, dst, ["Gather"]),
                                Path(spec["float_dir"]) / "embed.onnx", work / "embed.onnx",
                                spec["threads"])
    except Exception as exc:  # noqa: BLE001 -- as any GPTQ step: GPTQ unfinished, said
        return {"method": "gptq_unfinished", "reason": gptq_failed(exc)}
    return onnx_int4_by_gptq(
        spec, torch, np, policy, modules, calibration_record(torch, policy),
        fits_layout(policy, lay),
        lambda records, store: groot_onnx_stages(torch, np, modules, records, lay, table, embed,
                                                 store))


def onnx_recipe(spec, entry, np, torch, inputs, records, lay, post, gptq=None):
    """One recipe's five graphs, audited and compared, then chained. int4 writes each graph
    but embed with `int4_onnx` from GPTQ's account `gptq` (or rounded to nearest, its reason in
    `gptq`), and answers the account over the graphs (`int4_account`)."""
    from pathlib import Path

    started = time.time()
    out_dir = Path(entry["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    recipe = entry["name"]
    answer = {}
    parts = {}
    steps, buckets = int(lay["num_inference_timesteps"]), int(lay["num_timestep_buckets"])
    for g in ONNX_GRAPHS:
        src = Path(spec["float_dir"]) / f"{g}.onnx"
        dst = out_dir / f"{g}.onnx"
        began = time.time()

        def compare(path, g=g, src=src):
            return fold_parity(np, src, path, inputs[g], spec["threads"])

        if recipe == "int4" and g != "embed":
            fold, parts[g] = phase("quantize", lambda: int4_onnx(
                np, g, src, dst, gptq, spec["int4_block"], compare))
        else:
            fold = phase("quantize", lambda: build(np, recipe, g, src, dst, spec["int4_block"],
                                                    spec["accuracy_levels"].get(recipe),
                                                    compare))
        block = {"quantize_seconds": time.time() - began, "fold": fold}
        block["dtype_audit"] = phase("audit", lambda: audit(src, dst, recipe, g))
        block["external_data"] = phase("audit", lambda: external_locations(dst))
        graph = phase("session", lambda: Ort(dst, spec["threads"]))
        block["ort_inputs"], block["ort_outputs"] = graph.signature()
        block["parity"] = phase("parity", lambda: run_parity(np, graph, inputs[g], AGAINST[g]))
        del graph
        gc.collect()
        answer[g] = block
    graphs = {g: phase("session", lambda g=g: Ort(out_dir / f"{g}.onnx", spec["threads"]))
              for g in ONNX_GRAPHS}
    head = phase("parity", lambda: head_parity(np, graphs, inputs["head"], steps, buckets))
    e2e = phase("parity", lambda: onnx_e2e(torch, np, graphs, records, spec["width"],
                                           lay["pad_token_id"], steps, buckets, post))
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
    q = phase("import", lambda: __import__(
        "transformers.models.qwen3_vl.modeling_qwen3_vl", fromlist=["x"]))
    torch.set_num_threads(spec["threads"])
    policy = phase("load", lambda: load(spec["policy"]))
    pre, post = phase("load", lambda: processors(policy, spec["policy"]))
    width = spec["width"]
    generator = torch.Generator().manual_seed(spec["seed"])
    probes, noises = [], []
    gcfg = policy._groot_model.config

    def draw_all():
        for _ in range(spec["probe_inputs"]):
            probes.append(draw(torch, policy, generator))
            noises.append(torch.randn(1, gcfg.action_horizon, gcfg.max_action_dim,
                                      generator=generator))

    phase("inputs", draw_all)
    records = phase("reference", lambda: record(torch, policy, pre, probes, noises))
    lay = phase("interface", lambda: layout(policy, records, width))
    iface = phase("interface", lambda: interface(policy, pre, lay))
    lay["pad_token_id"] = iface["pad_token_id"]
    lay["num_inference_timesteps"] = iface["num_inference_timesteps"]
    lay["num_timestep_buckets"] = int(gcfg.num_timestep_buckets)
    iface["num_timestep_buckets"] = lay["num_timestep_buckets"]
    answer["probes"] = [{"task": p["task"][0], "prompt_tokens": int(r["input_ids"].shape[1])}
                        for p, r in zip(probes, records)]
    backbone = policy._groot_model.backbone
    lm = backbone.language_model
    table = lm.get_input_embeddings().weight.detach().float()
    counts = {}

    def build_modules():
        prefix, step, c = head_split(torch, policy._groot_model.action_head,
                                     lay["embodiment_id"], width, lay["image_positions"])
        counts.update(c)
        return {"embed": embed_graph(torch, table),
                "vision": vision_graph(torch, q, backbone.visual, lay["grid"]),
                "llm": llm_graph(torch, q, lm, width, lay["image_runs"]),
                "head_prefix": prefix, "head_step": step}

    modules = phase("patch", build_modules)
    iface["cross_attention_blocks"] = counts["cross_attention_blocks"]
    answer["interface"] = iface
    answer["patches"] = {"counts": counts}
    inputs, head_effect = phase("patch", lambda: onnx_inputs(
        torch, np, records, lay, width, lay["pad_token_id"], table, modules["head_prefix"],
        modules["head_step"], lay["num_timestep_buckets"]))
    effect = phase("patch", lambda: onnx_effect(torch, np, modules, inputs))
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
                else groot_int4_by_gptq(spec, torch, np, policy, modules, lay, table))
    del modules, policy, backbone, lm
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
)

GROOT_ONNX_EXPORT_SCRIPT: Final = (
    vg._GROOT_SCRIPT_HEAD
    + vl.SCRIPT_TOOLS
    + vg.GROOT_LOADER_SOURCE
    + vl.graphs_int4_sources()
    + _SHARED_BODY
    + HEAD_SPLIT_SOURCE
    + ONNX_INT4_SOURCE
    + _ONNX_BODY
)
