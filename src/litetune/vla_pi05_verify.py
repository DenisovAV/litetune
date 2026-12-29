"""`verify` for a π0.5 folder (`convert litertlm`'s four LiteRT graphs or `convert onnx`'s four
ONNX graphs): the script sources the verify runners put together for it.

The candidate replaces PI05Pytorch.sample_actions with the folder's graphs (`pi05_serve`): the
same preprocessed images, masks and prompt as LeRobot's own, the same noise, the chunk returned as
LeRobot's would be. Offline, every reference is computed first and what sample_actions would
give the graphs recorded (`pi05_record`); the float policy is freed, and only then do the graphs
open, one at a time (`Pi05Candidate.run_all`). Everything before it (the preprocessor, the
image resize and scaling) and after it (the crop to the action columns, the postprocessor) is
LeRobot's on both sides.

Both sides load the policy as the export did (`vla_pi05_script.LOADER_SOURCE`: strict, float32,
no torch.compile), and both refuse a prompt the tokenizer would cut (`pi05_refuse_truncation`;
under lerobot-eval `pi05_refuse_truncation_everywhere`). The closed loop runs the policy with
`n_action_steps` `CLOSED_LOOP_ACTION_STEPS`: LeRobot evaluates LIBERO with
`--policy.n_action_steps=10` (lerobot 0.7.1 docs libero.mdx:209,213), where the v044 checkpoint
stores 50.
"""

from __future__ import annotations

import json
import math
import struct
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

from litetune import recipes
from litetune import vla_litert as vl
from litetune import vla_pi05_script as ps
from litetune.ort_gpu import ORT_GPU_SOURCE
from litetune.vla_dataset import DATASET_CHECK_SOURCE
from litetune.vla_litert import EMBEDDING_TABLES_SOURCE

CLOSED_LOOP_ACTION_STEPS: Final = 10
# PI05Config.chunk_size's default (lerobot 0.7.1 configuration_pi05.py:38), which LeRobot
# uses for a config.json that leaves the key out; test_vla_pi05_torch reads it off the class.
DEFAULT_CHUNK_SIZE: Final = 50


def closed_loop_refusal(config: Mapping[str, Any]) -> str | None:
    """Why the LIBERO closed loop cannot run this policy with `CLOSED_LOOP_ACTION_STEPS`, or None.
    lerobot-eval is given `--policy.n_action_steps`, and PI05Config refuses one above
    chunk_size while it is parsed (lerobot 0.7.1 configuration_pi05.py, __post_init__)."""
    chunk = config.get("chunk_size", DEFAULT_CHUNK_SIZE)
    if not isinstance(chunk, int) or isinstance(chunk, bool):
        return f"the policy's config.json has no usable chunk_size ({chunk!r})"
    if chunk < CLOSED_LOOP_ACTION_STEPS:
        return (
            f"the policy's chunk_size is {chunk}: LeRobot's LIBERO evaluation of π0.5 runs "
            f"{CLOSED_LOOP_ACTION_STEPS} actions of each chunk (libero.mdx:209,213), more than "
            "the chunk holds"
        )
    return None


# What one π0.5 closed-loop child needs. Both sides hold the float policy in float32: its
# parameters at 4 bytes (16.58 GB for v044), times `POLICY_OVERHEAD`. The candidate also holds its
# graphs, at `GRAPH_FACTOR` times their files. Together they cover each peak offline verify of
# v044 measured (2026-12-25, MEASUREMENTS.md *A robot policy: π0.5 in LIBERO*): LiteRT fp32 35.11 GB
# with 15.23 GB of graphs, int8 27.92 GB with 3.98 GB; ONNX fp32 25.71 GB with 12.98 GB, int8
# 25.71 GB with 3.59 GB. The two ONNX peaks are equal whatever the graphs, so the policy's own
# share is taken from them.
POLICY_OVERHEAD: Final = 1.4
# Offline verify holds more beside the policy while it computes the references: its peaks with the
# policy the larger part were 25.71 GB (ONNX fp32 and int8), 26.2 GB (LiteRT int4 on Linux's GPU)
# and 27.92 GB (LiteRT int8 on the CPU) for v044's 16.58 GB of float32 parameters, 1.69 times
# them at most. Once the policy is freed, the graphs one at a time beside the process's own
# `OFFLINE_HOST` bytes: on Linux's GPU 40.5 GB at fp32 and 30.2 GB at int8 where the largest graph
# alone peaked at 39.18 and 28.87 (MEASUREMENTS.md, π0.5 on Linux: LiteRT's GPU accelerator).
OFFLINE_POLICY_OVERHEAD: Final = 1.7
OFFLINE_HOST: Final = 2_500_000_000
GRAPH_FACTOR: Final[Mapping[str, float]] = {"litert": 2.5, "onnx": 0.75}
# A candidate on the GPU holds its graphs in the GPU's memory too, at `GPU_GRAPH_FACTOR[recipe]`
# times their files: per recipe, the ratio of GPU peak to graph size that offline verify of v044's
# ONNX folders measured on an NVIDIA L4 (2026-12-27, nvidia-smi each minute), rounded up to a
# tenth: fp32 16,742 MiB for 12.1 GiB of graphs (1.35), fp16 16,744 MiB for 6.0 GiB (2.73), int8
# 6,444 MiB for 3.3 GiB (1.91), int4 4,378 MiB for 2.1 GiB (2.04); a recipe not among them, the
# largest. LiteRT uses the same factors on a Mac, where the GPU's memory is the machine's; on
# Linux it is planned from its own peaks (`LINUX_LITERT_GPU_DEVICE_PEAKS`).
GPU_GRAPH_FACTOR: Final[Mapping[str, float]] = {"fp32": 1.4, "fp16": 2.8, "int8": 2.0, "int4": 2.1}
# The GPU memory one π0.5 LiteRT graph took on Linux's GPU accelerator, at most over the four, by
# recipe: offline verify of v044's folders, one graph open at a time with sharing off, on an
# NVIDIA L4 (2026-12-28, nvidia-smi every 10 s), in MiB. Which graph each peak was is not
# resolved at that rate, so a candidate holding all four is planned at four times it, a bound.
LINUX_LITERT_GPU_DEVICE_PEAKS: Final[Mapping[str, int]] = {
    "fp32": 10_030,
    "fp16": 12_134,
    "int8": 12_141,
    "int4": 2_103,
}
_MIB: Final = 2**20
# LeRobot's key conversion copies the PaliGemma lm_head into the language model's embedding
# whenever the checkpoint holds the lm_head (modeling_pi05.py:1296-1302), so the loaded policy holds
# both. A checkpoint with an embedding of its own has both counted already; one without has the
# copy counted here.
_LM_HEAD: Final = "model.paligemma_with_expert.paligemma.lm_head.weight"
_EMBED: Final = "model.paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"


def policy_parameters(weights: Path) -> int:
    """The parameters the loaded policy holds, read from its safetensors header: every tensor's
    elements, and the lm_head's again when LeRobot copies it into the embedding."""
    total = weights.stat().st_size
    with weights.open("rb") as f:
        head = f.read(8)
        if len(head) != 8:
            raise ValueError(f"{weights} is too short for a safetensors header")
        (size,) = struct.unpack("<Q", head)
        if size > total - 8:
            raise ValueError(f"{weights}: its header claims {size} bytes of {total}")
        header = json.loads(f.read(size))
    if not isinstance(header, dict):
        raise ValueError(f"{weights}: its header is not a JSON object")
    # LeRobot copies the lm_head under either name, with or without the `model.` prefix an OpenPI
    # checkpoint's keys lack (modeling_pi05.py:1296-1302).
    shapes = {
        k if k.startswith("model.") else "model." + k: v["shape"]
        for k, v in header.items()
        if k != "__metadata__"
    }
    count = sum(math.prod(s) for s in shapes.values())
    if _LM_HEAD in shapes and _EMBED not in shapes:
        count += math.prod(shapes[_LM_HEAD])
    return count


def policy_held(weights: Path, overhead: float = POLICY_OVERHEAD) -> int:
    """The bytes a closed-loop child's float32 policy takes: its parameters at 4 bytes, times
    `overhead` (`POLICY_OVERHEAD`; offline verify's, `OFFLINE_POLICY_OVERHEAD`)."""
    return int(policy_parameters(weights) * 4 * overhead)


def precision_of(recipe: str | None) -> str:
    """The precision a folder's recorded recipe stands for (convert.json keeps the name as typed:
    `none` or a full recipe name as well as fp32, fp16, int8 and int4), the key of the tables
    below; a name standing for none of the four is returned as it is."""
    if not recipe:
        return ""
    resolved = vl.resolve(recipe)
    for precision in ("fp16", "int8", "int4"):
        if resolved == vl.ALIASES[precision]:
            return precision
    return "fp32" if resolved == recipes.NO_QUANTIZATION else recipe


def pi05_memory(
    weights: Path,
    folder: Path,
    on_gpu: bool = False,
    compiled: int | None = None,
    compiled_gpu: int | None = None,
    recipe: str | None = None,
) -> dict[str, int]:
    """{"gpu": bytes, "ram": bytes} one closed-loop child needs (vla_verify.memory_children): the
    float32 policy for the reference, and that plus the graphs for the candidate. A candidate
    `on_gpu` also needs "candidate_gpu" bytes of the GPU's memory for its graphs, at the folder's
    `recipe`'s `GPU_GRAPH_FACTOR`. `compiled`, where
    given, is what the graphs take in RAM once compiled (`linux_litert_gpu_plan`'s "graphs"), in
    place of their files times `GRAPH_FACTOR`; `compiled_gpu` likewise for the GPU's memory
    (`linux_litert_gpu_plan`'s "gpu_graphs")."""
    held = policy_held(weights)
    tflite = sum(p.stat().st_size for p in folder.glob("*.tflite"))
    onnx = sum(
        p.stat().st_size for pattern in ("*.onnx", "*.onnx.data") for p in folder.glob(pattern)
    )
    graphs = tflite * GRAPH_FACTOR["litert"] + onnx * GRAPH_FACTOR["onnx"]
    if compiled is not None:
        graphs = compiled
    need = {"gpu": held, "ram": held + int(graphs)}
    if on_gpu:
        factor = GPU_GRAPH_FACTOR.get(precision_of(recipe), max(GPU_GRAPH_FACTOR.values()))
        need["candidate_gpu"] = int((tflite + onnx) * factor)
        if compiled_gpu is not None:
            need["candidate_gpu"] = compiled_gpu
    return need


# Each π0.5 graph's peak RSS on Linux, compiled alone on LiteRT's GPU accelerator with constant
# tensor sharing off, by recipe: v044's folders on an NVIDIA L4 (ai-edge-litert 2.4.1, WebGPU over
# Vulkan, enforce_f32), 2026-12-27, GNU time's maximum resident set size in KiB. With sharing off,
# which on Linux it must be (sharing stops the process there, LiteRT#13533), each graph compiles
# its own copy of the weights, so the four a closed-loop candidate holds open take the sum. A
# process that only compiled one graph started at 0.04 GB, so the sum counts little twice. int4 is
# the rank-2 rewrite's (`vla_pi05`), whose embed graph is int8's byte for byte. fp16's embed,
# vision and head were not compiled alone; they are fp32's, which enforce_f32 widens fp16's
# constants to (offline verify's largest process peaked at 39.9 GB at fp16, 40.5 GB at fp32).
_KIB: Final = 1024
LINUX_LITERT_GPU_PEAKS: Final[Mapping[str, Mapping[str, int]]] = {
    "fp32": {
        "embed": 10_429_304 * _KIB,
        "vision": 6_788_596 * _KIB,
        "prefix": 29_606_496 * _KIB,
        "head": 38_263_404 * _KIB,
    },
    "fp16": {
        "embed": 10_429_304 * _KIB,
        "vision": 6_788_596 * _KIB,
        "prefix": 25_944_292 * _KIB,
        "head": 38_263_404 * _KIB,
    },
    "int8": {
        "embed": 2_723_360 * _KIB,
        "vision": 4_811_900 * _KIB,
        "prefix": 18_666_476 * _KIB,
        "head": 28_189_744 * _KIB,
    },
    "int4": {
        "embed": 2_723_360 * _KIB,
        "vision": 2_449_336 * _KIB,
        "prefix": 5_699_772 * _KIB,
        "head": 7_856_880 * _KIB,
    },
}


# The files the peaks above were measured on: v044's graphs at each recipe, in bytes. A folder's
# peak is its graph's measured one scaled by its file's size against these, so a checkpoint whose
# graphs are larger is planned larger (one of v044's shape scales by 1).
V044_GRAPH_FILES: Final[Mapping[str, Mapping[str, int]]] = {
    "fp32": {
        "embed": 2_106_591_200,
        "vision": 1_658_992_192,
        "prefix": 7_491_556_208,
        "head": 1_253_020_848,
    },
    "fp16": {
        "embed": 2_106_590_912,
        "vision": 832_142_416,
        "prefix": 3_746_057_408,
        "head": 629_966_336,
    },
    "int8": {
        "embed": 529_734_880,
        "vision": 553_457_856,
        "prefix": 1_890_710_528,
        "head": 321_294_496,
    },
    "int4": {
        "embed": 529_734_880,
        "vision": 299_007_552,
        "prefix": 1_053_979_200,
        "head": 182_217_216,
    },
}


def linux_litert_gpu_plan(
    recipe: str | None,
    held: int,
    memory: int | None,
    files: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Whether a closed-loop candidate of a π0.5 LiteRT folder fits on Linux's GPU accelerator,
    and the numbers that say so: the four graphs' measured peaks for `recipe`
    (`LINUX_LITERT_GPU_PEAKS`), each scaled by the folder's file (`files`, graph to bytes) over
    the one it was measured on (`V044_GRAPH_FILES`), beside the float policy the candidate keeps
    (`held`, `policy_held`: lerobot-eval builds the policy, and only its sample_actions is served
    by the graphs), against `memory` (`vla_verify.memory_bytes`). It does not fit where the
    recipe has no measured peaks or the machine does not say its memory."""
    recipe = precision_of(recipe)
    measured = LINUX_LITERT_GPU_PEAKS.get(recipe)
    peaks: dict[str, int] | None = None
    scale: dict[str, float] = {}
    if measured is not None:
        sizes = V044_GRAPH_FILES[recipe]
        scale = {g: (files or sizes).get(g, sizes[g]) / sizes[g] for g in measured}
        peaks = {g: int(measured[g] * scale[g]) for g in measured}
    graphs = sum(peaks.values()) if peaks is not None else None
    device = LINUX_LITERT_GPU_DEVICE_PEAKS.get(recipe)
    largest = max(scale.values()) if scale else 1.0
    need = held + graphs if graphs is not None else None
    return {
        "recipe": recipe,
        "graph_peaks": peaks,
        "file_scale": scale or None,
        "graphs": graphs,
        # The four graphs on the GPU, planned at up to four times the largest one graph took
        # (`LINUX_LITERT_GPU_DEVICE_PEAKS`), scaled as the largest file is: an upper bound, since
        # no graph's own peak was resolved.
        "gpu_graphs": int(4 * device * _MIB * largest) if device is not None else None,
        "policy": held,
        "need": need,
        "memory": memory,
        "fits": need is not None and memory is not None and need <= memory,
        "source": "MEASUREMENTS.md, π0.5 on Linux: LiteRT's GPU accelerator",
    }


def offline_plan(
    held: int, folder: Path, linux_gpu: Mapping[str, Any] | None, memory: int | None
) -> dict[str, Any]:
    """What offline verify of a π0.5 folder holds at its peak, and whether `memory` holds it: the
    float policy while the references are computed (`held`, at `OFFLINE_POLICY_OVERHEAD`), then,
    once it is freed, the graphs beside `OFFLINE_HOST`: on Linux's GPU accelerator one at a time,
    the largest of `linux_gpu`'s scaled peaks; elsewhere the files at `GRAPH_FACTOR` (LiteRT's one
    at a time is bounded by the four). Fits where `memory` is not known, which the plan then
    says."""
    peaks = linux_gpu.get("graph_peaks") if linux_gpu is not None else None
    estimated = not peaks
    if peaks:
        graphs = max(peaks.values())
    else:
        tflite = sum(p.stat().st_size for p in folder.glob("*.tflite"))
        onnx = sum(
            p.stat().st_size for pattern in ("*.onnx", "*.onnx.data") for p in folder.glob(pattern)
        )
        graphs = int(tflite * GRAPH_FACTOR["litert"] + onnx * GRAPH_FACTOR["onnx"])
    need = max(held, graphs + OFFLINE_HOST)
    return {
        "policy": held,
        "graphs": graphs,
        # The graphs from their files at `GRAPH_FACTOR`, an estimate, or from measured peaks.
        "graphs_estimated": estimated,
        "need": need,
        "memory": memory,
        "fits": memory is None or need <= memory,
    }


def linux_litert_gpu_refusal(plan: Mapping[str, Any]) -> str | None:
    """Why the closed loop does not run `plan`'s folder on Linux's GPU (`linux_litert_gpu_plan`),
    or None where it fits."""
    if plan["fits"]:
        return None
    lead = (
        "on Linux, LiteRT's GPU accelerator compiles each π0.5 graph with its own copy of the "
        "weights (constant tensor sharing stops the process there, LiteRT#13533), and the closed "
        "loop holds all four open beside the float policy"
    )
    if plan["graphs"] is None:
        return f"{lead}; recipe {plan['recipe']!r} has no measured per-graph peaks to plan it with"
    need = (
        f"{plan['graphs'] / 1e9:.1f} GB of graphs at {plan['recipe']} and "
        f"{plan['policy'] / 1e9:.1f} GB of policy, {plan['need'] / 1e9:.1f} GB"
    )
    if plan["memory"] is None:
        return f"{lead}: {need}, and this machine does not say its memory"
    return f"{lead}: {need}, more than this machine's {plan['memory'] / 1e9:.1f} GB"


# The host glue before the prefix graph, the export's own (`vla_pi05_script.GRAPHS_SOURCE`).
_GLUE: Final = ps.script_functions(ps.GRAPHS_SOURCE, ("pad_mask_of", "positions_of", "prefix_of"))
_STEPS: Final = ps.script_functions(ps.GRAPHS_SOURCE, ("step_times",))

# A π0.5 folder's graphs in either runtime, chained by the host glue its convert.json describes,
# served in place of PI05Pytorch.sample_actions. Uses the `Refused` of the script it is put into.
_PI05_CANDIDATE: Final = r'''
PI05_SIGNATURE = "serving_default"
PI05_GRAPHS = {"litert": ("embed", "vision", "prefix", "head"),
               "onnx": ("embed", "vision", "prefix", "step")}


def pi05_remove_dir(at, failing):
    """Remove the directory `at` and the files in it. While an exception is already on its way
    out (`failing`), a failure to remove is said on stderr instead of raised: raised, it would
    replace that exception, and the host would read an error where there was a refusal."""
    import sys
    from pathlib import Path

    at = Path(at)
    try:
        if at.is_dir():
            for left in at.iterdir():
                left.unlink()
            at.rmdir()
    except OSError as exc:
        if not failing:
            raise
        print(f"pi05: could not remove {at}: {exc}", file=sys.stderr)


def pi05_rank3_int4_fc(path):
    """How many FULLY_CONNECTED ops of the .tflite at `path` LiteRT's GPU accelerator stops on
    Linux ("Unable to parse bc coord for BATCH axis", google-ai-edge/LiteRT#12496): int4 weights,
    an input of more than two dimensions and a two-dimensional output. 0 for a file the export's
    rank-2 rewrite went through (`vla_pi05.RANK2_FC_SOURCE`), whatever its convert.json records.
    int8 weights are not counted: v044's int8 graphs ran there without the rewrite. Read in place
    through the flatbuffer, not into memory."""
    import mmap

    from ai_edge_litert import schema_py_generated as schema

    with open(path, "rb") as f:
        raw = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    try:
        model = schema.Model.GetRootAs(raw, 0)
        fc = set()
        for i in range(model.OperatorCodesLength()):
            code = model.OperatorCodes(i)
            if max(code.BuiltinCode(), code.DeprecatedBuiltinCode()) == (
                    schema.BuiltinOperator.FULLY_CONNECTED):
                fc.add(i)
        left = 0
        for s in range(model.SubgraphsLength()):
            sub = model.Subgraphs(s)
            for o in range(sub.OperatorsLength()):
                op = sub.Operators(o)
                if op.OpcodeIndex() not in fc:
                    continue
                x, w, y = (sub.Tensors(op.Inputs(0)), sub.Tensors(op.Inputs(1)),
                           sub.Tensors(op.Outputs(0)))
                if (w.Type() == schema.TensorType.INT4 and x.ShapeLength() > 2
                        and y.ShapeLength() == 2):
                    left += 1
        del model
        return left
    finally:
        raw.close()


def _pi05_index(name):
    tail = name.rsplit("_", 1)[-1]
    return int(tail) if tail.isdigit() else 0


# Each ONNX Runtime execution provider a π0.5 ONNX folder is served on, by `pi05["provider"]`.
PI05_ONNX_PROVIDERS = {"cpu": "CPUExecutionProvider", "webgpu": "WebGpuExecutionProvider",
                       "cuda": "CUDAExecutionProvider"}

# The options each provider is opened with, as the session reads them back. CUDA's multiplies
# float32 in TF32 unless told not to (`use_tf32{true}`, onnxruntime v1.32.0
# core/providers/cuda/cuda_execution_provider_info.h:90-91; microsoft/onnxruntime#23792): on an
# NVIDIA L4 that moved the fp32 folder's actions about 800 times as far as with it off
# (MEASUREMENTS.md, *π0.5 on Linux*), so float32 stays float32, as `tune` keeps it.
PI05_PROVIDER_OPTIONS = {"CUDAExecutionProvider": {"use_tf32": "0"}}


def pi05_placement_problem(placed, provider):
    """Why `placed` (`placement_of`, `ORT_GPU_SOURCE`) is not a graph run on `provider`, or
    None: some kernel ran, and none ran on another provider. On WebGPU and on CUDA alike every
    operator of every graph ran on the GPU (a Mac, 2026-12-26; an NVIDIA L4, 2026-12-27), so a
    kernel elsewhere, a shape computation included, is a run that is not the GPU's."""
    if not any(placed.values()):
        return f"the profile shows no kernel run ({placed})"
    elsewhere = {p: ops for p, ops in placed.items() if p != provider}
    if elsewhere:
        return f"kernels ran off {provider}: {elsewhere}"
    return None


class Pi05Candidate:
    """A π0.5 folder's four graphs on one accelerator with no CPU fallback: LiteRT's
    CompiledModel for `convert litertlm`'s, on its CPU or GPU; ONNX Runtime for `convert onnx`'s
    (its step graph run once per Euler step, LeRobot's loop on the host), on the CPU, WebGPU or
    CUDA execution provider.

    `opened` false opens no graph yet: `run_all` opens them, so that the offline comparison
    computes every reference and frees the float policy before any graph takes memory."""

    def __init__(self, pi05, threads, opened=True):
        import sys

        import numpy as np

        self.np = np
        self.kind = pi05["runtime"]
        if self.kind not in PI05_GRAPHS:
            raise RuntimeError(f"no π0.5 candidate for runtime {self.kind!r}")
        self.accelerator = pi05["accelerator"]
        if self.accelerator not in ("cpu", "gpu"):
            raise RuntimeError(f"a π0.5 folder is not served on the {self.accelerator!r} "
                               "accelerator")
        threads = pi05["threads"] if pi05.get("threads") is not None else threads
        iface = pi05["interface"]
        self.width = int(iface["width"])
        self.per = int(iface["tokens_per_image"])
        self.hidden = int(iface["hidden"])
        self.cameras = len(iface["camera_keys"])
        # Which of camera_keys carry a picture: the present cameras, first; the empty ones masked.
        self.keeps = [k in iface["cameras"] for k in iface["camera_keys"]]
        self.chunk = int(iface["chunk_size"])
        self.max_action_dim = int(iface["max_action_dim"])
        self.steps = int(iface["num_inference_steps"])
        self.graphs = PI05_GRAPHS[self.kind]
        self.seconds = {g: [] for g in self.graphs}
        self._pi05, self._iface, self._threads = pi05, iface, threads
        self.opened = False
        if self.kind == "litert":
            self.models, self.names, self.outputs, self.ind, self.outd = {}, {}, {}, {}, {}
            self._fully, self._sharing = {}, {}
            if self.accelerator == "gpu" and sys.platform.startswith("linux"):
                # Read from the files, before any graph opens: an int4 folder converted before
                # the rank-2 rewrite would stop at its first such op, after the references.
                for g in self.graphs:
                    left = pi05_rank3_int4_fc(pi05["paths"][g])
                    if left:
                        raise Refused(
                            f"the export's {g} graph has {left} int4 fully connected op(s) with an "
                            "input of more than two dimensions, which LiteRT's GPU accelerator "
                            "refuses on Linux (google-ai-edge/LiteRT#12496): a folder converted "
                            "before litetune gave them a rank-2 input; convert it again",
                            {"kind": "rank2", "graph": g, "ops": left})
        if opened:
            self._open_all()

    def _open_all(self):
        if self.kind == "litert":
            for g in self.graphs:
                self._open_litert(g)
        else:
            self._open_onnx(self._pi05, self._threads)
        self.opened = True

    def _open_litert(self, g):
        import sys

        from ai_edge_litert.compiled_model import CompiledModel
        from ai_edge_litert.hardware_accelerator import HardwareAccelerator
        from ai_edge_litert.options import CpuOptions, GpuOptions, Options

        pi05, iface, threads = self._pi05, self._iface, self._threads
        gpu = self.accelerator == "gpu"
        chosen = HardwareAccelerator.GPU if gpu else HardwareAccelerator.CPU
        fully, sharing = self._fully, self._sharing
        # GR00T's GPU options: float32 (enforce_f32), and constant_tensor_sharing by
        # `gpu_sharing`: on a Mac's Metal GPU every π0.5 graph but an fp32 or fp16 embed. On Linux
        # (WebGPU over Vulkan, an NVIDIA L4, ai-edge-litert 2.4.1, 2026-12-27) sharing
        # stopped the process (signal 11, LiteRT#13533) compiling every graph of every recipe,
        # and without it every graph compiled fully accelerated and ran, int4's with the export's
        # rank-2 rewrite (`vla_pi05.RANK2_FC_SOURCE`).
        sharing[g] = gpu_sharing(pi05["paths"][g], gpu)
        options = Options(hardware_accelerators=chosen,
                          cpu_options=CpuOptions(num_threads=threads),
                          gpu_options=GpuOptions(enforce_f32=True,
                                                 constant_tensor_sharing=sharing[g]))
        try:
            model = CompiledModel.from_file(pi05["paths"][g], options=options)
        except Exception as exc:
            said = f"{type(exc).__name__}: {exc}"
            raise Refused(
                f"LiteRT could not compile the export's {g} graph for the "
                f"{self.accelerator} accelerator, with no CPU fallback: {said}",
                {"kind": "accelerator", "accelerator": self.accelerator, "graph": g,
                 "error": said[-1500:]},
            ) from exc
        signatures = model.get_signature_list()
        if PI05_SIGNATURE not in signatures:
            raise RuntimeError(f"the {g} graph has no {PI05_SIGNATURE} signature")
        names = sorted(signatures[PI05_SIGNATURE]["inputs"], key=_pi05_index)
        outputs = sorted(signatures[PI05_SIGNATURE]["outputs"], key=_pi05_index)
        wanted = [e["name"] for e in iface["graphs"][g]["inputs"]]
        wanted_out = [e["name"] for e in iface["graphs"][g]["outputs"]]
        if names != wanted or outputs != wanted_out:
            raise RuntimeError(
                f"the {g} graph takes {names} and returns {outputs}; its convert.json says "
                f"{wanted} and {wanted_out}")
        self.models[g], self.names[g], self.outputs[g] = model, names, outputs
        self.ind[g] = model.get_input_tensor_details(PI05_SIGNATURE)
        self.outd[g] = model.get_output_tensor_details(PI05_SIGNATURE)
        fully[g] = bool(model.is_fully_accelerated())
        self.runtime = {"name": "ai-edge-litert", "api": "CompiledModel",
                        "accelerator": self.accelerator, "threads": threads,
                        "fully_accelerated": all(fully.values()), "graphs": fully,
                        "gpu_precision": "float32" if gpu else None,
                        "constant_tensor_sharing": sharing if gpu else None}

    def _open_onnx(self, pi05, threads):
        import onnxruntime as ort

        provider = pi05["provider"]
        on_gpu = self.accelerator == "gpu"
        if provider not in PI05_ONNX_PROVIDERS or (provider == "cpu") == on_gpu:
            raise RuntimeError(f"no ONNX Runtime provider {provider!r} for the "
                               f"{self.accelerator} accelerator")
        self.provider = PI05_ONNX_PROVIDERS[provider]
        self.sessions, self.types, self.placed = {}, {}, {}
        types = {"tensor(float)": "float32", "tensor(int64)": "int64", "tensor(int32)": "int32",
                 "tensor(bool)": "bool", "tensor(float16)": "float16"}
        devices = self._webgpu_devices(ort) if provider == "webgpu" else None
        if provider == "cuda":
            # onnxruntime-gpu opens CUDA and cuDNN by name; `preload_dlls` loads them from the
            # nvidia-* wheels torch installed beside it (onnxruntime/__init__.py, 1.32.0).
            ort.preload_dlls()
        import os
        import tempfile

        # Off the CPU each graph's first run is profiled into a directory of its own, removed
        # once every graph's profile is read (`_audit`).
        self._profile_dir = None if provider == "cpu" else tempfile.mkdtemp(prefix="pi05-profile-")
        prefix = os.path.join(self._profile_dir or "", "graph")
        try:
            self._open_sessions(ort, pi05, threads, provider, devices, prefix, types)
        except BaseException:
            self._drop_profiles(failing=True)
            raise

    def _open_sessions(self, ort, pi05, threads, provider, devices, prefix, types):
        options_read = None
        for g in self.graphs:
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
            try:
                if provider == "cpu":
                    session = ort.InferenceSession(pi05["paths"][g], sess_options=options,
                                                   providers=["CPUExecutionProvider"])
                else:
                    # The profiler on for the graph's first run, read once (`_audit`), so the
                    # placement measured is the run's own.
                    options.enable_profiling = True
                    options.profile_file_prefix = f"{prefix}-{g}"
                    # A node the GPU provider does not take is an error at load, not a kernel
                    # assigned to the CPU provider (onnxruntime_session_options_config_keys.h).
                    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
                    # onnxruntime opens a session again on the CPU when its provider fails to
                    # open it, and runs a graph again there when a run fails, unless told not to
                    # (`enable_fallback` in InferenceSession.__init__ and `disable_fallback`,
                    # onnxruntime_inference_collection.py:672,694-707 and 332-336 at v1.32.0): a
                    # GPU failure is an error, never a CPU run counted as the GPU's.
                    if devices is not None:
                        options.add_provider_for_devices(devices, {})
                        session = ort.InferenceSession(pi05["paths"][g], sess_options=options,
                                                       enable_fallback=0)
                    else:
                        asked = PI05_PROVIDER_OPTIONS.get(self.provider)
                        session = ort.InferenceSession(
                            pi05["paths"][g], sess_options=options,
                            providers=[(self.provider, asked) if asked else self.provider],
                            enable_fallback=0)
                    session.disable_fallback()
            except Exception as exc:
                said = f"{type(exc).__name__}: {exc}"
                raise Refused(
                    f"ONNX Runtime could not open the export's {g} graph on {self.provider}, "
                    f"with no CPU fallback: {said}",
                    {"kind": "accelerator", "accelerator": self.accelerator, "graph": g,
                     "provider": self.provider, "error": said[-1500:]},
                ) from exc
            if self.provider not in session.get_providers():
                raise Refused(
                    f"the {g} session was asked for {self.provider} and lists "
                    f"{session.get_providers()}",
                    {"kind": "accelerator", "accelerator": self.accelerator, "graph": g,
                     "provider": self.provider})
            options_read = self._options_read(session, g)
            self.sessions[g] = session
            self.types[g] = [(i.name, types[i.type]) for i in session.get_inputs()]
            expected = (pi05.get("inputs") or {}).get(g)
            if [name for name, _ in self.types[g]] != expected:
                # The host feeds by position: a graph whose inputs are named otherwise, or in
                # another order, than convert.json's would take them in the wrong places.
                raise Refused(
                    f"the export's {g} graph takes {[name for name, _ in self.types[g]]}; its "
                    f"convert.json names {expected}",
                    {"kind": "interface", "graph": g})
        self.runtime = {"name": "onnxruntime", "version": ort.__version__,
                        "provider": self.provider, "accelerator": self.accelerator,
                        "threads": threads, "placement": self.placed}
        if self.provider in PI05_PROVIDER_OPTIONS:
            self.runtime["provider_options"] = options_read

    def _options_read(self, session, g):
        """The options of `PI05_PROVIDER_OPTIONS` the `g` session reports it opened its provider
        with; a session that holds another value is refused, not run."""
        asked = PI05_PROVIDER_OPTIONS.get(self.provider)
        if not asked:
            return None
        held = session.get_provider_options().get(self.provider, {})
        read = {k: held.get(k) for k in asked}
        if read != asked:
            raise Refused(
                f"the {g} session was asked for {self.provider} with {asked} and holds {read}",
                {"kind": "accelerator", "accelerator": self.accelerator, "graph": g,
                 "provider": self.provider})
        return read

    @staticmethod
    def _webgpu_devices(ort):
        """`webgpu_devices` (`ORT_GPU_SOURCE`), a GPU with none listed a refusal."""
        try:
            return webgpu_devices(ort)
        except RuntimeError as exc:
            raise Refused(str(exc), {"kind": "accelerator", "accelerator": "gpu",
                                     "provider": "WebGpuExecutionProvider"}) from exc

    def _audit(self, g):
        """Which provider ran each kernel of `g`'s first run, from its profile; refused unless
        it ran on the provider asked (`pi05_placement_problem`)."""
        import json
        from pathlib import Path

        path = Path(self.sessions[g].end_profiling())
        try:
            placed = placement_of(json.loads(path.read_text(encoding="utf-8")))
        finally:
            path.unlink(missing_ok=True)
        self.placed[g] = placed
        if set(self.placed) == set(self.graphs):
            # Every graph's profile read: the directory they were written to goes too.
            self._drop_profiles()
        problem = pi05_placement_problem(placed, self.provider)
        if problem is not None:
            self._drop_profiles(failing=True)
            raise Refused(
                f"the export's {g} graph was asked to run on {self.provider}: {problem}",
                {"kind": "accelerator", "accelerator": self.accelerator, "graph": g,
                 "provider": self.provider, "placement": placed})

    def _drop_profiles(self, failing=False):
        """Remove the profile directory and what is in it, on whatever path the run leaves by:
        every profile read, a refusal, or an error (`failing`: `pi05_remove_dir`)."""
        if not self._profile_dir:
            return
        at, self._profile_dir = self._profile_dir, None
        pi05_remove_dir(at, failing)

    def _run(self, g, *arrays):
        import time

        np = self.np
        started = time.perf_counter()
        if self.kind == "onnx":
            feeds = {name: np.ascontiguousarray(np.asarray(a).astype(dtype))
                     for (name, dtype), a in zip(self.types[g], arrays)}
            try:
                ran = self.sessions[g].run(None, feeds)
            except BaseException:
                self._drop_profiles(failing=True)
                raise
            result = [np.asarray(o, np.float32) for o in ran]
            if self.provider != "CPUExecutionProvider" and g not in self.placed:
                self._audit(g)
        else:
            model = self.models[g]
            buffers = {}
            for name, value in zip(self.names[g], arrays):
                dtype = np.dtype(str(np.dtype(self.ind[g][name]["dtype"])))
                buffer = model.create_input_buffer_by_name(PI05_SIGNATURE, name)
                buffer.write(np.ascontiguousarray(np.asarray(value).astype(dtype)))
                buffers[name] = buffer
            out = {n: model.create_output_buffer_by_name(PI05_SIGNATURE, n)
                   for n in self.outputs[g]}
            model.run_by_name(PI05_SIGNATURE, buffers, out)
            result = []
            for n in self.outputs[g]:
                shape = [int(x) for x in self.outd[g][n]["shape"]]
                result.append(out[n].read(int(np.prod(shape)), np.float32).reshape(shape))
        self.seconds[g].append(time.perf_counter() - started)
        return result

    def check(self, images, keeps, tokens):
        """Refuses an observation the export does not take, before any graph runs on it."""
        np = self.np
        if len(images) != self.cameras:
            raise RuntimeError(f"{len(images)} cameras reached the model; the export has "
                               f"{self.cameras}")
        # LeRobot pads a camera the batch lacks with -1 and a False mask, after the present
        # ones (modeling_pi05.py _preprocess_images): a missing camera keeps the count and
        # shows only in the masks.
        if [bool(k) for k in keeps] != self.keeps:
            raise RuntimeError(f"the cameras reached the model with masks {list(keeps)}; the "
                               f"export takes {self.keeps}, a camera of its own missing from "
                               "the observation or one it masks given")
        if int(np.asarray(tokens).shape[-1]) != self.width:
            raise Refused(
                f"a prompt reached the model {int(np.asarray(tokens).shape[-1])} tokens wide; "
                f"the export takes {self.width}",
                {"kind": "width", "width": self.width})

    def run(self, images, keeps, tokens, masks, noise):
        """sample_actions' (1, chunk_size, max_action_dim) for one observation: `images` the
        preprocessed cameras (1, 3, H, W) in the prefix's order, `keeps` each one's mask,
        `tokens` and `masks` the prompt (1, width), `noise` the flow-matching start."""
        np = self.np
        self.check(images, keeps, tokens)
        (lang,) = self._run("embed", np.asarray(tokens).astype(np.int64))
        embs = [self._run("vision", img)[0] if keep else None for img, keep in zip(images, keeps)]
        embs, pad, pos, offset = prefix_of(np, embs, keeps, lang, masks, self.per, self.hidden)
        keys, values = self._run("prefix", embs, pad, pos)
        x = np.asarray(noise, np.float32)
        if self.kind == "litert":
            (x,) = self._run("head", keys, values, pad, offset, x)
            return x
        times, dt = step_times(self.steps)
        for t in times:
            (v,) = self._run("step", x, np.full((1,), t, np.float32), keys, values, pad, offset)
            # A narrower velocity would broadcast over the chunk and still read as an answer.
            if np.shape(v) != x.shape:
                raise ValueError(
                    f"the step graph gave a velocity of shape {tuple(np.shape(v))} for an "
                    f"action chunk of {tuple(x.shape)}"
                )
            x = (x + np.float32(dt) * v).astype(np.float32)
        return x

    def run_all(self, observations, work):
        """`run` for each of `observations` ((images, keeps, tokens, masks, noise)), in order.

        LiteRT's graphs run stage by stage: one graph open at a time, every observation through
        it, what the next graph takes kept in `work` (a directory) and the graph closed before
        the next one opens. On Linux's GPU accelerator each graph compiles its weights on its own
        (constants are not shared there), and the four held at once outgrow the machine
        (`LINUX_LITERT_GPU_PEAKS`). Each graph is given the same arrays as in `run`; the order
        differs, every observation through one graph before the next graph opens. Before a
        stage writes its observations' arrays, the disk under `work` must hold them all: the
        first observation's bytes times their number (`stage_room`)."""
        np = self.np
        for images, keeps, tokens, _, _ in observations:
            self.check(images, keeps, tokens)
        if self.kind != "litert" or self.opened:
            if not self.opened:
                self._open_all()
            return [self.run(*o) for o in observations]
        from pathlib import Path

        work = Path(work)
        count = len(observations)
        first = {}

        def keep(i, name, value):
            value = np.asarray(value)
            if i == 0:
                first[name] = value.nbytes
            np.save(work / f"{i}-{name}.npy", value, allow_pickle=False)

        def take(i, name):
            path = work / f"{i}-{name}.npy"
            value = np.load(path, allow_pickle=False)
            path.unlink()
            return value

        def room(stage):
            stage_room(work, sum(first.values()) * (count - 1), stage)
            first.clear()

        with self._stage("embed"):
            for i, (_, _, tokens, _, _) in enumerate(observations):
                keep(i, "lang", self._run("embed", np.asarray(tokens).astype(np.int64))[0])
                if i == 0:
                    room("embed")
        with self._stage("vision"):
            for i, (images, keeps, _, _, _) in enumerate(observations):
                for k, (img, kept) in enumerate(zip(images, keeps)):
                    if kept:
                        keep(i, f"vision{k}", self._run("vision", img)[0])
                if i == 0:
                    room("vision")
        with self._stage("prefix"):
            for i, (_, keeps, _, masks, _) in enumerate(observations):
                lang = take(i, "lang")
                embs = [take(i, f"vision{k}") if kept else None for k, kept in enumerate(keeps)]
                embs, pad, pos, offset = prefix_of(np, embs, keeps, lang, masks, self.per,
                                                   self.hidden)
                keys, values = self._run("prefix", embs, pad, pos)
                for name, value in (("keys", keys), ("values", values), ("pad", pad),
                                    ("offset", offset)):
                    keep(i, name, value)
                if i == 0:
                    room("prefix")
        out = []
        with self._stage("head"):
            for i, (_, _, _, _, noise) in enumerate(observations):
                keys, values, pad, offset = (take(i, n) for n in ("keys", "values", "pad",
                                                                   "offset"))
                (x,) = self._run("head", keys, values, pad, offset,
                                 np.asarray(noise, np.float32))
                out.append(x)
        return out

    def _stage(self, g):
        """The LiteRT graph `g` open for the `with` block, closed after it."""
        import contextlib

        @contextlib.contextmanager
        def opened():
            import sys

            # Said before the graph compiles: a native crash in it leaves this as the last line.
            print(f"pi05 stage: opening {g}", file=sys.stderr, flush=True)
            self._open_litert(g)
            try:
                yield
            finally:
                self._close_litert(g)

        return opened()

    def _close_litert(self, g):
        for held in (self.models, self.ind, self.outd):
            held.pop(g, None)
        release_memory()


def stage_room(work, need, stage):
    """Raise unless the disk under `work` has `need` more bytes free: what the rest of `stage`'s
    observations will keep there, so that a run does not fill the disk halfway through."""
    import shutil

    free = shutil.disk_usage(work).free
    if need > free:
        raise RuntimeError(
            f"the {stage} stage keeps {need / 1e9:.2f} GB more in {work} and its disk has "
            f"{free / 1e9:.2f} GB free; point LITETUNE_CACHE_DIR at a disk with room"
        )


def release_memory():
    """Collects what is no longer referenced and, on Linux, hands the freed heap back: glibc
    gives it back to the system only from the top of an arena unless asked (malloc_trim(3)), so
    the next graph would compile beside memory the last one left."""
    import gc
    import sys

    gc.collect()
    if sys.platform.startswith("linux"):
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)


def pi05_candidate(pi05, threads, opened=True):
    return Pi05Candidate(pi05, threads, opened)


def pi05_feeds(candidate, model, images, img_masks, tokens, masks, states=None, state_masks=None,
               noise=None, num_steps=None, **kwargs):
    """What PI05Pytorch.sample_actions' arguments give the export's graphs (`Pi05Candidate.run`):
    the same images, masks, prompt and noise (drawn as LeRobot draws it when none is given).
    Memory states, real-time chunking and another step count are refused."""
    if states is not None or state_masks is not None:
        raise RuntimeError("the export serves no memory states")
    if any(v is not None for v in kwargs.values()):
        raise RuntimeError("the export serves no real-time chunking options")
    rtc = getattr(model.config, "rtc_config", None)
    if rtc is not None and getattr(rtc, "enabled", True):
        raise RuntimeError("the export serves no real-time chunking (rtc_config.enabled)")
    if num_steps is not None and int(num_steps) != candidate.steps:
        raise RuntimeError(f"{num_steps} denoising steps asked; the export runs "
                           f"{candidate.steps}")
    # Given none, LeRobot runs config.num_inference_steps: the reference would integrate
    # that many while the graphs run the export's.
    if num_steps is None and int(model.config.num_inference_steps) != candidate.steps:
        raise RuntimeError(f"the policy's num_inference_steps {model.config.num_inference_steps}"
                           f" is not the {candidate.steps} denoising steps the export runs")
    if int(tokens.shape[0]) != 1:
        raise RuntimeError("the export serves one observation at a time")
    if noise is None:
        noise = model.sample_noise((1, model.config.chunk_size, model.config.max_action_dim),
                                   tokens.device)
    return (
        [i.detach().float().cpu().numpy() for i in images],
        [bool(m.reshape(-1)[0]) for m in img_masks],
        tokens.cpu().numpy(),
        masks.cpu().numpy(),
        noise.detach().float().cpu().numpy(),
    )


def pi05_serve(candidate, served):
    """PI05Pytorch.sample_actions served by the export (`pi05_feeds`), the prediction returned
    as LeRobot's would be."""
    import torch
    from lerobot.policies.pi05 import modeling_pi05

    def sample_actions(self, images, img_masks, tokens, *args, **kwargs):
        pred = candidate.run(*pi05_feeds(candidate, self, images, img_masks, tokens, *args,
                                         **kwargs))
        served["calls"] = served.get("calls", 0) + 1
        return torch.from_numpy(pred).to(tokens.device)

    modeling_pi05.PI05Pytorch.sample_actions = sample_actions
    return sample_actions


def pi05_record(candidate, recorded):
    """PI05Pytorch.sample_actions that runs no graph: it appends what `pi05_serve` would give
    the graphs (`pi05_feeds`, checked by `Pi05Candidate.check`) to `recorded` and returns
    `pi05_code` of the noise's shape, so that the caller can see what its caller did with it."""
    from lerobot.policies.pi05 import modeling_pi05

    def sample_actions(self, images, img_masks, tokens, *args, **kwargs):
        feeds = pi05_feeds(candidate, self, images, img_masks, tokens, *args, **kwargs)
        candidate.check(*feeds[:3])
        recorded.append(feeds)
        return pi05_code(feeds[4].shape).to(tokens.device)

    modeling_pi05.PI05Pytorch.sample_actions = sample_actions
    return sample_actions


def pi05_code(shape):
    """Each element its own index, exact in float32 for a chunk of fewer than 2**24 values."""
    import math

    import torch

    return torch.arange(math.prod(shape), dtype=torch.float32).reshape(tuple(shape))


'''

# What the reference side of the closed loop runs of π0.5's own, apart from the candidate's
# serving code above: the policy's loader, the tokenizer's check, the truncation refusal and the
# action horizon. The reference's cache key hashes this, not the candidate's code
# (`vla_verify.PI05_REFERENCE_KEY_SCRIPT`), so an edit to how the graphs are served does not
# make every cached reference run again.
_PI05_REFERENCE_SIDE: Final = r'''
def pi05_tokenizer_held(pre, interface):
    """The fingerprint of the tokenizer `pre` tokenizes with (`tokenizer_fingerprint`) against
    the one the export recorded: the graphs were checked on that tokenizer's ids, and a Hub
    tokenizer that changed after the convert would load on both sides alike and still pass.
    Returns both. Raises `Pi05TokenizerChanged` when they differ (a folder that records none
    is refused before this runs, `vla_pi05.unfingerprinted`)."""
    step = next(s for s in pre.steps if type(s).__name__ == "TokenizerProcessorStep")
    loaded = tokenizer_fingerprint(step.input_tokenizer)
    exported = interface.get("tokenizer_fingerprint")
    if loaded != exported:
        raise Pi05TokenizerChanged(loaded, exported)
    return {"loaded": loaded, "exported": exported}


class Pi05TokenizerChanged(Exception):
    def __init__(self, loaded, exported):
        super().__init__(
            f"the policy's tokenizer computes otherwise (fingerprint {loaded}) than the one the "
            f"export was converted with ({exported}): its graphs were not checked on these ids"
        )
        self.loaded, self.exported = loaded, exported



def pi05_refuse_truncation_everywhere():
    """`pi05_refuse_every_truncation` with a longer prompt a refusal of kind width, as the
    offline run's is."""

    def refuse(tokens, width):
        raise Refused(
            f"a prompt is {tokens} tokens; the policy's tokenizer keeps {width} and cuts the rest "
            "without saying so",
            {"kind": "width", "width": width, "tokens": tokens})

    return pi05_refuse_every_truncation(refuse)


def pi05_eval_loader(n_action_steps):
    """PI05Policy.from_pretrained as lerobot-eval calls it, loading as the export did
    (`pi05_strict_from_pretrained`): float32, no torch.compile or gradient checkpointing, the
    weights loaded strictly, running `n_action_steps` of each chunk. lerobot-eval moves the policy
    to its device itself."""
    import torch

    def adjust(config):
        if int(config.chunk_size) < int(n_action_steps):
            raise RuntimeError(
                f"the policy's chunk_size {config.chunk_size} is shorter than the "
                f"{n_action_steps} actions of each chunk the closed loop runs")
        config.dtype = torch.float32
        config.compile_model = False
        config.gradient_checkpointing = False
        config.n_action_steps = int(n_action_steps)

    return pi05_strict_from_pretrained(adjust)


'''

PI05_REFERENCE_SOURCE: Final = ps.LOADER_SOURCE + _PI05_REFERENCE_SIDE
PI05_CANDIDATE_SOURCE: Final = (
    PI05_REFERENCE_SOURCE + _GLUE + _STEPS + ORT_GPU_SOURCE + _PI05_CANDIDATE
)

_PI05_OFFLINE_SOURCE: Final = r'''
"""Offline action comparison for a π0.5 folder: the reference policy against its graphs, same
preprocessed observation, same noise.

Reads JSON {policy, pi05: {runtime, paths, accelerator, threads, interface}, dataset: {...},
episodes, tasks, seed, threads, report} from argv[1] and writes the report vla_verify reads for
every VLA folder (`offline_summary`). A prompt the tokenizer would cut or the export cannot take,
or a dataset that is not the split's, is {"error", "refusal": {"kind", ...}} and exit 3.
`check_metadata` is vla_dataset.DATASET_CHECK_SOURCE, put ahead of this source with the
candidate's (`PI05_CANDIDATE_SOURCE`).
"""
import gc
import hashlib
import importlib.metadata
import json
import sys
import tempfile
import time
from pathlib import Path

REFUSED_EXIT = 3
VERSIONED = ("lerobot", "torch", "transformers", "ai-edge-litert", "onnxruntime", "numpy")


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


class DiskFeeds:
    """What the graphs are given for each sample (`pi05_feeds`), kept in `at` (a directory) as
    each is recorded rather than in memory: the references for every sample are computed before
    the graphs run, and a held-out set of a thousand chunks would otherwise hold their images,
    about 1.8 MB a chunk, beside the float policy. A sequence of the same tuples, read back."""

    def __init__(self, at, np, expected):
        self.at, self.np, self.count, self.expected = Path(at), np, 0, expected

    def append(self, feeds):
        images, keeps, tokens, masks, noise = feeds
        arrays = {f"image{k}": image for k, image in enumerate(images)}
        path = self.at / f"{self.count}.npz"
        self.np.savez(path, keeps=self.np.asarray(keeps, bool), tokens=tokens, masks=masks,
                      noise=noise, **arrays)
        if self.count == 0:
            # The first sample's bytes for each of the rest (`stage_room`), before they are kept.
            stage_room(self.at, path.stat().st_size * (self.expected - 1), "reference")
        self.count += 1

    def __len__(self):
        return self.count

    def __getitem__(self, i):
        if i < 0:
            i += self.count
        if not 0 <= i < self.count:
            raise IndexError(i)
        with self.np.load(self.at / f"{i}.npz", allow_pickle=False) as f:
            keeps = [bool(k) for k in f["keeps"]]
            images = [f[f"image{k}"] for k in range(len(keeps))]
            return images, keeps, f["tokens"], f["masks"], f["noise"]

    def __iter__(self):
        return (self[i] for i in range(self.count))


def noise_seed(seed, episode, frame):
    """One seed per sample, from the split's seed and the frame's place in the dataset (the
    SmolVLA runner's own rule)."""
    digest = hashlib.sha256(f"{seed}:{episode}:{frame}".encode()).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def clone(batch):
    import torch

    return {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}



def run(spec):
    import numpy as np
    import torch
    from torch.utils.data import default_collate

    from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata, resolve_delta_timestamps
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.pi05 import modeling_pi05

    started = time.monotonic()
    ds = spec["dataset"]
    meta = LeRobotDatasetMetadata(ds["repo_id"], root=ds["root"], revision=ds["revision"])
    found, problem = check_metadata(meta, ds)
    if problem is not None:
        raise Refused(problem, {"kind": "dataset", "found": found})

    torch.set_num_threads(spec["threads"])
    policy = pi05_load(spec["policy"])
    config = policy.config
    cpu = {"device_processor": {"device": "cpu"}}
    pre, post = make_pre_post_processors(policy_cfg=config, pretrained_path=spec["policy"],
                                         preprocessor_overrides=cpu, postprocessor_overrides=cpu)
    try:
        tokenizer = pi05_tokenizer_held(pre, spec["pi05"]["interface"])
    except Pi05TokenizerChanged as exc:
        raise Refused(str(exc), {"kind": "tokenizer", "loaded": exc.loaded,
                                 "exported": exc.exported}) from exc
    longest = pi05_refuse_truncation(pre)
    # The graphs open only once every reference is computed and the policy freed (`run_all`).
    candidate = pi05_candidate(spec["pi05"], spec["threads"], opened=False)
    width = candidate.width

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
    chunk = int(config.chunk_size)
    rows = [i for i, f in enumerate(frames) if f % chunk == 0]
    wanted = set(spec["episodes"])
    seen = {episodes[i] for i in rows}
    if seen != wanted:
        raise RuntimeError(
            f"the dataset returned episodes {sorted(seen)[:10]}..., asked for "
            f"{sorted(wanted)[:10]}...: not the held-out episodes"
        )

    action_dim = config.action_feature.shape[0]
    original = modeling_pi05.PI05Pytorch.sample_actions
    # In the host's work directory for this run (`stage_dir`), which it removes on every exit.
    kept = Path(tempfile.mkdtemp(prefix="pi05-feeds-", dir=spec["stage_dir"]))
    feeds = DiskFeeds(kept, np, len(rows))
    record = pi05_record(candidate, feeds)
    modeling_pi05.PI05Pytorch.sample_actions = original
    tokens = {}

    # First the reference for every sample, and what the candidate's graphs are given for it.
    held = []
    for row in rows:
        item = dataset[row]
        episode, frame, task = int(item["episode_index"]), int(item["frame_index"]), item["task"]
        try:
            batch = pre(default_collate([item]))
        except Pi05Truncated as exc:
            raise Refused(str(exc), {"kind": "width", "width": exc.width,
                                     "over": {task: exc.tokens}}) from exc
        n = int(batch["observation.language.attention_mask"].sum())
        tokens[task] = max(tokens.get(task, 0), n)
        generator = torch.Generator().manual_seed(noise_seed(spec["seed"], episode, frame))
        noise = torch.randn((1, chunk, config.max_action_dim), generator=generator,
                            dtype=torch.float32)
        policy.reset()
        modeling_pi05.PI05Pytorch.sample_actions = original
        ref = policy.predict_action_chunk(clone(batch), noise=noise.clone())[0].double()
        policy.reset()
        modeling_pi05.PI05Pytorch.sample_actions = record
        coded = policy.predict_action_chunk(clone(batch), noise=noise.clone())
        modeling_pi05.PI05Pytorch.sample_actions = original
        if len(feeds) != len(held) + 1:
            raise RuntimeError("predict_action_chunk did not call sample_actions once")
        # The candidate's chunk is computed after the policy is gone: whatever
        # predict_action_chunk does to sample_actions' result is done to it here, and that must
        # be the crop to the action columns alone.
        if not torch.equal(coded, pi05_code(feeds[-1][4].shape)[:, :, :action_dim]):
            raise RuntimeError("predict_action_chunk does more than crop sample_actions' chunk "
                               "to the action columns; the candidate's chunk cannot be "
                               "computed apart from the policy")
        held.append({"episode": episode, "frame": frame, "ref": ref,
                     "truth": item["action"].double(), "pad": item["action_is_pad"].bool()})
    del policy, pre, dataset, record
    release_memory()

    # The host's work directory for this run (`stage_dir`), which it removes on every exit.
    work = Path(tempfile.mkdtemp(prefix="pi05-stages-", dir=spec["stage_dir"]))
    try:
        preds = candidate.run_all(feeds, work)
    except BaseException:
        pi05_remove_dir(work, failing=True)
        pi05_remove_dir(kept, failing=True)
        raise
    pi05_remove_dir(work, failing=False)
    pi05_remove_dir(kept, failing=False)
    samples, skipped, nonfinite = [], 0, {"reference": [], "candidate": []}
    for h, pred in zip(held, preds):
        episode, frame, ref = h["episode"], h["frame"], h["ref"]
        cand = torch.from_numpy(pred)[:, :, :action_dim][0].double()
        bad = False
        for side, value in (("reference", ref), ("candidate", cand)):
            if not bool(torch.isfinite(value).all()):
                nonfinite[side].append({"episode": episode, "frame": frame})
                bad = True
        if bad:
            skipped += 1
            continue
        raw_ref = post(ref.float()[None])[0].double()
        raw_cand = post(cand.float()[None])[0].double()
        truth = h["truth"]
        valid = ~h["pad"]
        steps = int(ref.shape[0])
        truth, valid = truth[:steps], valid[:steps]
        d_norm = (ref - cand).abs()
        d_raw = (raw_ref - raw_cand).abs()
        samples.append(
            {
                "episode": episode,
                "frame": frame,
                "steps": steps,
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
    seconds = {g: (float(np.median(v)) if v else None) for g, v in candidate.seconds.items()}
    return {
        "versions": versions(),
        "device": "cpu",
        "dtype": "float32",
        "threads": spec["threads"],
        "metadata_root": str(meta.root),
        "dataset": found,
        "width": width,
        "max_length": width,
        "longest_prompt": longest["longest"],
        "chunk_size": chunk,
        "num_steps": int(config.num_inference_steps),
        "action_dim": action_dim,
        "action_names": names if isinstance(names, list) else None,
        "camera_inputs": list(config.image_features),
        "tokens": tokens,
        "rows": len(rows),
        "skipped": skipped,
        "onnx_calls": len(preds),
        "runtime": {**candidate.runtime, "graph_seconds_median": seconds},
        "samples": samples,
        "nonfinite": nonfinite,
        "tokenizer": tokenizer,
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

# The dataset check first, so that `check_metadata` is defined when `main` runs.
OFFLINE_SCRIPT: Final = (
    DATASET_CHECK_SOURCE + EMBEDDING_TABLES_SOURCE + PI05_CANDIDATE_SOURCE + _PI05_OFFLINE_SOURCE
)

__all__ = [
    "CLOSED_LOOP_ACTION_STEPS",
    "DEFAULT_CHUNK_SIZE",
    "closed_loop_refusal",
    "pi05_memory",
    "policy_parameters",
    "OFFLINE_SCRIPT",
    "PI05_CANDIDATE_SOURCE",
]
