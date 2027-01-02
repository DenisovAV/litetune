"""`convert litertlm` for a GR00T N1.7 policy (LeRobot's `groot`): four LiteRT graphs per recipe.

`convert litertlm --model <GR00T N1.7 policy>` lands here, chosen by what the checkpoint is
(`is_groot_policy`: a LeRobot policy directory whose config.json says type `groot`, or a tune
output whose litetune.json names that policy), with no flag of its own. SmolVLA's export is one
graph (`vla_litert`); GR00T's is four, because the policy is three models in a row and the host
work between them is small:

- `embed.tflite`: the language model's token embedding, ids (1, W) int32 to (1, W, 2048), one
  GATHER on the table.
- `vision.tflite`: the Qwen3-VL vision tower on one observation's patches (1, P, 1536), to the
  merged image features and the three deepstack features, each (1, I, 2048).
- `llm.tflite`: the language model's first `select_layer` (16) layers on the prompt right-padded
  to W tokens, the image features put in at the image tokens' positions, to the last layer's
  output before the final norm (1, W, 2048): what GR00T's action head reads.
- `head.tflite`: the action head on those features, the key mask, the state and the
  flow-matching noise, the vlln, the VL self-attention, the embodiment's state encoder, the
  Euler steps unrolled (four on the N1.7 checkpoints) through the DiT and the action decoder, to
  (1, action_horizon, max_action_dim).

The host does what LeRobot's preprocessor does (images, instruction, state: `policy_preprocessor
.json` and its state file, copied beside the graphs), then pads the token ids to W with the
tokenizer's pad id, continues the three M-RoPE position rows past the prompt (max + 1, max + 2,
...) and gives the head a key mask that is True on the prompt; the policy's postprocessor turns
the head's output into actions. convert.json's `interface` records all of it: the graphs' inputs
and outputs by role, W, the prompt template, the pad and image token ids, where the image tokens
sit and the embodiment the head was cut to.

W is `WIDTH` (256 tokens), a choice: LeRobot runs GR00T on one observation at a time and pads
nothing, so the policy has no width of its own (tokenizer_max_length is SmolVLA's). On the LIBERO
checkpoint the prompt is 128 image tokens and 24 to 28 others for LIBERO-Spatial's instructions
(the probe behind docs/notes/vla.md, 2026-12-10), so W leaves about a hundred tokens for the
instruction. Padding does not change the actions: the causal mask keeps the prompt from seeing
the pads, and the head's key mask (`vl_self_attention_key_mask`) keeps them out of every
attention that reads the features. A prompt longer than W is refused, never cut.

The rewrites the graphs need are `PATCHES`, applied in the export process only, never to the
policy a user runs. Each graph is compared with LeRobot's own module on the same inputs, as
rewritten torch (`patches.effect`) and as LiteRT on the CPU (each recipe's per-graph parity), and
the four end to end, with the host glue above, against LeRobot's `predict_action_chunk` with the
same noise. The parity inputs are `PARITY_INPUTS` seeded observations (random images and state, an
instruction of seeded words) through the policy's own preprocessor. Recipes are `vla_litert`'s
(fp32, fp16, int8, int4 and any quantizer recipe by name), applied to each graph; each graph's
flatbuffer is audited.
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

from litetune import devices, envs, int4_gptq, recipes, vla_int4_tune
from litetune import vla_litert as vl
from litetune.checks import Check, CheckSet, Outcome
from litetune.events import EventStream
from litetune.exits import read_returncode
from litetune.onnx_convert import (
    FolderDigest,
    folder_digests,
    local_paths,
    rename_no_replace,
    shareable_name,
)
from litetune.vla_convert import PolicySource, copy_exclusive, resolve_policy
from litetune.vla_convert import _source_block as source_block
from litetune.vla_dataset import (
    CONVERT_RECORD_NAME,
    DATASET_CHECK_SOURCE,
    DIRECTION,
    RECORD_NAME,
    VlaError,
)

logger = logging.getLogger(__name__)

POLICY_TYPE: Final = "groot"
SCHEMA: Final = "litetune.convert.vla-litert-groot/1"
FORMAT: Final = vl.FORMAT
COMMAND: Final = vl.COMMAND
SCRIPT_NAME: Final = "vla_groot_litert_export.py"
GRAPHS: Final = ("embed", "vision", "llm", "head")
GRAPH_FILES: Final[Mapping[str, str]] = {g: f"{g}.tflite" for g in GRAPHS}
FLOAT_DIR: Final = "_float"
RESERVED: Final = frozenset(n.casefold() for n in (*GRAPH_FILES.values(), CONVERT_RECORD_NAME))
WIDTH: Final = 256
PARITY_INPUTS: Final = 4
PARITY_SEED: Final = 0
# A bound on the whole script, not a measurement of it. The probe converted the three graphs in
# about six minutes on an M5 Pro Mac mini (2026-12-10); each recipe adds four quantizations and
# its parity runs.
DEFAULT_TIMEOUT_S: Final = 6 * 3600

REQUEST_CHECK: Final = vl.REQUEST_CHECK
ENV_CHECK: Final = vl.ENV_CHECK
OUTPUT_CHECK: Final = vl.OUTPUT_CHECK
EXPORT_CHECK: Final = vl.EXPORT_CHECK
INTERFACE_CHECK: Final = vl.INTERFACE_CHECK
BUILD_CHECK: Final = vl.BUILD_CHECK
PARITY_CHECK: Final = "vla litert parity {recipe} {graph}"
E2E_CHECK: Final = "vla litert parity {recipe} end to end"
AUDIT_CHECK: Final = "vla litert dtype audit {recipe} {graph}"
FOLDER_CHECK: Final = vl.FOLDER_CHECK
PUBLISH_CHECK: Final = vl.PUBLISH_CHECK
MODEL_PHASES: Final = frozenset({"patch", "export", "quantize", "compile", "parity", "interface"})


class GrootLitertConvertError(VlaError):
    """A GR00T `convert litertlm` request that cannot be run as asked; said before anything runs."""


def _json_object(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def is_groot_policy(path: Path) -> bool:
    """A GR00T N1.7 checkpoint: a LeRobot policy directory of type `groot`, or a VLA tune output
    whose litetune.json names that policy."""
    if not path.is_dir():
        return False
    record = _json_object(path / RECORD_NAME)
    if record is not None and record.get("direction") == DIRECTION:
        return record.get("policy") == POLICY_TYPE
    config = _json_object(path / "config.json")
    return config is not None and config.get("type") == POLICY_TYPE


def config_refusal(config: Mapping[str, Any]) -> str | None:
    """Why `convert litertlm` or `convert onnx` does not export a GR00T policy with this
    config.json, or None.

    Each refused setting moves work into or out of what the graphs cover in a way no run here
    has checked (lerobot 0.7.0, `policies/groot/modeling_groot.py`)."""
    if config.get("type") != POLICY_TYPE:
        return f"the policy's config.json says type {config.get('type')!r}, not {POLICY_TYPE!r}"
    features = config.get("input_features")
    if not isinstance(features, dict) or not any(
        isinstance(f, dict) and f.get("type") == "VISUAL" for f in features.values()
    ):
        return "the policy's config.json lists no VISUAL input feature; GR00T needs a camera"
    if config.get("use_relative_actions"):
        return (
            "the policy sets use_relative_actions: its actions are decoded against the state "
            "outside the graphs, and no export with that has been checked"
        )
    if config.get("use_peft") or (config.get("lora_rank") or 0) > 0:
        return (
            "the policy holds a PEFT adapter (use_peft or lora_rank): convert reads a plain "
            "policy, which `tune` writes with the adapter merged"
        )
    return None


# The rewrites the conversion needs, in the order the script applies them; `effect` is what the
# probe measured (lerobot 0.7.1, transformers 5.22.2, litert-torch 0.10.0, nvidia/gr00t17-lerobot
# -libero_spatial-640 on ten real LIBERO-Spatial frames, 2026-12-10). Every run measures each
# graph's again (`patches.effect`).
PATCHES: Final = (
    {
        "name": "groot_base_from_defaults",
        "where": "lerobot.policies.groot.groot_n1_7.GR00TN17.from_pretrained",
        "why": "a fine-tuned GR00T policy names the base it was trained from in base_model_path, "
        "often a path on the training machine (the LIBERO checkpoint names /cache/huggingface/"
        "...), and GrootPolicy reads that base's config and weights before its own",
        "how": "the model is built from LeRobot's own N1.7 defaults (GR00T_N1_7_DEFAULTS, the "
        "public checkpoint's config) with load_bf16 off, and every weight comes from the "
        "policy's model.safetensors, loaded with strict=True",
        "effect": "no weight from anywhere but the policy's own file; a key or shape the "
        "defaults do not build stops the load",
    },
    {
        "name": "vision_static_chunks",
        "where": "transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLVisionAttention",
        "why": "the tower splits attention per image with cu_seqlens.tolist(), a data-dependent "
        "split torch.export cannot trace",
        "how": "the split by the image grid of the trace, a constant (every image of one policy "
        "is resized to the same grid)",
        "effect": "the same arithmetic",
    },
    {
        "name": "vision_host_tables",
        "where": "Qwen3VLVisionModel.fast_pos_embed_interpolate and rot_pos_emb",
        "why": "the interpolated position embeddings and the rotary tables depend only on the "
        "grid, and are computed with integer indexing litert-torch does not lower",
        "how": "computed once on the host by transformers' own functions for the fixed grid and "
        "folded in as float32 constants",
        "effect": "the same values",
    },
    {
        "name": "patch_embed_as_matmul",
        "where": "Qwen3VLVisionPatchEmbed.proj (Conv3d)",
        "why": "the Conv3d's kernel is the whole patch and its stride the kernel: a matmul",
        "how": "the kernel reshaped to (channels x t x h x w, hidden) and applied as a matmul "
        "with the bias",
        "effect": "the same arithmetic in another order of sums",
    },
    {
        "name": "vision_3d",
        "where": "the vision tower's every op",
        "why": "LiteRT's Metal GPU delegate computed the 2-D (patches, channels) graph wrongly "
        "(matmul, bias and position add off by up to 32) while the same ops on (1, patches, "
        "channels) were exact (ai-edge-litert 2.3.0, M5 Pro, 2026-12-10)",
        "how": "every tensor kept 3-D with a leading batch of 1",
        "effect": "the same arithmetic",
    },
    {
        "name": "layer_norm_keepdim",
        "where": "torch.nn.LayerNorm.forward, in the export process",
        "why": "litert-torch lowers layer_norm to means whose output drops the reduced axis; the "
        "probe saw the first vision LayerNorm off by up to 6 on the Metal GPU before the vision "
        "graph was made 3-D, and did not separate which of the two rewrites fixed it, so this "
        "one is kept unproven",
        "how": "mean and variance with keepdim=True, then the affine",
        "effect": "the same arithmetic up to float32 rounding",
    },
    {
        "name": "llm_causal_mask_constant",
        "where": "transformers Qwen3VLTextModel.forward",
        "why": "the mask is built from the attention mask and cache positions at run time; with "
        "the prompt right-padded to W and one observation per call it is the causal mask",
        "how": "the decoder layers called directly with a constant (W, W) causal mask",
        "effect": "the prompt's positions see what they saw; the pads after it are never seen",
    },
    {
        "name": "grouped_query_attention_along_sequence",
        "where": "Qwen3VLTextAttention (eager)",
        "why": "repeat_kv makes a 5-D expand the GPU delegate does not take",
        "how": "the query heads of one key/value head stacked along the sequence, the mask "
        "concatenated per group; the same dot products and softmax rows",
        "effect": "the same arithmetic in another order of operands",
    },
    {
        "name": "mrope_channel_masks",
        "where": "Qwen3VLTextRotaryEmbedding.forward (apply_interleaved_mrope)",
        "why": "the interleaved M-RoPE is a strided slice assignment, which became SELECT_V2 and "
        "PAD that the Metal delegate computed wrongly",
        "how": "the three rows' frequencies combined by constant 0/1 channel masks; positions "
        "handed in as float32 (exact below 2**24)",
        "effect": "the same angles",
    },
    {
        "name": "attention_3d",
        "where": "the language model's attention and every diffusers Attention of the head",
        "why": "litert squeezes the batch of 1 out of BATCH_MATMUL, and the Metal delegate added "
        "a 4-D mask to the 3-D scores wrongly; same-rank operands were exact",
        "how": "attention in explicit 3-D tensors, the mask (and the head's boolean key mask, as "
        "an additive bias of 0 or -1e9) of the scores' rank",
        "effect": "exp(-1e9) is 0 in float32, as boolean masking gives",
    },
    {
        "name": "image_features_at_fixed_positions",
        "where": "Qwen3VLModel.forward (masked_scatter of the image features, the deepstack add)",
        "why": "both index the prompt by a boolean mask built from the token ids at run time",
        "how": "the image tokens sit where the template puts them, at the same positions for "
        "every instruction; the features are concatenated in at those positions (and the "
        "deepstack added there), constants checked against every parity input",
        "effect": "the same values",
    },
    {
        "name": "head_embodiment_slice",
        "where": "the action head's CategorySpecificLinear tables (state encoder, action encoder "
        "and decoder)",
        "why": "the tables hold every embodiment's weights (32) and are indexed by the "
        "embodiment id at run time",
        "how": "each table cut to the policy's own embodiment (the one its preprocessor names)",
        "effect": "the same weights for that embodiment; the graph serves no other",
    },
    {
        "name": "one_row_tables_as_linear",
        "where": "the action head's CategorySpecificLinear tables called on one row (the state "
        "encoder's two), in the graph GPTQ writes for int4 only",
        "why": "torch.bmm of a (1, 1, in) input became a BATCH_MATMUL with a constant weight, "
        "which no int4 rule quantizes; on more rows it became a FULLY_CONNECTED",
        "how": "x @ W of the one embodiment as a 2-D linear on the input's one row",
        "effect": "the same product in another summation order: on a random 132 by 1024 table "
        "and input, 8.6e-6 at most apart",
    },
    {
        "name": "vl_self_attention_key_mask",
        "where": "GR00TN17ActionHead.process_backbone_output",
        "why": "LeRobot calls the VL self-attention without a mask (it never pads); with the "
        "prompt padded to W the pads would be read",
        "how": "the backbone's attention mask handed to every block as a key mask",
        "effect": "the probe: with it, padding to 256 moved the actions by 1.8e-7 at most; "
        "without it by up to 0.073",
    },
    {
        "name": "expand_by_matmul",
        "where": "torch.Tensor.expand and expand_as from lerobot, transformers or diffusers "
        "code inside the head, and diffusers Attention.prepare_attention_mask",
        "why": "an expand becomes BROADCAST_TO, which the GPU delegate does not take",
        "how": "each widened size-1 dimension made by a matmul with ones, in float32",
        "effect": "the same values",
    },
)

NOT_VERIFIED: Final = (
    "convert checks that the graphs are the policy's function on seeded inputs; what they cost "
    "in task terms is measured by `litetune verify --model <folder> --reference <policy> --data "
    "<split.json>`, scored by action"
)
CPU_ONLY: Final = vl.CPU_ONLY
RANDOM_INPUTS: Final = (
    "parity inputs are seeded random observations (images uniform in [0, 1], a standard normal "
    "state, an instruction of seeded words) through the policy's own preprocessor, not "
    "observations from a dataset"
)
PROCESSOR_MODEL: Final = (
    "the preprocessor tokenizes with the processor its config names (GR00T N1.7: "
    "nvidia/Cosmos-Reason2-2B on the Hub, fetched by LeRobot when it builds the step); it is not "
    "copied into this folder"
)


# -- the interface --------------------------------------------------------------------------------

_ROLES: Final[Mapping[str, tuple[str, ...]]] = {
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
    "head": ("features", "key_mask", "state", "noise"),
}
_OUT_ROLES: Final[Mapping[str, tuple[str, ...]]] = {
    "embed": ("inputs_embeds",),
    "vision": ("image_features", "deepstack_0", "deepstack_1", "deepstack_2"),
    "llm": ("features",),
    "head": ("action_pred",),
}


def _positive(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def raw_interface_problem(raw: Any) -> str | None:
    """Why the script's interface is not usable, or None."""
    if not isinstance(raw, dict):
        return "the script's answer has no interface"
    for key in (
        "width",
        "max_state_dim",
        "max_action_dim",
        "action_horizon",
        "chunk_size",
        "num_inference_timesteps",
        "image_token_id",
        "pad_token_id",
    ):
        if not _positive(raw.get(key)) and not (key == "pad_token_id" and raw.get(key) == 0):
            return f"the script's interface has {key} {raw.get(key)!r}"
    cams = raw.get("camera_keys")
    if not (isinstance(cams, list) and cams and all(isinstance(c, str) for c in cams)):
        return "the script's interface lists no camera keys"
    runs = raw.get("image_runs")
    if not (
        isinstance(runs, list)
        and runs
        and all(
            isinstance(r, list)
            and len(r) == 2
            and all(isinstance(x, int) for x in r)
            and 0 <= r[0] < r[1] <= raw["width"]
            for r in runs
        )
    ):
        return f"the script's interface has image_runs {runs!r}"
    if not isinstance(raw.get("embodiment_id"), int) or isinstance(raw.get("embodiment_id"), bool):
        return f"the script's interface has embodiment_id {raw.get('embodiment_id')!r}"
    if not isinstance(raw.get("template"), str):
        return "the script's interface has no prompt template"
    return None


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
        if len(ins) != len(_ROLES[g]) or len(outs) != len(_OUT_ROLES[g]):
            return (
                f"{g} takes {len(ins)} input(s) and returns {len(outs)}; the interface has "
                f"{len(_ROLES[g])} and {len(_OUT_ROLES[g])}"
            )
    return None


def interface_block(raw: Mapping[str, Any], signatures: Mapping[str, Any]) -> dict[str, Any]:
    """convert.json's `interface`: each graph's file, inputs and outputs with their roles, and
    the host glue that joins them."""
    graphs = {}
    for g in GRAPHS:
        graphs[g] = {
            "file": GRAPH_FILES[g],
            "signature": vl.SIGNATURE,
            "inputs": [
                {**e, "role": r} for e, r in zip(signatures[g]["inputs"], _ROLES[g], strict=True)
            ],
            "outputs": [
                {**e, "role": r}
                for e, r in zip(signatures[g]["outputs"], _OUT_ROLES[g], strict=True)
            ],
        }
    width = raw["width"]
    return {
        "policy": POLICY_TYPE,
        "graphs": graphs,
        "order": list(GRAPHS),
        "width": width,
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
            )
        },
        "host": {
            "preprocess": "the policy's preprocessor (policy_preprocessor.json beside the graphs) "
            "on one observation: input_ids, pixel_values, image_grid_thw, state, embodiment_id",
            "input_ids": f"the prompt's ids, right-padded to {width} with pad_token_id; a prompt "
            f"longer than {width} is refused; its image tokens must sit at image_positions",
            "position_ids": "the three M-RoPE rows of the prompt (transformers' Qwen3-VL "
            "get_rope_index, as LeRobot computes them), continued past the prompt by max + 1, "
            "max + 2, ..., float32, shape (3, 1, width)",
            "pixel_values": "the preprocessor's patches of every camera in camera_keys order, "
            "shape (1, patches, channels)",
            "key_mask": "True on the prompt's positions, False on the pads",
            "state": "the preprocessor's state, (1, 1, max_state_dim)",
            "noise": "the flow-matching start, standard normal, (1, action_horizon, "
            "max_action_dim); the same noise gives the same actions",
            "embodiment": "the head serves embodiment_id only; the preprocessor must name it",
            "actions": "action_pred[:, :chunk_size, :action_dim] is the chunk LeRobot's "
            "predict_action_chunk returns, before the postprocessor (policy_postprocessor.json)",
        },
    }


def interface_check(raw: Mapping[str, Any]) -> Check:
    runs = raw["image_runs"]
    return Check.passed(
        INTERFACE_CHECK,
        f"{len(raw['camera_keys'])} camera(s), {sum(b - a for a, b in runs)} image tokens at "
        f"fixed positions {runs}, prompts padded to {raw['width']} tokens, embodiment "
        f"{raw.get('embodiment_tag')!r} (id {raw['embodiment_id']}), actions "
        f"{raw['chunk_size']}x{raw.get('action_dim')} of {raw['action_horizon']}x"
        f"{raw['max_action_dim']}",
    )


# -- verdicts on the script's answer --------------------------------------------------------------


def _number(value: Any) -> TypeGuard[int | float]:
    return isinstance(value, int | float) and not isinstance(value, bool)


_STATS: Final = ("max_abs", "mean_abs", "reference_mean_abs")


def _stats_problem(block: Any) -> str | None:
    if not isinstance(block, dict) or not all(_number(block.get(k)) for k in _STATS):
        return "the parity block does not say what it compared"
    if not isinstance(block.get("finite"), bool):
        return "the parity block does not say whether LiteRT's outputs are finite"
    return None


def graph_parity_verdict(recipe: str, graph: str, got: Any, interface: Mapping[str, Any]) -> Check:
    """One graph of one recipe in LiteRT on the CPU against LeRobot's own module on the same
    inputs. Failed for a graph whose signature is not the interface's or whose outputs are not
    finite; could-not-check when the block does not say what it compared or LeRobot's outputs are
    not finite. Otherwise passed, numbers recorded and no threshold applied."""
    name = PARITY_CHECK.format(recipe=recipe, graph=graph)
    if not isinstance(got, dict):
        return Check.unchecked(name, f"the script's answer has nothing for {graph}")
    wanted = interface["graphs"][graph]
    strip = [{k: e[k] for k in ("name", "dtype", "shape")} for e in wanted["inputs"]]
    strip_out = [{k: e[k] for k in ("name", "dtype", "shape")} for e in wanted["outputs"]]
    if got.get("litert_inputs") != strip or got.get("litert_outputs") != strip_out:
        return Check.failed(
            name,
            f"{graph}'s signature is not the interface's (names, dtypes or shapes differ)",
            observed={
                "graph": [got.get("litert_inputs"), got.get("litert_outputs")],
                "interface": [strip, strip_out],
            },
        )
    parity = got.get("parity")
    problem = _stats_problem(parity)
    if problem:
        return Check.unchecked(name, problem)
    assert isinstance(parity, dict)
    if parity.get("reference_finite") is not True:
        return Check.unchecked(name, f"LeRobot's {graph} outputs are not finite")
    if not parity["finite"] or not all(math.isfinite(parity[k]) for k in ("max_abs", "mean_abs")):
        return Check.failed(name, f"LiteRT's {graph} returned values that are not finite")
    return Check.passed(
        name,
        f"LiteRT CPU against LeRobot's {graph} on {parity.get('probe_inputs')} seeded inputs: "
        f"max |Δ| {parity['max_abs']:.3g}, mean |Δ| {parity['mean_abs']:.3g} (mean |reference| "
        f"{parity['reference_mean_abs']:.3g}); recorded, no threshold",
    )


def e2e_verdict(recipe: str, block: Any) -> Check:
    """The four graphs chained with the host glue against LeRobot's predict_action_chunk."""
    name = E2E_CHECK.format(recipe=recipe)
    problem = _stats_problem(block)
    if problem:
        return Check.unchecked(name, problem)
    assert isinstance(block, dict)
    if block.get("reference_finite") is not True:
        return Check.unchecked(name, "LeRobot's actions are not finite")
    if not block["finite"] or not all(math.isfinite(block[k]) for k in ("max_abs", "mean_abs")):
        return Check.failed(name, "the chained graphs returned actions that are not finite")
    return Check.passed(
        name,
        f"embed, vision, llm and head chained in LiteRT on the CPU against LeRobot's "
        f"predict_action_chunk, same noise, {block.get('probe_inputs')} seeded observations: "
        f"max |Δ| {block['max_abs']:.3g}, mean |Δ| {block['mean_abs']:.3g} over the normalized "
        f"chunk (mean |action| {block['reference_mean_abs']:.3g}); recorded, no threshold",
    )


# The embedding table is a lookup (GATHER), not a fully connected op: a recipe quantizes it only
# when one of its rules covers that op. `embed_expected` is what the written embed graph must
# hold: the recipe's own type when its rules name the table's op, else float32 (and no narrow
# constant), as no quantization.
_EMBEDDING_OPS: Final = ("EMBEDDING_LOOKUP", "GATHER")


def _embed_rule(rules: Any, ops: Sequence[str]) -> Mapping[str, Any] | str | None:
    """The rule of a recipe's definition that quantizes the embed graph's lookup: the last one
    naming its op (a later rule overrides an earlier one), "toolchain" for a recipe defined by
    the quantizer itself (whose rules litetune does not read), or None when no rule names it."""
    if not isinstance(rules, list):
        return None
    found: Mapping[str, Any] | str | None = None
    for rule in rules:
        if not isinstance(rule, dict):
            continue
        if rule.get("toolchain_recipe"):
            found = "toolchain"
        elif rule.get("operation") in ops or rule.get("operation") == "*":
            found = rule
    return found


def _written_as(rule: Mapping[str, Any]) -> str | None:
    """The constant type a rule writes its weights in: FLOAT16, INT8, INT4."""
    config = rule.get("op_config")
    weight = config.get("weight_tensor_config") if isinstance(config, dict) else None
    if not isinstance(weight, dict):
        return None
    bits, dtype = weight.get("num_bits"), weight.get("dtype")
    if dtype == "FLOAT" and bits == 16:
        return "FLOAT16"
    if dtype == "INT" and bits in (4, 8):
        return f"INT{bits}"
    return None


def vanishing_problems(recipe: str, audit: Any) -> tuple[list[str], Any] | None:
    """The weights the script marked as having a block whose int4 scale would be 0 in float16
    (`weight_audit`'s ninth field, `vanishing_weights`), checked here, and the audit with the rest
    of the weights as `vla_litert.weight_problems` reads them (eight fields). For the VLA int4 a
    marked fully connected weight must be int4 channelwise (`GROOT_INT4_SELECT`); for every other
    recipe a marked weight is what the recipe's own rules make it, and stays in the rest. None
    when the audit's weights are not rows of nine fields."""
    if not isinstance(audit, dict):
        return [], audit
    weights = audit.get("weights")
    if not isinstance(weights, list) or not all(
        isinstance(row, list) and len(row) == 9 for row in weights
    ):
        return None
    int4 = vl.resolve(recipe) == vl.VLA_INT4
    problems, rest = [], []
    for op, dtype, quantized, blockwise, *flags, marked, count in weights:
        if marked and int4 and op == "FULLY_CONNECTED":
            if (dtype, bool(quantized), bool(blockwise)) != ("INT4", True, False):
                problems.append(
                    f"{count} {op} weight(s) with a block whose int4 scale is 0 in float16 are "
                    f"{dtype}{' quantized' if quantized else ''}"
                    f"{' blockwise' if blockwise else ''}, not INT4 quantized channelwise"
                )
            continue
        rest.append([op, dtype, quantized, blockwise, *flags, count])
    return problems, {**audit, "weights": rest}


def graph_audit_verdict(recipe: str, graph: str, audit: Any, embed_ops: Sequence[str]) -> Check:
    """`vla_litert.audit_verdict` for one graph, named for it, after `vanishing_problems`. The
    embed graph holds one lookup, which a recipe quantizes by the rule naming its op
    (`embed_ops`, read off the float graph): with no such rule it is left float32, which is then
    what the file must hold; with one, the file must hold constants of the type that rule writes
    (int4's lookup rule writes int8)."""
    name = AUDIT_CHECK.format(recipe=recipe, graph=graph)
    split = vanishing_problems(recipe, audit)
    if split is None:
        return Check.unchecked(
            name, "the dtype audit does not say which weights have a vanishing int4 block"
        )
    problems, rest = split
    if problems:
        return Check.failed(
            name,
            f"requested {recipe} ({vl.resolve(recipe)}): " + "; ".join(problems),
            observed=dict(audit),
        )
    audit = rest
    check = vl.audit_verdict(recipe, audit)
    if graph == "embed" and vl.resolve(recipe) != recipes.NO_QUANTIZATION:
        rule = _embed_rule(vl.definition_of(recipe), embed_ops)
        if rule is None:
            check = vl.audit_verdict(recipes.NO_QUANTIZATION, audit)
            if check.outcome is Outcome.PASSED:
                return Check.passed(
                    name,
                    f"no rule of {vl.resolve(recipe)} names the table's op "
                    f"({', '.join(embed_ops) or 'none'}): left float32, as written; "
                    + check.detail,
                )
        elif isinstance(rule, Mapping):
            wanted = _written_as(rule)
            constants = audit.get("constants_by_dtype") if isinstance(audit, dict) else None
            quantized = (
                audit.get("quantized_constants_by_dtype") if isinstance(audit, dict) else None
            )
            if wanted is None or not isinstance(constants, dict) or not isinstance(quantized, dict):
                return Check.unchecked(name, "the dtype audit does not say what the table holds")
            have = constants.get(wanted, 0)
            if wanted != "FLOAT16":
                have = min(have, quantized.get(wanted, 0))
            if not isinstance(have, int) or have < 1:
                return Check.failed(
                    name,
                    f"requested {recipe}, whose rule for the table's op writes {wanted}, and the "
                    f"embed graph holds no {wanted} constant (constants: {constants})",
                    observed=dict(audit),
                )
            # Every table, weight by weight: what the rule writes, quantized unless float16.
            tables = [
                row
                for row in audit.get("weights") or []
                if isinstance(row, list) and row and row[0] in _EMBEDDING_OPS
            ]
            if not tables:
                return Check.unchecked(name, "the dtype audit lists no embedding table weight")
            want = (wanted, wanted != "FLOAT16", False)
            odd = [row for row in tables if (row[1], bool(row[2]), bool(row[3])) != want]
            if odd:
                return Check.failed(
                    name,
                    f"requested {recipe}, whose rule for the table's op writes {wanted}; "
                    + "; ".join(
                        f"{row[-1]} {row[0]} table(s) are {row[1]}"
                        f"{' quantized' if row[2] else ''}{' blockwise' if row[3] else ''}"
                        for row in odd
                    ),
                    observed=dict(audit),
                )
            return Check.passed(
                name,
                f"{sum(row[-1] for row in tables)} table(s) written as {wanted}, as the recipe's "
                "rule asks",
            )
    return Check(name=name, outcome=check.outcome, detail=check.detail, observed=check.observed)


def _phase_check(name: str, answer: Mapping[str, Any], what: str) -> Check:
    phase = answer.get("phase")
    reason = vl._reason(answer.get("reason"))
    if phase in MODEL_PHASES:
        return Check.failed(name, f"{what} stopped at {phase}: {reason}")
    return Check.unchecked(name, f"{what} stopped at {phase!r}, not at the policy: {reason}")


# -- the request and the result -------------------------------------------------------------------


def stage_env(request: vl.VlaLitertExportRequest) -> envs.StageEnv:
    return request.env if request.env is not None else envs.VLA_GROOT


@dataclass
class GrootLitertExport:
    """One recipe: its checks, and the folder when it was published."""

    recipe: str
    checks: CheckSet
    folder: Path | None = None
    files: FolderDigest | None = None
    graphs: Mapping[str, Any] | None = None
    e2e: Mapping[str, Any] | None = None
    limitations: list[str] = field(default_factory=list)
    # How the int4 recipe's weights were made (`vl.int4_record`); None for any other recipe.
    int4: dict[str, Any] | None = None

    @property
    def recipe_name(self) -> str:
        return vl.resolve(self.recipe)

    @property
    def published(self) -> bool:
        return self.folder is not None

    def as_dict(self) -> dict[str, Any]:
        return {
            "recipe": self.recipe,
            "recipe_name": self.recipe_name,
            "outcome": self.checks.outcome.value,
            "published": self.published,
            "folder": str(self.folder) if self.folder is not None else None,
            "shipped_bytes": self.files.total_bytes if self.files is not None else None,
            "files": self.files.as_dict() if self.files is not None else None,
            "graphs": dict(self.graphs) if self.graphs is not None else None,
            "e2e": dict(self.e2e) if self.e2e is not None else None,
            "int4_weights": self.int4,
            "checks": self.checks.as_dict(),
            "limitations": list(self.limitations),
            "verified": False,
        }


@dataclass
class GrootLitertExportResult:
    request: vl.VlaLitertExportRequest
    checks: CheckSet = field(default_factory=lambda: CheckSet(name="convert:litertlm:vla:groot"))
    interface: dict[str, Any] | None = None
    versions: dict[str, Any] | None = None
    source: dict[str, Any] | None = None
    patches: dict[str, Any] | None = None
    probes: list[Any] | None = None
    threads: devices.CpuThreads | None = None
    exports: list[GrootLitertExport] = field(default_factory=list)
    not_attempted: tuple[str, ...] = ()
    limitations: list[str] = field(default_factory=list)
    seconds: dict[str, Any] = field(default_factory=dict)
    float_bytes: dict[str, Any] | None = None
    policy: str = POLICY_TYPE
    # The split GPTQ calibrates the int4 recipe on, or why there is none (`vl.calibration_for`).
    calibration: vl.Calibration | None = None

    @property
    def outcome(self) -> Outcome:
        every = CheckSet(name="all", checks=list(self.checks.checks))
        for export in self.exports:
            every.checks.extend(export.checks.checks)
        return every.outcome

    def as_dict(self) -> dict[str, Any]:
        env = stage_env(self.request)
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
            "calibration": self.calibration.as_dict() if self.calibration is not None else None,
            "exports": [e.as_dict() for e in self.exports],
            "not_attempted": list(self.not_attempted),
            "request": {
                **self.request.as_dict(),
                "environment": {"name": env.name, "identity": env.identity},
            },
            "checks": self.checks.as_dict(),
            "limitations": list(self.limitations),
            "seconds": dict(self.seconds),
        }


class _RecipeStopped(Exception):
    """One recipe stopped; its check is already recorded."""


def _add(checks: CheckSet, events: EventStream, check: Check) -> Check:
    checks.add(check)
    events.check(check)
    return check


def _stop(checks: CheckSet, events: EventStream, check: Check) -> NoReturn:
    _add(checks, events, check)
    raise _RecipeStopped(check.name)


def _stopped(
    result: GrootLitertExportResult, events: EventStream, check: Check
) -> GrootLitertExportResult:
    _add(result.checks, events, check)
    result.not_attempted = tuple(result.request.recipes)
    events.stage_finished(result.outcome.value, attempted=0)
    return result


@dataclass(frozen=True)
class _Staging:
    root: Path

    def out(self, recipe: str) -> Path:
        return self.root / recipe

    @property
    def float_dir(self) -> Path:
        return self.root / FLOAT_DIR

    @property
    def gptq_float_dir(self) -> Path:
        return self.root / vl.GPTQ_FLOAT_DIR

    @property
    def script(self) -> Path:
        return self.root / SCRIPT_NAME

    @property
    def spec(self) -> Path:
        return self.root / "spec.json"

    @property
    def answer(self) -> Path:
        return self.root / "answer.json"


# GR00T's int4 adds to the VLA int4's unaligned selection the weights with a block whose int4
# scale would be 0 in float16 (the script's `vanishing_weights`): one weight of the LIBERO
# checkpoint's vision tower had 32 such blocks, and XNNPACK refused the file ("unsupported scale
# value (0.000000) ... for INT4 tensor", ai-edge-litert 2.3.0, 2026-12-11). They are written int4
# channelwise, as the unaligned ones are, and left out of the single-block int4 rule: one scale a
# row is stored as float32, so no row's scale is 0 (a one-op model with near-zero rows and a
# near-zero block compiled and ran on XNNPACK and the Metal GPU, ai-edge-litert 2.4.1,
# 2026-12-30).
GROOT_INT4_SELECT: Final = "unaligned_or_vanishing"


def generated(recipe: str) -> list[dict[str, Any]] | None:
    """The rules the script generates for `recipe` from each float graph (`vla_litert.GENERATED`),
    in order, with GR00T's int4 selection in place of the unaligned one; None for a recipe
    without any."""
    resolved = vl.resolve(recipe)
    if resolved not in vl.GENERATED:
        return None
    return [
        {
            "select": (
                GROOT_INT4_SELECT if resolved == vl.VLA_INT4 and select == "unaligned" else select
            ),
            "block": vl.INT4_BLOCK,
            "rule": dict(rule),
        }
        for select, rule in vl.GENERATED[resolved]
    ]


def script_spec(
    request: vl.VlaLitertExportRequest,
    source: PolicySource,
    staging: _Staging,
    threads: int,
    calibration: vl.Calibration | None = None,
) -> dict[str, Any]:
    """What the script is told: the policy, each recipe's rules and folder, the parity draw.
    With a split to calibrate on, the int4 recipe also names the readback rules its GPTQ graphs
    are quantized with, and the script writes those graphs into `gptq_float_dir`; without one
    int4 is the rules alone, rounded to nearest."""
    cal = (
        vl.calibration_spec(calibration, source.policy_dir, request.timeout_s)
        if calibration is not None
        else None
    )
    # The LLM's readback rules without its output-projection rule (`vl.readback_rules`), as the
    # report records them.
    readback = vl.readback_rules(staging.root)
    return {
        "policy": str(source.policy_dir.absolute()),
        "float_dir": str(staging.float_dir),
        "gptq_float_dir": str(staging.gptq_float_dir),
        "calibration": cal,
        "recipes": [
            {
                "name": recipe,
                "resolved": vl.resolve(recipe),
                "quantizer": vl.quantizer_argument(recipe),
                "generated": generated(recipe),
                "out_dir": str(staging.out(recipe)),
                # The block the audit reads each weight's alignment against (`weight_audit`).
                "weight_block": vl.INT4_BLOCK,
                "gptq": (
                    {"readback": str(readback), "off_grid_rule": vl.off_grid_rule()}
                    if vl.gptq_applies(recipe) and cal is not None and readback is not None
                    else None
                ),
            }
            for recipe in request.recipes
        ],
        "probe_inputs": PARITY_INPUTS,
        "seed": PARITY_SEED,
        "threads": threads,
        # GPTQ and its calibration on request.threads, which convert leaves unset: every core
        # (`with_gptq_threads`);
        # `threads` is the LiteRT parity runs', one on an SME2 host
        # (`devices.runtime_cpu_threads`).
        "gptq_threads": request.threads or os.cpu_count() or 1,
        "width": WIDTH,
        "answer": str(staging.answer),
    }


# -- the run --------------------------------------------------------------------------------------


def run_groot_litert_export(
    request: vl.VlaLitertExportRequest, events: EventStream | None = None
) -> GrootLitertExportResult:
    """Export, check and publish every requested recipe of a GR00T N1.7 policy. Raises nothing
    about the policy: every refusal and failure is a check in the result, and a recipe is
    published only when its own checks passed."""
    envs.forget_reported_drops()
    events = events or EventStream(echo_json=False)
    events.stage_started(
        "convert-litertlm-vla-groot", model=request.model, recipes=list(request.recipes)
    )
    result = GrootLitertExportResult(request=request)
    env = stage_env(request)
    if not env.ready:
        refusal = env.refusal()
        if refusal:
            return _stopped(result, events, Check.unchecked(REQUEST_CHECK, refusal))
    model = Path(request.model)
    source, refused = resolve_policy(model, COMMAND, RESERVED)
    if refused or source is None:
        return _stopped(result, events, Check.unchecked(REQUEST_CHECK, refused or "not GR00T"))
    if any(vl.gptq_applies(r) for r in request.recipes):
        try:
            vla_int4_tune.tuning_spec(request.timeout_s)
        except devices.DeviceSettingError as exc:
            return _stopped(result, events, Check.unchecked(REQUEST_CHECK, str(exc)))
        try:
            result.calibration = vl.calibration_for(request)
        except VlaError as exc:
            return _stopped(
                result,
                events,
                Check.unchecked(REQUEST_CHECK, f"{vl.FROM_FLAG} is not a VLA split: {exc}"),
            )
    elif request.calibration_data is not None:
        return _stopped(
            result,
            events,
            Check.unchecked(
                REQUEST_CHECK,
                f"{vl.FROM_FLAG} is read by the int4 recipe, whose weights GPTQ computes; none "
                f"of {', '.join(request.recipes)} is int4",
            ),
        )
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
            + ", ".join(
                r if vl.resolve(r) == r else f"{r} ({vl.resolve(r)})" for r in request.recipes
            ),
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
        for recipe in request.recipes:
            vl.definition_of(recipe)
    except recipes.RecipeDefinitionError as exc:
        return _stopped(result, events, Check.unchecked(REQUEST_CHECK, str(exc)))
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
        int4_stop = vl.int4_refusal(result.calibration, flag=True)
        if int4_stop is not None:
            # int4 alone is dropped: the run's other recipes are converted as usual.
            kept = vl.without_int4(request.recipes, int4_stop)
            if not kept:
                return _stopped(result, events, int4_stop)
            dropped = tuple(r for r in request.recipes if r not in kept)
            request = dataclasses.replace(request, recipes=kept)
    result.threads = devices.runtime_cpu_threads(request.threads or os.cpu_count() or 1)
    said = result.threads.limitation("the parity runs")
    if said:
        result.limitations.append(said.replace("LiteRT-LM", "LiteRT"))
    try:
        request.output_dir.mkdir(parents=True, exist_ok=True)
        staging = _Staging(request.output_dir / f".vla-litert.partial-{os.getpid()}")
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
                export = GrootLitertExport(
                    recipe=recipe, checks=CheckSet(name=f"convert:litertlm:vla:groot:{recipe}")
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
        export = GrootLitertExport(
            recipe=recipe, checks=CheckSet(name=f"convert:litertlm:vla:groot:{recipe}")
        )
        assert int4_stop is not None
        _add(export.checks, events, int4_stop)
        result.exports.append(export)
    events.stage_finished(result.outcome.value, attempted=len(result.exports))
    return result


def _run_script(
    request: vl.VlaLitertExportRequest,
    result: GrootLitertExportResult,
    source: PolicySource,
    staging: _Staging,
    events: EventStream,
) -> dict[str, Any] | None:
    assert result.threads is not None
    env = stage_env(request)
    staging.script.write_text(GROOT_EXPORT_SCRIPT, encoding="utf-8")
    # The GPTQ arithmetic, imported by the script from beside it (`int4_gptq.CORE_FILE`).
    shutil.copyfile(int4_gptq.CORE_FILE, staging.root / int4_gptq.CORE_FILE.name)
    spec = script_spec(request, source, staging, result.threads.used or 1, result.calibration)
    staging.spec.write_text(json.dumps(spec), encoding="utf-8")
    events.note(
        f"exporting {', '.join(request.recipes)} to LiteRT (four graphs) in {env.name}",
        recipes=list(request.recipes),
    )
    started = time.monotonic()
    said = "no stderr"

    def unchecked(detail: str) -> None:
        _add(result.checks, events, Check.unchecked(EXPORT_CHECK, detail))

    def ended(detail: str) -> dict[str, Any] | None:
        # A script that ended during a recipe, GPTQ or int4's build leaves the answer it wrote after
        # its last recipe: the recipes answered are kept, the others not built, int4 GPTQ
        # unfinished. One that ended after its final answer was in place leaves that answer
        # (`vl.answer_before_gptq`). Either is checked as usual.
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
            "applied": [dict(p) for p in PATCHES],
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
    _add(
        result.checks,
        events,
        Check.passed(
            EXPORT_CHECK,
            f"litert_torch.convert of {', '.join(GRAPHS)} with {len(PATCHES)} rewrites"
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
    request: vl.VlaLitertExportRequest,
    result: GrootLitertExportResult,
    source: PolicySource,
    export: GrootLitertExport,
    answer: Mapping[str, Any],
    staging: _Staging,
    events: EventStream,
) -> None:
    recipe = export.recipe
    try:
        unbuilt = (
            vl.unbuilt_int4(recipe, answer, result.calibration) if vl.gptq_applies(recipe) else None
        )
        if unbuilt is not None:
            # No file for an int4 GPTQ did not finish: its reason is the recipe's check.
            export.int4 = unbuilt
            _stop(
                export.checks,
                events,
                vl.int4_verdict(recipe, unbuilt, ", ".join(GRAPH_FILES.values())),
            )
        out, got = _built(export, answer, staging, events)
        graphs = got.get("graphs")
        if not isinstance(graphs, dict):
            _stop(
                export.checks,
                events,
                Check.unchecked(BUILD_CHECK.format(recipe=recipe), "no per-graph answer"),
            )
        export.graphs = graphs
        export.e2e = got.get("e2e") if isinstance(got.get("e2e"), dict) else None
        if vl.gptq_applies(recipe):
            export.int4 = vl.int4_record(got, result.calibration)
            held = vl.int4_verdict(recipe, export.int4, ", ".join(GRAPH_FILES.values()))
            if held.outcome is not Outcome.PASSED:
                _stop(export.checks, events, held)
            _add(export.checks, events, held)
            if export.int4.get("method") != int4_gptq.GPTQ:
                export.limitations.append(
                    "int4 weights were rounded to nearest, not computed by GPTQ: "
                    f"{export.int4.get('reason')}"
                )
        assert result.interface is not None
        listed = answer.get("embed_ops")
        embed_ops: list[str] = [str(op) for op in listed] if isinstance(listed, list) else []
        verdicts = []
        for g in GRAPHS:
            entry = graphs.get(g)
            block: dict[str, Any] = entry if isinstance(entry, dict) else {}
            verdicts.append(graph_audit_verdict(recipe, g, block.get("dtype_audit"), embed_ops))
            verdicts.append(graph_parity_verdict(recipe, g, block, result.interface))
        verdicts.append(e2e_verdict(recipe, export.e2e))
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
    export: GrootLitertExport, answer: Mapping[str, Any], staging: _Staging, events: EventStream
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
    missing = [f for f in GRAPH_FILES.values() if not (out / f).is_file()]
    if missing:
        _stop(
            export.checks,
            events,
            Check.failed(name, f"the script reported {export.recipe} and wrote no {missing}"),
        )
    resolved = export.recipe_name
    how = (
        "litert_torch.convert, no quantization"
        if resolved == recipes.NO_QUANTIZATION
        else f"litert-quantizer {resolved} ({vl.source_of(export.recipe)} recipe) of each "
        "float graph"
    )
    given = got.get("graphs")
    graphs: dict[str, Any] = given if isinstance(given, dict) else {}
    chosen = [
        f"{g} {one.get('weights')} {one.get('select')}"
        for g, block in graphs.items()
        if isinstance(block, dict) and isinstance(block.get("generated"), list)
        for one in block["generated"]
        if isinstance(one, dict) and _positive(one.get("weights"))
    ]
    if chosen:
        how += f"; weights chosen by the generated rules: {', '.join(chosen)}"
    # How the VLA int4's weights were made is `vl.int4_verdict`'s check; another block-32 int4
    # asked for by name is rounded to nearest, and its pass says so.
    caveat = vl.named_int4_caveat(resolved)
    _add(export.checks, events, dataclasses.replace(Check.passed(name, how), caveat=caveat))
    return out, got


def folder_report(
    request: vl.VlaLitertExportRequest,
    result: GrootLitertExportResult,
    export: GrootLitertExport,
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
        limitations.append(vl.PATH_LEFT_OUT)
    checks = [*result.checks.checks, *export.checks.checks]
    so_far = CheckSet(name="so far", checks=list(checks))
    given = got.get("graphs")
    graphs: dict[str, Any] = given if isinstance(given, dict) else {}
    seconds = dict(result.seconds)
    if _number(got.get("seconds")):
        seconds["recipe"] = float(got["seconds"])
    env = stage_env(request)
    by_gptq = export.int4 is not None and export.int4.get("method") == int4_gptq.GPTQ
    said = (export.int4 or {}).get("off_grid")
    off_grid: dict[str, Any] = said if by_gptq and isinstance(said, dict) else {}
    return {
        "schema": SCHEMA,
        "direction": DIRECTION,
        "format": FORMAT,
        "kind": FORMAT,
        "policy": POLICY_TYPE,
        "recipe": export.recipe,
        "recipe_name": export.recipe_name,
        "recipe_source": vl.source_of(export.recipe),
        "recipe_rules": {
            g: vl.recipe_rules(
                export.recipe,
                (graphs.get(g) or {}).get("generated"),
                readback=by_gptq and g in off_grid,
                off_grid=off_grid.get(g),
            )
            for g in GRAPHS
        },
        "verified": False,
        "outcome": so_far.outcome.value,
        "checks": [
            {
                k: vl.PATH_LEFT_OUT if k in ("detail", "caveat") and local(v) else v
                for k, v in c.as_dict().items()
            }
            for c in checks
        ],
        "checks_note": vl.PUBLISH_WHERE,
        "interface": result.interface,
        "source": result.source,
        "exporter": {
            "litert_torch_convert": {"enable_x64": False, "signature": vl.SIGNATURE},
            "quantizer": (
                None
                if export.recipe_name == recipes.NO_QUANTIZATION
                else {"package": "litert-quantizer", "recipe": export.recipe_name}
            ),
        },
        "patches": result.patches,
        "parity": {
            "graphs": {g: (graphs.get(g) or {}).get("parity") for g in GRAPHS},
            "e2e": got.get("e2e"),
            "probes": result.probes,
            "seed": PARITY_SEED,
            "threads": got.get("threads"),
            "runtime": "ai-edge-litert CompiledModel, HardwareAccelerator.CPU",
            "reference": "LeRobot's own modules and predict_action_chunk, torch CPU float32, "
            "bfloat16 autocast off",
        },
        "dtype_audit": {g: (graphs.get(g) or {}).get("dtype_audit") for g in GRAPHS},
        "generated_rule": {g: (graphs.get(g) or {}).get("generated") for g in GRAPHS},
        "int4_weights": vl._no_local(export.int4, needles) if export.int4 is not None else None,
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


def _publish(
    request: vl.VlaLitertExportRequest,
    export: GrootLitertExport,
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
    events.artifact(str(target), name=f"litert vla groot {export.recipe}", verified=False)


def summarise(result: GrootLitertExportResult) -> list[str]:
    lines = [
        f"outcome: {result.outcome.value}",
        f"  {result.request.model} (GR00T N1.7): LiteRT embed, vision, llm and head, "
        f"{', '.join(result.request.recipes)}",
    ]
    if result.interface is not None:
        lines.append(
            f"  interface: {len(result.interface['camera_keys'])} camera(s), prompt "
            f"{result.interface['width']} tokens, actions {result.interface['chunk_size']}x"
            f"{result.interface['action_dim']}"
        )
    for check in result.checks.checks:
        if check.outcome is not Outcome.PASSED:
            lines.append(f"  {check.outcome.value}: {check.name} — {check.detail}")
    for export in result.exports:
        label = export.recipe
        if export.recipe_name != export.recipe:
            label += f" ({export.recipe_name})"
        if export.files is not None:
            lines.append(f"  {label}: {export.files.total_bytes:,} bytes — {export.folder}")
        e2e = export.e2e
        if isinstance(e2e, dict) and _number(e2e.get("max_abs")):
            lines.append(
                f"  {label}: end to end max |Δ| {e2e['max_abs']:.3g}, mean |Δ| "
                f"{e2e.get('mean_abs', float('nan')):.3g} against LeRobot fp32"
            )
        for check in export.checks.checks:
            if check.outcome is not Outcome.PASSED:
                lines.append(f"  {check.outcome.value}: {check.name} — {check.detail}")
            elif check.caveat:
                lines.append(f"  ! {label}: {check.caveat}")
    for text in result.limitations:
        lines.append(f"  note: {text}")
    if any(e.published for e in result.exports):
        lines.append(f"  note: {NOT_VERIFIED}")
    return lines


# -- verify ---------------------------------------------------------------------------------------


def groot_graphs(model: Path, interface: Mapping[str, Any], backend: str) -> dict[str, Any] | str:
    """What the verify scripts need to serve a GR00T folder (`GROOT_CANDIDATE_SOURCE`), read off
    its convert.json interface, or why it cannot be. `threads` is set by the offline run."""
    graphs = interface.get("graphs")
    if not isinstance(graphs, dict) or set(graphs) != set(GRAPHS):
        return f"its {CONVERT_RECORD_NAME} interface does not name the graphs {', '.join(GRAPHS)}"
    paths: dict[str, str] = {}
    signatures: dict[str, Any] = {}
    for g in GRAPHS:
        entry = graphs[g]
        file = entry.get("file") if isinstance(entry, dict) else None
        ins = entry.get("inputs") if isinstance(entry, dict) else None
        outs = entry.get("outputs") if isinstance(entry, dict) else None
        if file != GRAPH_FILES[g] or not isinstance(ins, list) or not isinstance(outs, list):
            return f"its {CONVERT_RECORD_NAME} interface entry for {g} is not {GRAPH_FILES[g]}"
        if [e.get("role") if isinstance(e, dict) else None for e in ins] != list(_ROLES[g]):
            return f"its {CONVERT_RECORD_NAME} interface gives {g} inputs other than {_ROLES[g]}"
        paths[g] = str(model / file)
        signatures[g] = {
            "inputs": [{"name": e.get("name")} for e in ins],
            "outputs": [{"name": e.get("name")} for e in outs if isinstance(e, dict)],
        }
    problem = raw_interface_problem(dict(interface))
    if problem:
        return f"its {CONVERT_RECORD_NAME} interface: {problem.replace('the script', 'it')}"
    positions = interface.get("image_positions")
    if not (isinstance(positions, list) and all(isinstance(p, int) for p in positions)):
        return f"its {CONVERT_RECORD_NAME} interface has no image_positions"
    return {
        "runtime": "litert",
        "paths": paths,
        "accelerator": backend,
        "threads": None,
        "interface": {
            "graphs": signatures,
            **{
                k: interface[k]
                for k in (
                    "width",
                    "pad_token_id",
                    "image_token_id",
                    "image_positions",
                    "embodiment_id",
                )
            },
        },
    }


def groot_processor_model(policy: Path) -> str | None:
    """The processor model a GR00T policy's preprocessor names: the `model_name` of its
    `groot_n1_7_vlm_encode_v1` step in policy_preprocessor.json; None when it names none."""
    config = _json_object(policy / "policy_preprocessor.json")
    steps = config.get("steps") if config is not None else None
    for step in steps if isinstance(steps, list) else []:
        if isinstance(step, dict) and step.get("registry_name") == "groot_n1_7_vlm_encode_v1":
            name = _mapping_of(step.get("config")).get("model_name")
            return name if isinstance(name, str) and name else None
    return None


def _mapping_of(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


__all__ = [
    "DEFAULT_TIMEOUT_S",
    "GRAPHS",
    "PATCHES",
    "SCHEMA",
    "WIDTH",
    "GrootLitertExportResult",
    "config_refusal",
    "e2e_verdict",
    "graph_audit_verdict",
    "graph_parity_verdict",
    "interface_block",
    "groot_graphs",
    "is_groot_policy",
    "run_groot_litert_export",
    "summarise",
]


# Runs inside envs.VLA_GROOT. Spec: `script_spec`. Writes the answer:
#   {"ok": true, "versions", "interface", "signatures": {graph: {inputs, outputs}}, "embed_ops",
#    "probes", "patches": {"counts", "effect"}, "export_seconds", "float_bytes",
#    "recipes": {name: {"ok": true, "graphs": {graph: {"parity", "dtype_audit", "generated",
#                       "quantize_seconds", "litert_inputs", "litert_outputs"}}, "e2e", "seconds"}
#                     | {"ok": false, "phase", "reason"}}}
#   or {"ok": false, "phase", "reason", "versions"}; exits 0 once written.
_GROOT_SCRIPT_HEAD: Final = r'''
"""Export a GR00T N1.7 policy to LiteRT as four graphs, quantize each per recipe, compare them."""
import collections
import mmap
'''

_GROOT_SCRIPT_BODY: Final = r'''
# -- GR00T N1.7 ----------------------------------------------------------------------------------
import gc
import importlib.metadata
import json
import math
import os
import sys
import time
import traceback

VERSIONED = ("lerobot", "torch", "transformers", "diffusers", "litert-torch", "litert-converter",
             "ai-edge-litert", "litert-quantizer", "jax", "jaxlib", "numpy")
SIGNATURE = "serving_default"
GRAPHS = ("embed", "vision", "llm", "head")
# The words seeded instructions are drawn from: the parity inputs are random, and an instruction
# is text the policy's own preprocessor tokenizes, so the template, the image token positions and
# the right padding are the ones a real instruction gets.
WORDS = ("pick", "up", "the", "black", "bowl", "place", "it", "on", "plate", "next", "to",
         "cookie", "box", "open", "top", "drawer", "and", "put", "inside", "of", "cabinet",
         "turn", "stove", "red", "mug", "left", "right", "between", "table", "center")
class Stopped(Exception):
    def __init__(self, phase, exc):
        super().__init__(f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-1500:]}")
        self.phase = phase


def phase(name, fn):
    try:
        return fn()
    except Stopped:
        raise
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


# -- loading -------------------------------------------------------------------------------------


def load(path):
    return groot_load(path)


def processors(policy, path):
    from lerobot.policies import make_pre_post_processors

    cpu = {"device_processor": {"device": "cpu"}}
    return make_pre_post_processors(policy_cfg=policy.config, pretrained_path=path,
                                    preprocessor_overrides=cpu, postprocessor_overrides=cpu)


def camera_shape(feature):
    """(channels, height, width) of a VISUAL feature, whichever order config.json lists it in
    (a GR00T checkpoint lists (height, width, channels))."""
    shape = [int(x) for x in feature.shape]
    if len(shape) == 3 and shape[-1] in (1, 3) and shape[0] not in (1, 3):
        return [shape[2], shape[0], shape[1]]
    return shape


def draw(torch, policy, generator):
    """One seeded observation as LeRobot hands it to the preprocessor: every camera a float image
    in [0, 1], the state standard normal in the robot's units, an instruction of seeded words."""
    cfg = policy.config
    batch = {}
    for key, feature in cfg.image_features.items():
        c, h, w = camera_shape(feature)
        batch[key] = torch.rand(1, c, h, w, generator=generator)
    state = cfg.robot_state_feature
    batch["observation.state"] = torch.randn(1, int(state.shape[0]), generator=generator)
    count = int(torch.randint(3, 16, (1,), generator=generator))
    picks = torch.randint(0, len(WORDS), (count,), generator=generator).tolist()
    batch["task"] = [" ".join(WORDS[i] for i in picks)]
    return batch


# -- the LeRobot reference and what each graph takes -------------------------------------------


def runs_of(positions):
    """[(start, stop), ...] of consecutive positions."""
    runs, start = [], None
    for a, b in zip(positions, positions[1:] + [None]):
        start = a if start is None else start
        if b != a + 1:
            runs.append((start, a + 1))
            start = None
    return runs


def record(torch, policy, pre, probes, noises):
    """predict_action_chunk of the unmodified policy on every probe, and what it computed on the
    way: the vision tower's outputs, the language model's inputs, the backbone's features and the
    action head's prediction, each captured by a hook on LeRobot's own modules."""
    model = policy._groot_model
    backbone, head = model.backbone, model.action_head
    captured = {}
    hooks = []
    original_pos = type(backbone)._ensure_legacy_qwen3_position_ids

    def keep_positions(self, model_input):
        original_pos(self, model_input)
        captured["position_ids"] = model_input["position_ids"].clone()

    def keep_vision(module, args, out):
        captured["vision"] = [out.pooler_output.clone(),
                              *[d.clone() for d in out.deepstack_features]]

    def keep_lm(module, args, kwargs):
        captured["inputs_embeds"] = kwargs["inputs_embeds"].clone()

    original_bb = type(backbone).forward

    def keep_backbone(self, vl_input):
        out = original_bb(self, vl_input)
        captured["features"] = out["backbone_features"].clone()
        return out

    original_ga = type(head).get_action

    def keep_action(self, backbone_output, action_input, options=None, *, noise=None):
        captured["state"] = action_input["state"].clone()
        captured["embodiment_id"] = action_input["embodiment_id"].clone()
        out = original_ga(self, backbone_output, action_input, options, noise=noise)
        captured["action_pred"] = out["action_pred"].clone()
        return out

    type(backbone)._ensure_legacy_qwen3_position_ids = keep_positions
    type(backbone).forward = keep_backbone
    type(head).get_action = keep_action
    hooks.append(backbone.visual.register_forward_hook(keep_vision))
    hooks.append(backbone.language_model.register_forward_pre_hook(keep_lm, with_kwargs=True))
    records = []
    try:
        for batch, noise in zip(probes, noises):
            captured.clear()
            processed = pre(dict(batch))
            policy.reset()
            with torch.no_grad():
                chunk = policy.predict_action_chunk(processed, noise=noise.clone())
            records.append({
                "input_ids": processed["input_ids"].clone(),
                "attention_mask": processed["attention_mask"].clone(),
                "pixel_values": processed["pixel_values"].clone().float(),
                "image_grid_thw": processed["image_grid_thw"].clone(),
                "position_ids": captured["position_ids"], "vision": captured["vision"],
                "inputs_embeds": captured["inputs_embeds"], "features": captured["features"],
                "state": captured["state"].float(), "embodiment_id": captured["embodiment_id"],
                "action_pred": captured["action_pred"], "chunk": chunk.clone(),
                "noise": noise.clone(),
            })
    finally:
        type(backbone)._ensure_legacy_qwen3_position_ids = original_pos
        type(backbone).forward = original_bb
        type(head).get_action = original_ga
        for h in hooks:
            h.remove()
    return records


def layout(policy, records, width):
    """What every probe shares and the graphs fix: the image grid, the image token positions,
    the embodiment. Raises when the probes disagree (the graphs could not serve them all)."""
    config = policy._groot_model.backbone.model.config
    first = records[0]
    grid = first["image_grid_thw"].tolist()
    ids = first["input_ids"][0]
    image = (ids == config.image_token_id).nonzero()[:, 0].tolist()
    eid = int(first["embodiment_id"].reshape(-1)[0])
    for r in records:
        if r["input_ids"].shape[0] != 1:
            raise ValueError("the preprocessor returned a batch of more than one")
        if r["image_grid_thw"].tolist() != grid:
            raise ValueError(f"image grids differ between probes: {grid} and "
                             f"{r['image_grid_thw'].tolist()}")
        got = (r["input_ids"][0] == config.image_token_id).nonzero()[:, 0].tolist()
        if got != image:
            raise ValueError("the image tokens sit at different positions in two probes")
        if not bool(r["attention_mask"].all()):
            raise ValueError("the preprocessor padded a batch of one")
        if int(r["input_ids"].shape[1]) > width:
            raise ValueError(f"a probe's prompt is {int(r['input_ids'].shape[1])} tokens, over "
                             f"the export width {width}")
        if int(r["embodiment_id"].reshape(-1)[0]) != eid:
            raise ValueError("the probes name different embodiments")
    merge = int(policy._groot_model.backbone.visual.spatial_merge_size)
    return {"grid": grid, "image_positions": image, "image_runs": runs_of(image),
            "patches_per_image": [t * h * w for t, h, w in grid],
            "tokens_per_image": [t * h * w // (merge * merge) for t, h, w in grid],
            "embodiment_id": eid, "image_token_id": int(config.image_token_id),
            "pad_token_id": None, "width": width}


def padded_positions(np, position_ids, width):
    """The three M-RoPE rows LeRobot computed (rows 1-3 of its four), continued past the prompt by
    max + 1, max + 2, ... to `width`, as float32 (exact below 2**24)."""
    rows = position_ids[1:].numpy().astype(np.int64)
    n = rows.shape[-1]
    tail = rows.max() + 1 + np.arange(width - n)
    tail = np.broadcast_to(tail.reshape(1, 1, -1), (3, 1, width - n))
    return np.concatenate([rows, tail], -1).astype(np.float32)


def padded_ids(np, input_ids, width, pad):
    ids = input_ids[0].numpy().astype(np.int64)
    padded = np.concatenate([ids, np.full(width - ids.shape[0], pad, np.int64)])
    return padded[None].astype(np.int32)


# -- the graphs (vla_groot.PATCHES says why each rewrite is there) ------------------------------


def layer_norm_keepdim(torch):
    """nn.LayerNorm.forward as mean and variance with keepdim (layer_norm_keepdim)."""
    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        xc = x - mu
        var = (xc * xc).mean(-1, keepdim=True)
        y = xc * torch.rsqrt(var + self.eps)
        if self.weight is not None:
            y = y * self.weight
        if self.bias is not None:
            y = y + self.bias
        return y
    return forward


def matmul_layer(torch, kn, b):
    """x @ kn + b with `kn` (in, out): the matmul a graph writes, held as a module of its own so
    that GPTQ measures what it reads (`kn_linear`). The same ops as the bare matmul and add."""

    class MatMulLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.kn = torch.nn.Parameter(kn)
            self.b = torch.nn.Parameter(b)

        def forward(self, x):
            return torch.matmul(x, self.kn) + self.b

    return MatMulLayer()


def vision_graph(torch, q, visual, grid):
    """The vision tower on one observation's patches (1, patches, channels): static per-image
    attention chunks, host-computed position embeddings and rotary tables, the patch Conv3d as a
    matmul, every tensor 3-D."""
    nn = torch.nn
    grid_t = torch.tensor(grid)
    chunks = [t * h * w for t, h, w in grid]
    with torch.no_grad():
        ii, iw = q.get_vision_interpolation_indices_and_weights(
            grid_t, num_grid_per_side=visual.num_grid_per_side, mode=visual.interpolation_mode,
            align_corners=visual.interpolation_align_corners,
            spatial_merge_size=visual.config.spatial_merge_size, kwargs={})
        pid = q.get_vision_position_ids(grid_t, visual.spatial_merge_size, kwargs={})
        pos = (visual.pos_embed(ii) * iw[:, :, None]).sum(1)
        cos, sin = visual.rotary_pos_emb(torch.zeros(1, 1), pid)

    class Vision(nn.Module):
        def __init__(self):
            super().__init__()
            self.v = visual
            proj = visual.patch_embed.proj
            self.pe = matmul_layer(
                torch, proj.weight.detach().reshape(proj.weight.shape[0], -1).t().contiguous(),
                proj.bias.detach().clone())
            self.register_buffer("pos", pos.clone()[None])
            self.register_buffer("cos", cos.clone()[None, None])
            self.register_buffer("sin", sin.clone()[None, None])

        def attn(self, a, h):
            n, c = h.shape[1], h.shape[2]
            qkv = a.qkv(h)
            qs, ks, vs = (qkv[..., i * c:(i + 1) * c].reshape(1, n, a.num_heads, -1).transpose(1, 2)
                          for i in range(3))
            qs = qs * self.cos + q.rotate_half(qs) * self.sin
            ks = ks * self.cos + q.rotate_half(ks) * self.sin
            outs, o = [], 0
            for size in chunks:
                qc, kc, vc = qs[:, :, o:o + size], ks[:, :, o:o + size], vs[:, :, o:o + size]
                o += size
                w = torch.softmax(torch.matmul(qc, kc.transpose(-1, -2)) * a.scaling, dim=-1)
                outs.append(torch.matmul(w, vc))
            return a.proj(torch.cat(outs, 2).transpose(1, 2).reshape(1, n, c))

        def merge(self, m, h):
            n = h.shape[1]
            if m.use_postshuffle_norm:
                x = m.norm(h.reshape(1, n // 4, -1))
            else:
                x = m.norm(h).reshape(1, n // 4, -1)
            return m.linear_fc2(m.act_fn(m.linear_fc1(x)))

        def forward(self, pixel_values):
            v = self.v
            h = self.pe(pixel_values) + self.pos
            deep = []
            for block in vision.layers:
                h, merged = block(h)
                if merged is not None:
                    deep.append(merged)
            return (self.merge(v.merger, h), *deep)

    class Block(nn.Module):
        """Vision block `i`, and the deepstack merger after it if there is one: h to (the next h,
        the merged features or None). A module of its own, so that GPTQ replays the blocks one
        by one (`sequential_gptq`); held apart from Vision, which reaches each weight once."""

        def __init__(self, block, i):
            super().__init__()
            self.block = block
            v = visual
            self.merger = (v.deepstack_merger_list[v.deepstack_visual_indexes.index(i)]
                           if i in v.deepstack_visual_indexes else None)

        def forward(self, h):
            block = self.block
            h = h + vision.attn(block.attn, block.norm1(h))
            h = h + block.mlp(block.norm2(h))
            return h, (vision.merge(self.merger, h) if self.merger is not None else None)

    vision = Vision().eval()
    vision.layers = [Block(block, i).eval() for i, block in enumerate(visual.blocks)]
    return vision


def llm_graph(torch, q, lm, width, runs):
    """The language model's 16 layers on the prompt right-padded to `width`: the image features
    put in at their fixed positions, the deepstack added there, a constant causal mask, grouped
    query heads stacked along the sequence, M-RoPE from float positions with 0/1 channel masks,
    attention in explicit 3-D tensors. Output: the last layer's output before the final norm."""
    nn = torch.nn
    rot = lm.rotary_emb
    sec = rot.mrope_section
    half = rot.inv_freq.shape[0]
    masks = torch.zeros(3, half)
    masks[0] = 1.0
    for dim, offset in enumerate((1, 2), start=1):
        idx = torch.arange(offset, sec[dim] * 3, 3)
        masks[0, idx] = 0.0
        masks[dim, idx] = 1.0
    if not torch.equal(masks.sum(0), torch.ones(half)):
        raise ValueError("the M-RoPE sections do not cover every channel once")

    class LLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.t = lm
            causal = torch.full((width, width), torch.finfo(torch.float32).min).triu(1)
            self.register_buffer("mask3", causal.view(1, width, width))
            self.register_buffer("inv", rot.inv_freq.detach().float().clone().view(1, 1, -1))
            self.register_buffer("msk", masks.view(3, 1, 1, half))
            self.scale = float(rot.attention_scaling)

        def attn(self, a, h, cos, sin):
            b, n, _ = h.shape
            hd = a.head_dim
            qs = a.q_norm(a.q_proj(h).view(b, n, -1, hd)).transpose(1, 2)
            ks = a.k_norm(a.k_proj(h).view(b, n, -1, hd)).transpose(1, 2)
            vs = a.v_proj(h).view(b, n, -1, hd).transpose(1, 2)
            qs, ks = q.apply_rotary_pos_emb(qs, ks, cos, sin)
            kv = ks.shape[1]
            g = qs.shape[1] // kv
            sc = torch.matmul(qs.reshape(kv, g * n, hd), ks.reshape(kv, n, hd).transpose(1, 2))
            sc = sc * a.scaling + torch.cat([self.mask3] * g, dim=1)
            p = torch.softmax(sc, dim=-1)
            o = torch.matmul(p, vs.reshape(kv, n, hd)).reshape(1, kv * g, n, hd)
            return a.o_proj(o.transpose(1, 2).reshape(b, n, -1))

        def scatter(self, base, feats):
            """`base` with `feats` at the image positions, `base` elsewhere (or zeros)."""
            parts, prev, off = [], 0, 0
            for a_, b_ in runs:
                if a_ > prev:
                    parts.append(base[:, prev:a_] if base is not None
                                 else torch.zeros(1, a_ - prev, feats.shape[2]))
                parts.append(feats[:, off:off + (b_ - a_)])
                off += b_ - a_
                prev = b_
            if width > prev:
                parts.append(base[:, prev:width] if base is not None
                             else torch.zeros(1, width - prev, feats.shape[2]))
            return torch.cat(parts, 1)

        def forward(self, inputs_embeds, position_ids, image, deep0, deep1, deep2):
            f = position_ids.unsqueeze(-1) * self.inv
            cos = ((f.cos() * self.scale) * self.msk).sum(0)
            sin = ((f.sin() * self.scale) * self.msk).sum(0)
            cos, sin = torch.cat([cos, cos], -1), torch.cat([sin, sin], -1)
            h = self.scatter(inputs_embeds, image)
            for block in llm.layers:
                h = block(h, cos, sin, (deep0, deep1, deep2))
            return h

    class Block(nn.Module):
        """Layer `i` on (h, cos, sin, the three deepstack features): every layer is called alike,
        so that GPTQ replays them one by one (`sequential_gptq`); held apart from LLM, which
        reaches each weight once."""

        def __init__(self, layer, i):
            super().__init__()
            self.layer = layer
            self.i = i

        def forward(self, h, cos, sin, deep):
            layer = self.layer
            h = h + llm.attn(layer.self_attn, layer.input_layernorm(h), cos, sin)
            h = h + layer.mlp(layer.post_attention_layernorm(h))
            if self.i < 3:
                h = h + llm.scatter(None, deep[self.i])
            return h

    llm = LLM().eval()
    llm.layers = [Block(layer, i).eval() for i, layer in enumerate(lm.layers)]
    return llm


SCOPED_CALLERS = ("lerobot.", "transformers.", "diffusers.")


def _from_model_code():
    name = sys._getframe(2).f_globals.get("__name__", "")
    return name.startswith(SCOPED_CALLERS)


def expand_by_matmul(original, x, sizes):
    """x.expand(*sizes) with every widened size-1 dimension made by a matmul with ones, in
    float32 and cast back (vla_litert.PATCHES expand_by_matmul)."""
    import torch

    if len(sizes) == 1 and isinstance(sizes[0], (tuple, list, torch.Size)):
        sizes = tuple(sizes[0])
    sizes = [int(s) for s in sizes]
    lead = len(sizes) - x.dim()
    if lead < 0:
        return original(x, *sizes)
    target = [x.shape[i - lead] if s == -1 and i >= lead else s for i, s in enumerate(sizes)]
    y = x.reshape([1] * lead + list(x.shape)) if lead else x
    widen = [d for d in range(len(target)) if y.shape[d] != target[d]]
    if not widen or any(y.shape[d] != 1 for d in widen):
        return original(y, *target)
    dtype = y.dtype
    z = y if dtype == torch.float32 else y.to(torch.float32)
    for d in widen:
        ones = torch.ones(1, target[d], dtype=torch.float32, device=z.device)
        z = torch.matmul(z.movedim(d, -1), ones).movedim(-1, d)
    return z if dtype == torch.float32 else z.to(dtype)


def expand_scope(torch, fn):
    import functools

    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        expand, expand_as = torch.Tensor.expand, torch.Tensor.expand_as

        def new_expand(self, *sizes):
            if not _from_model_code():
                return expand(self, *sizes)
            return expand_by_matmul(expand, self, sizes)

        def new_expand_as(self, other):
            if not _from_model_code():
                return expand_as(self, other)
            return expand_by_matmul(expand, self, (tuple(other.shape),))

        torch.Tensor.expand, torch.Tensor.expand_as = new_expand, new_expand_as
        try:
            return fn(*args, **kwargs)
        finally:
            torch.Tensor.expand, torch.Tensor.expand_as = expand, expand_as

    return wrapped


class Attention3D:
    """A diffusers Attention processor in explicit 3-D tensors (batch 1), the boolean key mask as
    an additive (1, 1, keys) bias of the same rank: 0 kept, -1e9 dropped (attention_3d)."""

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None,
                 temb=None, **kwargs):
        import torch

        if (attn.spatial_norm is not None or attn.group_norm is not None
                or attn.norm_q is not None or attn.norm_k is not None
                or attn.residual_connection or attn.rescale_output_factor != 1.0
                or attn.norm_cross):
            raise ValueError("an Attention configuration the 3-D processor does not cover")
        n = hidden_states.shape[1]
        ctx = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        nk = ctx.shape[1]
        qv, kv, vv = attn.to_q(hidden_states), attn.to_k(ctx), attn.to_v(ctx)
        heads = attn.heads
        hd = kv.shape[-1] // heads
        q3 = qv.view(n, heads, hd).transpose(0, 1)
        k3 = kv.view(nk, heads, hd).transpose(0, 1)
        v3 = vv.view(nk, heads, hd).transpose(0, 1)
        sc = torch.matmul(q3, k3.transpose(1, 2)) * (hd ** -0.5)
        if attention_mask is not None:
            sc = sc + (attention_mask.to(torch.float32).reshape(1, 1, nk) - 1.0) * 1e9
        p = torch.softmax(sc, dim=-1)
        o = torch.matmul(p, v3).transpose(0, 1).reshape(1, n, heads * hd)
        return attn.to_out[1](attn.to_out[0](o))


def one_row_as_linear(torch, m, bmm):
    """A sliced embodiment table's forward: on an input of one row (the state encoder's), x @ W
    as a 2-D linear, which litert_torch writes as FULLY_CONNECTED; LeRobot's torch.bmm there
    becomes a BATCH_MATMUL, which no int4 rule takes. On more rows LeRobot's own `bmm`, which
    litert_torch already writes as FULLY_CONNECTED."""

    def forward(x, cat_ids):
        if x.dim() != 3 or x.shape[1] != 1:
            return bmm(x, cat_ids)
        y = torch.nn.functional.linear(x.reshape(-1, x.shape[-1]), m.W[0].t(), m.b[0])
        return y.reshape(x.shape[0], 1, -1)

    return forward


def one_embodiment(torch, head, eid):
    """Every per-embodiment table of `head` (W (embodiments, in, out), b) cut to embodiment
    `eid`'s; returns how many."""
    nn = torch.nn
    sliced = 0
    for m in head.modules():
        weight = getattr(m, "W", None)
        if isinstance(weight, nn.Parameter) and weight.dim() == 3 and hasattr(m, "b"):
            m.W = nn.Parameter(m.W.data[eid:eid + 1].clone())
            m.b = nn.Parameter(m.b.data[eid:eid + 1].clone())
            sliced += 1
    return sliced


def tables_as_linear(torch, head):
    """Every one-embodiment table of `head` (`one_embodiment`) reading a one-row input as a
    linear layer (`one_row_as_linear`), for the graph GPTQ writes alone: the float graphs the
    other recipes quantize keep LeRobot's BATCH_MATMUL, whose constant fp16 leaves float32.
    Returns how many."""
    nn = torch.nn
    done = 0
    for m in head.modules():
        weight = getattr(m, "W", None)
        if (isinstance(weight, nn.Parameter) and weight.dim() == 3 and weight.shape[0] == 1
                and hasattr(m, "b") and "forward" not in m.__dict__):
            m.forward = one_row_as_linear(torch, m, m.forward)
            done += 1
    return done


def head_graph(torch, head, eid, width, image_positions):
    """The action head on the backbone's features right-padded to `width`: the embodiment's own
    weights, a key mask in the VL self-attention, the image mask a constant, expand as matmul,
    3-D attention; the noise an input, the four Euler steps unrolled."""
    from diffusers.models.attention_processor import Attention
    from transformers.feature_extraction_utils import BatchFeature

    nn = torch.nn
    sliced = one_embodiment(torch, head, eid)
    image = torch.zeros(1, width, dtype=torch.bool)
    image[0, image_positions] = True

    def process_backbone_output(self, backbone_output):
        h = self.vlln(backbone_output["backbone_features"])
        for block in self.vl_self_attention.transformer_blocks:
            h = block(h, attention_mask=backbone_output["backbone_attention_mask"])
        backbone_output["backbone_features"] = h
        return backbone_output

    type(head).process_backbone_output = process_backbone_output
    type(head).get_action = expand_scope(torch, type(head).get_action)
    original_pam = Attention.prepare_attention_mask

    def prepare_attention_mask(self, attention_mask, target_length, batch_size, out_dim=3):
        if (attention_mask is None or out_dim != 3 or attention_mask.shape[0] != 1
                or attention_mask.shape[-1] != target_length):
            return original_pam(self, attention_mask, target_length, batch_size, out_dim)
        dtype = attention_mask.dtype
        f = attention_mask.to(torch.float32)
        f = torch.matmul(f.movedim(0, -1), torch.ones(1, self.heads)).movedim(-1, 0)
        return f.to(dtype)

    Attention.prepare_attention_mask = prepare_attention_mask
    processors = 0
    for m in head.modules():
        if isinstance(m, Attention):
            m.set_processor(Attention3D())
            processors += 1

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.h = head
            self.register_buffer("img", image)

        def forward(self, features, mask, state, noise):
            eid0 = torch.zeros(1, dtype=torch.long)
            bo = BatchFeature(data={"backbone_features": features,
                                    "backbone_attention_mask": mask, "image_mask": self.img})
            ai = BatchFeature(data={"state": state, "embodiment_id": eid0})
            return self.h.get_action(bo, ai, noise=noise)["action_pred"]

    return Head().eval(), {"embodiment_tables_sliced": sliced, "attention_processors": processors}


def embed_graph(torch, table):
    nn = torch.nn

    class Embed(nn.Module):
        def __init__(self):
            super().__init__()
            self.table = nn.Parameter(table.detach().clone(), requires_grad=False)

        def forward(self, ids):
            return nn.functional.embedding(ids, self.table)

    return Embed().eval()


# -- inputs of each graph, from the LeRobot records ---------------------------------------------


def graph_inputs(torch, np, records, lay, width, pad, embed_table):
    """Per graph, per probe: the inputs (numpy, the graph's dtypes) and LeRobot's output for them.

    vision: LeRobot's pixel values -> its vision tower outputs; embed: the padded ids -> the
    embedding rows; llm: LeRobot's own embedding of the padded ids and its vision outputs ->
    its backbone features (the prompt's positions only: the pads are not the policy's); head:
    LeRobot's backbone features padded with zeros, the key mask, state and noise -> its
    action prediction."""
    out = {g: [] for g in GRAPHS}
    for r in records:
        n = int(r["input_ids"].shape[1])
        ids = padded_ids(np, r["input_ids"], width, pad)
        emb = embed_table[torch.from_numpy(ids.astype(np.int64))].numpy()
        pos = padded_positions(np, r["position_ids"], width)
        vis = [v.reshape(1, -1, v.shape[-1]).numpy() for v in r["vision"]]
        pv = r["pixel_values"].reshape(1, *r["pixel_values"].shape[-2:]).numpy()
        feats = r["features"].numpy()
        padded = np.concatenate([feats, np.zeros((1, width - n, feats.shape[2]), np.float32)], 1)
        mask = np.zeros((1, width), bool)
        mask[0, :n] = True
        out["vision"].append({"inputs": (pv,), "golden": vis, "n": None})
        out["embed"].append({"inputs": (ids,), "golden": [emb], "n": None})
        out["llm"].append({"inputs": (emb, pos, *vis), "golden": [feats], "n": n})
        out["head"].append({"inputs": (padded, mask, r["state"].numpy(), r["noise"].numpy()),
                            "golden": [r["action_pred"].numpy()], "n": None})
    return out


# -- running and comparing -----------------------------------------------------------------------


def open_graph(path, accelerator, threads):
    from ai_edge_litert.compiled_model import CompiledModel
    from ai_edge_litert.hardware_accelerator import HardwareAccelerator
    from ai_edge_litert.options import CpuOptions, GpuOptions, Options

    chosen = {"cpu": HardwareAccelerator.CPU, "gpu": HardwareAccelerator.GPU}[accelerator]
    options = Options(hardware_accelerators=chosen, cpu_options=CpuOptions(num_threads=threads),
                      gpu_options=GpuOptions(enforce_f32=True))
    return Graph(CompiledModel.from_file(str(path), options=options))


def _index(name):
    tail = name.rsplit("_", 1)[-1]
    return int(tail) if tail.isdigit() else 0


class Graph:
    """One .tflite in CompiledModel: inputs in the signature's order (litert-torch's args_<i>, the
    wrapper's order), outputs in output_<i> order."""

    def __init__(self, model):
        import numpy as np

        self.np = np
        self.model = model
        signatures = model.get_signature_list()
        if SIGNATURE not in signatures:
            raise RuntimeError(f"no {SIGNATURE} signature: {sorted(signatures)}")
        self.names = sorted(signatures[SIGNATURE]["inputs"], key=_index)
        self.outputs = sorted(signatures[SIGNATURE]["outputs"], key=_index)
        self.ind = model.get_input_tensor_details(SIGNATURE)
        self.outd = model.get_output_tensor_details(SIGNATURE)

    def signature(self):
        def entry(n, d):
            return {"name": n, "dtype": str(self.np.dtype(d["dtype"])),
                    "shape": [int(x) for x in d["shape"]]}
        return ([entry(n, self.ind[n]) for n in self.names],
                [entry(n, self.outd[n]) for n in self.outputs])

    def __call__(self, *arrays):
        np = self.np
        buffers = {}
        for name, value in zip(self.names, arrays):
            dtype = np.dtype(str(np.dtype(self.ind[name]["dtype"])))
            array = np.ascontiguousarray(np.asarray(value).astype(dtype))
            buffer = self.model.create_input_buffer_by_name(SIGNATURE, name)
            buffer.write(array)
            buffers[name] = buffer
        out = {n: self.model.create_output_buffer_by_name(SIGNATURE, n) for n in self.outputs}
        self.model.run_by_name(SIGNATURE, buffers, out)
        result = []
        for n in self.outputs:
            shape = [int(x) for x in self.outd[n]["shape"]]
            result.append(out[n].read(int(np.prod(shape)), np.float32).reshape(shape))
        return result


def float_signature(path):
    """The serving signature of a .tflite read off its flatbuffer: names, dtypes and shapes of
    the inputs and outputs, in args_<i> / output_<i> order."""
    from ai_edge_litert import schema_py_generated as schema

    kinds = {schema.TensorType.FLOAT32: "float32", schema.TensorType.INT32: "int32",
             schema.TensorType.BOOL: "bool", schema.TensorType.INT64: "int64",
             schema.TensorType.FLOAT16: "float16"}
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        model = schema.Model.GetRootAs(buf, 0)
        for s in range(model.SignatureDefsLength()):
            sig = model.SignatureDefs(s)
            if sig.SignatureKey().decode() != SIGNATURE:
                continue
            sub = model.Subgraphs(sig.SubgraphIndex())

            def entries(count, get):
                out = []
                for i in range(count):
                    item = get(i)
                    tensor = sub.Tensors(item.TensorIndex())
                    out.append({"name": item.Name().decode(),
                                "dtype": kinds.get(tensor.Type(), f"TYPE_{tensor.Type()}"),
                                "shape": [int(x) for x in tensor.ShapeAsNumpy()]})
                return sorted(out, key=lambda e: _index(e["name"]))

            return {"inputs": entries(sig.InputsLength(), sig.Inputs),
                    "outputs": entries(sig.OutputsLength(), sig.Outputs)}
    raise RuntimeError(f"no {SIGNATURE} signature in {path}")


def compare(np, outs, golden, n=None):
    """max and mean |Δ| over every output of one call; `n` keeps the first n positions."""
    pairs = []
    for got, ref in zip(outs, golden):
        got, ref = np.asarray(got, np.float64), np.asarray(ref, np.float64)
        if n is not None:
            got, ref = got[:, :n], ref[:, :n]
        pairs.append((got, ref))
    return pairs


def summary(np, pairs_per_probe):
    flat = [p for pairs in pairs_per_probe for p in pairs]
    block = stats(np, flat)
    block["per_input_max"] = [max(float(np.abs(g - r).max()) for g, r in pairs)
                              for pairs in pairs_per_probe]
    block["finite"] = all(bool(np.isfinite(g).all()) for g, _ in flat)
    block["reference_finite"] = all(bool(np.isfinite(r).all()) for _, r in flat)
    return block


def torch_effect(torch, np, modules, inputs):
    """Each rewritten graph in torch against LeRobot on the same inputs: what the rewrites
    changed."""
    effect = {}
    for g in GRAPHS:
        per = []
        for entry in inputs[g]:
            args = [torch.from_numpy(np.asarray(a)) if a.dtype != np.int32
                    else torch.from_numpy(a.astype(np.int64)) for a in entry["inputs"]]
            with torch.no_grad():
                out = modules[g](*args)
            out = [o.numpy() for o in (out if isinstance(out, (tuple, list)) else [out])]
            per.append(compare(np, out, entry["golden"], entry["n"]))
        effect[g] = summary(np, per)
    return effect


def chain(np, graphs, record, lay, width, pad):
    """The four graphs end to end on one LeRobot-preprocessed observation: host glue as
    convert.json describes it (ids right-padded with the pad token, M-RoPE rows continued past the
    prompt, the key mask), then the action head's (1, action_horizon, max_action_dim)."""
    n = int(record["input_ids"].shape[1])
    times = {}
    started = time.perf_counter()
    ids = padded_ids(np, record["input_ids"], width, pad)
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
    (pred,) = graphs["head"](feats, mask, record["state"].numpy(), record["noise"].numpy())
    times["head"] = time.perf_counter() - started
    return pred, times


def e2e(torch, np, graphs, records, lay, width, pad, post):
    """The chain against LeRobot's predict_action_chunk with the same noise: the chunk the policy
    returns (normalized, cropped to its horizon and action columns), the head's whole prediction,
    and both chunks through the policy's postprocessor."""
    chunks, preds, raws, per, times = [], [], [], [], []
    for r in records:
        pred, t = chain(np, graphs, r, lay, width, pad)
        times.append(t)
        horizon, dims = int(r["chunk"].shape[1]), int(r["chunk"].shape[2])
        chunk = pred[:, :horizon, :dims]
        chunks.append(compare(np, [chunk], [r["chunk"].numpy()]))
        preds.append(compare(np, [pred], [r["action_pred"].numpy()]))
        raw = post(torch.from_numpy(chunk.copy()))
        raw_ref = post(r["chunk"].clone())
        raws.append(compare(np, [np.asarray(raw)], [np.asarray(raw_ref)]))
    block = summary(np, chunks)
    block["over"] = "the chunk predict_action_chunk returns: normalized, horizon x action columns"
    block["prediction"] = summary(np, preds)
    block["raw"] = summary(np, raws)
    block["probe_inputs"] = len(records)
    block["seconds_median"] = {g: float(np.median([t[g] for t in times])) for g in GRAPHS}
    return block


def graph_parity(np, graph, entries):
    per, times = [], []
    for entry in entries:
        started = time.perf_counter()
        out = graph(*entry["inputs"])
        times.append(time.perf_counter() - started)
        per.append(compare(np, out, entry["golden"], entry["n"]))
    block = summary(np, per)
    block["seconds_median"] = float(np.median(times))
    block["probe_inputs"] = len(entries)
    return block


def link_or_copy(src, dst):
    import shutil

    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def vanishing_weights(path, block):
    """The FULLY_CONNECTED weights of the float file with a block of `block` input weights whose
    largest |w| is so small that its int4 scale is 0 in float16, where the quantizer writes
    the block scales: max |w| / 8 rounds to 0. XNNPACK refuses a zero scale ("unsupported scale
    value (0.000000) ... for INT4 tensor"; GR00T N1.7's vision tower has one such weight, blocks
    down to 1.9e-12). Their ops' scopes, as `generated_fully_connected` gives them."""
    import numpy as np
    from ai_edge_litert import schema_py_generated as schema

    scopes, weights = set(), set()
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        model = schema.Model.GetRootAs(buf, 0)
        codes = [max(model.OperatorCodes(i).BuiltinCode(),
                     model.OperatorCodes(i).DeprecatedBuiltinCode())
                 for i in range(model.OperatorCodesLength())]
        verdict = {}
        for g in range(model.SubgraphsLength()):
            sub = model.Subgraphs(g)
            for o in range(sub.OperatorsLength()):
                op = sub.Operators(o)
                if codes[op.OpcodeIndex()] != schema.BuiltinOperator.FULLY_CONNECTED:
                    continue
                if op.InputsLength() < 2 or op.Inputs(1) < 0:
                    continue
                key = (g, op.Inputs(1))
                if key not in verdict:
                    tensor = sub.Tensors(op.Inputs(1))
                    shape = [int(x) for x in tensor.ShapeAsNumpy()] if tensor.ShapeLength() else []
                    found = False
                    if (tensor.Buffer() > 0 and len(shape) == 2 and shape[1] % block == 0
                            and tensor.Type() == schema.TensorType.FLOAT32):
                        data = model.Buffers(tensor.Buffer())
                        if data.Offset() > 1:
                            f.seek(data.Offset())
                            values = np.frombuffer(f.read(data.Size()), np.float32)
                        else:
                            values = data.DataAsNumpy().view(np.float32)
                        if values.size == shape[0] * shape[1]:
                            peaks = np.abs(values.reshape(shape[0], -1, block)).max(-1)
                            found = bool((np.float16(peaks / 8.0) == 0).any())
                        del values
                    verdict[key] = found
                if verdict[key]:
                    weights.add(key)
                    scopes.add(sub.Tensors(op.Outputs(0)).Name().decode())
    return sorted(scopes), len(weights)


def generated_rule(path, select, block, vanishing):
    """One generated rule's selection on the float file (`generated_fully_connected`), with the
    weights `vanishing_weights` found (`vanishing`: their ops' scopes and how many) written int4
    channelwise: for "unaligned_or_vanishing" (GR00T's int4) added to the unaligned ones, and for
    "single_block" left out, so that no weight is given two configurations."""
    scopes, count = vanishing
    if select == "single_block":
        return generated_fully_connected(path, select, block, exclude=set(scopes))
    if select != "unaligned_or_vanishing":
        return generated_fully_connected(path, select, block)
    generated = generated_fully_connected(path, "unaligned", block, include=set(scopes))
    generated.update({"select": select, "vanishing_ops": list(scopes), "vanishing_weights": count})
    return generated


def recipe_answer(spec, entry, np, torch, inputs, records, lay, post, vanishing, gptq=None):
    """One recipe: each graph quantized from its float file, audited and compared, then the four
    chained. `vanishing` caches `vanishing_weights` per graph file and block across recipes.
    int4 with GPTQ's weights (`gptq`) is quantized from the GPTQ graphs instead
    (`int4_from_gptq`); an int4 GPTQ did not finish never gets here (`recipes_then_int4`)."""
    from pathlib import Path

    def vanishing_of(g, src, block):
        if (str(src), block) not in vanishing:
            vanishing[(str(src), block)] = vanishing_weights(str(src), block)
        return vanishing[(str(src), block)]

    started = time.time()
    out_dir = Path(entry["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    graphs_answer = {g: {"generated": None, "quantize_seconds": None} for g in GRAPHS}
    int4 = None
    if entry.get("gptq") and gptq is not None:
        int4 = {k: v for k, v in gptq.items() if k != "grid"}
        if gptq["method"] == "gptq":
            int4 = int4_from_gptq(spec, entry, np, gptq, graphs_answer, out_dir, vanishing_of)
        if int4["method"] != "gptq":
            # The quantizer refused GPTQ's weights: no int4 rounded to nearest in their place.
            return gptq_not_finished(int4)
    for g in GRAPHS:
        src = Path(spec["float_dir"]) / f"{g}.tflite"
        dst = out_dir / f"{g}.tflite"
        block = graphs_answer[g]
        if int4 is not None and int4["method"] == "gptq":
            # Built by `int4_from_gptq`, from the file the audit reads its selection off.
            if g in gptq["graphs"]:
                src = Path(spec["gptq_float_dir"]) / f"{g}.tflite"
        elif entry["quantizer"] is None:
            phase("quantize", lambda: link_or_copy(src, dst))
        else:
            block["generated"] = build_graph(entry, src, dst, entry["quantizer"], g, vanishing_of,
                                             block)
        marked = phase("audit", lambda: vanishing_of(g, src, entry["weight_block"]))[0]
        block["dtype_audit"] = phase("audit", lambda: {
            **audit(str(dst)),
            "weights": weight_audit(str(dst), entry["weight_block"], set(marked))})
        graph = phase("compile", lambda: open_graph(dst, "cpu", spec["threads"]))
        ins, outs = graph.signature()
        block["litert_inputs"], block["litert_outputs"] = ins, outs
        block["parity"] = phase("parity", lambda: graph_parity(np, graph, inputs[g]))
        del graph
        gc.collect()
        graphs_answer[g] = block
    graphs = {g: phase("compile", lambda g=g: open_graph(out_dir / f"{g}.tflite", "cpu",
                                                         spec["threads"])) for g in GRAPHS}
    block = phase("parity", lambda: e2e(torch, np, graphs, records, lay, spec["width"],
                                        lay["pad_token_id"], post))
    del graphs
    gc.collect()
    answer = {"ok": True, "graphs": graphs_answer, "e2e": block, "threads": spec["threads"],
              "seconds": time.time() - started}
    if int4 is not None:
        answer["int4_weights"] = int4
    return answer


def noise_shape(policy):
    cfg = policy._groot_model.config
    return (1, int(cfg.action_horizon), int(cfg.max_action_dim))


# What a calibration record keeps of `record`'s: the graphs' inputs, not LeRobot's intermediates.
CALIBRATION_KEEPS = ("input_ids", "attention_mask", "pixel_values", "image_grid_thw",
                     "position_ids", "state", "embodiment_id", "noise")


def calibration_record(torch, policy):
    """One calibration frame (already preprocessed) through `record`, kept light: the inputs
    the graphs are fed."""
    def one(batch, noise):
        r = record(torch, policy, lambda b: b, [batch], [noise])[0]
        return {k: r[k] for k in CALIBRATION_KEEPS}
    return one


def fits_layout(policy, lay):
    """Whether a calibration record is one the graphs were cut for (`layout`): one prompt no
    wider than the graphs, unpadded, the same image grid and image token positions, the same
    embodiment."""
    def fits(r):
        try:
            got = layout(policy, [r], lay["width"])
        except ValueError:
            return False
        return all(got[k] == lay[k] for k in ("grid", "image_positions", "embodiment_id"))
    return fits


def groot_stages(torch, np, modules, records, lay, table, embed=None, heads=None):
    """GPTQ's stages for GR00T (`graphs_gptq`): the vision graph on each frame's patches, the
    language model on the padded prompt's embedding and the quantized vision graph's outputs,
    the action head on the quantized language model's features with the frame's state and noise,
    each fed as `chain` feeds the graphs. The vision and language blocks are replayed one by one
    (`vision_graph`, `llm_graph` keep them in `layers`). `embed(ids)` gives the padded prompt's
    embedding (by default `table`'s rows); `heads(items, features)` gives the head's stages in the
    head graph's place, from `items()`, which computes every frame's features once the language
    model is quantized, and `features(i)`, frame i's (padded features, key mask)."""
    width, pad = lay["width"], lay["pad_token_id"]
    held = {}

    def pixels(r):
        return torch.from_numpy(r["pixel_values"].reshape(1, *r["pixel_values"].shape[-2:])
                                .numpy())

    def llm_feed(i):
        r = records[i]
        ids = padded_ids(np, r["input_ids"], width, pad).astype(np.int64)
        emb = table[torch.from_numpy(ids)] if embed is None else embed(ids)
        pos = torch.from_numpy(padded_positions(np, r["position_ids"], width))
        return emb, pos

    def llm_items():
        for i, r in enumerate(records):
            with torch.no_grad():
                held[i] = [v.detach().clone() for v in modules["vision"](pixels(r))]
        return list(range(len(records)))

    def llm_run(i):
        emb, pos = llm_feed(i)
        return modules["llm"](emb, pos, *held[i])

    def head_items():
        for i, r in enumerate(records):
            with torch.no_grad():
                feats = llm_run(i)
            n = int(r["input_ids"].shape[1])
            padded = torch.zeros(1, width, feats.shape[2])
            padded[:, :n] = feats[:, :n]
            mask = torch.zeros(1, width, dtype=torch.bool)
            mask[0, :n] = True
            held[i] = (padded, mask)
        return list(range(len(records)))

    def head_run(i):
        padded, mask = held[i]
        r = records[i]
        return modules["head"](padded, mask, r["state"], r["noise"])

    head = ([{"name": "head", "modules": [modules["head"]], "items": head_items,
              "run": head_run}] if heads is None else heads(head_items, lambda i: held[i]))
    return [{"name": "vision", "modules": [modules["vision"], modules["vision"].layers],
             "items": lambda: list(range(len(records))),
             "run": lambda i: modules["vision"](pixels(records[i]))},
            {"name": "llm", "modules": [modules["llm"], modules["llm"].layers],
             "items": llm_items, "run": llm_run},
            *head]


def int4_by_gptq(spec, torch, np, litert_torch, policy, modules, inputs, lay, table, recorded):
    """`graphs_int4_by_gptq` over GR00T's vision, language model and head graphs
    (`groot_stages`), on the calibration frames `recorded` gives (`frames_now`, run while the
    policy was LeRobot's own: `head_graph` cuts its embodiment tables to one row)."""
    return graphs_int4_by_gptq(
        spec, torch, np, litert_torch, policy, modules, inputs, calibration_record(torch, policy),
        fits_layout(policy, lay),
        lambda records, store: groot_stages(torch, np, modules, records, lay, table),
        ("vision", "llm", "head"), recorded=recorded)


def peak_rss():
    try:
        import resource
    except ImportError:  # Windows
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss is bytes on macOS and kilobytes on Linux.
    return int(peak if sys.platform == "darwin" else peak * 1024)


def interface(policy, pre, lay):
    cfg = policy.config
    gcfg = policy._groot_model.config
    step = next(s for s in pre.steps if type(s).__name__ == "GrootN17VLMEncodeStep")
    proc = step.proc
    conversation = [{"role": "user", "content": [
        *[{"type": "image"} for _ in lay["grid"]], {"type": "text", "text": "{instruction}"}]}]
    template = proc.apply_chat_template(conversation, tokenize=False, add_generation_prompt=False)
    state, action = cfg.robot_state_feature, cfg.action_feature
    return {
        "camera_keys": list(cfg.image_features),
        "camera_shapes": [camera_shape(f) for f in cfg.image_features.values()],
        "state_dim": int(state.shape[0]) if state is not None else None,
        "action_dim": int(action.shape[0]) if action is not None else None,
        "max_state_dim": int(gcfg.max_state_dim),
        "max_action_dim": int(gcfg.max_action_dim),
        "action_horizon": int(gcfg.action_horizon),
        "chunk_size": int(cfg.chunk_size),
        "n_action_steps": int(cfg.n_action_steps),
        "num_inference_timesteps": int(gcfg.num_inference_timesteps),
        "embodiment_tag": cfg.embodiment_tag,
        "processor_model": step.model_name,
        "template": template,
        "pad_token_id": int(proc.tokenizer.pad_token_id),
        **{k: lay[k] for k in ("width", "grid", "image_positions", "image_runs",
                               "patches_per_image", "tokens_per_image", "embodiment_id",
                               "image_token_id")},
    }


def main(spec, answer):
    from pathlib import Path

    torch = phase("import", lambda: __import__("torch"))
    np = phase("import", lambda: __import__("numpy"))
    litert_torch = phase("import", lambda: __import__("litert_torch"))
    phase("import", lambda: __import__("ai_edge_litert.compiled_model"))
    phase("import", lambda: __import__("litert_quantizer.quantizer"))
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
    answer["interface"] = iface
    answer["probes"] = [{"task": p["task"][0], "prompt_tokens": int(r["input_ids"].shape[1])}
                        for p, r in zip(probes, records)]
    backbone = policy._groot_model.backbone
    lm = backbone.language_model
    table = lm.get_input_embeddings().weight.detach().float()
    inputs = phase("inputs", lambda: graph_inputs(torch, np, records, lay, width,
                                                  lay["pad_token_id"], table))
    counts = {}
    wants_gptq = gptq_will_run(spec)
    # The calibration frames through the policy as LeRobot runs it, before `head_graph` cuts its
    # embodiment tables to one row (an embodiment id past 0 would index past it) and the build
    # patches LayerNorm.
    recorded = (frames_now(torch, spec, policy, calibration_record(torch, policy),
                           fits_layout(policy, lay)) if wants_gptq else None)

    def build():
        torch.nn.LayerNorm.forward = layer_norm_keepdim(torch)
        head, c = head_graph(torch, policy._groot_model.action_head, lay["embodiment_id"],
                             width, lay["image_positions"])
        counts.update(c)
        return {"embed": embed_graph(torch, table),
                "vision": vision_graph(torch, q, backbone.visual, lay["grid"]),
                "llm": llm_graph(torch, q, lm, width, lay["image_runs"]),
                "head": head}

    modules = phase("patch", build)
    answer["patches"] = {"counts": counts}
    effect = phase("patch", lambda: torch_effect(torch, np, modules, inputs))
    answer["patches"]["effect"] = effect
    float_dir = Path(spec["float_dir"])
    float_dir.mkdir(parents=True, exist_ok=True)
    answer["export_seconds"], answer["float_bytes"] = {}, {}
    for g in GRAPHS:
        sample = tuple(torch.from_numpy(np.asarray(a)) for a in inputs[g][0]["inputs"])

        def export(g=g, sample=sample):
            with torch.no_grad():
                converted = litert_torch.convert(modules[g], sample, enable_x64=False)
            converted.export(str(float_dir / f"{g}.tflite"))

        started = time.time()
        phase("export", export)
        answer["export_seconds"][g] = time.time() - started
        answer["float_bytes"][g] = os.path.getsize(float_dir / f"{g}.tflite")
        gc.collect()
    answer["signatures"] = {g: phase("export", lambda g=g: float_signature(
        str(float_dir / f"{g}.tflite"))) for g in GRAPHS}
    answer["embed_ops"] = sorted(phase("export", lambda: audit(str(float_dir / "embed.tflite")))
                                 ["ops"])
    vanishing = {}

    def one(entry, gptq):
        return recipe_answer(spec, entry, np, torch, inputs, records, lay, post, vanishing, gptq)

    def make_gptq():
        # After the float graphs and the other recipes: they never see GPTQ's weights, nor the
        # state encoder's tables as linear layers.
        answer["patches"]["counts"]["tables_as_linear"] = tables_as_linear(
            torch, policy._groot_model.action_head)
        return int4_by_gptq(spec, torch, np, litert_torch, policy, modules, inputs, lay, table,
                            recorded)

    if not wants_gptq:
        # Nothing reads the policy again: freed before the recipes, as 0.13.3 did.
        del modules, policy, backbone, lm
        gc.collect()
    return recipes_then_int4(spec, answer, one, make_gptq)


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

# How every GR00T script loads the policy: built from LeRobot's N1.7 defaults, every weight from
# the policy's own file (`PATCHES` groot_base_from_defaults), on the CPU in float32. The export,
# verify and tune scripts each put it ahead of their own source.
GROOT_LOADER_SOURCE: Final = r'''
# The GR00TN17Config fields GrootPolicy hands GR00TN17.from_pretrained (lerobot 0.7.0,
# modeling_groot.GrootPolicy._create_groot_model).
GROOT_OVERRIDES = ("tune_llm", "tune_visual", "tune_projector", "tune_diffusion_model",
                   "tune_vlln", "tune_top_llm_layers", "use_flash_attention",
                   "num_inference_timesteps", "rtc_ramp_rate")


def groot_base_from_defaults():
    """GR00TN17.from_pretrained built from LeRobot's own N1.7 defaults, every weight then loaded
    from the policy's model.safetensors (vla_groot.PATCHES groot_base_from_defaults)."""
    from lerobot.policies.groot import groot_n1_7

    def build(cls, pretrained_model_name_or_path=None, **kwargs):
        config = groot_n1_7.GR00TN17Config(
            load_bf16=False, **{k: kwargs[k] for k in GROOT_OVERRIDES if k in kwargs})
        return groot_n1_7.GR00TN17(config, load_backbone_weights=False)

    groot_n1_7.GR00TN17.from_pretrained = classmethod(build)


def groot_load(path):
    """The GR00T policy on the CPU in float32, bfloat16 autocast off."""
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.groot import GrootPolicy

    groot_base_from_defaults()
    config = PreTrainedConfig.from_pretrained(path)
    config.device = "cpu"
    config.use_bf16 = False
    policy = GrootPolicy.from_pretrained(path, config=config, strict=True)
    policy = policy.eval().to("cpu", torch.float32)
    policy.config.device = "cpu"
    return policy
'''

GROOT_EXPORT_SCRIPT: Final = (
    _GROOT_SCRIPT_HEAD
    + vl.SCRIPT_TOOLS
    + GROOT_LOADER_SOURCE
    + vl.graphs_int4_sources()
    + _GROOT_SCRIPT_BODY
)

# The GR00T folder as verify serves it, offline and in LIBERO (`vla_verify`): the policy loaded
# as the export loaded it, the four graphs chained (`GrootCandidate`), GR00TN17.get_action
# served by them (`groot_serve`). Uses the `Refused` and the `no_float_embedding_table`
# (`vla_litert.EMBEDDING_TABLES_SOURCE`) of the script it is put into.
_GROOT_CANDIDATE: Final = r'''
GROOT_SIGNATURE = "serving_default"
GROOT_GRAPHS = ("embed", "vision", "llm", "head")


def _groot_index(name):
    tail = name.rsplit("_", 1)[-1]
    return int(tail) if tail.isdigit() else 0


class GrootCandidate:
    """A `convert litertlm` GR00T folder's four graphs in CompiledModel on one accelerator, with
    no CPU fallback, chained by the host glue its convert.json describes."""

    def __init__(self, groot, threads):
        import numpy as np
        from ai_edge_litert.compiled_model import CompiledModel
        from ai_edge_litert.hardware_accelerator import HardwareAccelerator
        from ai_edge_litert.options import CpuOptions, GpuOptions, Options

        self.np = np
        accelerator = groot["accelerator"]
        chosen = {"cpu": HardwareAccelerator.CPU, "gpu": HardwareAccelerator.GPU,
                  "npu": HardwareAccelerator.NPU}[accelerator]
        threads = groot["threads"] if groot.get("threads") is not None else threads
        iface = groot["interface"]
        self.width = int(iface["width"])
        self.pad = int(iface["pad_token_id"])
        self.image_token_id = int(iface["image_token_id"])
        self.image_positions = [int(p) for p in iface["image_positions"]]
        self.embodiment_id = int(iface["embodiment_id"])
        self.models, self.names, self.outputs, self.ind, self.outd = {}, {}, {}, {}, {}
        fully, sharing = {}, {}
        for g in GROOT_GRAPHS:
            # The GPU in float32 (enforce_f32), and constant_tensor_sharing on it exactly when the
            # graph holds no float embedding table (`no_float_embedding_table`, SmolVLA's rule):
            # vision, llm and head have no table and hold the blockwise int4 weights the Metal
            # delegate builds correctly only with sharing; embed shares only when its table is int8.
            # Never on Linux (`gpu_sharing`).
            sharing[g] = gpu_sharing(groot["paths"][g], accelerator == "gpu")
            options = Options(hardware_accelerators=chosen,
                              cpu_options=CpuOptions(num_threads=threads),
                              gpu_options=GpuOptions(enforce_f32=True,
                                                     constant_tensor_sharing=sharing[g]))
            try:
                model = CompiledModel.from_file(groot["paths"][g], options=options)
            except Exception as exc:
                said = f"{type(exc).__name__}: {exc}"
                raise Refused(
                    f"LiteRT could not compile the export's {g} graph for the {accelerator} "
                    f"accelerator, with no CPU fallback: {said}",
                    {"kind": "accelerator", "accelerator": accelerator, "graph": g,
                     "error": said[-1500:]},
                ) from exc
            signatures = model.get_signature_list()
            if GROOT_SIGNATURE not in signatures:
                raise RuntimeError(f"the {g} graph has no {GROOT_SIGNATURE} signature")
            names = sorted(signatures[GROOT_SIGNATURE]["inputs"], key=_groot_index)
            outputs = sorted(signatures[GROOT_SIGNATURE]["outputs"], key=_groot_index)
            wanted = [e["name"] for e in iface["graphs"][g]["inputs"]]
            wanted_out = [e["name"] for e in iface["graphs"][g]["outputs"]]
            if names != wanted or outputs != wanted_out:
                raise RuntimeError(
                    f"the {g} graph takes {names} and returns {outputs}; its convert.json says "
                    f"{wanted} and {wanted_out}")
            self.models[g], self.names[g], self.outputs[g] = model, names, outputs
            self.ind[g] = model.get_input_tensor_details(GROOT_SIGNATURE)
            self.outd[g] = model.get_output_tensor_details(GROOT_SIGNATURE)
            fully[g] = bool(model.is_fully_accelerated())
        self.runtime = {"name": "ai-edge-litert", "api": "CompiledModel",
                        "accelerator": accelerator, "threads": threads,
                        "fully_accelerated": all(fully.values()), "graphs": fully,
                        "gpu_precision": "float32" if accelerator == "gpu" else None,
                        "constant_tensor_sharing": sharing if accelerator == "gpu" else None}
        self.seconds = {g: [] for g in GROOT_GRAPHS}

    def _run(self, g, *arrays):
        import time

        np = self.np
        model = self.models[g]
        started = time.perf_counter()
        buffers = {}
        for name, value in zip(self.names[g], arrays):
            dtype = np.dtype(str(np.dtype(self.ind[g][name]["dtype"])))
            buffer = model.create_input_buffer_by_name(GROOT_SIGNATURE, name)
            buffer.write(np.ascontiguousarray(np.asarray(value).astype(dtype)))
            buffers[name] = buffer
        out = {n: model.create_output_buffer_by_name(GROOT_SIGNATURE, n) for n in self.outputs[g]}
        model.run_by_name(GROOT_SIGNATURE, buffers, out)
        result = []
        for n in self.outputs[g]:
            shape = [int(x) for x in self.outd[g][n]["shape"]]
            result.append(out[n].read(int(np.prod(shape)), np.float32).reshape(shape))
        self.seconds[g].append(time.perf_counter() - started)
        return result

    def run(self, input_ids, pixel_values, position_ids, state, embodiment_id, noise):
        """The action head's (1, action_horizon, max_action_dim) for one preprocessed
        observation: `input_ids` (1, n), `pixel_values` (patches, channels), `position_ids`
        LeRobot's four rows (4, 1, n), `state` (1, 1, max_state_dim), `noise`."""
        np = self.np
        padded, positions, mask, pv = groot_glue(self, input_ids, pixel_values, position_ids,
                                                 embodiment_id)
        (emb,) = self._run("embed", padded.astype(np.int32))
        vision = self._run("vision", pv)
        (features,) = self._run("llm", emb, positions, *vision)
        (pred,) = self._run("head", features, mask, np.asarray(state, np.float32),
                            np.asarray(noise, np.float32))
        return pred


def groot_glue(candidate, input_ids, pixel_values, position_ids, embodiment_id):
    """The host's part before the graphs, as convert.json's interface says, for either runtime's
    candidate (its width, pad, image_token_id, image_positions, embodiment_id): the ids right-
    padded with the pad token (int64), LeRobot's three M-RoPE rows continued past the prompt by
    max + 1, max + 2, ... as float32, the key mask True on the prompt, the patches (1, P, C).
    Refuses a prompt wider than the export; raises on image tokens moved or another embodiment.
    """
    import numpy as np

    ids = np.asarray(input_ids, np.int64).reshape(-1)
    n = int(ids.shape[0])
    width = candidate.width
    if n > width:
        raise Refused(
            f"a prompt reached the model as {n} tokens; the export takes {width}",
            {"kind": "width", "width": width, "tokens": n})
    images = np.nonzero(ids == candidate.image_token_id)[0].tolist()
    if images != candidate.image_positions:
        raise RuntimeError("the prompt's image tokens are not where the export put them")
    eid = int(np.asarray(embodiment_id).reshape(-1)[0])
    if eid != candidate.embodiment_id:
        raise RuntimeError(
            f"the observation names embodiment {eid}; the export's head serves "
            f"{candidate.embodiment_id} only")
    padded = np.concatenate([ids, np.full(width - n, candidate.pad, np.int64)])[None]
    rows = np.asarray(position_ids, np.int64)[1:]
    tail = rows.max() + 1 + np.arange(width - n)
    tail = np.broadcast_to(tail.reshape(1, 1, -1), (3, 1, width - n))
    positions = np.concatenate([rows, tail], -1).astype(np.float32)
    mask = np.zeros((1, width), bool)
    mask[0, :n] = True
    pv = np.asarray(pixel_values, np.float32)
    pv = pv.reshape(1, *pv.shape[-2:])
    return padded, positions, mask, pv


GROOT_ONNX_GRAPHS = ("embed", "vision", "llm", "head_prefix", "head_step")


class GrootOnnxCandidate:
    """A `convert onnx` GR00T folder's five graphs in ONNX Runtime's CPU execution provider,
    chained by the host glue its convert.json describes (`groot_glue`), the denoising loop
    LeRobot's Euler steps over head_step (`vla_groot_onnx` interface.host.denoising)."""

    def __init__(self, groot, threads):
        import numpy as np
        import onnxruntime as ort

        self.np = np
        threads = groot["threads"] if groot.get("threads") is not None else threads
        iface = groot["interface"]
        self.width = int(iface["width"])
        self.pad = int(iface["pad_token_id"])
        self.image_token_id = int(iface["image_token_id"])
        self.image_positions = [int(p) for p in iface["image_positions"]]
        self.embodiment_id = int(iface["embodiment_id"])
        self.steps = int(iface["num_inference_timesteps"])
        self.buckets = int(iface["num_timestep_buckets"])
        self.sessions, self.names, self.types = {}, {}, {}
        for g in GROOT_ONNX_GRAPHS:
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
            try:
                s = ort.InferenceSession(groot["paths"][g], options,
                                         providers=["CPUExecutionProvider"])
            except Exception as exc:
                said = f"{type(exc).__name__}: {exc}"
                raise Refused(
                    f"ONNX Runtime could not load the export's {g} graph on its CPU execution "
                    f"provider: {said}",
                    {"kind": "accelerator", "accelerator": "cpu", "graph": g,
                     "error": said[-1500:]},
                ) from exc
            self.sessions[g] = s
            self.names[g] = [i.name for i in s.get_inputs()]
            self.types[g] = {i.name: i.type for i in s.get_inputs()}
        providers = sorted({p for s in self.sessions.values() for p in s.get_providers()})
        self.runtime = {"name": "onnxruntime", "api": "InferenceSession",
                        "providers": providers, "accelerator": "cpu",
                        "threads": threads, "graphs": list(GROOT_ONNX_GRAPHS)}
        self.seconds = {g: [] for g in GROOT_ONNX_GRAPHS}

    def _run(self, g, *arrays):
        import time

        np = self.np
        kinds = {"tensor(float)": np.float32, "tensor(int64)": np.int64,
                 "tensor(bool)": np.bool_, "tensor(int32)": np.int32}
        feeds = {n: np.ascontiguousarray(np.asarray(a).astype(kinds[self.types[g][n]]))
                 for n, a in zip(self.names[g], arrays, strict=True)}
        started = time.perf_counter()
        out = self.sessions[g].run(None, feeds)
        self.seconds[g].append(time.perf_counter() - started)
        return out

    def run(self, input_ids, pixel_values, position_ids, state, embodiment_id, noise):
        """GrootCandidate.run's contract: the action head's (1, action_horizon,
        max_action_dim) for one preprocessed observation and its noise."""
        np = self.np
        padded, positions, mask, pv = groot_glue(self, input_ids, pixel_values, position_ids,
                                                 embodiment_id)
        (emb,) = self._run("embed", padded)
        vision = self._run("vision", pv)
        (features,) = self._run("llm", emb, positions, *vision)
        prefix = self._run("head_prefix", features, mask, np.asarray(state, np.float32))
        x = np.asarray(noise, np.float32)
        dt = 1.0 / self.steps
        for k in range(self.steps):
            t = np.full((1,), int((k / float(self.steps)) * self.buckets), np.float32)
            (v,) = self._run("head_step", x, t, *prefix)
            x = (x + dt * np.asarray(v, np.float32)).astype(np.float32)
        return x


def groot_candidate(groot, threads):
    """The candidate a GR00T folder's runtime names: ONNX Runtime for `convert onnx`'s folder,
    LiteRT's CompiledModel for `convert litertlm`'s."""
    runtime = groot.get("runtime", "litert")
    if runtime == "onnx":
        return GrootOnnxCandidate(groot, threads)
    if runtime == "litert":
        return GrootCandidate(groot, threads)
    raise RuntimeError(f"no GR00T candidate for runtime {runtime!r}")


def groot_feeds(model, inputs):
    """What `GrootCandidate.run` takes, from the inputs GR00TN17.get_action receives: the
    position ids computed by LeRobot's own backbone helpers, as its forward computes them."""
    model_input = {k: inputs[k] for k in ("input_ids", "attention_mask", "pixel_values",
                                          "image_grid_thw")}
    backbone = model.backbone
    backbone._ensure_mm_token_type_ids(model_input)
    backbone._ensure_legacy_qwen3_position_ids(model_input)
    if int(inputs["input_ids"].shape[0]) != 1:
        raise RuntimeError("the export serves one observation at a time")
    return (inputs["input_ids"].cpu().numpy(),
            inputs["pixel_values"].detach().float().cpu().numpy(),
            model_input["position_ids"].cpu().numpy(),
            inputs["state"].detach().float().cpu().numpy(),
            inputs["embodiment_id"].cpu().numpy())


def groot_serve(candidate, served):
    """GR00TN17.get_action served by the export: same inputs, same noise (drawn as LeRobot draws
    it when none is given), the head's prediction returned as LeRobot's would be."""
    import torch
    from lerobot.policies.groot import groot_n1_7
    from transformers.feature_extraction_utils import BatchFeature

    def get_action(self, inputs, options=None, *, noise=None):
        if options is not None:
            raise RuntimeError("the export serves no real-time chunking options")
        if noise is None:
            noise = groot_n1_7.sample_noise(
                (1, self.config.action_horizon, self.config.max_action_dim),
                torch.device("cpu"), dtype=torch.float32)
        pred = candidate.run(*groot_feeds(self, inputs), noise.detach().float().cpu().numpy())
        served["calls"] = served.get("calls", 0) + 1
        return BatchFeature(data={"action_pred": torch.from_numpy(pred)})

    groot_n1_7.GR00TN17.get_action = get_action
    return get_action


def groot_camera_shape(feature):
    """(channels, height, width) of a VISUAL feature, whichever order config.json lists it in
    (a GR00T checkpoint lists (height, width, channels))."""
    shape = [int(x) for x in feature.shape]
    if len(shape) == 3 and shape[-1] in (1, 3) and shape[0] not in (1, 3):
        return [shape[2], shape[0], shape[1]]
    return shape


# The files of GR00T's processor model that LeRobot's processor reads (tokenizer, image and video
# processors, chat template): the Hub repository's weights are not fetched for it.
GROOT_PROCESSOR_FILES = ("*.json", "*.txt", "*.jinja", "*.py", "*.model", "*.tiktoken")


def groot_processor_revision(model):
    """The commit of `model` on the Hub that the processor files resolve to here: the snapshot
    huggingface_hub fetches its tokenizer_config.json into (the cached one when offline)."""
    from pathlib import Path

    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(model, "tokenizer_config.json")).parent.name


def groot_pin_processor(model, revision):
    """LeRobot builds GR00T's Qwen3-VL processor from the Hub id its preprocessor step names, at
    whatever that id's main is when the step is built (lerobot 0.7.0
    policies/groot/processor_groot.py:1330-1343, called at :2036). Build it from `model` at
    `revision` instead, a local snapshot of its processor files, so that every side and every
    host tokenizes with one processor; a step naming another model is refused."""
    from huggingface_hub import snapshot_download
    from lerobot.policies.groot import processor_groot

    original = processor_groot._build_n1_7_processor

    def build(model_name=processor_groot.GROOT_N1_7_BACKBONE_MODEL, **options):
        if model_name != model:
            raise RuntimeError(
                f"the preprocessor names processor model {model_name!r}; this run pinned {model!r}"
            )
        path = snapshot_download(
            model_name, revision=revision, allow_patterns=list(GROOT_PROCESSOR_FILES)
        )
        # LeRobot 0.7.1 passes `trust_remote_code` from the preprocessor step.
        return original(path, **options)

    processor_groot._build_n1_7_processor = build
    return build


def groot_prompt_tokens(pre, config, language):
    """The prompt length an instruction gets: the policy's preprocessor on a blank observation
    (every camera black, the state zero) with that instruction."""
    import torch

    batch = {}
    for key, feature in config.image_features.items():
        c, h, w = groot_camera_shape(feature)
        batch[key] = torch.zeros(1, c, h, w)
    batch["observation.state"] = torch.zeros(1, int(config.robot_state_feature.shape[0]))
    batch["task"] = [language]
    return int(pre(batch)["input_ids"].shape[1])


def groot_channels_first_check():
    """lerobot-eval's validate_checkpoint with every camera the checkpoint declares height x
    width x channels (GR00T's LIBERO checkpoint: [256, 256, 3]) shown to it channels first. It
    compares a camera by its first dimension, the channels of LeRobot's own channels-first
    features (lerobot 0.7.0 envs/utils.py:209-211), so it read 256 against the env's 3. Nothing
    else it checks changes."""
    import copy

    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.scripts import lerobot_eval

    original = lerobot_eval.validate_checkpoint

    def validate(descriptor, config, rename_map, **kwargs):
        shown = copy.copy(config)
        features = {}
        for name, feature in (config.input_features or {}).items():
            shape = tuple(feature.shape)
            if (feature.type is FeatureType.VISUAL and len(shape) == 3
                    and shape[-1] in (1, 3) and shape[0] not in (1, 3)):
                feature = PolicyFeature(type=feature.type, shape=(shape[2], shape[0], shape[1]))
            features[name] = feature
        shown.input_features = features
        return original(descriptor, shown, rename_map, **kwargs)

    lerobot_eval.validate_checkpoint = validate
    return validate
'''
GROOT_CANDIDATE_SOURCE: Final = GROOT_LOADER_SOURCE + _GROOT_CANDIDATE

_GROOT_OFFLINE_SOURCE: Final = r'''
"""Offline action comparison for a GR00T N1.7 LiteRT folder: the reference policy against its four
graphs, same preprocessed observation, same noise.

Reads JSON {policy, groot: {paths, accelerator, threads, interface}, dataset: {...}, episodes,
tasks, seed, threads, report} from argv[1] and writes the report vla_verify reads for every VLA
folder (`offline_summary`). A prompt the export cannot take whole, a dataset that is not the
split's, or a graph the accelerator cannot compile is {"error", "refusal": {"kind", ...}} and
exit 3. `check_metadata` is vla_dataset.DATASET_CHECK_SOURCE, put ahead of this source with the
candidate's (`GROOT_CANDIDATE_SOURCE`).
"""
import hashlib
import importlib.metadata
import json
import sys
import time
from pathlib import Path

REFUSED_EXIT = 3
VERSIONED = ("lerobot", "torch", "transformers", "diffusers", "ai-edge-litert", "numpy")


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
    """One seed per sample, from the split's seed and the frame's place in the dataset (the
    SmolVLA runner's own rule)."""
    digest = hashlib.sha256(f"{seed}:{episode}:{frame}".encode()).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def dataset_refusal(meta, expected):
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
    from lerobot.policies.groot import groot_n1_7

    started = time.monotonic()
    ds = spec["dataset"]
    meta = LeRobotDatasetMetadata(ds["repo_id"], root=ds["root"], revision=ds["revision"])
    found, refusal = dataset_refusal(meta, ds)
    if refusal is not None:
        raise refusal

    torch.set_num_threads(spec["threads"])
    policy = groot_load(spec["policy"])
    config = policy.config
    cpu = {"device_processor": {"device": "cpu"}}
    pre, post = make_pre_post_processors(policy_cfg=config, pretrained_path=spec["policy"],
                                         preprocessor_overrides=cpu, postprocessor_overrides=cpu)
    candidate = groot_candidate(spec["groot"], spec["threads"])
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

    model = policy._groot_model
    gcfg = model.config
    action_dim = config.action_feature.shape[0]
    original = groot_n1_7.GR00TN17.get_action
    served_state = {"calls": 0}
    served = groot_serve(candidate, served_state)
    groot_n1_7.GR00TN17.get_action = original
    tokens = {}

    samples, skipped, nonfinite = [], 0, {"reference": [], "candidate": []}
    for row in rows:
        item = dataset[row]
        episode, frame, task = int(item["episode_index"]), int(item["frame_index"]), item["task"]
        batch = pre(default_collate([item]))
        tokens.setdefault(task, int(batch["input_ids"].shape[1]))
        if tokens[task] > width:
            raise Refused(
                f"the prompt of {task!r} is {tokens[task]} tokens; the export takes {width}",
                {"kind": "width", "width": width, "over": {task: tokens[task]}},
            )
        generator = torch.Generator().manual_seed(noise_seed(spec["seed"], episode, frame))
        noise = torch.randn((1, gcfg.action_horizon, gcfg.max_action_dim), generator=generator,
                            dtype=torch.float32)
        policy.reset()
        groot_n1_7.GR00TN17.get_action = original
        ref = policy.predict_action_chunk(clone(batch), noise=noise.clone())[0].double()
        policy.reset()
        groot_n1_7.GR00TN17.get_action = served
        cand = policy.predict_action_chunk(clone(batch), noise=noise.clone())[0].double()
        groot_n1_7.GR00TN17.get_action = original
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
        truth = item["action"].double()
        valid = ~item["action_is_pad"].bool()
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
        "chunk_size": chunk,
        "num_steps": int(gcfg.num_inference_timesteps),
        "action_dim": action_dim,
        "action_names": names if isinstance(names, list) else None,
        "camera_inputs": list(config.image_features),
        "tokens": tokens,
        "rows": len(rows),
        "skipped": skipped,
        "onnx_calls": served_state["calls"],
        "runtime": {**candidate.runtime, "graph_seconds_median": seconds},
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

# The dataset check first, so that `check_metadata` is defined when `main` runs.
OFFLINE_SCRIPT: Final = (
    DATASET_CHECK_SOURCE
    + vl.EMBEDDING_TABLES_SOURCE
    + GROOT_CANDIDATE_SOURCE
    + _GROOT_OFFLINE_SOURCE
)
