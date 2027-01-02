"""`convert litertlm` for a VLA policy: SmolVLA's `sample_actions` as one LiteRT graph per recipe.

LiteRT is the VLA path's main format; `convert onnx` (`vla_convert`) is the other. Nothing chooses
it but what `--model` is: `convert litertlm --model <VLA policy>` lands here
(`vla_dataset.is_vla_policy`).

What the graph is: the same function `vla_convert` exports to ONNX -- a wrapper around
`VLAFlowMatching.sample_actions`, the prefix pass, the KV cache and every flow-matching step
inside, the noise an input, the language at the policy's own `tokenizer_max_length` -- converted by
`litert_torch.convert` (litert-torch 0.11.1, `enable_x64=False`) into one `.tflite` with the
signature `serving_default`. Its inputs keep litert-torch's names, `args_0` ... in the order the
wrapper takes them (one image per camera, the image mask, the language tokens and mask, the state,
the noise), and its output is `output_0`; `convert.json`'s interface names each one's role.
`enable_x64=False` turns the int64 language tokens into int32 at the boundary (litert-torch's own
warning, "downcasts 64-bit model I/O to 32-bit"), so the graph takes int32 tokens.

The conversion needs the rewrites in `PATCHES`, applied in the export process only and never to
the policy a user runs. The probe behind them (2026-12-09, an M5 Pro Mac, litert-torch 0.10.0,
torch 2.14.1, transformers 5.22.2, `lerobot/smolvla_base`) listed every aten op litert-torch had
no lowering for and every dtype the converter refused; after the first five, the one graph
converted and ran in LiteRT's CompiledModel on the CPU within max |Δ| 8.8e-6 (mean 3.2e-7) of the
patched torch model. Three of those are the same arithmetic written in ops that lower; two compute
in float32 what LeRobot and transformers compute in float64, which TFLite has no kernels for: the
vision patch fractions and the timestep embedding. The other four make the graph one LiteRT's
GPU delegate takes whole (every tensor at most 4-D, no BROADCAST_TO, CUMSUM over float, no SUM of
constants): with them the fp32 file of lerobot/smolvla_libero compiled on the Metal GPU with no
CPU in the accelerator set and was fully accelerated (2026-12-10). Each run measures what the
rewrites changed: the torch policy with and without them on the same seeded inputs and noise
(`patches.effect` in the report). The parity reference is the patched torch model, so parity
measures the conversion and the rewrites' effect is beside it. On `lerobot/smolvla_base`
(2026-12-10, a Mac mini) that effect was max |Δ| 3.1e-6 over the action columns, and each recipe's
parity is in docs/notes/vla.md.

Recipes are the LLM path's (`litetune.recipes`), applied as litert-torch 0.10.0's `export_hf`
applied them to a .litertlm (`export_lib.quantize_model`): litert-quantizer's `Quantizer` on
the float file, a recipe defined by litetune as its rules, any other name as the quantizer's own
recipe function of that name. A name the quantizer cannot build is that recipe's failure, with
the quantizer's error. `fp32` is no quantization. The three other precision names stand for VLA
recipes (`ALIASES`), each the LLM's with one change, one file for every backend; the LLM recipes
stay reachable by their full names.

`fp16` is `VLA_FP16`, weight_only_wf16_fc_afp32: litetune's weight_only_wf16_afp32 without its
EMBEDDING_LOOKUP rule. LiteRT's Metal GPU delegate refused the float16 embedding table
("EMBEDDING_LOOKUP: Empty quantization params"); with the table left float32 the file of
lerobot/smolvla_libero ran on the GPU fully accelerated (ai-edge-litert 2.3.0, 2026-12-10).

`int8` is `VLA_INT8`, dynamic_wi8_flat16_afp32: dynamic_wi8_afp32, then float16 for the weights of
every fully connected op that takes a 3-D input and gives a 2-D output (the script reads them off
the float graph and records them; 22 weights, 59 ops on lerobot/smolvla_libero). The Metal GPU
delegate cannot build such an op as dynamic int8 ("Unable to parse bc coord for BATCH axis"; a
one-op model reproduces it, and quantizing every other fully connected op does not); with those
weights in float16 the file ran on the GPU fully accelerated.

`int4` differs: it is made total. litetune's dynamic_wi4b32_emb8_afp32, the LLM's int4 up to
0.11.2 (fully connected weights int4 in blocks of 32, embeddings int8), stops on SmolVLA:
"Quantized dimension 720 in tensor shape (720, 720) is not divisible by block size 32"
(lerobot/smolvla_base, 2026-12-10). litert-quantizer 0.12.0 offers no block below 32, XNNPACK
takes blocks that are multiples of 32, and 720 is a multiple of none of 32, 64, 128 or 256. So on
the VLA path `int4` is `VLA_INT4`, dynamic_wi4b32_fc4_emb8_afp32: the LLM rules, then int4
channelwise (one scale a row) for every fully connected op whose weight's input dimension is not
a multiple of 32 or is a single block of 32 -- lists the script reads off the float graph's
shapes, not off names, and records. On lerobot/smolvla_base the first is 66 weights, all 720 wide
on the input side (the action expert's projections and MLP, and action_out_proj and
action_time_mlp_out), each used by the ten Euler steps: 660 ops. Every linear weight of the file
is int4, in blocks or channelwise; the embedding table is int8 channelwise; convolutions, position
tables, norms and biases stay float32. The audit fails a file holding any other linear weight.

Where a split to calibrate on is found, every linear weight is computed by GPTQ on the grid its
rule writes: the block-32 ones on the blockwise grid (`gptq_core.gptq`), the channelwise ones on
one bf16 scale a row with integers in [-7, 7], the grid the quantizer's min-max channelwise int4
reads back to the same integers and scale (`gptq_core.gptq_rows`, `minmax_rows`). Where the export
environment sees a GPU, their scales, biases and norms are then tuned to the float policy's
actions (`vla_int4_tune`, `int4_tuned`).

Each recipe's file is run in CompiledModel on the CPU against the patched torch model on
`PARITY_INPUTS` seeded random inputs with the same noise, over the action columns, and recorded
with no threshold, as on the ONNX path. Its flatbuffer is audited: every tensor's type, the
constant tensors' types and bytes, the quantized and the blockwise tensors and the operators, and
a file whose weights contradict its recipe fails ("requested int8, wrote float", the failure
arXiv 2609.14146 found in another tool's int8 export).

Each recipe's folder, `<output-dir>/<recipe as given>/`, holds `model.tflite`, the policy's
processor files (`vla_dataset.processor_files`) and `convert.json` with `"format": "litert"`;
`verify`, scored by action, measures it (`vla_verify`). Publishing is as on the ONNX path: staged
under the output folder, every file hashed and searched for a local path, moved into place in one
rename that refuses an existing destination.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Final, NoReturn, TypeGuard

from litetune import devices, envs, int4_gptq, recipes, vla_int4_tune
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
from litetune.owned import output_root
from litetune.vla_convert import (
    PARITY_INPUTS,
    PARITY_SEED,
    POLICY_SUBDIR,
    PolicySource,
    _reason,
    copy_exclusive,
    interface_block,
    raw_interface_problem,
    resolve_policy,
)
from litetune.vla_convert import _source_block as source_block
from litetune.vla_dataset import (
    CONVERT_RECORD_NAME,
    DATASET_CHECK_SOURCE,
    DIRECTION,
    RECORD_NAME,
    VlaError,
    VlaSplit,
    _json_object,
    owner_folder_read,
    read_split,
    split_dataset_spec,
)

logger = logging.getLogger(__name__)

VLA_LITERT_SCHEMA: Final = "litetune.convert.vla-litert/1"
FORMAT: Final = "litert"
COMMAND: Final = "convert litertlm"
SCRIPT_NAME: Final = "vla_litert_export.py"
MODEL_FILE: Final = "model.tflite"
SIGNATURE: Final = "serving_default"
OUTPUT_NAME: Final = "output_0"
FLOAT_DIR: Final = "_float"
RESERVED: Final = frozenset(n.casefold() for n in (MODEL_FILE, CONVERT_RECORD_NAME))
# A bound on the whole script, not a measurement of it, and one that costs every recipe of the run
# when it passes. The probe's conversion alone took 224 s on an M5 Pro Mac (2026-12-09), and int4's
# GPTQ step 4798 s on a Mac mini's CPU (MEASUREMENTS.md, "int4 with int8 layers", the recipe of
# 0.13 that kept some layers at int8).
DEFAULT_TIMEOUT_S: Final = 8 * 3600

REQUEST_CHECK: Final = "vla litert request"
ENV_CHECK: Final = "vla litert environment"
OUTPUT_CHECK: Final = "vla litert output folder"
EXPORT_CHECK: Final = "vla litert export"
INTERFACE_CHECK: Final = "vla litert interface"
BUILD_CHECK: Final = "vla litert build {recipe}"
PARITY_CHECK: Final = "vla litert parity {recipe}"
AUDIT_CHECK: Final = "vla litert dtype audit {recipe}"
FOLDER_CHECK: Final = "vla litert folder {recipe}"
PUBLISH_CHECK: Final = "vla litert publish {recipe}"
INT4_CHECK: Final = "vla litert int4 weights {recipe}"

# Phases of the script that are statements about the policy or the graph, not the environment.
MODEL_PHASES: Final = frozenset({"patch", "export", "quantize", "compile", "parity"})

# The VLA path's precisions (module docstring). Each is the LLM path's recipe with one change, the
# same file for every backend:
# - int4: the LLM's int4 rules, plus int4 channelwise (one scale a row) for the fully connected
#   weights a block of 32 does not divide (the quantizer refuses them in blocks) and for those
#   whose input dimension is one block (LiteRT 2.3.0's Metal delegate refuses a blockwise weight of
#   a single block with constant_tensor_sharing: "Linear layout can not have more than one
#   non-linear dimension", 2026-12-12). Channelwise int4 fully connected weights 720 and 4,304
#   wide compiled on XNNPACK and on the Metal GPU, with and without constant_tensor_sharing, fully
#   accelerated, the GPU within 1.1e-5 of the file's own dequantized weights (ai-edge-litert
#   2.4.1, one-op models, 2026-12-30);
# - int8: the quantizer's dynamic_wi8_afp32, plus float16 for the weights of the fully
#   connected ops that take a 3-D input and give a 2-D output (LiteRT's Metal GPU delegate cannot
#   build those as dynamic int8: "Unable to parse bc coord for BATCH axis", 2026-12-10);
# - fp16: litetune's weight_only_wf16_afp32 without its EMBEDDING_LOOKUP rule (the Metal GPU
#   delegate refuses a float16 embedding table: "EMBEDDING_LOOKUP: Empty quantization params").
VLA_INT4: Final = "dynamic_wi4b32_fc4_emb8_afp32"
LLM_INT4: Final = "dynamic_wi4b32_emb8_afp32"
VLA_INT8: Final = "dynamic_wi8_flat16_afp32"
LLM_INT8: Final = "dynamic_wi8_afp32"
VLA_FP16: Final = "weight_only_wf16_fc_afp32"
LLM_FP16: Final = "weight_only_wf16_afp32"
INT4_BLOCK: Final = 32
ALIASES: Final[Mapping[str, str]] = {
    **recipes.ALIASES,
    "fp16": VLA_FP16,
    "int8": VLA_INT8,
    "int4": VLA_INT4,
}
VLA_RECIPES: Final = frozenset({VLA_INT4, VLA_INT8, VLA_FP16})
_INT4_CHANNELWISE: Final[Mapping[str, Any]] = {
    "weight_tensor_config": {
        "num_bits": 4,
        "symmetric": True,
        "granularity": "CHANNELWISE",
        "dtype": "INT",
    },
    "compute_precision": "INTEGER",
    "explicit_dequantize": False,
    "skip_checks": False,
    "min_weight_elements": 0,
}
# The rules appended for those weights; each regex is generated by the script from the float graph
# (one alternation of the ops' scopes, each anchored as `^<scope>;$`: litert-quantizer matches a
# rule's regex with re.search against the op's scope). Every op of a chosen weight is in it: the
# quantizer stops on one weight given two configurations.
UNALIGNED_INT4_RULE: Final[Mapping[str, Any]] = {
    "regex": "<generated: the FULLY_CONNECTED ops whose weight's input dimension is not a "
    f"multiple of {INT4_BLOCK}>",
    "operation": "FULLY_CONNECTED",
    "algorithm_key": "min_max_uniform_quantize",
    "op_config": dict(_INT4_CHANNELWISE),
}
SINGLE_BLOCK_INT4_RULE: Final[Mapping[str, Any]] = {
    "regex": "<generated: the FULLY_CONNECTED ops whose weight's input dimension is one block, "
    f"{INT4_BLOCK}>",
    "operation": "FULLY_CONNECTED",
    "algorithm_key": "min_max_uniform_quantize",
    "op_config": dict(_INT4_CHANNELWISE),
}
FLATTENING_FP16_RULE: Final[Mapping[str, Any]] = {
    "regex": "<generated: the FULLY_CONNECTED ops of every weight one of whose ops takes a 3-D "
    "input and gives a 2-D output>",
    "operation": "FULLY_CONNECTED",
    "algorithm_key": "float_casting",
    "op_config": {
        "weight_tensor_config": {"num_bits": 16, "dtype": "FLOAT"},
        "compute_precision": "FLOAT",
        "explicit_dequantize": False,
        "skip_checks": False,
        "min_weight_elements": 0,
    },
}
# A recipe whose last rules the script generates, in order: which weights each selects, and the
# rule. The selections of one recipe are disjoint (an unaligned weight is never one block).
GENERATED: Final[Mapping[str, tuple[tuple[str, Mapping[str, Any]], ...]]] = {
    VLA_INT4: (("unaligned", UNALIGNED_INT4_RULE), ("single_block", SINGLE_BLOCK_INT4_RULE)),
    VLA_INT8: (("flattening", FLATTENING_FP16_RULE),),
}


# int4 by GPTQ (module docstring): GPTQ calibrates on CALIBRATION_FRAMES frames of the split's
# training episodes, drawn with CALIBRATION_SEED evenly over the tasks, from two episodes of each
# task and no fewer than CALIBRATION_EPISODES in all (`calibration_batches`), each through the
# policy's own preprocessor and `predict_action_chunk`, the path the graph is.
CALIBRATION_FRAMES: Final = 256
CALIBRATION_EPISODES: Final = 32
MIN_CALIBRATION_FRAMES: Final = 16
# Frames run through the policy together; a Hessian is a sum over input rows, so it does not
# change with them (`joined_batches` checks the policy's own output does not either).
CALIBRATION_BATCH: Final = 16
CALIBRATION_SEED: Final = 0
# The int4 rule for the weights of the GPTQ float file that are not on the grid (the
# converter built them from a layer's weight): the LLM int4's own fully connected rule, appended
# after the readback rules with a regex the script generates (`off_grid_fully_connected`).
OFF_GRID_REGEX: Final = (
    "<generated: the FULLY_CONNECTED ops of the GPTQ float file whose weight the readback cannot "
    "read: not on the int4 grid>"
)


def off_grid_rule() -> dict[str, Any]:
    """The LLM int4's fully connected rule (its rules file), with the generated placeholder."""
    rules = recipes.definition_of(LLM_INT4) or []
    rule = next(r for r in rules if r.get("operation") == "FULLY_CONNECTED")
    return {**rule, "regex": OFF_GRID_REGEX}


FROM_FLAG: Final = int4_gptq.FROM_FLAG
FROM_TUNE: Final = int4_gptq.FROM_TUNE
GPTQ_FLOAT_DIR: Final = "_float_gptq"
# The keys a multi-graph script's answer carries while it is still building (`recipes_then_int4`):
# the int4 recipes by GPTQ not answered yet, and the other recipes not answered yet; the ONNX
# scripts' `recipes_in_turn` writes the second alone. The host reads such an answer after a timeout
# or a kill (`answer_before_gptq`).
PENDING_INT4: Final = "pending_int4"
PENDING_RECIPES: Final = "pending_recipes"
# The phase of a recipe the script ended before it answered: not the policy's.
NOT_BUILT_PHASE: Final = "ended"


def resolve(recipe: str) -> str:
    """The recipe a name stands for on the VLA path: `recipes.resolve`, but the precision names
    stand for the VLA recipes (`ALIASES`)."""
    return ALIASES.get(recipe, recipe)


def source_of(recipe: str) -> str:
    resolved = resolve(recipe)
    return recipes.LITETUNE if resolved in VLA_RECIPES else recipes.source_of(resolved)


# The file a policy's GPTQ graphs are quantized with, in its staging folder (`readback_rules`).
READBACK_RULES_NAME: Final = "readback_rules.json"


def readback_base() -> list[dict[str, Any]] | None:
    """The language model's int4 readback rules a policy's GPTQ file is quantized with: without
    the output-projection rule, which is not a policy's; None where that recipe has none."""
    rules = recipes.readback_definition(LLM_INT4)
    return None if rules is None else recipes.without_head_rule(rules)


def readback_rules(folder: Path) -> Path | None:
    """`readback_base` written into `folder` for a policy's script, every policy's the same
    (SmolVLA, π0.5, GR00T), and the same rules its report records (`definition_of`); None where
    there are none."""
    base = readback_base()
    if base is None:
        return None
    path = folder / READBACK_RULES_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(base, indent=2), encoding="utf-8")
    return path


def definition_of(recipe: str, readback: bool = False) -> list[dict[str, Any]] | None:
    """The rules recorded for a recipe. A VLA recipe's: its base's rules (a toolchain recipe as
    `{"toolchain_recipe": name}`) and, for a generated one, the rule whose regex the script's
    answer fills in (`recipe_rules`). `readback`: int4's with the LLM's readback rules as its
    base, the rules a file of GPTQ's weights is quantized with (`recipes.readback_recipe`)."""
    resolved = resolve(recipe)
    if resolved == VLA_FP16:
        rules = recipes.definition_of(LLM_FP16) or []
        return [r for r in rules if r.get("operation") != "EMBEDDING_LOOKUP"]
    if resolved == VLA_INT4:
        # The language model's head rule is not a policy's: its rules stay as they were.
        base = readback_base() if readback else recipes.definition_of(LLM_INT4)
        return [
            *(base or []),
            dict(UNALIGNED_INT4_RULE),
            dict(SINGLE_BLOCK_INT4_RULE),
        ]
    if resolved == VLA_INT8:
        return [{"toolchain_recipe": LLM_INT8}, dict(FLATTENING_FP16_RULE)]
    return recipes.definition_of(resolved)


def recipe_rules(
    recipe: str,
    generated: Any,
    readback: bool = False,
    off_grid: Any = None,
) -> list[dict[str, Any]] | None:
    """The rules a recipe was quantized with: `definition_of`, with each generated regex the
    script reported in place of its placeholder, a generated rule no weight needed left out (the
    script did not append it), the placeholder kept where the script reported nothing, and the
    off-grid rule appended last, as the script applied it."""
    rules = definition_of(recipe, readback)
    if rules is None or resolve(recipe) not in GENERATED:
        return rules
    n = len(GENERATED[resolve(recipe)])
    if isinstance(generated, list) and len(generated) == n:
        out = list(rules[:-n])
        for got, rule in zip(generated, rules[-n:], strict=True):
            regex = got.get("regex") if isinstance(got, dict) else None
            if regex:
                out.append({**rule, "regex": regex})
            elif not (isinstance(got, dict) and got.get("ops") == []):
                out.append(rule)
    else:
        out = list(rules)
    off_regex = off_grid.get("regex") if isinstance(off_grid, dict) else None
    if readback and off_regex:
        out.append({**off_grid_rule(), "regex": off_regex})
    return out


def quantizer_argument(recipe: str) -> str | list[dict[str, Any]] | None:
    """What the script hands litert-quantizer: None for no quantization, a rules file, the
    quantizer's own recipe name, or (`VLA_FP16`) the rules themselves. A generated recipe starts
    from its base: the LLM int4 rules file, or dynamic_wi8_afp32."""
    resolved = resolve(recipe)
    if resolved == recipes.NO_QUANTIZATION:
        return None
    if resolved == VLA_FP16:
        return definition_of(VLA_FP16)
    base = {VLA_INT4: LLM_INT4, VLA_INT8: LLM_INT8}.get(resolved, resolved)
    return recipes.toolchain_argument(base)


# The constant tensors a recipe's weights must be written as, keyed by the recipe it resolves to
# (`resolve`): the quantizer's own recipe functions (`recipe.py`), the two
# litetune defines (`litetune/recipes/*.json`) and the VLA recipes. `None` is no quantization: no
# quantized and no 16-bit float constant may be in the file. A recipe not named here must hold at
# least one quantized or 16-bit float constant.
EXPECTED_WEIGHTS: Final[Mapping[str, str | None]] = {
    recipes.NO_QUANTIZATION: None,
    "weight_only_wf16_afp32": "FLOAT16",
    "dynamic_wi8_afp32": "INT8",
    "weight_only_wi8_afp32": "INT8",
    "dynamic_wi4_afp32": "INT4",
    "weight_only_wi4_afp32": "INT4",
    "dynamic_wi4b32_afp32": "INT4",
    LLM_INT4: "INT4",
    VLA_INT4: "INT4",
    VLA_INT8: "INT8",
    VLA_FP16: "FLOAT16",
}
# The recipes whose int4 weights are written in blocks: the file must hold blockwise INT4 tensors
# (TFLite's BlockwiseQuantization details), not only channelwise ones.
BLOCKWISE: Final = frozenset({"dynamic_wi4b32_afp32", LLM_INT4, VLA_INT4})
NARROW_DTYPES: Final = ("FLOAT16", "INT8", "INT4", "UINT8", "INT16")

# The rewrites the conversion needs, in the order the script applies them. `effect` is what the
# probe measured; every run measures it again (`patches.effect` in the report).
PATCHES: Final = (
    {
        "name": "smolvlm_vision_position_ids",
        "where": "transformers.models.smolvlm.modeling_smolvlm.SmolVLMVisionEmbeddings.forward",
        "why": "torch.bucketize has no litert-torch lowering (`Lowering not found: "
        "aten.bucketize.Tensor`), nor has the boolean index assignment after it",
        "how": "bucketize(x, b, right=True) as the count of boundaries <= x, the boolean index "
        "assignment as torch.where",
        "effect": "the same arithmetic",
    },
    {
        "name": "smolvlm_patch_fractions_float32",
        "where": "transformers.models.smolvlm.modeling_smolvlm.SmolVLMVisionEmbeddings.forward",
        "why": "1/nb_patches is computed in float64, which TFLite has no kernels for",
        "how": "the patch fractions in float32 (the same replacement forward as above)",
        "effect": "not measured on its own; the rewrites together are (patches.effect)",
    },
    {
        "name": "apply_rope",
        "where": "lerobot.policies.smolvla.smolvlm_with_expert.apply_rope",
        "why": "torch.empty_like followed by slice assignment does not lower",
        "how": "the two rotated halves joined with torch.cat",
        "effect": "the same arithmetic",
    },
    {
        "name": "conv2d_valid_padding",
        "where": "every torch.nn.Conv2d of the policy with padding='valid'",
        "why": "padding='valid' traces to aten.conv2d.padding, which has no litert-torch lowering",
        "how": "padding=(0, 0), what 'valid' means",
        "effect": "the same arithmetic",
    },
    {
        "name": "timestep_embedding_float32",
        "where": "lerobot.policies.smolvla.modeling_smolvla.create_sinusoidal_pos_embedding",
        "why": "LeRobot builds the sinusoidal timestep table and multiplies by it in float64 on "
        "the CPU; TFLite has no float64 pow or division",
        "how": "the frequency table computed on the host in float64 and folded into the graph as "
        "a float32 constant, the product, sine and cosine in float32",
        "effect": "the embedding moves by up to 1.0e-4 at the ten timesteps 1.0 ... 0.1 "
        "(lerobot/smolvla_base: width 720, periods 4e-3 to 4.0; float32 rounding of arguments up "
        "to ~1570 rad); the actions, with all the rewrites, by what patches.effect records "
        "(probe: 8.3e-7 on one input)",
    },
    # The four below are for LiteRT's GPU delegate, which refused the graph without them
    # (ai-edge-litert 2.3.0, Metal, lerobot/smolvla_libero, 2026-12-10): "RESHAPE: Tensor
    # dimensions must be less than 5" (412 ops), BROADCAST_TO "Operation is not supported" (219),
    # CUMSUM "Input/output must be float type" (1) and SUM "Expected 1 const input tensor(s), but
    # node has 2" (1). The CPU runs the graph either way.
    {
        "name": "smolvlm_full_grid_position_ids",
        "where": "transformers.models.smolvlm.modeling_smolvlm.SmolVLMVisionTransformer.forward",
        "why": "SmolVLA always calls the vision tower without a patch mask, so transformers builds "
        "an all-ones mask inside the graph and sums it: a SUM whose inputs are both constant, "
        "which the GPU delegate refuses",
        "how": "when the tower is called without a mask, the position ids of the full patch grid "
        "are computed once on the host by transformers' own formula and folded in as a constant",
        "effect": "the same position ids",
    },
    {
        "name": "grouped_query_attention_4d",
        "where": "lerobot.policies.smolvla.smolvlm_with_expert.SmolVLMWithExpertModel"
        ".eager_attention_forward",
        "why": "LeRobot repeats each key/value head for its query group through a 5-D expand and "
        "reshape; the GPU delegate takes no tensor above 4-D and no BROADCAST_TO",
        "how": "the query heads of one key/value head are stacked along the sequence instead "
        "(batch, kv heads, groups x queries, head dim), so each key/value head is used once, "
        "the mask repeated per group by concatenation; the same dot products and softmax rows",
        "effect": "the same arithmetic in another order of operands",
    },
    {
        "name": "expand_by_matmul",
        "where": "torch.Tensor.expand and expand_as, called from lerobot or transformers code "
        "inside VLAFlowMatching.sample_actions",
        "why": "an expand that reaches the graph becomes BROADCAST_TO, which the GPU delegate does "
        "not take (the image masks, the timestep embedding, the prefix pad mask)",
        "how": "each size-1 dimension widened by a matmul with a row of ones, in float32, and cast "
        "back to the tensor's dtype: x * 1.0 summed over one term, exact for float32, booleans "
        "and integers below 2**24, except that a negative zero comes back as zero",
        "effect": "the same values",
    },
    {
        "name": "cumsum_float32",
        "where": "torch.cumsum called from lerobot code inside VLAFlowMatching.sample_actions",
        "why": "LeRobot sums the boolean pad mask into position ids; the GPU delegate takes "
        "CUMSUM over float only",
        "how": "the cumulative sum in float32 and cast to int64, what torch.cumsum of a boolean "
        "returns; exact below 2**24 (the prefix is a few hundred tokens)",
        "effect": "the same position ids",
    },
)

NOT_VERIFIED: Final = (
    "convert checks that the graph is the policy's function on random inputs; what it costs in "
    "task terms is measured by `litetune verify --model <folder> --reference <tune output> "
    "--data <split.json>`, scored by action"
)
CPU_ONLY: Final = (
    "the parity run used LiteRT's CompiledModel with the CPU accelerator; the GPU and NPU "
    "accelerators were not run here (verify --backend gpu|npu runs them)"
)
RANDOM_INPUTS: Final = (
    "parity inputs are seeded random tensors (images in [-1, 1], token ids below 1000, a "
    "random language length), not observations from a dataset"
)
PATCHED_REFERENCE: Final = (
    "parity is against the torch policy with the conversion's rewrites applied; what the rewrites "
    "themselves changed is measured separately (patches.effect)"
)
PATH_LEFT_OUT: Final = (
    "a note that named a local path was left out of this report; the run's own result has it"
)
PUBLISH_WHERE: Final = (
    "this report is written before the folder is published; the publish check is in the run's "
    "own result"
)


class VlaLitertConvertError(VlaError):
    """A VLA `convert litertlm` request that cannot be run as asked; said before anything runs."""


_RECIPE_NAME = r"[A-Za-z0-9][A-Za-z0-9_.-]*"


def recipe_problem(names: Sequence[str]) -> str | None:
    """Why `names` cannot be built for a VLA policy, or None. No default, as on the LLM path."""
    import re

    if not names:
        aliases = ", ".join(f"{a} = {r}" for a, r in ALIASES.items())
        return (
            "convert litertlm needs --recipe for a VLA policy, and there is no default: what a "
            f"recipe costs is verify's to measure. A precision name stands for a recipe: {aliases}"
        )
    for name in names:
        if not re.fullmatch(_RECIPE_NAME, name):
            return (
                f"--recipe {name!r} is not a recipe name: it names the output folder, so it "
                "must start with a letter or digit and hold only letters, digits, '_', '.' and '-'"
            )
    return None


# -- the request ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class VlaLitertExportRequest:
    model: str
    output_dir: Path
    recipes: tuple[str, ...]
    timeout_s: int = DEFAULT_TIMEOUT_S
    auto_provision: bool = True
    # The CPU threads of the parity runs; None is every CPU this machine reports, or one on a CPU
    # with SME2 (`devices.runtime_cpu_threads`).
    threads: int | None = None
    # None is `envs.VLA_LITERT_EXPORT`; tests hand in an environment of their own.
    env: envs.StageEnv | None = None
    # The split whose training episodes GPTQ calibrates int4 on (`--calibration-data`); None is
    # the split `tune` recorded (`calibration_for`).
    calibration_data: Path | None = None

    def __post_init__(self) -> None:
        cleaned: list[str] = []
        for recipe in self.recipes:
            name = recipe.strip()
            if name not in cleaned:
                cleaned.append(name)
        problem = recipe_problem(cleaned)
        if problem:
            raise VlaLitertConvertError(problem)
        if not isinstance(self.timeout_s, int) or isinstance(self.timeout_s, bool):
            raise VlaLitertConvertError(
                f"--timeout-s must be a whole number, not {self.timeout_s!r}"
            )
        if self.timeout_s <= 0:
            raise VlaLitertConvertError(f"--timeout-s must be positive, not {self.timeout_s}")
        object.__setattr__(self, "recipes", tuple(cleaned))
        object.__setattr__(self, "output_dir", output_root(self.output_dir))
        if self.calibration_data is not None:
            object.__setattr__(self, "calibration_data", Path(self.calibration_data))

    @property
    def stage_env(self) -> envs.StageEnv:
        return self.env if self.env is not None else envs.VLA_LITERT_EXPORT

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
            "calibration_data": (
                str(self.calibration_data) if self.calibration_data is not None else None
            ),
            "environment": {"name": env.name, "identity": env.identity},
        }


# -- int4 by GPTQ ---------------------------------------------------------------------------------


def gptq_applies(recipe: str) -> bool:
    """Whether `recipe` is the VLA int4, whose block-32 weights GPTQ computes."""
    return resolve(recipe) == VLA_INT4


def named_int4_caveat(resolved: str) -> str | None:
    """The caveat of a block-32 int4 recipe asked for by its own name (one with readback rules,
    `recipes.readback_recipe`) that is not the VLA int4 (`gptq_applies`): the quantizer rounds
    its weights to nearest. None for any other recipe."""
    if resolved == VLA_INT4 or recipes.readback_recipe(resolved) is None:
        return None
    return int4_gptq.rounded_caveat(
        f"{resolved} is asked for by its own name, and GPTQ computes the weights of int4 "
        f"({VLA_INT4}) alone"
    )


@dataclass(frozen=True)
class Calibration:
    """The split GPTQ calibrates on and how it was found, or why there is none. Recorded by name
    and digest, never by path: the folder's report names no local path."""

    split: VlaSplit | None
    origin: str | None
    detail: str
    sha256: str | None = None
    # Where the split file is: never recorded, only left out of the report (`local_paths`).
    path: Path | None = None
    # No split because the policy is not a tune output: `with_training_split` may make one from
    # the dataset the policy's train_config.json names.
    untuned: bool = False
    # What `with_training_split` tried and could not use: its work folder and the dataset it gave
    # prepare, never recorded, only left out of the report (`local_paths`).
    tried: tuple[Path | str, ...] = ()
    # Set when the policy names its training dataset and no split could be made of it: the
    # outcome of the check int4 gets in place of a file (`int4_refusal`), failed or could not
    # check, never rounded to nearest in GPTQ's place.
    refused: Outcome | None = None

    def local(self) -> list[Path | str]:
        """The local paths the report must not name: the split file and its dataset root, and
        what `with_training_split` tried."""
        found: list[Path | str] = [self.path] if self.path is not None else []
        found += [t for t in self.tried if Path(t).is_absolute()]
        if self.split is not None and self.split.local_path:
            found.append(self.split.local_path)
        return found

    def as_dict(self) -> dict[str, Any]:
        split = self.split
        return {
            "origin": self.origin,
            "detail": self.detail,
            "split": (
                {
                    "name": split.path.name,
                    "sha256": self.sha256,
                    "repo_id": split.repo_id,
                    "revision": split.revision,
                    "train_episodes": len(split.train_episodes),
                }
                if split is not None
                else None
            ),
        }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def calibration_for(request: VlaLitertExportRequest) -> Calibration:
    """`calibration_of` the request's `--model` and `--calibration-data`."""
    return calibration_of(request.model, request.calibration_data)


def calibration_of(
    model_name: str, given: Path | None, none_given: str = f"no {FROM_FLAG}, and "
) -> Calibration:
    """`given` (`--calibration-data`) when there is one, else the split `tune` recorded beside
    the policy `model_name` names (its litetune.json's `split`, held to the digest recorded
    there), else none, with why, each reason starting with `none_given`. `convert onnx` passes
    None and no prefix: it takes no `--calibration-data`.

    A split given by the flag that is not one raises `VlaError`: the caller named it. A recorded
    one that is gone or changed is no calibration, said plainly."""
    if given is not None:
        split = read_split(given)
        try:
            digest = _sha256(given)
        except OSError as exc:
            raise VlaError(f"{given.name} could not be read: {exc}") from None
        return Calibration(split, FROM_FLAG, f"{FROM_FLAG} {given.name}", digest, given)
    # `--model` names the tune output or the policy folder inside it, as `resolve_policy` takes.
    model = Path(model_name)
    record = _json_object(model / RECORD_NAME)
    if record is None and model.name == POLICY_SUBDIR:
        record = _json_object(model.parent / RECORD_NAME)
    if record is None or record.get("direction") != DIRECTION:
        return Calibration(
            None,
            None,
            f"{none_given}the policy is not a tune output (no {RECORD_NAME} recording "
            "the split it was trained on)",
            untuned=True,
        )
    recorded = record.get("split")
    if not isinstance(recorded, dict):
        recorded = {}
    path = recorded.get("path")
    if not isinstance(path, str) or not path:
        return Calibration(None, None, f"{none_given}its {RECORD_NAME} records no split")
    split_path = Path(path)
    if not split_path.is_file():
        return Calibration(
            None,
            None,
            f"{none_given}the split its {RECORD_NAME} records ({split_path.name}) is not "
            "on this machine",
        )
    try:
        digest = _sha256(split_path)
    except OSError as exc:
        return Calibration(None, None, f"{none_given}the recorded split could not be read: {exc}")
    if digest != recorded.get("sha256"):
        return Calibration(
            None,
            None,
            f"{none_given}the split its {RECORD_NAME} records ({split_path.name}) hashes "
            f"to {digest}, not to the {recorded.get('sha256')} tune trained on",
        )
    try:
        split = read_split(split_path)
    except VlaError as exc:
        return Calibration(
            None, None, f"{none_given}the recorded split is not one: {exc}", path=split_path
        )
    return Calibration(split, FROM_TUNE, f"the split {RECORD_NAME} records", digest, split_path)


FROM_TRAINING: Final = "train_config.json dataset"
TRAIN_CONFIG: Final = "train_config.json"


def lerobot_home() -> Path:
    """Where LeRobot keeps local copies of Hub datasets and reads them before the Hub
    (lerobot.utils.constants.HF_LEROBOT_HOME): $HF_LEROBOT_HOME, else $HF_HOME/lerobot, else
    ~/.cache/huggingface/lerobot."""
    given = os.environ.get("HF_LEROBOT_HOME")
    if given:
        return Path(given).expanduser()
    hf_home = os.environ.get("HF_HOME")
    base = Path(hf_home).expanduser() if hf_home else Path.home() / ".cache" / "huggingface"
    return base / "lerobot"


# A Hub dataset id as train_config.json names one: an owner and a name, nothing that walks out of
# the folder it is joined under.
HUB_DATASET_ID: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*")


def hub_dataset_id(repo_id: Any) -> bool:
    """Whether `repo_id` is an owner/name Hub id (`HUB_DATASET_ID`), with no `..` in it."""
    return (
        isinstance(repo_id, str)
        and HUB_DATASET_ID.fullmatch(repo_id) is not None
        and ".." not in repo_id
    )


def named_dataset(policy_dir: Path) -> str | None:
    """The `dataset.repo_id` the train_config.json beside the policy names, or None when there
    is no such file or it names none."""
    config = _json_object(policy_dir / TRAIN_CONFIG)
    dataset = config.get("dataset") if config is not None else None
    repo_id = dataset.get("repo_id") if isinstance(dataset, dict) else None
    return repo_id if isinstance(repo_id, str) and repo_id else None


def training_dataset(policy_dir: Path) -> tuple[str | None, str]:
    """The dataset the policy was trained on, as `prepare` takes it, from the `dataset` block of
    the train_config.json LeRobot writes beside a policy: the local copy of its `repo_id` under
    `lerobot_home()`, else the Hub id. The block's `root` is not read: a folder the policy file
    names is taken only through `--calibration-data`. A `repo_id` that is not an owner/name Hub
    id is none, and so is one that is also a path under the working directory. Returns (that
    or None, the dataset's name or why there is none)."""
    if _json_object(policy_dir / TRAIN_CONFIG) is None:
        return None, f"the policy has no readable {TRAIN_CONFIG} naming its training dataset"
    repo_id = named_dataset(policy_dir)
    if repo_id is None:
        return None, f"its {TRAIN_CONFIG} names no training dataset (dataset.repo_id)"
    if not hub_dataset_id(repo_id):
        return None, f"its {TRAIN_CONFIG}'s dataset.repo_id is not an owner/name Hub id"
    home = lerobot_home().resolve()
    local = (home / repo_id).resolve()
    if local.is_relative_to(home) and (local / "meta" / "info.json").is_file():
        return str(local), f"{repo_id} (the local copy LeRobot reads)"
    # prepare reads a string that names an existing path as that folder, not as the Hub id: a
    # folder of that name under the working directory would be split in the Hub dataset's place.
    if os.path.lexists(repo_id):
        return None, (
            f"its {TRAIN_CONFIG}'s dataset {repo_id} is also a path under the working directory, "
            "which prepare would read in place of the Hub dataset"
        )
    return repo_id, repo_id


def with_training_split(
    calibration: Calibration,
    policy_dir: Path,
    work_dir: Path,
    events: EventStream,
    auto_provision: bool = True,
    dataset: tuple[str | None, str] | None = None,
) -> Calibration:
    """`calibration`, or for a policy that is not a tune output (`Calibration.untuned`) the split
    `prepare` writes with its defaults for the dataset the policy's train_config.json names
    (`training_dataset`): GPTQ calibrates on its training episodes, and `verify` on that split
    scores its held-out ones. The split is made in `work_dir`, read, and the folder removed. Any
    failure is no calibration, saying why, and `refused`: with prepare's outcome (failed, else
    could not check) where the policy names a dataset, could not check where it names none, so
    int4 is not written (`int4_refusal`) instead of being rounded to nearest. `dataset`:
    `training_dataset`'s answer when the caller already has it, so that the folder this removes
    is the one made for the answer it was made for."""
    if calibration.split is not None or not calibration.untuned:
        return calibration
    data, about = dataset if dataset is not None else training_dataset(policy_dir)
    if data is None:
        return no_training_dataset(calibration, about)
    from litetune import vla_prepare

    named = f"{about}, the dataset its {TRAIN_CONFIG} names"
    stage = events.stage
    try:
        try:
            made = vla_prepare.run_vla_prepare(
                vla_prepare.VlaPrepareRequest(
                    data=data, output_dir=work_dir, auto_provision=auto_provision
                ),
                events=events,
            )
        finally:
            # prepare's own stage_finished cleared the convert's stage.
            if stage is not None:
                events.resume_stage(stage)
        path = made.split_path
        if made.outcome == Outcome.FAILED or path is None or not path.is_file():
            left = [c for c in made.checks.checks if c.outcome != Outcome.PASSED]
            # prepare's own words stay in its events and the log: they may name a local path,
            # and this detail is published in convert.json.
            logger.warning(
                "prepare could not split %s: %s", data, left[-1].detail if left else "no split"
            )
            why = f"its {left[-1].name} check did not pass" if left else "it wrote no split"
            return replace(
                calibration,
                detail=f"{calibration.detail}, and prepare could not split {named}: {why}",
                tried=(*calibration.tried, work_dir, data),
                refused=(Outcome.FAILED if made.outcome == Outcome.FAILED else Outcome.UNCHECKED),
            )
        split = read_split(path)
        digest = _sha256(path)
    except (VlaError, OSError) as exc:
        logger.warning("the split prepare wrote for %s could not be read: %s", data, exc)
        return replace(
            calibration,
            detail=f"{calibration.detail}, and prepare could not split {named}: the split it "
            f"wrote could not be read ({type(exc).__name__})",
            tried=(*calibration.tried, work_dir, data),
            refused=Outcome.UNCHECKED,
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    detail = f"the training episodes of the split prepare writes by default for {named}"
    # A Hub id beside a folder named like its owner: which dataset was read, in the report.
    beside = owner_folder_read(split.repo_id, split.revision)
    if beside is not None and data == split.repo_id:
        events.note(beside, repo_id=split.repo_id)
        detail = f"{detail}; {beside}"
    return Calibration(split, FROM_TRAINING, detail, digest, path)


CALIBRATION_WORK: Final = ".vla-calibration.partial-"


def no_training_dataset(calibration: Calibration, about: str) -> Calibration:
    """`calibration` refused, could not check: the policy names no dataset prepare could split
    (`training_dataset`'s `about` says why)."""
    return replace(
        calibration, detail=f"{calibration.detail}, and {about}", refused=Outcome.UNCHECKED
    )


def training_calibration(
    calibration: Calibration,
    policy_dir: Path,
    output_dir: Path,
    events: EventStream,
    auto_provision: bool = True,
) -> Calibration:
    """`with_training_split` with its work folder in `output_dir`, on the external disk the
    outputs go to: a folder made for this call alone (`tempfile.mkdtemp`, named
    `CALIBRATION_WORK` and a random part), so that the removal after it never takes a folder
    another run, or anyone, left there."""
    if calibration.split is not None or not calibration.untuned:
        return calibration
    # Resolved once: the folder made below is removed only by the call it is made
    # for, never a folder chosen before a second lookup.
    dataset = training_dataset(policy_dir)
    if dataset[0] is None:
        return no_training_dataset(calibration, dataset[1])
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix=CALIBRATION_WORK, dir=output_dir))
    except OSError as exc:
        logger.warning("no work folder for the training split in %s: %s", output_dir, exc)
        return replace(
            calibration,
            detail=f"{calibration.detail}, and no work folder for prepare's split could be made "
            f"in the output folder ({type(exc).__name__})",
            refused=Outcome.UNCHECKED,
        )
    return with_training_split(calibration, policy_dir, work, events, auto_provision, dataset)


CALIBRATION_CHECK: Final = "vla int4 calibration"


def int4_refusal(calibration: Calibration | None, flag: bool = True) -> Check | None:
    """The check a VLA int4 recipe gets in place of a file when GPTQ has no split to calibrate
    on (`calibration.split` None): the policy names no training dataset, a tune output's recorded
    split is gone or changed, or the named dataset could not be split. Failed where prepare
    failed (`Calibration.refused`), else could not check; never int4 rounded to nearest. The
    run's other recipes are written as usual. `flag`: whether the command takes
    `--calibration-data` (`convert litertlm` does, `convert onnx` does not). None with a split,
    or without int4."""
    if calibration is None or calibration.split is not None:
        return None
    action = (
        "run litetune prepare on your own LeRobot dataset and tune on its split, and convert the "
        "tune output"
        + (f", or give a split prepare wrote with {FROM_FLAG}" if flag else "")
        + "; for a tune output whose split is no longer where its litetune.json records it, put "
        "the split back there"
    )
    detail = (
        f"int4 was not written: its weights are GPTQ's, computed on frames of the training "
        f"episodes, and {calibration.detail}. To have int4, {action}. The run's other recipes "
        "are written as usual"
    )
    if calibration.refused == Outcome.FAILED:
        return Check.failed(CALIBRATION_CHECK, detail)
    return Check.unchecked(CALIBRATION_CHECK, detail)


def without_int4(recipes_: Sequence[str], refusal: Check | None) -> tuple[str, ...]:
    """The recipes a run converts when int4 has no calibration (`int4_refusal`): all of them but
    the VLA int4 (`gptq_applies`); all of them when there is no refusal."""
    if refusal is None:
        return tuple(recipes_)
    return tuple(r for r in recipes_ if not gptq_applies(r))


def calibration_spec(
    calibration: Calibration, policy_dir: Path, timeout_s: float
) -> dict[str, Any] | None:
    """What the script draws its calibration frames and tunes with, or None without a split."""
    split = calibration.split
    if split is None:
        return None
    return {
        "policy": str(policy_dir.absolute()),
        "dataset": split_dataset_spec(split),
        "episodes": list(split.train_episodes),
        "frames": CALIBRATION_FRAMES,
        "min_episodes": CALIBRATION_EPISODES,
        "min_frames": MIN_CALIBRATION_FRAMES,
        "batch": CALIBRATION_BATCH,
        "seed": CALIBRATION_SEED,
        "block": INT4_BLOCK,
        "tune": vla_int4_tune.tuning_spec(timeout_s),
    }


def int4_record(got: Mapping[str, Any], calibration: Calibration | None) -> dict[str, Any]:
    """How a VLA int4 recipe's block-32 weights were made, as the folder's report records it:
    the script's account. GPTQ, or GPTQ unfinished (`int4_gptq.GPTQ_UNFINISHED`) for every other
    answer: a script that rounded to nearest (too few frames, no frame reached the layers, the
    quantizer refused GPTQ's weights), no split, or no account."""
    said = got.get("int4_weights")
    if isinstance(said, dict) and said.get("method") in (int4_gptq.GPTQ, int4_gptq.GPTQ_UNFINISHED):
        record = dict(said)
    elif isinstance(said, dict) and said.get("method") == int4_gptq.ROUND_TO_NEAREST:
        record = {
            **said,
            "method": int4_gptq.GPTQ_UNFINISHED,
            "reason": f"{said.get('reason') or 'no reason given'}; int4 rounded to nearest "
            "in GPTQ's place is not written",
        }
    elif calibration is None or calibration.split is None:
        reason = calibration.detail if calibration is not None else "no calibration was attempted"
        record = {"method": int4_gptq.GPTQ_UNFINISHED, "reason": reason}
    else:
        record = {
            "method": int4_gptq.GPTQ_UNFINISHED,
            "reason": "the export script gave no account of the int4 weights",
        }
    record["calibration"] = calibration.as_dict() if calibration is not None else None
    return record


def unbuilt_int4(
    recipe: str, answer: Mapping[str, Any], calibration: Calibration | None
) -> dict[str, Any] | None:
    """The int4 account (`int4_record`) of a recipe the script did not build because GPTQ did not
    finish (its answer not ok, with "int4_weights" not GPTQ's), or None. The host reads it before
    requiring a file, so that GPTQ's own reason is the recipe's check."""
    built = answer.get("recipes")
    got = built.get(recipe) if isinstance(built, dict) else None
    if not isinstance(got, dict) or got.get("ok") is True:
        return None
    said = got.get("int4_weights")
    if not isinstance(said, dict) or said.get("method") == int4_gptq.GPTQ:
        return None
    return int4_record(got, calibration)


def answer_before_gptq(path: Path, said: str, recipes: Sequence[str]) -> dict[str, Any] | None:
    """The answer a multi-graph script left when it did not end normally (a timeout, a crash, a
    kill; `said` is how it ended), so that what it built is still checked and published as usual.
    Either an answer it wrote while building (`recipes_then_int4`): the recipes it answered, each
    other recipe it had not answered (`PENDING_RECIPES`) answered as not built, and each int4
    recipe by GPTQ (`PENDING_INT4`) as GPTQ unfinished. Or its final answer, renamed into place
    before the end, taken as it is. Either only when it then answers every recipe in `recipes`,
    the names in the script's spec; None otherwise, so the run is as unanswered as before."""
    try:
        answer = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(answer, dict) or not isinstance(answer.get("recipes"), dict):
        return None
    pending: dict[str, list[str]] = {}
    for key in (PENDING_RECIPES, PENDING_INT4):
        if key in answer:
            names = answer.pop(key)
            if not isinstance(names, list):
                return None
            pending[key] = [str(name) for name in names]
    built = answer["recipes"]
    unbuilt = pending.get(PENDING_RECIPES, [])
    for name in unbuilt:
        built[name] = {"ok": False, "phase": NOT_BUILT_PHASE, "reason": not_built(said)}
    # GPTQ runs after every other recipe: with one still unanswered, it had not started.
    why = not_built(said, before_gptq=True) if unbuilt else gptq_did_not_end(said)
    for name in pending.get(PENDING_INT4, []):
        built[name] = {
            "ok": False,
            "phase": "gptq",
            "reason": why,
            "int4_weights": {"method": int4_gptq.GPTQ_UNFINISHED, "reason": why},
        }
    whole = bool(recipes) and all(isinstance(built.get(name), dict) for name in recipes)
    return answer if whole else None


def not_built(said: str, before_gptq: bool = False) -> str:
    """Why a recipe is not written when the script ended before it answered it
    (`answer_before_gptq`)."""
    return f"not built: the script ended{' before GPTQ started' if before_gptq else ''} ({said})"


def gptq_did_not_end(said: str) -> str:
    """Why int4 is not written when the script ended during GPTQ or during int4's build after it
    (its quantization and check), every other recipe answered (`answer_before_gptq`)."""
    return (
        f"GPTQ or the int4 build did not end: {said}. The other recipes were built before GPTQ "
        "started and are checked as usual"
    )


def off_grid_total(said: Any) -> tuple[int, int | None]:
    """The off-grid fully connected weights of the GPTQ float files (`off_grid_fully_connected`),
    summed over the graphs where the account is one a graph ({graph: account}, π0.5's and
    GR00T's): (weights, not_multiple), `not_multiple` None where an account does not say."""
    if not isinstance(said, dict):
        return 0, 0
    parts = (
        [said]
        if "weights" in said or "ops" in said
        else [v for v in said.values() if isinstance(v, dict)]
    )
    weights, unsaid, not_multiple = 0, False, 0
    for part in parts:
        n = part.get("weights")
        n = n if isinstance(n, int) and not isinstance(n, bool) else 0
        weights += n
        m = part.get("not_multiple")
        if isinstance(m, int) and not isinstance(m, bool):
            not_multiple += m
        elif n:
            unsaid = True
    return weights, None if unsaid else not_multiple


def int4_verdict(recipe: str, record: Mapping[str, Any], files: str = MODEL_FILE) -> Check:
    """GPTQ's weights must be the file's, one to one (`int4_gptq.judge` on the script's
    comparison); a file that does not hold them fails. Anything but GPTQ over every linear layer
    could not check, and nothing is published: GPTQ that did not finish
    (`int4_gptq.GPTQ_UNFINISHED`, a script's rounding to nearest included), a layer no frame
    reached, a fully connected weight of the graphs GPTQ never computed that the int4 rule
    rounded (`off_grid_total`'s `not_multiple`), or any weight the int4 rule rounded at all,
    a constant multiple of a GPTQ weight included: its integers are then the quantizer's."""
    name = INT4_CHECK.format(recipe=recipe)

    def unfinished(reason: str) -> Check:
        return Check.unchecked(name, int4_gptq.unfinished_detail(reason))

    if record.get("method") != int4_gptq.GPTQ:
        reason = record.get("reason")
        return unfinished(str(reason or "no reason given"))
    rounded = record.get("layers_rounded") or []
    if rounded:
        shown = ", ".join(map(str, rounded[:5])) + (" ..." if len(rounded) > 5 else "")
        return unfinished(
            f"no calibration frame reached {len(rounded)} linear layer(s) ({shown}), which "
            "would be rounded to nearest"
        )
    held = record.get("bundle_check")
    if not isinstance(held, dict):
        return Check.unchecked(name, "the script did not compare the file with GPTQ's weights")
    verdict = int4_gptq.judge(held)
    if not verdict.passed:
        return Check.failed(name, f"{files} does not hold GPTQ's weights: {verdict.detail}")
    off_weights, not_multiple = off_grid_total(record.get("off_grid"))
    if not_multiple is None:
        return Check.unchecked(
            name, "the script's off-grid account does not say which weights GPTQ computed"
        )
    if not_multiple:
        return unfinished(
            f"{not_multiple} fully connected weight(s) of the graphs are no GPTQ weight "
            "and no constant multiple of one: GPTQ never computed them, and the int4 rule "
            "would round them to nearest"
        )
    by_rule = held.get("rounded_off_grid")
    by_rule = by_rule if isinstance(by_rule, int) and not isinstance(by_rule, bool) else 0
    if by_rule or off_weights:
        return unfinished(
            f"the files hold {max(by_rule, off_weights)} fully connected weight(s) off GPTQ's "
            "grid that the int4 rule rounds to nearest (a constant the converter folded into a "
            "GPTQ weight it could not write back on the grid)"
        )
    return Check.passed(
        name,
        f"int4 weights by GPTQ on {record.get('frames')} frames of "
        f"{record.get('episodes')} training episodes of {record.get('tasks')} task(s); "
        f"{verdict.detail}"
        + (
            f"; {len(held['absent_rescaled'])} written with the converter's constant in the scales"
            if held.get("absent_rescaled")
            else ""
        )
        + (
            f"; {len(held['absent_not_in_graph'])} not in the graph"
            if held.get("absent_not_in_graph")
            else ""
        )
        + vla_int4_tune.tuning_note(record),
    )


# -- the result -----------------------------------------------------------------------------------


@dataclass
class VlaLitertExport:
    """One recipe: its checks, and the folder when it was published."""

    recipe: str
    checks: CheckSet
    folder: Path | None = None
    files: FolderDigest | None = None
    parity: Mapping[str, Any] | None = None
    dtype_audit: Mapping[str, Any] | None = None
    limitations: list[str] = field(default_factory=list)
    # How a VLA int4 recipe's block-32 weights were made (`int4_record`); None for any other.
    int4: dict[str, Any] | None = None

    @property
    def recipe_name(self) -> str:
        return resolve(self.recipe)

    @property
    def outcome(self) -> Outcome:
        return self.checks.outcome

    @property
    def published(self) -> bool:
        return self.folder is not None

    def as_dict(self) -> dict[str, Any]:
        return {
            "recipe": self.recipe,
            "recipe_name": self.recipe_name,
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
class VlaLitertExportResult:
    request: VlaLitertExportRequest
    checks: CheckSet = field(default_factory=lambda: CheckSet(name="convert:litertlm:vla"))
    policy: str | None = None
    interface: dict[str, Any] | None = None
    versions: dict[str, Any] | None = None
    source: dict[str, Any] | None = None
    patches: dict[str, Any] | None = None
    threads: devices.CpuThreads | None = None
    calibration: Calibration | None = None
    exports: list[VlaLitertExport] = field(default_factory=list)
    not_attempted: tuple[str, ...] = ()
    limitations: list[str] = field(default_factory=list)
    seconds: dict[str, float] = field(default_factory=dict)

    @property
    def outcome(self) -> Outcome:
        every = CheckSet(name="all", checks=list(self.checks.checks))
        for export in self.exports:
            every.checks.extend(export.checks.checks)
        return every.outcome

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": VLA_LITERT_SCHEMA,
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
            "parity_threads": self.threads.as_dict() if self.threads is not None else None,
            "calibration": self.calibration.as_dict() if self.calibration is not None else None,
            "exports": [e.as_dict() for e in self.exports],
            "not_attempted": list(self.not_attempted),
            "request": self.request.as_dict(),
            "checks": self.checks.as_dict(),
            "limitations": list(self.limitations),
            "seconds": dict(self.seconds),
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


def _stopped(
    result: VlaLitertExportResult, events: EventStream, check: Check
) -> VlaLitertExportResult:
    """The run stopped before any recipe: `check` says why, nothing was attempted."""
    _add(result.checks, events, check)
    result.not_attempted = tuple(result.request.recipes)
    events.stage_finished(result.outcome.value, attempted=0)
    return result


# -- the interface --------------------------------------------------------------------------------


def litert_interface_block(raw: Mapping[str, Any]) -> dict[str, Any]:
    """The graph's interface: the ONNX path's description of each input, under the names and
    dtypes litert-torch gives them (`args_<i>` in the wrapper's order, int32 tokens, `output_0`),
    each with its role."""
    block = interface_block(raw)
    block.pop("opset", None)
    inputs = []
    for i, entry in enumerate(block["inputs"]):
        dtype = "int32" if entry["dtype"] == "int64" else entry["dtype"]
        inputs.append(
            {"name": f"args_{i}", "role": entry["name"], "dtype": dtype, "shape": entry["shape"]}
        )
    (out,) = block["outputs"]
    block["inputs"] = inputs
    block["outputs"] = [{**out, "name": OUTPUT_NAME, "role": out["name"]}]
    block["signature"] = SIGNATURE
    block["language"] = (
        "lang_tokens (int32: litert-torch converts int64 graph inputs to int32) and lang_mask as "
        "the policy's preprocessor writes them, padded to lang_width; an instruction longer than "
        "lang_width would be truncated"
    )
    return block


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


def _number(value: Any) -> TypeGuard[int | float]:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _count(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _signature_only(entries: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [{"name": e["name"], "dtype": e["dtype"], "shape": e["shape"]} for e in entries]


def parity_verdict(recipe: str, parity: Any, interface: Mapping[str, Any]) -> Check:
    """The parity block as a check. Failed for a graph whose inputs or output are not the
    interface, or whose output is not finite; could-not-check when the torch side itself is not
    finite or the block does not say what it compared. Otherwise passed, numbers recorded and no
    threshold applied."""
    name = PARITY_CHECK.format(recipe=recipe)
    if not isinstance(parity, dict):
        return Check.unchecked(name, "the script's answer has no parity block")
    observed_in, observed_out = parity.get("litert_inputs"), parity.get("litert_outputs")
    if not (isinstance(observed_in, list) and isinstance(observed_out, list)):
        return Check.unchecked(name, "the parity block does not say what the graph takes")
    wanted_in = _signature_only(interface["inputs"])
    wanted_out = _signature_only(interface["outputs"])
    if observed_in != wanted_in:
        return Check.failed(
            name,
            "the graph's inputs are not the interface (names, dtypes or shapes differ)",
            observed={"graph": observed_in, "interface": wanted_in},
        )
    if observed_out != wanted_out:
        return Check.failed(
            name,
            "the graph's output is not the interface (name, dtype or shape differ)",
            observed={"graph": observed_out, "interface": wanted_out},
        )
    if parity.get("shape") != wanted_out[0]["shape"]:
        return Check.failed(
            name,
            f"LiteRT returned actions of shape {parity.get('shape')}, not {wanted_out[0]['shape']}",
        )
    fields = ("probe_inputs", "max_abs", "mean_abs", "reference_mean_abs")
    if not all(_number(parity.get(k)) for k in fields) or not isinstance(
        parity.get("finite"), bool
    ):
        return Check.unchecked(name, "the parity block does not say what it compared")
    if parity.get("reference_finite") is not True:
        return Check.unchecked(name, "the torch reference's actions are not finite")
    if not parity["finite"] or not all(math.isfinite(parity[k]) for k in ("max_abs", "mean_abs")):
        return Check.failed(name, "LiteRT returned actions that are not finite")
    return Check.passed(
        name,
        f"LiteRT CompiledModel CPU ({parity.get('threads')} thread(s)) against patched torch CPU "
        f"fp32 on {parity['probe_inputs']} seeded random inputs, same noise, over the first "
        f"{parity.get('action_dims')} action columns: max |Δ| {parity['max_abs']:.3g}, mean |Δ| "
        f"{parity['mean_abs']:.3g} (mean |action| {parity['reference_mean_abs']:.3g}, normalized "
        "units); recorded, no threshold",
    )


def _counts(value: Any) -> dict[str, int] | None:
    if not isinstance(value, dict) or not all(
        isinstance(k, str) and _count(v) for k, v in value.items()
    ):
        return None
    return value


# What each weight of a VLA recipe's file must be, by what its rules select (`definition_of`):
# (dtype, quantized, blockwise) for a weight of `op` that is unaligned to INT4_BLOCK or not, one
# block wide or not, and flattening or not (`weight_audit`). Read from the rules. Under `VLA_INT4`
# every fully connected weight is int4, whatever its width: in blocks where a block of 32 divides
# its input and it is wider than one block, channelwise otherwise; only the embedding table (an
# EMBEDDING_LOOKUP's or a constant GATHER's) is int8, and a convolution's kernel stays float32
# (the recipe's rules select fully connected ops and lookups only). A file holding an int8 or
# float linear weight, or a quantized convolution kernel, fails its audit. The other recipes'
# convolution kernels are not held here (`weight_problems` skips them).
CONVOLUTIONS: Final = frozenset({"CONV_2D", "DEPTHWISE_CONV_2D", "CONV_3D", "TRANSPOSE_CONV"})
# `weight_audit`'s dtype for a convolution kernel computed from constants by an op that is not
# only a move of one: held to FLOAT32 under VLA_INT4 like any kernel, so it fails there.
UNRESOLVED_KERNEL: Final = "UNRESOLVED_CONSTANT"


def expected_weight(
    resolved: str,
    op: str,
    unaligned: bool,
    single_block: bool,
    flattening: bool,
) -> tuple[str, bool, bool] | None:
    """The weight a VLA recipe must have written, or None for a recipe this table does not hold."""
    if resolved == recipes.NO_QUANTIZATION:
        return ("FLOAT32", False, False)
    if op in CONVOLUTIONS:
        return ("FLOAT32", False, False) if resolved == VLA_INT4 else None
    if resolved == VLA_FP16:
        return ("FLOAT16", False, False) if op == "FULLY_CONNECTED" else ("FLOAT32", False, False)
    if resolved == VLA_INT8:
        if op == "FULLY_CONNECTED" and flattening:
            return ("FLOAT16", False, False)
        return ("INT8", True, False)
    if resolved == VLA_INT4:
        if op == "BATCH_MATMUL":
            # A linear layer's weight, int4 as every one is; no rule of the recipe writes it.
            return ("INT4", True, False)
        if op != "FULLY_CONNECTED":
            return ("INT8", True, False)
        if unaligned or single_block:
            return ("INT4", True, False)
        return ("INT4", True, True)
    return None


def weight_problems(resolved: str, weights: Any) -> list[str] | None:
    """Each kind of weight whose dtype is not what the recipe selects, with its count; [] when
    every weight is; None when the audit has no weights a VLA recipe can be checked against
    (`weight_audit`'s rows of 8 fields)."""
    if not isinstance(weights, list) or not weights:
        return None
    problems = []
    for row in weights:
        if not (isinstance(row, list) and len(row) == 8):
            return None
        op, dtype, quantized, blockwise, unaligned, single_block, flattening, count = row
        wanted = expected_weight(
            resolved, op, bool(unaligned), bool(single_block), bool(flattening)
        )
        if op in CONVOLUTIONS and (
            wanted is None or (dtype == UNRESOLVED_KERNEL and resolved != VLA_INT4)
        ):
            continue
        if wanted is None:
            return None
        if (dtype, bool(quantized), bool(blockwise)) != wanted:
            flags = (
                ("unaligned", unaligned),
                ("single block", single_block),
                ("flattening", flattening),
            )
            what = ", ".join([w for w, on in flags if on])
            problems.append(
                f"{count} {op} weight(s){f' ({what})' if what else ''} are {dtype}"
                f"{' quantized' if quantized else ''}{' blockwise' if blockwise else ''}, "
                f"not {wanted[0]}{' quantized' if wanted[1] else ''}"
                f"{' blockwise' if wanted[2] else ''}"
            )
    return problems


def audit_verdict(recipe: str, audit: Any) -> Check:
    """The written file's constant tensors against the recipe it resolves to (`EXPECTED_WEIGHTS`).

    A quantizing recipe must have written constants of its type (quantized, for an integer type);
    no quantization must have written no quantized and no 16-bit float constant; a recipe not
    in the table must have written at least one narrow (`NARROW_DTYPES`) or quantized constant.
    A VLA recipe's file is also held weight by weight to what its rules select
    (`expected_weight`)."""
    name = AUDIT_CHECK.format(recipe=recipe)
    if not isinstance(audit, dict):
        return Check.unchecked(name, "the script's answer has no dtype audit")
    constants = _counts(audit.get("constants_by_dtype"))
    quantized = _counts(audit.get("quantized_constants_by_dtype"))
    nbytes = _counts(audit.get("constant_bytes_by_dtype"))
    if constants is None or quantized is None or nbytes is None:
        return Check.unchecked(name, "the dtype audit does not say what the file holds")
    resolved = resolve(recipe)
    shown = ", ".join(f"{k} {v}" for k, v in sorted(constants.items())) or "none"
    if expected_weight(resolved, "FULLY_CONNECTED", False, False, False) is not None:
        # A VLA recipe: every weight its rules select, not only one of each type.
        problems = weight_problems(resolved, audit.get("weights"))
        if problems is None:
            return Check.unchecked(
                name, "the dtype audit does not list the weights the recipe's rules select"
            )
        if problems:
            return Check.failed(
                name,
                f"requested {recipe} ({resolved}): " + "; ".join(problems),
                observed=dict(audit),
            )
    narrow = {k: v for k, v in constants.items() if k in NARROW_DTYPES and v > 0}
    n_quantized = sum(quantized.values())
    if resolved in EXPECTED_WEIGHTS and EXPECTED_WEIGHTS[resolved] is None:
        if n_quantized or narrow:
            return Check.failed(
                name,
                f"requested {recipe} (no quantization), wrote {n_quantized} quantized constant(s) "
                f"and narrow constants {narrow} (constants: {shown})",
                observed=dict(audit),
            )
        return Check.passed(name, f"no quantized constant; constants: {shown}")
    wanted = EXPECTED_WEIGHTS.get(resolved)
    if wanted is not None:
        have = constants.get(wanted, 0)
        if wanted != "FLOAT16":
            have = min(have, quantized.get(wanted, 0))
        if have == 0:
            return Check.failed(
                name,
                f"requested {recipe} ({resolved}), wrote float: no {wanted} "
                f"{'' if wanted == 'FLOAT16' else 'quantized '}constant in the written file "
                f"(constants: {shown}; {n_quantized} quantized)",
                observed=dict(audit),
            )
        if resolved in BLOCKWISE:
            blockwise = _counts(audit.get("blockwise_constants_by_dtype"))
            if blockwise is None:
                return Check.unchecked(
                    name, "the dtype audit does not say which tensors are blockwise"
                )
            if not blockwise.get("INT4"):
                return Check.failed(
                    name,
                    f"requested {recipe} ({resolved}), int4 in blocks, and the file holds no "
                    f"blockwise INT4 constant (constants: {shown}; {n_quantized} quantized)",
                    observed=dict(audit),
                )
    elif not (n_quantized or narrow):
        return Check.failed(
            name,
            f"requested {recipe}, wrote float: no quantized and no narrow constant in the written "
            f"file (constants: {shown})",
            observed=dict(audit),
        )
    total = sum(nbytes.values()) or 1
    float_share = nbytes.get("FLOAT32", 0) / total
    blocks = _counts(audit.get("blockwise_constants_by_dtype")) or {}
    in_blocks = f", {sum(blocks.values())} of them blockwise" if sum(blocks.values()) else ""
    return Check.passed(
        name,
        f"{n_quantized} quantized constant(s){in_blocks}; constants: {shown}; {float_share:.1%} of "
        "constant bytes still float32",
    )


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
    def float_file(self) -> Path:
        return self.root / FLOAT_DIR / MODEL_FILE

    @property
    def gptq_float_file(self) -> Path:
        return self.root / GPTQ_FLOAT_DIR / MODEL_FILE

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
    request: VlaLitertExportRequest,
    source: PolicySource,
    staging: _Staging,
    threads: int,
    calibration: Calibration | None = None,
) -> dict[str, Any]:
    """What the script is told: the policy, each recipe's rules and file, and the parity draw.
    The float file is always written (every recipe is quantized from it) and is discarded with
    the staging folder. With a split to calibrate on, the int4 recipe also names the readback
    rules its GPTQ file is quantized with, and the script writes that file beside the float one;
    without one int4 is the rules alone, rounded to nearest."""
    cal = (
        calibration_spec(calibration, source.policy_dir, request.timeout_s)
        if calibration is not None
        else None
    )
    readback = readback_rules(staging.root)
    return {
        "policy": str(source.policy_dir.absolute()),
        "float": str(staging.float_file),
        "gptq_float": str(staging.gptq_float_file),
        "calibration": cal,
        "recipes": [
            {
                "name": recipe,
                "resolved": resolve(recipe),
                "quantizer": quantizer_argument(recipe),
                # The rules the script generates from the float graph's shapes (`GENERATED`), in
                # order; None for a recipe without one.
                "generated": (
                    [
                        {"select": select, "block": INT4_BLOCK, "rule": dict(rule)}
                        for select, rule in GENERATED[resolve(recipe)]
                    ]
                    if resolve(recipe) in GENERATED
                    else None
                ),
                "out": str(staging.out(recipe) / MODEL_FILE),
                # The block the audit reads each weight's alignment against (`weight_audit`).
                "weight_block": INT4_BLOCK,
                "gptq": (
                    {"readback": str(readback), "off_grid_rule": off_grid_rule()}
                    if gptq_applies(recipe) and cal is not None and readback is not None
                    else None
                ),
            }
            for recipe in request.recipes
        ],
        "probe_inputs": PARITY_INPUTS,
        "seed": PARITY_SEED,
        "threads": threads,
        "answer": str(staging.answer),
    }


def run_vla_litert_export(
    request: VlaLitertExportRequest, events: EventStream | None = None
) -> VlaLitertExportResult:
    """Export, check and publish every requested recipe. Raises nothing about the policy: every
    refusal and failure is a check in the result, and a recipe is published only when its own
    checks passed."""
    envs.forget_reported_drops()
    events = events or EventStream(echo_json=False)
    events.stage_started("convert-litertlm-vla", model=request.model, recipes=list(request.recipes))
    result = VlaLitertExportResult(request=request)
    env = request.stage_env

    if not env.ready:
        refusal = env.refusal()
        if refusal:
            return _stopped(result, events, Check.unchecked(REQUEST_CHECK, refusal))
    model = Path(request.model)
    if not model.is_dir():
        return _stopped(
            result,
            events,
            Check.unchecked(
                REQUEST_CHECK,
                f"{COMMAND} reads a local policy directory for a VLA policy, and "
                f"{shareable_name(request.model)} is not one (a Hub id is not downloaded here)",
            ),
        )
    source, refused = resolve_policy(model, COMMAND, RESERVED)
    if refused or source is None:
        return _stopped(
            result, events, Check.unchecked(REQUEST_CHECK, refused or "not a VLA policy")
        )
    result.policy = str(source.config["type"])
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
    if any(gptq_applies(r) for r in request.recipes):
        try:
            vla_int4_tune.tuning_spec(request.timeout_s)
        except devices.DeviceSettingError as exc:
            return _stopped(result, events, Check.unchecked(REQUEST_CHECK, str(exc)))
        try:
            result.calibration = calibration_for(request)
        except VlaError as exc:
            return _stopped(
                result,
                events,
                Check.unchecked(REQUEST_CHECK, f"{FROM_FLAG} is not a VLA split: {exc}"),
            )
    elif request.calibration_data is not None:
        return _stopped(
            result,
            events,
            Check.unchecked(
                REQUEST_CHECK,
                f"{FROM_FLAG} is read by the int4 recipe, whose block-32 weights GPTQ computes; "
                f"none of {', '.join(request.recipes)} is int4",
            ),
        )
    _add(
        result.checks,
        events,
        Check.passed(
            REQUEST_CHECK,
            f"{result.policy} policy ({shareable_name(request.model)}), recipes "
            + ", ".join(r if resolve(r) == r else f"{r} ({resolve(r)})" for r in request.recipes),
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
            definition_of(recipe)
            if gptq_applies(recipe):
                definition_of(recipe, readback=True)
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
        result.calibration = training_calibration(
            result.calibration,
            source.policy_dir,
            request.output_dir,
            events,
            request.auto_provision,
        )
        int4_stop = int4_refusal(result.calibration, flag=True)
        if int4_stop is not None:
            # int4 alone is dropped: the run's other recipes are converted as usual.
            kept = without_int4(request.recipes, int4_stop)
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
    except OSError as exc:
        logger.exception("could not make %s", request.output_dir)
        return _stopped(
            result,
            events,
            Check.unchecked(OUTPUT_CHECK, f"{request.output_dir} could not be made: {exc}"),
        )
    staging = _Staging(request.output_dir / f".vla-litert.partial-{os.getpid()}")
    try:
        staging.root.mkdir()
    except OSError as exc:
        logger.exception("could not make the staging folder %s", staging.root)
        return _stopped(
            result,
            events,
            Check.unchecked(OUTPUT_CHECK, f"the staging folder could not be made: {exc}"),
        )
    try:
        answer = _run_script(request, result, source, staging, events)
        if answer is not None:
            for recipe in request.recipes:
                export = VlaLitertExport(
                    recipe=recipe, checks=CheckSet(name=f"convert:litertlm:vla:{recipe}")
                )
                result.exports.append(export)
                _finish_one(request, result, source, export, answer, staging, events)
        else:
            result.not_attempted = tuple(request.recipes)
    finally:
        _remove_staging(result, staging)
    for recipe in dropped:
        export = VlaLitertExport(
            recipe=recipe, checks=CheckSet(name=f"convert:litertlm:vla:{recipe}")
        )
        assert int4_stop is not None
        _add(export.checks, events, int4_stop)
        result.exports.append(export)
    events.stage_finished(result.outcome.value, attempted=len(result.exports))
    return result


def _remove_staging(result: VlaLitertExportResult, staging: _Staging) -> None:
    if not staging.root.exists():
        return
    try:
        shutil.rmtree(staging.root)
    except OSError as exc:
        logger.exception("the staging folder %s was not removed", staging.root)
        result.limitations.append(f"the staging folder {staging.root} was not removed: {exc}")


def _run_script(
    request: VlaLitertExportRequest,
    result: VlaLitertExportResult,
    source: PolicySource,
    staging: _Staging,
    events: EventStream,
) -> dict[str, Any] | None:
    """Run the export script; its answer when the export itself got through, else None with the
    reason recorded as a check on the result."""
    assert result.threads is not None
    staging.script.write_text(EXPORT_SCRIPT, encoding="utf-8")
    # The GPTQ arithmetic, imported by the script from beside it (`int4_gptq.CORE_FILE`).
    shutil.copyfile(int4_gptq.CORE_FILE, staging.root / int4_gptq.CORE_FILE.name)
    spec = script_spec(request, source, staging, result.threads.used or 1, result.calibration)
    staging.spec.write_text(json.dumps(spec), encoding="utf-8")
    events.note(
        f"exporting {', '.join(request.recipes)} to LiteRT in {request.stage_env.name}",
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
    patches = answer.get("patches")
    if isinstance(patches, dict):
        result.patches = {"applied": [dict(p) for p in PATCHES], "effect": patches.get("effect")}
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
        result.seconds["export_float"] = float(seconds)
    _add(
        result.checks,
        events,
        Check.passed(
            EXPORT_CHECK,
            f"litert_torch.convert of sample_actions with {len(PATCHES)} rewrites"
            + (f" in {seconds:.0f}s" if _number(seconds) else ""),
        ),
    )
    result.interface = litert_interface_block(raw)
    checked = _add(result.checks, events, interface_check(raw, source.config))
    if checked.outcome is not Outcome.PASSED:
        return None
    return answer


def _finish_one(
    request: VlaLitertExportRequest,
    result: VlaLitertExportResult,
    source: PolicySource,
    export: VlaLitertExport,
    answer: Mapping[str, Any],
    staging: _Staging,
    events: EventStream,
) -> None:
    """Check, assemble and publish one recipe. Every outcome is a check on `export`."""
    recipe = export.recipe
    try:
        unbuilt = unbuilt_int4(recipe, answer, result.calibration) if gptq_applies(recipe) else None
        if unbuilt is not None:
            export.int4 = unbuilt
            _stop(export.checks, events, int4_verdict(recipe, unbuilt))
        out, got = _built(export, answer, staging, events)
        export.parity, export.dtype_audit = got.get("parity"), got.get("dtype_audit")
        if gptq_applies(recipe):
            export.int4 = int4_record(got, result.calibration)
            held = int4_verdict(recipe, export.int4)
            if held.outcome is not Outcome.PASSED:
                _stop(export.checks, events, held)
            _add(export.checks, events, held)
            if export.int4.get("method") != int4_gptq.GPTQ:
                export.limitations.append(
                    "int4 weights were rounded to nearest, not computed by GPTQ: "
                    f"{export.int4.get('reason')}"
                )
        assert result.interface is not None
        for check in (
            parity_verdict(recipe, export.parity, result.interface),
            audit_verdict(recipe, export.dtype_audit),
        ):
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
        files = _checked_files(export, events, out, needles)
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
    export: VlaLitertExport, answer: Mapping[str, Any], staging: _Staging, events: EventStream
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
    if not (out / MODEL_FILE).is_file():
        _stop(
            export.checks,
            events,
            Check.failed(name, f"the script reported {export.recipe} and wrote no {MODEL_FILE}"),
        )
    resolved = export.recipe_name
    how = (
        "litert_torch.convert, no quantization"
        if resolved == recipes.NO_QUANTIZATION
        else f"litert-quantizer {resolved} ({source_of(export.recipe)} recipe) of the " "float file"
    )
    generated = got.get("generated")
    for one in generated if isinstance(generated, list) else []:
        if not (isinstance(one, dict) and _count(one.get("weights"))):
            continue
        chosen = {
            "unaligned": f"whose input dimension {one.get('block')} does not divide",
            "single_block": f"whose input dimension is one block of {one.get('block')}",
            "flattening": "with an op taking a 3-D input to a 2-D output",
        }.get(str(one.get("select")), "chosen by the graph's shapes")
        written = {
            "unaligned": "int4 channelwise",
            "single_block": "int4 channelwise",
            "flattening": "float16",
        }.get(str(one.get("select")), "by the generated rule")
        how += (
            f", with {one['weights']} fully connected weight(s) {chosen} "
            f"({len(one.get('ops') or [])} ops) as {written}"
        )
    caveat = named_int4_caveat(export.recipe_name)
    _add(export.checks, events, replace(Check.passed(name, how), caveat=caveat))
    return out, got


def _checked_files(
    export: VlaLitertExport, events: EventStream, out: Path, needles: Sequence[bytes]
) -> FolderDigest:
    name = FOLDER_CHECK.format(recipe=export.recipe)
    files, leaks = folder_digests(out, needles)
    if leaks:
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
    request: VlaLitertExportRequest,
    result: VlaLitertExportResult,
    export: VlaLitertExport,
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
        PATCHED_REFERENCE,
        *_no_local(export.limitations, needles),
        *shareable,
    ]
    if len(shareable) < len(result.limitations):
        limitations.append(PATH_LEFT_OUT)
    checks = [*result.checks.checks, *export.checks.checks]
    so_far = CheckSet(name="so far", checks=list(checks))
    parity = dict(export.parity or {})
    seconds = dict(result.seconds)
    by_gptq = export.int4 is not None and export.int4.get("method") == int4_gptq.GPTQ
    for key in ("seconds", "quantize_seconds"):
        if _number(got.get(key)):
            seconds[f"recipe_{key}" if key != "seconds" else "recipe"] = float(got[key])
    resolved = export.recipe_name
    return {
        "schema": VLA_LITERT_SCHEMA,
        "direction": DIRECTION,
        "format": FORMAT,
        "kind": FORMAT,
        "policy": result.policy,
        "recipe": export.recipe,
        "recipe_name": resolved,
        "recipe_source": source_of(export.recipe),
        "recipe_rules": recipe_rules(
            export.recipe,
            got.get("generated"),
            readback=by_gptq,
            off_grid=(export.int4 or {}).get("off_grid"),
        ),
        "generated_rule": got.get("generated"),
        "verified": False,
        "outcome": so_far.outcome.value,
        "checks": [
            {
                k: PATH_LEFT_OUT if k in ("detail", "caveat") and local(v) else v
                for k, v in c.as_dict().items()
            }
            for c in checks
        ],
        "checks_note": PUBLISH_WHERE,
        "interface": result.interface,
        "source": result.source,
        "exporter": {
            "litert_torch_convert": {"enable_x64": False, "signature": SIGNATURE},
            "quantizer": (
                None
                if resolved == recipes.NO_QUANTIZATION
                else {"package": "litert-quantizer", "recipe": resolved}
            ),
        },
        "patches": result.patches,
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
            "threads": parity.get("threads"),
            "runtime": "ai-edge-litert CompiledModel, HardwareAccelerator.CPU",
            "reference": "torch CPU fp32 with the conversion's rewrites applied",
        },
        "dtype_audit": dict(export.dtype_audit or {}),
        "int4_weights": _no_local(export.int4, needles) if export.int4 is not None else None,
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


def _no_local(value: Any, needles: Sequence[bytes]) -> Any:
    """`value` with every local path (`needles`) inside its strings replaced by `<local path>`:
    the rest of a reason stays, so a fallback still says why."""
    if isinstance(value, str):
        pattern = _local_path_pattern(needles)
        return pattern.sub("<local path>", value) if pattern is not None else value
    if isinstance(value, dict):
        return {k: _no_local(v, needles) for k, v in value.items()}
    if isinstance(value, list):
        return [_no_local(v, needles) for v in value]
    return value


# One separator as a reason may write it: `/`, `\`, or `\` as JSON escapes it. A reason built on
# Windows joins a folder litetune was given (`C:\...\policy`) with `/` as often as with `\`.
_SEPARATOR: Final = r"(?:\\\\|[\\/])"


def _local_path_pattern(needles: Sequence[bytes]) -> re.Pattern[str] | None:
    """One pattern for every path in `needles`, each separator matching any spelling of one,
    the longest path first: an alternation takes the first branch that matches where it
    starts, so a folder inside the home folder goes whole, not as the home folder and a tail."""
    branches: dict[str, int] = {}
    for needle in needles:
        parts = re.split(r"[\\/]+", needle.decode("utf-8", "replace"))
        if not any(parts):
            continue
        branch = _SEPARATOR.join(re.escape(part) for part in parts)
        branches[branch] = max(branches.get(branch, 0), sum(len(part) for part in parts))
    if not branches:
        return None
    ordered = sorted(branches, key=lambda b: (branches[b], len(b)), reverse=True)
    return re.compile("|".join(ordered))


def _publish(
    request: VlaLitertExportRequest,
    export: VlaLitertExport,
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
    events.artifact(str(target), name=f"litert vla {export.recipe}", verified=False)


def summarise(result: VlaLitertExportResult) -> list[str]:
    lines = [
        f"outcome: {result.outcome.value}",
        f"  {result.request.model} ({result.policy or 'policy not read'}): LiteRT of "
        f"sample_actions, {', '.join(result.request.recipes)}",
    ]
    if result.interface is not None:
        lines.append(
            f"  interface: {len(result.interface['camera_keys'])} camera(s) "
            f"{result.interface['image_hw'][0]}x{result.interface['image_hw'][1]}, language "
            f"{result.interface['lang_width']} tokens, actions "
            f"{result.interface['chunk_size']}x{result.interface['max_action_dim']}"
        )
    effect = (result.patches or {}).get("effect")
    if isinstance(effect, dict) and _number(effect.get("max_abs")):
        lines.append(
            f"  rewrites: max |Δ| {effect['max_abs']:.3g} on the torch policy's actions "
            "(with against without)"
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
        parity = export.parity
        if isinstance(parity, dict) and _number(parity.get("max_abs")):
            lines.append(
                f"  {label}: max |Δ| {parity['max_abs']:.3g}, mean |Δ| "
                f"{parity.get('mean_abs', float('nan')):.3g} against patched torch fp32"
            )
        for text in export.limitations:
            lines.append(f"  note: {label}: {text}")
        for check in export.checks.checks:
            if check.outcome is not Outcome.PASSED:
                lines.append(f"  {check.outcome.value}: {check.name} — {check.detail}")
            elif check.caveat:
                # A pass with a known cost (`checks.Check.caveat`): never shown as a plain pass.
                lines.append(f"  ! {label}: {check.name} — {check.caveat}")
    for text in result.limitations:
        lines.append(f"  note: {text}")
    if any(e.published for e in result.exports):
        lines.append(f"  note: {NOT_VERIFIED}")
    return lines


__all__ = [
    "DEFAULT_TIMEOUT_S",
    "EXPECTED_WEIGHTS",
    "PATCHES",
    "VLA_LITERT_SCHEMA",
    "VlaLitertConvertError",
    "VlaLitertExport",
    "VlaLitertExportRequest",
    "VlaLitertExportResult",
    "audit_verdict",
    "litert_interface_block",
    "parity_verdict",
    "named_int4_caveat",
    "recipe_problem",
    "run_vla_litert_export",
    "summarise",
    "unbuilt_int4",
    "answer_before_gptq",
    "gptq_did_not_end",
    "not_built",
]


# Whether a LiteRT file holds no embedding table other than an int8 one, and `gpu_sharing`, the
# rule for constant_tensor_sharing on the GPU built on it, which every LiteRT verify script
# follows (SmolVLA's, GR00T's, π0.5's and Whisper's). Script source; it imports what it uses.
EMBEDDING_TABLES_SOURCE: Final = r'''
def no_float_embedding_table(path):
    """Whether every embedding table of the file is INT8 quantized (read through a DEQUANTIZE, as a
    weight-only file holds it): the table of each EMBEDDING_LOOKUP (its second input) and of each
    GATHER on a constant (its first), read from the flatbuffer; True for a file with no table.
    ai-edge-litert 2.3.0's Metal delegate stops the process on a float table with
    constant_tensor_sharing ("EMBEDDING_LOOKUP: Unsupported external weights type"), and builds
    blockwise int4 weights correctly only with it, so sharing is on exactly when this holds: a
    SmolVLA file always has its table; of GR00T's graphs only `embed` has one."""
    import mmap

    from ai_edge_litert import schema_py_generated as schema

    tables = []
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        model = schema.Model.GetRootAs(buf, 0)
        codes = [max(model.OperatorCodes(i).BuiltinCode(),
                     model.OperatorCodes(i).DeprecatedBuiltinCode())
                 for i in range(model.OperatorCodesLength())]
        for g in range(model.SubgraphsLength()):
            sub = model.Subgraphs(g)
            dequantized = {}
            for o in range(sub.OperatorsLength()):
                op = sub.Operators(o)
                if codes[op.OpcodeIndex()] == schema.BuiltinOperator.DEQUANTIZE:
                    dequantized[op.Outputs(0)] = op.Inputs(0)
            for o in range(sub.OperatorsLength()):
                op = sub.Operators(o)
                code = codes[op.OpcodeIndex()]
                if code == schema.BuiltinOperator.EMBEDDING_LOOKUP:
                    slot = 1
                elif code == schema.BuiltinOperator.GATHER:
                    slot = 0
                else:
                    continue
                table = sub.Tensors(dequantized.get(op.Inputs(slot), op.Inputs(slot)))
                if code == schema.BuiltinOperator.GATHER and table.Buffer() <= 0:
                    continue
                q = table.Quantization()
                tables.append(table.Type() == schema.TensorType.INT8 and q is not None
                              and (q.ScaleLength() > 0 or q.DetailsType() != 0))
    return all(tables)


def gpu_sharing(path, gpu):
    """Whether the LiteRT file at `path` is compiled with constant_tensor_sharing, the one rule
    every verify script follows: never off the GPU, and never on Linux, where a graph compiled
    with sharing stops the process (signal 11, google-ai-edge/LiteRT#13533: every wheel from
    2.1.6, add_simple.tflite included); elsewhere exactly when the file holds no float embedding
    table (`no_float_embedding_table`)."""
    import sys

    return gpu and not sys.platform.startswith("linux") and no_float_embedding_table(path)
'''

# The measuring and quantizing half of the VLA export scripts, shared by SmolVLA's (`EXPORT_SCRIPT`)
# and GR00T's (`vla_groot`): run statistics, CompiledModel on the CPU, the flatbuffer audits and
# litert-quantizer with the generated rules. Plain functions; each script defines `versions()`
# and imports collections, json, mmap and os.
SCRIPT_TOOLS: Final = r'''
# -- measuring -----------------------------------------------------------------------------------


def gptq_not_finished(gptq):
    """A recipe answer for an int4 GPTQ did not finish: no file, GPTQ's own reason."""
    return {"ok": False, "phase": "gptq", "reason": gptq.get("reason"),
            "int4_weights": {k: v for k, v in gptq.items() if k != "grid"}}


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


def open_cpu(path, threads):
    from ai_edge_litert.compiled_model import CompiledModel
    from ai_edge_litert.hardware_accelerator import HardwareAccelerator
    from ai_edge_litert.options import CpuOptions, Options

    options = Options(hardware_accelerators=HardwareAccelerator.CPU,
                      cpu_options=CpuOptions(num_threads=threads))
    return CompiledModel.from_file(str(path), options=options)


def details(entries):
    return [{"name": n, "dtype": str(d["dtype"]), "shape": [int(x) for x in d["shape"]]}
            for n, d in entries]


def audit(path):
    """Every tensor's type, the constant tensors' types and bytes, the quantized constants and the
    operators, read from the flatbuffer itself (ai_edge_litert's generated schema)."""
    from ai_edge_litert import schema_py_generated as schema

    dtype_names = {v: k for k, v in vars(schema.TensorType).items() if not k.startswith("_")}
    op_names = {v: k for k, v in vars(schema.BuiltinOperator).items() if not k.startswith("_")}
    tensors, constants, nbytes = (collections.Counter() for _ in range(3))
    quantized, blockwise, ops = (collections.Counter() for _ in range(3))
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        model = schema.Model.GetRootAs(buf, 0)
        codes = []
        for i in range(model.OperatorCodesLength()):
            code = model.OperatorCodes(i)
            builtin = max(code.BuiltinCode(), code.DeprecatedBuiltinCode())
            if builtin == schema.BuiltinOperator.CUSTOM:
                custom = code.CustomCode()
                codes.append("CUSTOM:" + (custom.decode() if custom else "?"))
            else:
                codes.append(op_names.get(builtin, f"BUILTIN_{builtin}"))
        subgraphs = model.SubgraphsLength()
        for g in range(subgraphs):
            sub = model.Subgraphs(g)
            for t in range(sub.TensorsLength()):
                tensor = sub.Tensors(t)
                kind = dtype_names.get(tensor.Type(), f"TYPE_{tensor.Type()}")
                tensors[kind] += 1
                index = tensor.Buffer()
                if index <= 0:
                    continue
                buffer = model.Buffers(index)
                size = buffer.DataLength() or (buffer.Size() if buffer.Offset() > 1 else 0)
                if not size:
                    continue
                constants[kind] += 1
                nbytes[kind] += int(size)
                q = tensor.Quantization()
                if q is not None and (q.ScaleLength() > 0 or q.DetailsType() != 0):
                    quantized[kind] += 1
                    if q.DetailsType() == schema.QuantizationDetails.BlockwiseQuantization:
                        blockwise[kind] += 1
            for o in range(sub.OperatorsLength()):
                ops[codes[sub.Operators(o).OpcodeIndex()]] += 1
    return {"tensors_by_dtype": dict(sorted(tensors.items())),
            "constants_by_dtype": dict(sorted(constants.items())),
            "constant_bytes_by_dtype": dict(sorted(nbytes.items())),
            "quantized_constants_by_dtype": dict(sorted(quantized.items())),
            "blockwise_constants_by_dtype": dict(sorted(blockwise.items())),
            "ops": dict(sorted(ops.items())), "operators": sum(ops.values()),
            "subgraphs": subgraphs, "file_bytes": os.path.getsize(path)}


def weight_audit(path, block, marked=None):
    """Every weight a FULLY_CONNECTED, EMBEDDING_LOOKUP, GATHER, BATCH_MATMUL or convolution
    (CONV_2D, DEPTHWISE_CONV_2D, CONV_3D, TRANSPOSE_CONV: its kernel) op reads (a
    GATHER's table is its first input, the others' weight their second; a BATCH_MATMUL's either
    operand where it is a constant, as a linear layer litert_torch did not write as
    FULLY_CONNECTED is, GR00T's one-row tables in the float graphs), as the file holds it,
    counted by kind: [op, dtype, quantized, blockwise, unaligned, single_block, flattening,
    count]. A weight read through a DEQUANTIZE, TRANSPOSE or RESHAPE of a constant is that
    constant (`constant_source`). A constant two ops of different kinds read (a table a GATHER
    and a matmul share) is a row for each kind, held to each one's rule. A quantized
    embedding table, and a vocabulary head (a FULLY_CONNECTED weight of a table's shape), not in
    blocks must carry one scale a row along dimension 0; otherwise its dtype reads, say, "INT8
    per-tensor" and no rule expects it. `unaligned` is a 2-D weight
    whose shape[1] `block` does not divide; `single_block` one whose shape[1] is `block`;
    `flattening` a weight one of whose FULLY_CONNECTED ops takes a 3-D input to a 2-D output: the
    selections `generated_fully_connected` makes on the float file. With `marked`, a set of op
    scopes (each op's output tensor name), every row also says, before its count, whether one of
    the weight's ops is among them: a selection read off the float file's values, not its
    shapes (GR00T's `vanishing_weights`)."""
    from ai_edge_litert import schema_py_generated as schema

    def dims(tensor):
        return [int(x) for x in tensor.ShapeAsNumpy()] if tensor.ShapeLength() else []

    names = {v: k for k, v in vars(schema.TensorType).items() if not k.startswith("_")}
    read_by = {schema.BuiltinOperator.FULLY_CONNECTED: ("FULLY_CONNECTED", 1),
               schema.BuiltinOperator.EMBEDDING_LOOKUP: ("EMBEDDING_LOOKUP", 1),
               schema.BuiltinOperator.GATHER: ("GATHER", 0),
               schema.BuiltinOperator.BATCH_MATMUL: ("BATCH_MATMUL", 1),
               schema.BuiltinOperator.CONV_2D: ("CONV_2D", 1),
               schema.BuiltinOperator.DEPTHWISE_CONV_2D: ("DEPTHWISE_CONV_2D", 1),
               schema.BuiltinOperator.CONV_3D: ("CONV_3D", 1),
               schema.BuiltinOperator.TRANSPOSE_CONV: ("TRANSPOSE_CONV", 1)}
    found = {}
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        model = schema.Model.GetRootAs(buf, 0)
        codes = [max(model.OperatorCodes(i).BuiltinCode(),
                     model.OperatorCodes(i).DeprecatedBuiltinCode())
                 for i in range(model.OperatorCodesLength())]
        uses, tables = [], set()
        for g in range(model.SubgraphsLength()):
            sub = model.Subgraphs(g)
            source = constant_source(schema, model, sub, codes)
            computed = from_constants(model, sub)
            for o in range(sub.OperatorsLength()):
                op = sub.Operators(o)
                kind, slot = read_by.get(codes[op.OpcodeIndex()], (None, None))
                if kind is None or op.InputsLength() < 2:
                    continue
                slots = (0, 1) if kind == "BATCH_MATMUL" else (slot,)
                for i in slots:
                    if op.Inputs(i) < 0:
                        continue
                    index = source(op.Inputs(i))
                    if index is None and kind in CONVOLUTION_KINDS and computed(
                            op.Inputs(i)):
                        # A kernel computed from constants by an op that is not only a move of
                        # one: its dtype is not read, so no rule can pass it.
                        key = (g, op.Inputs(i), kind)
                        found.setdefault(key, [kind, UNRESOLVED_KERNEL, False, False, False,
                                               False, False,
                                               *(() if marked is None else (False,))])
                        continue
                    if index is None:
                        # Attention's products read two activations: no constant.
                        continue
                    uses.append((g, sub, op, kind, index))
                    if kind in ("GATHER", "EMBEDDING_LOOKUP"):
                        tables.add(tuple(dims(sub.Tensors(index))))
        for g, sub, op, kind, index in uses:
            weight = sub.Tensors(index)
            per_row = kind in ("GATHER", "EMBEDDING_LOOKUP") or (
                kind == "FULLY_CONNECTED" and tuple(dims(weight)) in tables)
            _audit_row(schema, sub, op, kind, index, weight, g, block, marked, names, dims,
                       found, per_row)
    counts = collections.Counter(tuple(v) for v in found.values())
    return [[*k, n] for k, n in sorted(counts.items(), key=str)]


# A convolution kernel computed from constants by an op that is not only a move of one
# (`constant_source`): `weight_audit`'s dtype for it (the host's vla_litert.UNRESOLVED_KERNEL).
UNRESOLVED_KERNEL = "UNRESOLVED_CONSTANT"
CONVOLUTION_KINDS = ("CONV_2D", "DEPTHWISE_CONV_2D", "CONV_3D", "TRANSPOSE_CONV")


def from_constants(model, sub):
    """A function from a tensor index of `sub` to whether it is computed from constants alone:
    a constant, or the output of an op every input of which is (a graph's input, or an op's
    output from one, is not)."""
    made_by = {}
    for o in range(sub.OperatorsLength()):
        op = sub.Operators(o)
        for k in range(op.OutputsLength()):
            made_by[op.Outputs(k)] = [op.Inputs(i) for i in range(op.InputsLength())]
    known = {}

    def holds_data(index):
        tensor = sub.Tensors(index)
        data = model.Buffers(tensor.Buffer()) if tensor.Buffer() > 0 else None
        return data is not None and (data.DataLength() > 0 or data.Offset() > 1)

    def constant(index):
        # Depth first on an explicit stack, a graph's chain of ops being as deep as it is long:
        # each tensor is first opened (its inputs pushed), then, when they are known, decided.
        # One reached again while still open is on a cycle, which no constant closes: decided
        # then, from inputs not yet known taken as not constant.
        stack, opened = [index], set()
        while stack:
            at = stack[-1]
            if at in known:
                stack.pop()
                continue
            inputs = [i for i in made_by.get(at, ()) if i >= 0]
            if at not in opened:
                opened.add(at)
                if holds_data(at):
                    known[at] = True
                elif at not in made_by:
                    known[at] = False
                else:
                    stack.extend(i for i in inputs if i not in known)
                continue
            known[at] = all(known.get(i, False) for i in inputs)
        return known[index]

    return constant


def constant_source(schema, model, sub, codes):
    """A function from a tensor index of `sub` to the constant it is (one whose buffer holds
    data), through the DEQUANTIZE, TRANSPOSE, RESHAPE, EXPAND_DIMS and SQUEEZE ops that only move
    a constant's values, or None for an activation. Given a list `moved`, it appends the codes
    passed other than DEQUANTIZE. The dtype audit and the grid check both resolve constants with
    it."""
    through = {schema.BuiltinOperator.DEQUANTIZE, schema.BuiltinOperator.TRANSPOSE,
               schema.BuiltinOperator.RESHAPE, schema.BuiltinOperator.EXPAND_DIMS,
               schema.BuiltinOperator.SQUEEZE}
    made_by = {}
    for o in range(sub.OperatorsLength()):
        op = sub.Operators(o)
        if codes[op.OpcodeIndex()] in through and op.InputsLength() >= 1:
            made_by[op.Outputs(0)] = (op.Inputs(0), codes[op.OpcodeIndex()])

    def holds_data(index):
        tensor = sub.Tensors(index)
        if tensor.Buffer() <= 0:
            return False
        data = model.Buffers(tensor.Buffer())
        return data.DataLength() > 0 or data.Offset() > 1

    def source(index, moved=None):
        seen = set()
        while index >= 0 and index not in seen:
            seen.add(index)
            if holds_data(index):
                return index
            if index not in made_by:
                return None
            index, code = made_by[index]
            if moved is not None and code != schema.BuiltinOperator.DEQUANTIZE:
                moved.append(code)
        return None

    return source


def _audit_row(schema, sub, op, kind, index, weight, g, block, marked, names, dims, found,
               per_row=False):
    """`weight_audit`'s row for one op's constant `weight` (tensor `index` of graph `g`), read as
    a weight of `kind`. `per_row`: a table or vocabulary head, whose scales are read too."""
    q = weight.Quantization()
    quantized = q is not None and (q.ScaleLength() > 0 or q.DetailsType() != 0)
    blockwise = bool(quantized and q.DetailsType()
                     == schema.QuantizationDetails.BlockwiseQuantization)
    shape = dims(weight)
    flattening = (kind == "FULLY_CONNECTED"
                  and len(dims(sub.Tensors(op.Inputs(0)))) == 3
                  and len(dims(sub.Tensors(op.Outputs(0)))) == 2)
    dtype = names.get(weight.Type(), f"TYPE_{weight.Type()}")
    if per_row and quantized and not blockwise:
        dtype += scales_off_rows(q, shape)
    entry = found.setdefault((g, index, kind), [
        kind, dtype, quantized, blockwise,
        len(shape) == 2 and shape[1] % block != 0,
        len(shape) == 2 and shape[1] == block, False,
        *(() if marked is None else (False,))])
    entry[6] = entry[6] or flattening
    if marked is not None:
        entry[7] = entry[7] or sub.Tensors(op.Outputs(0)).Name().decode() in marked


def scales_off_rows(q, shape):
    """"" for a quantization with one scale a row of `shape` along dimension 0, else what it
    has instead (" per-tensor", or " 64 scales on dimension 1"), for `_audit_row`'s dtype."""
    n = q.ScaleLength()
    if shape and n == shape[0] and q.QuantizedDimension() == 0:
        return ""
    if n == 1:
        return " per-tensor"
    return f" {n} scales on dimension {q.QuantizedDimension()}"


def quantizer_recipe(rules):
    """What `Quantizer.load_quantization_recipe` takes for `rules`, as export_lib.quantize_model
    read it in litert-torch 0.10.0: a rules file by its path, else the quantizer's own recipe
    function of that name, called. A list is the rules themselves (a VLA recipe defined inline).
    0.11.1's `quantize_model` also takes its own LLM recipe names (`_LOCAL_QUANTIZATION_RECIPES`:
    Gemma 4, Qwen 3.5, MoE and embedding variants); those are not taken here."""
    from litert_quantizer import recipe as recipe_lib

    if isinstance(rules, list):
        return rules
    if rules.endswith(".json"):
        return rules
    if callable(getattr(recipe_lib, rules, None)):
        return getattr(recipe_lib, rules)()
    raise ValueError(f"litert-quantizer {versions().get('litert-quantizer')} has no recipe "
                     f"named {rules!r} (litert_quantizer.recipe)")


def generated_fully_connected(path, select, block, include=(), exclude=()):
    """The FULLY_CONNECTED ops of the float file that a generated rule covers, chosen by weight:
    "unaligned", a constant 2-D weight whose input dimension (shape[1]) `block` does not divide;
    "flattening", a constant weight one of whose ops takes a 3-D input to a 2-D output. Every op
    of a chosen weight is covered (the quantizer stops on one weight given two configurations).
    Their scopes (the op's output tensor name, which litert-quantizer matches a rule's regex
    against, followed by ';'), the distinct weights and their shapes, and one regex matching
    exactly those scopes. `include` and `exclude` are op scopes whose weights are added to the
    selection or left out of it (GR00T's int4, `vla_groot`)."""
    import re
    from ai_edge_litert import schema_py_generated as schema

    def dims(tensor):
        return [int(x) for x in tensor.ShapeAsNumpy()] if tensor.ShapeLength() else []

    uses = []
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        model = schema.Model.GetRootAs(buf, 0)
        codes = [max(model.OperatorCodes(i).BuiltinCode(),
                     model.OperatorCodes(i).DeprecatedBuiltinCode())
                 for i in range(model.OperatorCodesLength())]
        for g in range(model.SubgraphsLength()):
            sub = model.Subgraphs(g)
            for o in range(sub.OperatorsLength()):
                op = sub.Operators(o)
                if codes[op.OpcodeIndex()] != schema.BuiltinOperator.FULLY_CONNECTED:
                    continue
                if op.InputsLength() < 2 or op.Inputs(1) < 0:
                    continue
                weight = sub.Tensors(op.Inputs(1))
                if weight.Buffer() <= 0 or len(dims(weight)) != 2:
                    continue
                uses.append({"weight": (g, op.Inputs(1)), "shape": dims(weight),
                             "rank_in": len(dims(sub.Tensors(op.Inputs(0)))),
                             "rank_out": len(dims(sub.Tensors(op.Outputs(0)))),
                             "scope": sub.Tensors(op.Outputs(0)).Name().decode()})
    if select == "unaligned":
        chosen = {u["weight"] for u in uses if u["shape"][1] % block}
    elif select == "single_block":
        chosen = {u["weight"] for u in uses if u["shape"][1] == block}
    elif select == "flattening":
        chosen = {u["weight"] for u in uses if u["rank_in"] == 3 and u["rank_out"] == 2}
    else:
        raise ValueError(f"no selection named {select!r}")
    chosen |= {u["weight"] for u in uses if u["scope"] in include}
    chosen -= {u["weight"] for u in uses if u["scope"] in exclude}
    ops = sorted({u["scope"] for u in uses if u["weight"] in chosen})
    shapes = collections.Counter()
    for key in chosen:
        shape = next(u["shape"] for u in uses if u["weight"] == key)
        shapes["x".join(map(str, shape))] += 1
    regex = ("^(?:" + "|".join(re.escape(n) for n in ops) + ");$") if ops else None
    return {"select": select, "block": block, "ops": ops, "weights": len(chosen),
            "weight_shapes": dict(sorted(shapes.items())), "regex": regex}


def with_generated(recipe, generated, rule):
    """`recipe` (a rules file or a list of rules) with `rule` for the generated ops appended last:
    litert-quantizer lets a later rule override an earlier one for the ops both match."""
    rules = json.load(open(recipe, encoding="utf-8")) if isinstance(recipe, str) else list(recipe)
    if generated["regex"] is None:
        return rules
    return [*rules, {**rule, "regex": generated["regex"]}]


def quantize(src, dst, recipe):
    from litert_quantizer import quantizer

    qt = quantizer.Quantizer(str(src))
    qt.load_quantization_recipe(recipe)
    qt.quantize().export_model(str(dst), overwrite=True)


'''

_SMOLVLA_SCRIPT_HEAD: Final = r'''
"""Export a SmolVLA policy's sample_actions to LiteRT, quantize it per recipe, compare it.

`check_metadata` is vla_dataset.DATASET_CHECK_SOURCE, put ahead of this source; the GPTQ
arithmetic is gptq_core.py, copied beside this script.
"""
import collections
import importlib.metadata
import json
import math
import mmap
import os
import re
import sys
import time
import traceback

VERSIONED = ("lerobot", "torch", "transformers", "litert-torch", "litert-converter",
             "ai-edge-litert", "litert-quantizer", "jax", "jaxlib", "numpy")
# Token ids of the parity inputs are drawn below this, as the probe export drew them.
TOKEN_BOUND = 1000
SIGNATURE = "serving_default"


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


# -- the rewrites (vla_litert.PATCHES says why each one is needed) -------------------------------


def _bucketize_right(x, boundaries):
    """torch.bucketize(x, boundaries, right=True): the number of boundaries <= x."""
    return (x[..., None] >= boundaries).sum(-1)


def smolvlm_vision_embeddings_forward(self, pixel_values, patch_attention_mask):
    """SmolVLMVisionEmbeddings.forward of transformers 5.22.2 (modeling_smolvlm.py:90-133) with
    bucketize written as a comparison and a sum, the boolean index assignment as torch.where and
    the patch fractions in float32."""
    import torch

    batch_size, _, max_im_h, max_im_w = pixel_values.shape
    patch_embeds = self.patch_embedding(pixel_values)
    embeddings = patch_embeds.flatten(2).transpose(1, 2)
    grid = getattr(self, "_litetune_full_grid", None)
    if grid is not None and batch_size == 1 and tuple(patch_attention_mask.shape[1:]) == grid[0]:
        # The tower was called without a mask (smolvlm_full_grid_position_ids): every patch is
        # valid, and the ids are the host-computed constant.
        return embeddings + self.position_embedding(grid[1])
    boundaries = torch.arange(1 / self.num_patches_per_side, 1.0, 1 / self.num_patches_per_side,
                              device=pixel_values.device)
    nb_patches_h = patch_attention_mask[:, :, 0].sum(dim=1)
    nb_patches_w = patch_attention_mask[:, 0, :].sum(dim=1)
    step_h = 1.0 / nb_patches_h.to(torch.float32)
    step_w = 1.0 / nb_patches_w.to(torch.float32)
    h_indices = torch.arange(patch_attention_mask.size(1), device=pixel_values.device,
                             dtype=torch.float32)
    w_indices = torch.arange(patch_attention_mask.size(2), device=pixel_values.device,
                             dtype=torch.float32)
    fh = torch.clamp(h_indices[None, :] * step_h[:, None], max=(1.0 - 1e-6))
    fw = torch.clamp(w_indices[None, :] * step_w[:, None], max=(1.0 - 1e-6))
    bh = _bucketize_right(fh, boundaries)
    bw = _bucketize_right(fw, boundaries)
    pos_ids = (bh[:, :, None] * self.num_patches_per_side + bw[:, None, :]).reshape(batch_size, -1)
    mask = patch_attention_mask.view(batch_size, -1)
    position_ids = torch.where(mask, pos_ids, 0)
    return embeddings + self.position_embedding(position_ids)


def apply_rope(x, positions, max_wavelength=10_000):
    """lerobot 0.7.0 smolvlm_with_expert.apply_rope with torch.cat in place of empty_like and
    slice assignment; the same arithmetic."""
    import torch

    d_half = x.shape[-1] // 2
    dtype = x.dtype
    x = x.to(torch.float32)
    freq_exponents = (2.0 / x.shape[-1]) * torch.arange(d_half, dtype=torch.float32,
                                                        device=x.device)
    timescale = max_wavelength**freq_exponents
    radians = positions[..., None].to(torch.float32) / timescale[None, None, :].to(torch.float32)
    radians = radians[..., None, :]
    sin, cos = torch.sin(radians), torch.cos(radians)
    x1, x2 = x.split(d_half, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(dtype)


def sinusoidal_float32(time, dimension, min_period, max_period, device="cpu"):
    """lerobot 0.7.0 common/vla_utils.create_sinusoidal_pos_embedding with the float64 frequency
    table computed on the host and folded into the graph as a float32 constant, and the product,
    sine and cosine in float32."""
    import numpy as np
    import torch

    if dimension % 2 != 0:
        raise ValueError(f"dimension ({dimension}) must be divisible by 2")
    fraction = np.linspace(0.0, 1.0, dimension // 2, dtype=np.float64)
    scaling = (1.0 / (min_period * (max_period / min_period) ** fraction) * 2 * math.pi)
    scaling = torch.from_numpy(scaling.astype(np.float32)).to(time.device)
    x = time.to(torch.float32)[..., None] * scaling
    return torch.cat([torch.sin(x), torch.cos(x)], dim=-1)


def full_grid_position_ids(embeddings, n_h, n_w):
    """The position ids transformers 5.22.2 gives a batch of one with every patch valid
    (SmolVLMVisionEmbeddings.forward, modeling_smolvlm.py:90-133, its own arithmetic and
    torch.bucketize), computed eagerly on the host: [1, n_h * n_w] int64."""
    import torch

    with torch.no_grad():
        mask = torch.ones(1, n_h, n_w, dtype=torch.bool)
        side = embeddings.num_patches_per_side
        boundaries = torch.arange(1 / side, 1.0, 1 / side)
        step_h = 1.0 / mask[:, :, 0].sum(dim=1)
        step_w = 1.0 / mask[:, 0, :].sum(dim=1)
        fh = torch.arange(n_h, dtype=torch.float32)[None, :] * step_h[:, None]
        fw = torch.arange(n_w, dtype=torch.float32)[None, :] * step_w[:, None]
        bh = torch.bucketize(torch.clamp(fh, max=(1.0 - 1e-6)), boundaries, right=True)
        bw = torch.bucketize(torch.clamp(fw, max=(1.0 - 1e-6)), boundaries, right=True)
        return (bh[:, :, None] * side + bw[:, None, :]).reshape(1, -1).clone()


def vision_transformer_forward(original):
    """SmolVLMVisionTransformer.forward that, called without a patch mask, tells its embeddings
    the full grid's host-computed ids for that one call (smolvlm_full_grid_position_ids)."""

    def forward(self, pixel_values, patch_attention_mask=None, **kwargs):
        grids = getattr(self.embeddings, "_litetune_grids", {})
        shape = (pixel_values.size(2) // self.patch_size, pixel_values.size(3) // self.patch_size)
        if patch_attention_mask is not None or shape not in grids:
            return original(self, pixel_values, patch_attention_mask, **kwargs)
        self.embeddings._litetune_full_grid = (shape, grids[shape])
        try:
            return original(self, pixel_values, None, **kwargs)
        finally:
            self.embeddings._litetune_full_grid = None

    return forward


def grouped_attention_forward(self, attention_mask, batch_size, head_dim, query_states,
                              key_states, value_states):
    """lerobot 0.7.0 SmolVLMWithExpertModel.eager_attention_forward without the 5-D repeat of
    the key/value heads: query head h = kv * groups + g is row g * q_len + s of key/value head kv
    (the order LeRobot's expand and reshape give), the mask concatenated once per group."""
    import torch
    from torch import nn

    heads = self.num_attention_heads
    kv_heads = self.num_key_value_heads
    groups = heads // kv_heads
    q_len = query_states.shape[1]
    query = query_states.to(dtype=torch.float32).transpose(1, 2)
    query = query.reshape(batch_size, kv_heads, groups * q_len, head_dim)
    key = key_states.to(dtype=torch.float32).transpose(1, 2)
    value = value_states.transpose(1, 2)
    att_weights = torch.matmul(query, key.transpose(2, 3))
    att_weights *= head_dim**-0.5
    att_weights = att_weights.to(dtype=torch.float32)
    big_neg = torch.finfo(att_weights.dtype).min
    mask = torch.cat([attention_mask] * groups, dim=1)[:, None, :, :]
    probs = nn.functional.softmax(torch.where(mask, att_weights, big_neg), dim=-1)
    probs = probs.to(dtype=value.dtype)
    att_output = torch.matmul(probs, value).reshape(batch_size, heads, q_len, head_dim)
    att_output = att_output.permute(0, 2, 1, 3)
    return att_output.reshape(batch_size, -1, heads * head_dim)


SCOPED_CALLERS = ("lerobot.", "transformers.")


def _from_model_code():
    """Whether the caller of the patched torch function is LeRobot's or transformers' code (two
    frames up: the patched function, then its caller), so torch's own Python is left alone."""
    name = sys._getframe(2).f_globals.get("__name__", "")
    return name.startswith(SCOPED_CALLERS)


def expand_by_matmul(original, x, sizes):
    """x.expand(*sizes) with every widened size-1 dimension made by a matmul with ones, in
    float32 and cast back (expand_by_matmul in vla_litert.PATCHES)."""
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


def cumsum_float32(original, x, dim, **kwargs):
    """torch.cumsum of a boolean or integer tensor, summed in float32 and returned as the int64
    torch.cumsum gives (cumsum_float32 in vla_litert.PATCHES)."""
    import torch

    if x.is_floating_point() or kwargs.get("dtype") is not None:
        return original(x, dim, **kwargs)
    return original(x.to(torch.float32), dim).to(torch.int64)


def gpu_scope(fn):
    """`fn` with torch.Tensor.expand, expand_as and torch.cumsum replaced, for calls from
    LeRobot's or transformers' code, while it runs."""
    import functools
    import torch

    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        expand, expand_as, cumsum = torch.Tensor.expand, torch.Tensor.expand_as, torch.cumsum

        def new_expand(self, *sizes):
            if not _from_model_code():
                return expand(self, *sizes)
            return expand_by_matmul(expand, self, sizes)

        def new_expand_as(self, other):
            if not _from_model_code():
                return expand_as(self, other)
            return expand_by_matmul(expand, self, (tuple(other.shape),))

        def new_cumsum(x, dim=None, **kw):
            if not _from_model_code():
                return cumsum(x, dim, **kw)
            return cumsum_float32(cumsum, x, dim, **kw)

        torch.Tensor.expand, torch.Tensor.expand_as, torch.cumsum = (
            new_expand, new_expand_as, new_cumsum)
        try:
            return fn(*args, **kwargs)
        finally:
            torch.Tensor.expand, torch.Tensor.expand_as, torch.cumsum = expand, expand_as, cumsum

    return wrapped


def apply_patches(model):
    import torch
    from lerobot.policies.smolvla import modeling_smolvla, smolvlm_with_expert
    from transformers.models.smolvlm import modeling_smolvlm

    modeling_smolvlm.SmolVLMVisionEmbeddings.forward = smolvlm_vision_embeddings_forward
    smolvlm_with_expert.apply_rope = apply_rope
    changed = 0
    grids = 0
    for module in model.modules():
        if isinstance(module, torch.nn.Conv2d) and module.padding == "valid":
            module.padding = (0, 0)
            changed += 1
        if isinstance(module, modeling_smolvlm.SmolVLMVisionEmbeddings):
            side = module.num_patches_per_side
            module._litetune_grids = {(side, side): full_grid_position_ids(module, side, side)}
            module._litetune_full_grid = None
            grids += 1
    modeling_smolvla.create_sinusoidal_pos_embedding = sinusoidal_float32
    tower = modeling_smolvlm.SmolVLMVisionTransformer
    tower.forward = vision_transformer_forward(tower.forward)
    smolvlm_with_expert.SmolVLMWithExpertModel.eager_attention_forward = grouped_attention_forward
    flow = modeling_smolvla.VLAFlowMatching
    flow.sample_actions = gpu_scope(flow.sample_actions)
    return {"conv2d_valid_padding": changed, "full_grid_embeddings": grids}


'''

# The calibration half of GPTQ for a VLA policy, shared by the SmolVLA scripts of `convert
# litertlm` (`EXPORT_SCRIPT`) and `convert onnx` (`vla_convert`): the policy's own frames, the
# input Hessians of the layers GPTQ is for, and gptq_core.py, copied beside the script. Uses
# `check_metadata` (vla_dataset.DATASET_CHECK_SOURCE), which each script puts ahead of it.
GPTQ_CALIBRATION_SOURCE: Final = r'''
def episode_tasks(meta, task_source):
    """Each episode's task or tasks, as a key to group it by, read where prepare read them:
    the episode table's `tasks`, or, for a dataset whose table has none (lerobot/libero), the
    `task_index` of the episode's frames in data/, which `check_metadata` has fetched."""
    if task_source == "meta/episodes":
        pairs = zip(meta.episodes["episode_index"], meta.episodes["tasks"])
        return {int(e): tuple(sorted(tasks)) for e, tasks in pairs}
    from pathlib import Path
    import pyarrow.parquet as pq

    found = {}
    for path in sorted((Path(meta.root) / "data").glob("**/*.parquet")):
        table = pq.read_table(path, columns=["episode_index", "task_index"])
        for row in table.group_by(["episode_index", "task_index"]).aggregate([]).to_pylist():
            found.setdefault(row["episode_index"], set()).add(row["task_index"])
    return {e: tuple(sorted(tasks)) for e, tasks in found.items()}


def shares(rng, sizes, total):
    """How many of `total` each group gives, {group: count}: one each in turn, in an order drawn
    with the seed, until the total is reached or every group has given all it has."""
    order = sorted(sizes)
    rng.shuffle(order)
    out = dict.fromkeys(order, 0)
    total = min(total, sum(sizes.values()))
    while total:
        for group in order:
            if total and out[group] < sizes[group]:
                out[group] += 1
                total -= 1
    return out


def episodes_by_task(rng, pool, task_of, at_least, frames):
    """The calibration episodes: EPISODES_PER_TASK of every task, and no fewer than `at_least`,
    but never more than there are frames to draw."""
    groups = {}
    for e in pool:
        groups.setdefault(task_of[e], []).append(e)
    total = min(max(at_least, EPISODES_PER_TASK * len(groups)), frames)
    count = shares(rng, {t: len(g) for t, g in groups.items()}, total)
    return sorted(e for t in sorted(groups) for e in rng.sample(groups[t], count[t]))


def frames_by_task(rng, row_tasks, frames):
    """The calibration rows: the same number from every task's episodes, as far as they go."""
    groups = {}
    for row, task in enumerate(row_tasks):
        groups.setdefault(task, []).append(row)
    count = shares(rng, {t: len(g) for t, g in groups.items()}, frames)
    return sorted(r for t in sorted(groups) for r in rng.sample(groups[t], count[t]))


# With 32 episodes drawn from all of lerobot/libero, 21 of its 40 tasks were calibrated on.
EPISODES_PER_TASK = 2


def calibration_dataset(torch, policy, cal):
    """The split's dataset, held to its digests first (`check_metadata`, as tune and verify):
    (episodes -> their LeRobotDataset, the policy's own preprocessor, {episode: its tasks}, the
    split's training episodes)."""
    from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata, resolve_delta_timestamps
    from lerobot.policies import make_pre_post_processors

    ds = cal["dataset"]
    meta = LeRobotDatasetMetadata(ds["repo_id"], root=ds["root"], revision=ds["revision"])
    _, problem = check_metadata(meta, ds)
    if problem is not None:
        raise ValueError(problem)
    task_of = episode_tasks(meta, ds["task_source"])
    pre, _ = make_pre_post_processors(
        policy_cfg=policy.config, pretrained_path=cal["policy"],
        preprocessor_overrides={"device_processor": {"device": "cpu"}})

    def dataset_of(episodes):
        # PyAV, whose wheel carries FFmpeg: the export environment needs no system FFmpeg
        # (envs.VLA_LITERT_EXPORT).
        return LeRobotDataset(ds["repo_id"], root=ds["root"], episodes=episodes,
                              delta_timestamps=resolve_delta_timestamps(policy.config, meta),
                              revision=ds["revision"], video_backend="pyav")

    return dataset_of, pre, task_of, sorted(int(e) for e in cal["episodes"])


def calibration_batches(torch, policy, cal, guard=None):
    """The policy's own preprocessor on `cal["frames"]` frames of the split's training episodes:
    drawn with the seed, evenly over the tasks those episodes perform (`episodes_by_task`,
    `frames_by_task`). Returns (episodes, tasks covered, rows, the batches). `guard(pre)`, when
    given, installs on the preprocessor what the export installs on its own (π0.5's refusal of a
    prompt its tokenizer would cut, `pi05_refuse_truncation`) and returns the exception it
    raises: such a frame is None among the batches."""
    import random
    from torch.utils.data import default_collate

    rng = random.Random(cal["seed"])
    dataset_of, pre, task_of, pool = calibration_dataset(torch, policy, cal)
    episodes = episodes_by_task(rng, pool, task_of, cal["min_episodes"], cal["frames"])
    dataset = dataset_of(episodes)
    row_tasks = [task_of[int(e)] for e in dataset.hf_dataset["episode_index"]]
    rows = frames_by_task(rng, row_tasks, cal["frames"])
    covered = len({task_of[e] for e in episodes})
    if guard is None:
        return episodes, covered, rows, (pre(default_collate([dataset[r]])) for r in rows)
    refused = guard(pre)

    def guarded():
        for r in rows:
            try:
                yield pre(default_collate([dataset[r]]))
            except refused:
                yield None
    return episodes, covered, rows, guarded()


def input_hessians(torch, np, policy, targets, batches, seed):
    """2/N X^T X of each target's input over every row the calibration frames feed it, through
    `predict_action_chunk` with seeded noise: the prefix once, the action expert at each step.
    Returns ({name: hessian or None}, frames, {name: rows})."""
    sums = {n: None for n in targets}
    counts = {n: 0 for n in targets}

    def hook_for(name):
        def hook(module, inputs):
            x = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).to(torch.float32)
            part = (x.T @ x).to(torch.float64)
            sums[name] = part if sums[name] is None else sums[name] + part
            counts[name] += int(x.shape[0])
        return hook

    hooks = [m.register_forward_pre_hook(hook_for(n)) for n, m in targets.items()]
    cfg = policy.config
    frames = 0
    try:
        with torch.no_grad():
            for i, batch in enumerate(batches):
                generator = torch.Generator().manual_seed(seed + i)
                noise = torch.randn((1, cfg.chunk_size, cfg.max_action_dim), generator=generator)
                policy.reset()
                policy.predict_action_chunk(batch, noise=noise)
                frames += 1
    finally:
        for h in hooks:
            h.remove()
    hessians = {n: (None if not counts[n] else (2.0 / counts[n]) * sums[n].numpy())
                for n in targets}
    return hessians, frames, counts


def joined_batches(torch, policy, items, size):
    """`items`, (batch, noise) of one frame each, joined along the batch axis up to `size` frames
    where their inputs have the same shapes, each frame keeping its own noise. The largest joined
    batch is held to its frames run one by one. Returns (batches, how), and `items` as they are
    where joining fails or changes the actions, or a frame has no batch axis of 1. `items` is
    emptied once joined, so the frames are not held twice."""
    groups = {}
    for batch, noise in items:
        key = tuple((k, tuple(v.shape), str(v.dtype)) for k, v in sorted(batch.items())
                    if isinstance(v, torch.Tensor))
        if any(not shape or shape[0] != 1 for _, shape, _ in key):
            return items, "frames run one by one: an input has no batch axis of 1"
        groups.setdefault(key, []).append((batch, noise))
    parts = [found[i:i + size] for found in groups.values() for i in range(0, len(found), size)]
    parts.sort(key=lambda part: -len(part))
    groups.clear()

    def join(part):
        joined = {}
        for k, v in part[0][0].items():
            vs = [b[k] for b, _ in part]
            joined[k] = (torch.cat(vs) if isinstance(v, torch.Tensor)
                         else [x for y in vs for x in y] if isinstance(v, list) else v)
        return joined, torch.cat([n for _, n in part])

    def run(batch, eps):
        policy.reset()
        with torch.no_grad():
            return policy.predict_action_chunk(dict(batch), noise=eps.clone())

    alone = torch.cat([run(b, n) for b, n in parts[0]])
    try:
        far = float((run(*join(parts[0])) - alone).abs().max())
    except Exception as exc:  # out of memory on the joined batch, say
        return items, f"frames run one by one: joined, the policy raised {type(exc).__name__}"
    # Not `far > ...`: a NaN is not taken either.
    if not far <= JOINED_TOLERANCE:
        return items, f"frames run one by one: joined, the actions moved by {far:.2g}"
    items.clear()
    out = []
    while parts:
        out.append(join(parts.pop(0)))
    return out, f"frames joined in batches of at most {size}"


# How far joining frames may move an action; 16 SmolVLA frames on a CPU moved one by 5.9e-4.
JOINED_TOLERANCE = 5e-3


def sequential_gptq(torch, np, core, policy, targets, batches, seed, quantise_group,
                    progress=None, batch_size=1, restore=True, after_last_call=False):
    """Sequential group-by-group GPTQ over `targets`: each shared-input group (`core.in_groups`)
    is measured on the current policy and quantized in place via `quantise_group(names, h)` before
    the next group is measured, so downstream layers see upstream quantization error.

    Verified accelerations (each checked on frame 0 and falling back to full-model sequential
    passes if verification fails):
    - Stage A: any `torch.nn.ModuleList` whose children's `forward()` are called directly in order
      with contiguous targets (SmolVLA's vision encoder) captures layer-0 inputs once and replays
      layer-by-layer, advancing quantized `hidden`; a list the frame runs more than once (the
      encoder, once a camera) is captured on every run of every frame, whatever frame 0 ran, so
      each layer's Hessian holds them all; with `after_last_call`, a frame that runs it fewer
      or more times than frame 0 fails.
    - Stage B: once all targets inside `policy.model.embed_prefix` are quantized, `embed_prefix`
      outputs are memoized per frame (cloned on read).
    - Stage C: once all targets inside call #0 of `policy.model.vlm_with_expert.forward` are
      quantized, call #0's output (including its KV cache) is deep-cloned and memoized per frame
      after a two-call frame-0 check catches in-place cache mutation.
    - Single-call groups (`call_counts == 1`) stop the forward once they have read as many inputs
      as that frame holds (one whole pass over frames 1..N-1 counts each frame's calls first,
      without `after_last_call`: a frame's cameras are not frame 0's); multi-call groups (e.g.
      Euler denoising steps) run the full frame, or with
      `after_last_call` (a graph whose calls a frame are fixed: π0.5's and GR00T's unrolled
      heads) stop once they have read as many inputs as on frame 0, the rest of the frame
      being computed for nothing; a frame whose calls differ from frame 0's, fewer or more,
      fails before any group is measured.

    Restores modified target weights (with `restore`, from a copy of them taken first) and
    temporary wrappers on any exception. Returns `(frames, counts, mode_description)`."""
    import copy

    class _Stop(Exception):
        pass

    cfg = policy.config
    items = []
    for i, batch in enumerate(batches):
        generator = torch.Generator().manual_seed(seed + i)
        noise = torch.randn((1, cfg.chunk_size, cfg.max_action_dim), generator=generator)
        items.append((batch, noise))
    real_frames = len(items)
    joined = None
    if batch_size > 1 and real_frames > 1:
        items, joined = joined_batches(torch, policy, items, batch_size)
    frames = len(items)
    counts = {n: 0 for n in targets}
    if progress is not None:
        progress["frames"] = real_frames
        progress["counts"] = counts
    if not frames:
        for name in targets:
            quantise_group([name], None)
        return 0, counts, "sequential by group (no calibration frames)"

    saved_weights = {
        n: m.weight.detach().clone()
        for n, m in targets.items()
        if restore and hasattr(m, "weight") and m.weight is not None
    }
    model = getattr(policy, "model", None)
    orig_ep_own = model is not None and "embed_prefix" in getattr(model, "__dict__", {})
    orig_ep = getattr(model, "embed_prefix", None) if model is not None else None
    has_ep = callable(orig_ep)
    vlm = getattr(model, "vlm_with_expert", None) if model is not None else None
    orig_vlm_own = vlm is not None and "forward" in getattr(vlm, "__dict__", {})
    orig_vlm = getattr(vlm, "forward", None) if vlm is not None else None
    has_vlm = vlm is not None and callable(orig_vlm)

    state = {
        "frame": 0,
        "ep_active": False,
        "ep_cache": {},
        "ep_call": 0,
        "vlm_active": False,
        "vlm_cache": {},
        "vlm_call": 0,
    }

    def restore_ep():
        if not has_ep:
            return
        if orig_ep_own:
            model.embed_prefix = orig_ep
        elif "embed_prefix" in model.__dict__:
            delattr(model, "embed_prefix")

    def restore_vlm():
        if not has_vlm:
            return
        if orig_vlm_own:
            vlm.forward = orig_vlm
        elif "forward" in vlm.__dict__:
            delattr(vlm, "forward")

    def clone_tree(obj):
        if isinstance(obj, torch.Tensor):
            return obj.detach().clone()
        if isinstance(obj, tuple):
            return tuple(clone_tree(x) for x in obj)
        if isinstance(obj, list):
            return [clone_tree(x) for x in obj]
        if isinstance(obj, dict):
            return {k: clone_tree(v) for k, v in obj.items()}
        if obj is None or isinstance(obj, (bool, int, float, str, bytes)):
            return obj
        return copy.deepcopy(obj)

    def trees_close(a, b, rtol=1e-4, atol=1e-5):
        if type(a) is not type(b):
            return False
        if isinstance(a, torch.Tensor):
            return (a.shape == b.shape and a.dtype == b.dtype
                    and bool(torch.allclose(a, b, rtol=rtol, atol=atol)))
        if isinstance(a, (tuple, list)):
            return len(a) == len(b) and all(trees_close(x, y, rtol, atol) for x, y in zip(a, b))
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(trees_close(a[k], b[k], rtol, atol) for k in a)
        return bool(a == b)

    def hidden_of(args, kwargs):
        if args and isinstance(args[0], torch.Tensor):
            return "pos", args[0]
        if isinstance(kwargs.get("hidden_states"), torch.Tensor):
            return "kw", kwargs["hidden_states"]
        return None

    def extra_of(args, kwargs, kind):
        if kind == "pos":
            return args[1:], dict(kwargs)
        return args, {k: v for k, v in kwargs.items() if k != "hidden_states"}

    def with_hidden(kind, extra_args, extra_kwargs, h):
        if kind == "pos":
            return (h, *extra_args), extra_kwargs
        return extra_args, {**extra_kwargs, "hidden_states": h}

    def first_tensor(out):
        if isinstance(out, torch.Tensor):
            return out
        if isinstance(out, (tuple, list)) and out and isinstance(out[0], torch.Tensor):
            return out[0]
        return None

    def call_policy(idx):
        batch, noise = items[idx]
        state["frame"] = idx
        state["ep_call"] = 0
        state["vlm_call"] = 0
        arg = dict(batch) if isinstance(batch, dict) else batch
        policy.reset()
        return policy.predict_action_chunk(arg, noise=noise)

    def memo_ep(*args, **kwargs):
        key = (state["frame"], state["ep_call"])
        state["ep_call"] += 1
        if key in state["ep_cache"]:
            return clone_tree(state["ep_cache"][key])
        res = orig_ep(*args, **kwargs)
        state["ep_cache"][key] = clone_tree(res)
        return res

    def memo_vlm(*args, **kwargs):
        idx = state["vlm_call"]
        state["vlm_call"] += 1
        if idx == 0:
            key = state["frame"]
            if key in state["vlm_cache"]:
                return clone_tree(state["vlm_cache"][key])
            res = orig_vlm(*args, **kwargs)
            state["vlm_cache"][key] = clone_tree(res)
            return res
        return orig_vlm(*args, **kwargs)

    # Candidate ModuleLists that hold targets in at least two direct children.
    target_ids = {id(m): n for n, m in targets.items()}
    ml_candidates = []
    if isinstance(model, torch.nn.Module):
        for ml_name, mod in model.named_modules():
            if not isinstance(mod, torch.nn.ModuleList) or len(mod) < 2:
                continue
            child_targets = []
            for child in mod:
                names = {target_ids[id(sub)] for sub in child.modules() if id(sub) in target_ids}
                child_targets.append(names)
            if sum(1 for s in child_targets if s) >= 2:
                ml_candidates.append((ml_name, mod, child_targets))

    replayed_lists, memoized, notes = [], [], []
    done = set()
    try:
        # 1. Frame-0 discovery: execution order, per-target input id tuples, call counts,
        # invoked ModuleList children, and embed_prefix / vlm_with_expert[0] membership.
        order, seen_order, input_ids, alive = [], set(), {}, []
        invoked_ml = {ml_name: [] for ml_name, _, _ in ml_candidates}
        in_ep, in_vlm0 = set(), set()
        depth = {"ep": 0, "vlm_calls": 0, "in_vlm0": False}

        def disc_ep(*args, **kwargs):
            depth["ep"] += 1
            try:
                return orig_ep(*args, **kwargs)
            finally:
                depth["ep"] -= 1

        def disc_vlm(*args, **kwargs):
            first = depth["vlm_calls"] == 0
            depth["vlm_calls"] += 1
            if first:
                depth["in_vlm0"] = True
            try:
                return orig_vlm(*args, **kwargs)
            finally:
                if first:
                    depth["in_vlm0"] = False

        def target_hook(name):
            def hook(mod, inputs):
                if name not in seen_order:
                    seen_order.add(name)
                    order.append(name)
                alive.append(inputs[0])
                input_ids.setdefault(name, []).append(id(inputs[0]))
                if depth["ep"] > 0:
                    in_ep.add(name)
                if depth["in_vlm0"]:
                    in_vlm0.add(name)
            return hook

        def ml_hook(ml_name, child_idx):
            def hook(mod, inputs):
                invoked_ml[ml_name].append(child_idx)
            return hook

        hooks = [m.register_forward_pre_hook(target_hook(n)) for n, m in targets.items()]
        for ml_name, ml, _ in ml_candidates:
            for c_idx, child in enumerate(ml):
                hooks.append(child.register_forward_pre_hook(ml_hook(ml_name, c_idx)))
        if has_ep:
            model.embed_prefix = disc_ep
        if has_vlm:
            vlm.forward = disc_vlm
        try:
            with torch.no_grad():
                call_policy(0)
        finally:
            for h in hooks:
                h.remove()
            restore_ep()
            restore_vlm()

        sigs = {n: tuple(ids) for n, ids in input_ids.items()}
        groups = core.in_groups(order, sigs)
        call_counts = {n: len(ids) for n, ids in input_ids.items()}
        missed = [n for n in targets if n not in seen_order]
        alive.clear()

        # Calls a frame, frame by frame: frame 0's from the discovery, the others' counted in one
        # pass over them. A policy that embeds the cameras a frame holds (lerobot's SmolVLA,
        # `prepare_images`: the image features present, then padding up to `empty_cameras`)
        # runs its encoder and connector once a camera, and one frame's count is not another's;
        # a frame stopped at frame 0's count would lose its other cameras' rows. A graph whose
        # calls a frame are fixed (`after_last_call`) is held to frame 0's: a frame whose count
        # differs, more or fewer, fails (below).
        frame_calls = [dict(call_counts)]
        frame_runs = [{ml_name: invoked_ml[ml_name].count(len(ml) - 1)
                       for ml_name, ml, _ in ml_candidates}]
        if frames > 1:
            now_calls, now_runs = {}, {}

            def count_hook(name):
                def hook(mod, inputs):
                    now_calls[name] = now_calls.get(name, 0) + 1
                return hook

            def runs_hook(ml_name):
                def hook(mod, inputs):
                    now_runs[ml_name] = now_runs.get(ml_name, 0) + 1
                return hook

            c_hooks = [m.register_forward_pre_hook(count_hook(n)) for n, m in targets.items()]
            c_hooks += [ml[-1].register_forward_pre_hook(runs_hook(ml_name))
                        for ml_name, ml, _ in ml_candidates]
            try:
                with torch.no_grad():
                    for f in range(1, frames):
                        now_calls.clear()
                        now_runs.clear()
                        call_policy(f)
                        frame_calls.append(dict(now_calls))
                        frame_runs.append(dict(now_runs))
            finally:
                for h in c_hooks:
                    h.remove()

        def calls_on(f, name):
            return (frame_calls[f] if f < len(frame_calls) else frame_calls[0]).get(name, 0)

        def runs_on(f, ml_name):
            return (frame_runs[f] if f < len(frame_runs) else frame_runs[0]).get(ml_name, 0)

        # 2. Match qualifying ModuleLists to contiguous spans of `groups`.
        ml_by_start, ml_reps = {}, {}
        ml_group_indices = set()
        for ml_name, ml, child_targets in ml_candidates:
            all_ml = set().union(*child_targets)
            seq = invoked_ml[ml_name]
            n_children = len(ml)
            if not seq or len(seq) % n_children != 0:
                continue
            reps = len(seq) // n_children
            if seq != list(range(n_children)) * reps:
                continue
            g_indices = [i for i, g in enumerate(groups) if any(n in all_ml for n in g)]
            if not g_indices:
                continue
            # Contiguous groups and no group mixes ml targets with external targets.
            if (g_indices != list(range(g_indices[0], g_indices[-1] + 1))
                    or any(not set(groups[i]) <= all_ml for i in g_indices)):
                continue
            if any(i in ml_group_indices for i in g_indices):
                continue
            ml_by_start[g_indices[0]] = (ml_name, ml, child_targets, g_indices)
            ml_group_indices.update(g_indices)
            ml_reps[ml_name] = reps

        if after_last_call:
            # Stopping at frame 0's count would cut a frame that calls more, silently.
            for f in range(1, len(frame_calls)):
                for ml_name in ml_reps:
                    if runs_on(f, ml_name) != runs_on(0, ml_name):
                        raise ValueError(f"{ml_name} ran {runs_on(f, ml_name)} time(s) on frame "
                                         f"{f}, not the {runs_on(0, ml_name)} of frame 0")
                for name in targets:
                    if calls_on(f, name) != calls_on(0, name):
                        raise ValueError(f"{name} read {calls_on(f, name)} inputs on frame {f}, "
                                         f"not the {calls_on(0, name)} of frame 0")

        def measure_full(names, stop_early, stop_after=None):
            leader = names[0]
            total = None
            rows = 0
            calls = {"now": 0, "frame": 0}

            def hook(mod, inputs):
                nonlocal total, rows
                x = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).to(torch.float32)
                part = (x.T @ x).to(torch.float64)
                total = part if total is None else total + part
                rows += int(x.shape[0])
                calls["now"] += 1
                # A group read once on frame 0 stops each frame after that frame's own calls.
                if ((stop_early and calls["now"] == calls_on(calls["frame"], leader))
                        or calls["now"] == stop_after):
                    raise _Stop()

            h = targets[leader].register_forward_pre_hook(hook)
            try:
                with torch.no_grad():
                    for f in range(frames):
                        calls["now"], calls["frame"] = 0, f
                        try:
                            call_policy(f)
                        except _Stop:
                            pass
                        if stop_after is not None and calls["now"] != stop_after:
                            raise ValueError(f"{leader} read {calls['now']} inputs on frame {f}, "
                                             f"not the {stop_after} of frame 0")
            finally:
                h.remove()
            for n in names:
                counts[n] = rows
            return None if not rows else (2.0 / rows) * total.numpy()

        def try_enable_ep():
            if not (has_ep and in_ep and not state["ep_active"] and in_ep <= done):
                return
            try:
                with torch.no_grad():
                    ref = call_policy(0)
                    state["ep_cache"].clear()
                    model.embed_prefix = memo_ep
                    out1 = call_policy(0)
                    out2 = call_policy(0)
                if state["ep_cache"] and trees_close(ref, out1) and trees_close(ref, out2):
                    state["ep_active"] = True
                    memoized.append("embed_prefix")
                else:
                    restore_ep()
                    state["ep_cache"].clear()
                    notes.append("embed_prefix memoization verification mismatched")
            except Exception as exc:  # noqa: BLE001 -- fall back cleanly
                restore_ep()
                state["ep_cache"].clear()
                notes.append(f"embed_prefix memoization skipped: {type(exc).__name__}")

        def try_enable_vlm0():
            if not (has_vlm and in_vlm0 and not state["vlm_active"]
                    and in_vlm0 <= done and in_ep <= done):
                return
            try:
                with torch.no_grad():
                    ref = call_policy(0)
                    state["vlm_cache"].clear()
                    vlm.forward = memo_vlm
                    out1 = call_policy(0)
                    out2 = call_policy(0)
                    out3 = call_policy(0)
                if (0 in state["vlm_cache"] and trees_close(ref, out1)
                        and trees_close(ref, out2) and trees_close(ref, out3)):
                    state["vlm_active"] = True
                    memoized.append("vlm_with_expert[0]")
                else:
                    restore_vlm()
                    state["vlm_cache"].clear()
                    notes.append("vlm_with_expert[0] memoization verification mismatched")
            except Exception as exc:  # noqa: BLE001 -- fall back cleanly
                restore_vlm()
                state["vlm_cache"].clear()
                notes.append(f"vlm_with_expert[0] memoization skipped: {type(exc).__name__}")

        def run_modulelist(ml_name, ml, child_targets, g_indices):
            # A frame stops once the list's last child has run as often as on that frame
            # (`runs_on`: SmolVLA's vision encoder runs once a camera), so every call of the list
            # reaches the Hessians, not only those before the first target after the list
            # (SmolVLA's connector, which runs after each camera's encoder).
            reps = ml_reps[ml_name]
            ran = {"now": 0, "reps": reps}

            def stop_hook(mod, inputs, output):
                ran["now"] += 1
                if ran["now"] == ran["reps"]:
                    raise _Stop()

            # Verify layer-by-layer replay on frame 0 before capturing all frames.
            n_children = len(ml)
            cap0 = [[] for _ in range(n_children)]
            inner_counts = [{} for _ in range(n_children)]

            def cap0_hook(c_idx):
                def hook(mod, args, kwargs):
                    got = hidden_of(args, kwargs)
                    if got is None:
                        cap0[c_idx].append(None)
                        return
                    kind, h_ten = got
                    ex_a, ex_k = extra_of(args, kwargs, kind)
                    cap0[c_idx].append((kind, h_ten.detach().clone(),
                                        clone_tree(ex_a), clone_tree(ex_k)))
                return hook

            def inner_hook(c_idx, name):
                def hook(mod, inputs):
                    if len(cap0[c_idx]) == 1:
                        inner_counts[c_idx][name] = inner_counts[c_idx].get(name, 0) + 1
                return hook

            v_hooks = [
                child.register_forward_pre_hook(cap0_hook(c_idx), with_kwargs=True)
                for c_idx, child in enumerate(ml)
            ]
            for c_idx, names in enumerate(child_targets):
                for name in names:
                    v_hooks.append(targets[name].register_forward_pre_hook(inner_hook(c_idx, name)))
            v_hooks.append(ml[-1].register_forward_hook(stop_hook))
            ran["now"] = 0
            try:
                with torch.no_grad():
                    try:
                        call_policy(0)
                    except _Stop:
                        pass
            finally:
                for h in v_hooks:
                    h.remove()

            ok = (all(cap0) and all(len(c) == len(cap0[0]) for c in cap0)
                  and all(entry is not None for c in cap0 for entry in c))
            if ok:
                kind = cap0[0][0][0]
                ok = all(entry[0] == kind for c in cap0 for entry in c)
            if ok:
                try:
                    with torch.no_grad():
                        for call_i in range(len(cap0[0])):
                            h_cur = cap0[0][call_i][1].clone()
                            base_extra = (cap0[0][call_i][2], cap0[0][call_i][3])
                            for c_idx in range(n_children):
                                _, exp_h, ex_a, ex_k = cap0[c_idx][call_i]
                                if not (trees_close(h_cur, exp_h)
                                        and trees_close((ex_a, ex_k), base_extra)):
                                    ok = False
                                    break
                                a_in, k_in = with_hidden(kind, ex_a, ex_k, h_cur)
                                nxt = first_tensor(ml[c_idx](*a_in, **k_in))
                                if nxt is None:
                                    ok = False
                                    break
                                h_cur = nxt
                            if not ok:
                                break
                except Exception:  # noqa: BLE001 -- any replay failure falls back
                    ok = False
            cap0.clear()
            if not ok:
                notes.append(f"{ml_name} replay fallback: layer replay did not match forward")
                return False

            # Capture layer-0 inputs of every call across all frames.
            hidden_list, extras = [], []

            def cap_all_hook(mod, args, kwargs):
                got = hidden_of(args, kwargs)
                if got is None:
                    return
                k_got, h_ten = got
                ex_a, ex_k = extra_of(args, kwargs, k_got)
                hidden_list.append(h_ten.detach().clone())
                extras.append((k_got, clone_tree(ex_a), clone_tree(ex_k)))

            c_hooks = [ml[0].register_forward_pre_hook(cap_all_hook, with_kwargs=True)]
            c_hooks.append(ml[-1].register_forward_hook(stop_hook))
            try:
                with torch.no_grad():
                    for f in range(frames):
                        ran["now"], ran["reps"] = 0, runs_on(f, ml_name)
                        try:
                            call_policy(f)
                        except _Stop:
                            pass
                        if after_last_call and ran["now"] != reps:
                            raise ValueError(f"{ml_name} ran {ran['now']} time(s) on frame {f}, "
                                             f"not the {reps} of frame 0")
            finally:
                for h in c_hooks:
                    h.remove()

            # Replay layer-by-layer, group-by-group, quantizing in place and advancing hidden.
            for c_idx, child in enumerate(ml):
                c_names = child_targets[c_idx]
                c_groups = [groups[i] for i in g_indices if groups[i][0] in c_names]
                for group in c_groups:
                    leader = group[0]
                    stop_layer = inner_counts[c_idx].get(leader, 0) == 1
                    total = None
                    rows = 0

                    def grp_hook(mod, inputs):
                        nonlocal total, rows
                        x = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).to(torch.float32)
                        part = (x.T @ x).to(torch.float64)
                        total = part if total is None else total + part
                        rows += int(x.shape[0])
                        if stop_layer:
                            raise _Stop()

                    gh = targets[leader].register_forward_pre_hook(grp_hook)
                    try:
                        with torch.no_grad():
                            for idx_c, h_in in enumerate(hidden_list):
                                k_got, ex_a, ex_k = extras[idx_c]
                                a_in, k_in = with_hidden(k_got, ex_a, ex_k, h_in)
                                try:
                                    child(*a_in, **k_in)
                                except _Stop:
                                    pass
                    finally:
                        gh.remove()
                    for n in group:
                        counts[n] = rows
                    h_mat = None if not rows else (2.0 / rows) * total.numpy()
                    quantise_group(group, h_mat)
                    done.update(group)
                if c_idx < n_children - 1:
                    with torch.no_grad():
                        for idx_c, h_in in enumerate(hidden_list):
                            k_got, ex_a, ex_k = extras[idx_c]
                            a_in, k_in = with_hidden(k_got, ex_a, ex_k, h_in)
                            hidden_list[idx_c] = first_tensor(child(*a_in, **k_in)).detach()
            hidden_list.clear()
            extras.clear()
            replayed_lists.append(ml_name)
            return True

        # 3. Execute stages in chronological order.
        ep_tried = vlm_tried = False
        gi = 0
        while gi < len(groups):
            if gi < len(groups):
                if not ep_tried and in_ep and in_ep <= done:
                    ep_tried = True
                    try_enable_ep()
                if not vlm_tried and in_vlm0 and in_vlm0 <= done and in_ep <= done:
                    vlm_tried = True
                    try_enable_vlm0()
            if gi in ml_by_start:
                ml_name, ml, child_targets, g_indices = ml_by_start[gi]
                if run_modulelist(ml_name, ml, child_targets, g_indices):
                    gi = g_indices[-1] + 1
                    continue
            group = groups[gi]
            many = call_counts.get(group[0], 0)
            h_mat = measure_full(group, stop_early=many == 1,
                                 stop_after=many if after_last_call and many > 1 else None)
            quantise_group(group, h_mat)
            done.update(group)
            gi += 1

        if missed:
            # All targets unreached on frame 0 are checked together in one pass over frames 1..N-1.
            m_sums = {n: None for n in missed}
            m_rows = {n: 0 for n in missed}

            def missed_hook(name):
                def hook(mod, inputs):
                    x = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).to(torch.float32)
                    part = (x.T @ x).to(torch.float64)
                    m_sums[name] = part if m_sums[name] is None else m_sums[name] + part
                    m_rows[name] += int(x.shape[0])
                return hook

            if frames > 1:
                m_hooks = [targets[n].register_forward_pre_hook(missed_hook(n)) for n in missed]
                try:
                    with torch.no_grad():
                        for f in range(1, frames):
                            call_policy(f)
                finally:
                    for h in m_hooks:
                        h.remove()
            for name in missed:
                counts[name] = m_rows[name]
                h_mat = None if not m_rows[name] else (2.0 / m_rows[name]) * m_sums[name].numpy()
                quantise_group([name], h_mat)
                done.add(name)
    except Exception:
        with torch.no_grad():
            for n, w in saved_weights.items():
                targets[n].weight.data.copy_(w)
        raise
    finally:
        restore_ep()
        restore_vlm()
        state["ep_cache"].clear()
        state["vlm_cache"].clear()

    parts = ["sequential by group (each group quantized in place before measuring the next)"]
    if replayed_lists:
        parts.append("replayed ModuleList(s): " + ", ".join(replayed_lists))
    if memoized:
        parts.append("memoized: " + ", ".join(memoized))
    if notes:
        parts.append("notes: " + "; ".join(notes))
    if joined:
        parts.append(joined)
    return real_frames, counts, "; ".join(parts)


def gptq_core():
    from pathlib import Path

    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import gptq_core as core

    return core


'''

# GPTQ over a policy cut into graphs, shared by π0.5's and GR00T's scripts of `convert litertlm`
# and `convert onnx`. Each graph's torch module is one stage: its items (one camera image, one
# frame's prefix, ...) are computed from the calibration frames through the stages before it,
# already quantized, and `sequential_gptq` measures each group's Hessian on the stage's own
# module with the groups before it already quantized. A stage whose layers are modules called one
# after another with the same other arguments is replayed layer by layer (`sequential_gptq`'s
# stage A); any other is run whole for each group. Uses `sequential_gptq`, `gptq_one`, `in_blocks`
# and `calibration_batches`, which each script puts ahead of it.
GRAPHS_GPTQ_SOURCE: Final = r'''
class GraphStage:
    """One graph's torch module as `sequential_gptq` drives a policy: `run(item)` computes one
    item through it. `modules` are held under one module, with any list of per-layer blocks the
    graph calls as a ModuleList, which `sequential_gptq` replays one by one."""

    def __init__(self, torch, modules, run):
        import types

        holder = torch.nn.Module()
        for k, m in enumerate(modules):
            holder.add_module(f"m{k}", m if isinstance(m, torch.nn.Module)
                              else torch.nn.ModuleList(m))
        self.model = holder
        self.config = types.SimpleNamespace(chunk_size=1, max_action_dim=1)
        self._run = run

    def reset(self):
        pass

    def predict_action_chunk(self, batch, noise=None):
        return self._run(batch["item"])


def reached_linears(torch, run, linears):
    """The layers of `linears` ({name: module}) that `run()` calls, in the order first called."""
    order = {}

    def hook_for(name):
        def hook(module, inputs):
            order.setdefault(name, module)
        return hook

    hooks = [m.register_forward_pre_hook(hook_for(n)) for n, m in linears.items()]
    try:
        with torch.no_grad():
            run()
    finally:
        for h in hooks:
            h.remove()
    return order


def policy_linears(torch, policy):
    """Every linear layer of the policy by its name in it, those kept as a table of one weight
    (`table_linear`) too, but one whose weight is an embedding table's (a tied output head):
    writing it on the int4 grid would write the table."""
    tables = {id(m.weight) for m in policy.modules() if isinstance(m, torch.nn.Embedding)}
    return {n: m for n, m in policy.named_modules()
            if (isinstance(m, torch.nn.Linear) and id(m.weight) not in tables)
            or table_linear(torch, m)}


def table_linear(torch, m):
    """Whether `m` is a linear layer kept as a table of one (1, in, out) weight a category, as
    GR00T's action head holds its embodiment's own (`head_graph` slices them to one)."""
    w = getattr(m, "W", None)
    return (isinstance(w, torch.nn.Parameter) and w.dim() == 3 and w.shape[0] == 1
            and hasattr(m, "b"))


def kn_linear(torch, m):
    """Whether `m` is a linear layer a graph reads as x @ kn + b, its weight `kn` kept (in, out)
    (`matmul_layer`): GR00T's ONNX head on one embodiment, its vision patch embedding."""
    w = getattr(m, "kn", None)
    return isinstance(w, torch.nn.Parameter) and w.dim() == 2


def graph_linears(torch, policy, modules):
    """The linear layers GPTQ may take: the policy's (`policy_linears`) and the ones a graph holds
    as its own (`kn_linear`: GR00T's ONNX head on one embodiment, its vision patch embedding in
    both formats), these named `<graph>.<module>`; each module once."""
    linears = policy_linears(torch, policy)
    seen = {id(m) for m in linears.values()}
    for g, module in modules.items():
        for n, m in module.named_modules():
            if kn_linear(torch, m) and id(m) not in seen:
                seen.add(id(m))
                linears[f"{g}.{n}"] = m
    return linears


def weight_of(torch, m):
    """A target's weight as float32 (out, in), as a fully connected op reads it."""
    w = (m.W[0].t() if table_linear(torch, m) else m.kn.t() if kn_linear(torch, m)
         else m.weight)
    return w.detach().to(torch.float32).numpy().copy()


def set_weight(torch, m, values):
    """`values` ((out, in)) written into the target in place."""
    with torch.no_grad():
        if table_linear(torch, m):
            m.W.data[0].copy_(torch.from_numpy(values).t())
        elif kn_linear(torch, m):
            m.kn.data.copy_(torch.from_numpy(values).t())
        else:
            m.weight.data.copy_(torch.from_numpy(values))


def vanishing_blocks(np, values, block):
    """Whether a weight has a block of `block` input weights whose int4 scale is 0 in float16,
    `vanishing_weights`' test, read on its values."""
    rows, cols = values.shape
    if cols % block:
        return False
    peaks = np.abs(values.reshape(rows, -1, block)).max(-1)
    return bool((np.float16(peaks / 8.0) == 0).any())


def fresh_report():
    return {"layers_gptq": 0, "layers_rounded": [], "repaired_blocks": 0, "repaired_rows": 0,
            "rows_for_vanishing": [], "weighted_error": {"gptq": 0.0, "round_to_nearest": 0.0}}


def merge_report(report, part):
    for key in ("layers_gptq", "repaired_blocks", "repaired_rows"):
        report[key] += part[key]
    for key in ("gptq", "round_to_nearest"):
        report["weighted_error"][key] += part["weighted_error"][key]


def vanishing_grid(np, core, name, w, h, block, report, hinv=None):
    """`gptq_one` on the grid π0.5's and GR00T's int4 rules write: a weight whose blocks of
    `block` would hold one with a vanishing scale (`vanishing_blocks`) is int4 channelwise there
    (`vla_groot.generated`, "unaligned_or_vanishing"), so its values are computed on one scale a
    row; every other weight as `gptq_one` puts it. Returns (values, rounded)."""
    part = fresh_report()
    values, rounded = gptq_one(np, core, w, h, block, part, hinv)
    if in_blocks(w.shape[1], block) and vanishing_blocks(np, values, block):
        part = fresh_report()
        values, rounded = gptq_one(np, core, w, h, block, part, hinv, blocks=False)
        report["rows_for_vanishing"].append(name)
    merge_report(report, part)
    return values, rounded


def graphs_gptq(torch, np, core, stages, linears, seed, block, report, grid,
                quantise_group=None):
    """Sequential GPTQ over `stages`, in order, each [{"name", "modules", "items", "run"}]:
    `items()` (called once the stages before are quantized) lists the stage's items, `run(item)`
    computes one. A stage's targets are the layers of `linears` its first item reaches that no
    stage before took. Each group is put on its int4 grid in place by `quantise_group(names, h)`:
    by default LiteRT's (`vanishing_grid`), into `grid` ({name: values}) and `report`. Returns
    {stage: what it calibrated on}."""
    done = set()
    account = {}

    def litert_group(names, h):
        live = h is not None and np.any(np.diag(h))
        hinv = core.inverse_factor(h) if live else None
        for name in names:
            module = linears[name]
            w = weight_of(torch, module)
            values, rounded = vanishing_grid(np, core, name, w, h if live else None, block,
                                             report, hinv)
            if rounded:
                report["layers_rounded"].append(name)
            set_weight(torch, module, values)
            grid[name] = values

    quantise_group = quantise_group or litert_group
    for stage in stages:
        started = time.time()
        items = stage["items"]()
        if not items:
            account[stage["name"]] = {"items": 0, "layers": 0}
            continue
        run = stage["run"]
        targets = {n: m for n, m in reached_linears(torch, lambda: run(items[0]),
                                                     linears).items() if n not in done}
        if not targets:
            account[stage["name"]] = {"items": len(items), "layers": 0}
            continue
        policy = GraphStage(torch, stage["modules"], run)
        # No copy of the weights to restore: the float graphs are written before GPTQ runs, and
        # a failure rounds int4 from them (π0.5's prefix alone is 8 GB in float32).
        _, counts, mode = sequential_gptq(torch, np, core, policy, targets,
                                          [{"item": item} for item in items], seed,
                                          quantise_group, restore=False, after_last_call=True)
        done.update(targets)
        account[stage["name"]] = {"items": len(items), "layers": len(targets),
                                  "rows": {"min": min(counts.values()),
                                           "max": max(counts.values())},
                                  "hessians": mode, "seconds": time.time() - started}
    return account


def build_graph(entry, src, dst, rules, g, vanishing_of, block, appended=None):
    """`rules` with the recipe's generated ones read off `src`, and `appended` (selection, rule)
    last, quantized into `dst`; returns the generated selections and times it in `block`."""
    recipe = phase("recipe", lambda: quantizer_recipe(rules))
    generated = None
    if entry.get("generated"):
        generated = []
        for extra in entry["generated"]:
            gone = phase("recipe", lambda: vanishing_of(g, src, extra["block"]))
            one = phase("recipe", lambda: generated_rule(
                str(src), extra["select"], extra["block"], gone))
            recipe = phase("recipe", lambda: with_generated(recipe, one, extra["rule"]))
            generated.append(one)
    if appended is not None:
        selection, rule = appended
        recipe = phase("recipe", lambda: with_generated(recipe, selection, rule))
    began = time.time()
    phase("quantize", lambda: quantize(src, dst, recipe))
    block["quantize_seconds"] = time.time() - began
    return generated


def int4_from_gptq(spec, entry, np, gptq, graphs_answer, out_dir, vanishing_of):
    """int4 of every graph from its GPTQ file: the readback rules, the generated ones, and the
    int4 rule for the weights the converter built off the grid (`off_grid_fully_connected`),
    then the written graphs compared with GPTQ's weights together (`grid_check_files`). The
    embed graph holds no linear weight and is quantized from its float file. Returns the int4
    account; where the quantizer refuses GPTQ's weights, rounded to nearest, saying why, with
    nothing written, and the caller writes no int4 (`gptq_not_finished`)."""
    from pathlib import Path

    core = gptq_core()
    int4 = {k: v for k, v in gptq.items() if k != "grid"}
    grid = gptq["grid"]
    offs, files = {}, []
    try:
        for g in GRAPHS:
            dst = out_dir / f"{g}.tflite"
            block = graphs_answer[g]
            if g not in gptq["graphs"]:
                block["generated"] = build_graph(entry, Path(spec["float_dir"]) / f"{g}.tflite",
                                                 dst, entry["quantizer"], g, vanishing_of, block)
                continue
            src = Path(spec["gptq_float_dir"]) / f"{g}.tflite"
            # litetune's own reading of the GPTQ file: a failure here stops the recipe.
            off = phase("recipe", lambda: off_grid_fully_connected(
                np, core, str(src), grid, entry["weight_block"]))
            offs[g] = off
            block["generated"] = build_graph(entry, src, dst, entry["gptq"]["readback"], g,
                                             vanishing_of, block,
                                             (off, entry["gptq"]["off_grid_rule"]))
            files.append((str(dst), off["rounded"], multiples_of(off)))
    except Stopped as exc:
        if exc.phase != "quantize":
            raise
        return {"method": "round_to_nearest", "gptq_attempt": int4,
                "reason": f"the quantizer did not take GPTQ's weights ({exc.phase}): "
                          f"{str(exc)[:600]}"}
    held = phase("audit", lambda: grid_check_files(np, core, files, grid,
                                                   entry["weight_block"]))
    merged = {"tensors": [t for o in offs.values() for t in o["tensors"]],
              "in_graph": sorted({n for o in offs.values() for n in o["in_graph"]}),
              "multiples": [m for o in offs.values() for m in o.get("multiples") or ()]}
    rescaled = {d["weight"] for d in int4.get("rescaled") or ()}
    held["absent_rescaled"] = [n for n in held["absent"] if n in rescaled]
    split = absent_explained([n for n in held["absent"] if n not in rescaled], merged)
    held.update({"absent": split["unexplained"], "absent_scaled": split["scaled"],
                 "absent_not_in_graph": split["not_in_graph"]})
    int4["bundle_check"] = held
    int4["off_grid"] = {g: {k: v for k, v in o.items() if k != "tensors"}
                        for g, o in offs.items()}
    return int4


def with_gptq_threads(torch, spec, fn):
    """`fn()` with torch on the threads GPTQ is given (`spec["gptq_threads"]`, every core), not the
    one a LiteRT parity run on an SME2 host keeps (`spec["threads"]`); the count put back after."""
    before = torch.get_num_threads()
    torch.set_num_threads(int(spec.get("gptq_threads") or before))
    try:
        return fn()
    finally:
        torch.set_num_threads(before)


def frames_now(torch, spec, policy, record_one, fits, guard=None):
    """`calibration_frames` run now, for a `graphs_int4_by_gptq` later (GR00T's, before its head
    is cut to one embodiment): a callable that gives what it gave, or raises what it raised."""
    try:
        got = with_gptq_threads(torch, spec, lambda: calibration_frames(
            torch, policy, spec["calibration"], record_one, fits, guard))
    except Exception as exc:  # noqa: BLE001 -- raised again where GPTQ would have met it
        failed = exc

        def again():
            raise failed
        return again
    return lambda: got


def graphs_int4_by_gptq(spec, torch, np, litert_torch, policy, modules, inputs, record_one, fits,
                        stages_of, graphs, guard=None, recorded=None):
    """GPTQ for the int4 recipe, once, after the float graphs are written: the calibration
    frames through LeRobot (`calibration_frames` with `record_one` and `fits`), every linear
    layer `graphs` read put on its int4 grid stage by stage (`graphs_gptq` over
    `stages_of(records, store)`), and those graphs exported again into
    `spec["gptq_float_dir"]`, the converter's scaled weights put back on the grid
    (`rescale_off_grid`). Returns the account with "grid", or rounded to nearest with the
    reason where GPTQ does not apply; a step that fails is "gptq_unfinished", saying why."""
    from pathlib import Path

    started = time.time()
    cal = spec["calibration"]
    store = ArrayStore(Path(spec["gptq_float_dir"]) / "_items")
    try:
        return with_gptq_threads(torch, spec, lambda: _graphs_int4_by_gptq(
            spec, torch, np, litert_torch, policy, modules, inputs, record_one, fits, stages_of,
            graphs, guard, recorded, started, cal, store))
    finally:
        store.clear()


def _graphs_int4_by_gptq(spec, torch, np, litert_torch, policy, modules, inputs, record_one, fits,
                         stages_of, graphs, guard, recorded, started, cal, store):
    """`graphs_int4_by_gptq`'s work, on GPTQ's threads."""
    from pathlib import Path

    try:
        core = gptq_core()
        records, frames = (recorded() if recorded is not None else calibration_frames(
            torch, policy, cal, record_one, fits, guard))
        if len(records) < cal["min_frames"]:
            return {"method": "round_to_nearest",
                    "reason": f"{frames['frames']} usable frames ({frames['left_out']} of "
                              f"{frames['drawn']} drawn left out: not the graphs' layout, or "
                              f"{frames.get('too_long', 0)} a prompt the tokenizer would cut) in "
                              f"the {frames['episodes']} training episodes drawn, fewer than "
                              f"{cal['min_frames']}"}
        grid, report = {}, fresh_report()
        # The graphs' own layers too: GR00T's vision patch embedding is one (`matmul_layer`).
        linears = graph_linears(torch, policy, {g: modules[g] for g in graphs})
        account = graphs_gptq(torch, np, core, stages_of(records, store), linears, cal["seed"],
                              cal["block"], report, grid)
        store.clear()
        del records
        gc.collect()
        if not report["layers_gptq"]:
            return {"method": "round_to_nearest",
                    "reason": "no calibration frame reached any of the linear layers the graphs "
                              "read, so every one would be rounded to nearest"}
        out = Path(spec["gptq_float_dir"])
        out.mkdir(parents=True, exist_ok=True)
        rescaled = []
        for g in graphs:
            sample = tuple(torch.from_numpy(np.asarray(a)) for a in inputs[g][0]["inputs"])
            with torch.no_grad():
                converted = litert_torch.convert(modules[g], sample, enable_x64=False)
            converted.export(str(out / f"{g}.tflite"))
            del converted
            gc.collect()
            rescaled += rescale_off_grid(np, core, str(out / f"{g}.tflite"), grid, cal["block"])
    except Exception as exc:  # noqa: BLE001 -- a step that fails is GPTQ unfinished, said
        return {"method": "gptq_unfinished",
                "reason": f"the GPTQ step failed: {type(exc).__name__}: {exc}"[:900]}
    finally:
        store.clear()
    return graphs_gptq_record(started, frames, account, report, grid,
                              {"graphs": list(graphs), "rescaled": rescaled})


class ArrayStore:
    """Arrays kept on disk under `root`, one .npy each, read back on demand: a stage's items
    that would not fit beside the policy (π0.5's prefix keys and values, 26 MB a frame)."""

    def __init__(self, root):
        from pathlib import Path

        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def put(self, key, *arrays):
        import numpy as np

        for i, a in enumerate(arrays):
            np.save(self.root / f"{key}-{i}.npy", np.ascontiguousarray(a))
        return key

    def get(self, key, count):
        import numpy as np

        return [np.load(self.root / f"{key}-{i}.npy") for i in range(count)]

    def clear(self):
        import shutil

        shutil.rmtree(self.root, ignore_errors=True)


def calibration_frames(torch, policy, cal, record_one, fits, guard=None):
    """The calibration frames (`calibration_batches`, with `guard`) each through
    `record_one(batch, noise)`, the script's own record of what LeRobot computes for it, with
    seeded noise of the policy's own shape; a frame `fits` refuses (another prompt width or image
    grid than the graphs were cut for) or the guard refused (a prompt the tokenizer would cut) is
    left out and counted. Returns (records, {"episodes", "tasks", "frames", "drawn", "left_out",
    "too_long"})."""
    episodes, tasks, rows, batches = calibration_batches(torch, policy, cal, guard)
    records, left_out, too_long = [], 0, 0
    for i, batch in enumerate(batches):
        if batch is None:
            left_out += 1
            too_long += 1
            continue
        generator = torch.Generator().manual_seed(cal["seed"] + i)
        noise = torch.randn(noise_shape(policy), generator=generator)
        r = record_one(batch, noise)
        if fits(r):
            records.append(r)
        else:
            left_out += 1
    return records, {"episodes": len(episodes), "tasks": tasks, "frames": len(records),
                     "drawn": len(rows), "left_out": left_out, "too_long": too_long}


def graphs_gptq_record(started, frames, account, report, grid, extra=None):
    """The int4 account GPTQ over the graphs gives: `int4_by_gptq`'s fields, by stage."""
    stages = [a for a in account.values() if a.get("rows")]
    return {"method": "gptq", "grid": grid, "episodes": frames["episodes"],
            "tasks": frames["tasks"], "frames": frames["frames"],
            "frames_left_out": frames["left_out"],
            "frames_too_long": frames.get("too_long", 0),
            "hessians": "; ".join(f"{k}: {a['hessians']}" for k, a in account.items()
                                  if a.get("hessians")),
            "rows": {"min": min(a["rows"]["min"] for a in stages),
                     "max": max(a["rows"]["max"] for a in stages)},
            "stages": {k: {x: y for x, y in a.items() if x != "hessians"}
                       for k, a in account.items()},
            "seconds": time.time() - started, **report, **(extra or {})}


# The keys of an answer written while the recipes are built: the int4 recipes by GPTQ and the
# other recipes still to come (the host's vla_litert.PENDING_INT4 and PENDING_RECIPES).
PENDING_INT4 = "pending_int4"
PENDING_RECIPES = "pending_recipes"


def write_answer(spec, answer):
    """The answer file, whole or not at all: written beside it and renamed over it, so a host
    reading it after a timeout never sees half of one."""
    import json
    import os

    part = spec["answer"] + ".part"
    with open(part, "w", encoding="utf-8") as f:
        json.dump(answer, f)
    os.replace(part, spec["answer"])


def gptq_will_run(spec):
    """Whether `recipes_then_int4` runs GPTQ: an int4 recipe by GPTQ and calibration frames.
    Without it a script frees the policy before the recipes."""
    return bool(spec.get("calibration")) and any(e.get("gptq") for e in spec["recipes"])


def recipes_in_turn(spec, answer, one):
    """Every recipe of the spec in its order, the answer written after each with the recipes
    still to come under `PENDING_RECIPES`: a run that ends during one leaves those before it
    answered for the host to publish. For the ONNX scripts, whose GPTQ runs before every recipe.
    `one(entry)` builds one recipe."""
    import gc

    names = [e["name"] for e in spec["recipes"]]
    for i, entry in enumerate(spec["recipes"]):
        try:
            answer["recipes"][entry["name"]] = one(entry)
        except Stopped as exc:
            answer["recipes"][entry["name"]] = {"ok": False, "phase": exc.phase,
                                                "reason": str(exc)}
        gc.collect()
        rest = names[i + 1:]
        if rest:
            answer[PENDING_RECIPES] = rest
        else:
            answer.pop(PENDING_RECIPES, None)
        write_answer(spec, answer)
    return answer


def recipes_then_int4(spec, answer, one, make_gptq):
    """Every recipe but int4 by GPTQ first, the answer written after each with the recipes still
    to come under `PENDING_RECIPES` and int4's names under `PENDING_INT4`, then GPTQ and int4. A
    run that ends during a recipe, during GPTQ or during int4's build after it leaves the recipes
    answered before it for the host to publish. `one(entry, gptq)` builds one recipe;
    `make_gptq()` runs GPTQ. No file is made for an int4 GPTQ did not finish."""
    import gc

    def run(entry, gptq):
        try:
            if entry.get("gptq") and gptq is not None and gptq["method"] != "gptq":
                return gptq_not_finished(gptq)
            return one(entry, gptq)
        except Stopped as exc:
            return {"ok": False, "phase": exc.phase, "reason": str(exc)}
        finally:
            gc.collect()

    later = [e for e in spec["recipes"] if e.get("gptq")]
    first = [e for e in spec["recipes"] if not e.get("gptq")]
    if later:
        answer[PENDING_INT4] = [e["name"] for e in later]
    for i, entry in enumerate(first):
        answer["recipes"][entry["name"]] = run(entry, None)
        rest = [e["name"] for e in first[i + 1:]]
        if rest:
            answer[PENDING_RECIPES] = rest
        else:
            answer.pop(PENDING_RECIPES, None)
        write_answer(spec, answer)
    if not later:
        return answer
    write_answer(spec, answer)
    gptq = None
    if gptq_will_run(spec):
        try:
            gptq = make_gptq()
        except Stopped as exc:
            gptq = {"method": "gptq_unfinished", "reason": str(exc)}
    for entry in later:
        answer["recipes"][entry["name"]] = run(entry, gptq)
    del answer[PENDING_INT4]
    return answer


'''
_SMOLVLA_SCRIPT_TAIL: Final = r'''
def parity(np, path, probes, refs, seed, action_dim, threads):
    """LiteRT on the CPU against the patched torch model on the probe inputs. The headline numbers
    are over the first `action_dim` columns, the action the policy emits; `padded` keeps them over
    the whole max_action_dim-wide output. Inputs are written in the signature's order, which is
    the wrapper's, each cast to the dtype the graph declares (the int64 tokens to int32)."""
    model = phase("compile", lambda: open_cpu(path, threads))
    signatures = model.get_signature_list()
    if SIGNATURE not in signatures:
        raise Stopped("compile", RuntimeError(f"no {SIGNATURE} signature: {sorted(signatures)}"))
    names = signatures[SIGNATURE]["inputs"]
    outputs = signatures[SIGNATURE]["outputs"]
    ind = model.get_input_tensor_details(SIGNATURE)
    outd = model.get_output_tensor_details(SIGNATURE)
    block = {"litert_inputs": details((n, ind[n]) for n in names),
             "litert_outputs": details((n, outd[n]) for n in outputs),
             "signature": SIGNATURE, "probe_inputs": len(probes), "seed": seed,
             "action_dims": action_dim, "threads": threads, "accelerator": "cpu"}
    if len(names) != len(probes[0]) or len(outputs) != 1:
        return block
    out_name = outputs[0]
    out_shape = [int(x) for x in outd[out_name]["shape"]]
    pairs, per_input, finite, shape = [], [], True, None
    for args, ref in zip(probes, refs):
        inputs = {}
        for name, value in zip(names, args):
            array = np.ascontiguousarray(value.numpy().astype(np.dtype(str(ind[name]["dtype"]))))
            buffer = model.create_input_buffer_by_name(SIGNATURE, name)
            buffer.write(array)
            inputs[name] = buffer
        output = {out_name: model.create_output_buffer_by_name(SIGNATURE, out_name)}
        model.run_by_name(SIGNATURE, inputs, output)
        got = output[out_name].read(int(np.prod(out_shape)), np.float32).reshape(out_shape)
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


# -- int4 by GPTQ (vla_litert, "int4 by GPTQ") ---------------------------------------------------


def gptq_targets(torch, model, block):
    """Every linear layer: the int4 rules write each one's weight in int4, in blocks of `block`
    where `in_blocks` says so and with one scale a row otherwise, and GPTQ puts it on that grid."""
    return {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}


def in_blocks(width, block):
    """Whether the int4 rules write a weight of input width `width` in blocks of `block`: a
    width `block` divides, wider than one block. The others are int4 channelwise."""
    return width % block == 0 and width > block


def gptq_one(np, core, w, h, block, report, hinv=None, blocks=None):
    """GPTQ of one weight `w` onto the grid its rules write (`in_blocks`, or `blocks` when
    given): blocks of `core.GROUP` (`core.gptq`), or one scale a row (`core.gptq_rows`), from
    Hessian `h`; a weight no frame reached (`h` None or all 0) rounded to nearest on that grid.
    Then made exactly what the quantizer reads back (`core.make_recoverable`,
    `make_recoverable_rows`). Adds to `report`; returns (values, rounded)."""
    if blocks is None:
        blocks = in_blocks(w.shape[1], block)
    rtn, solve, dq = ((core.rtn, core.gptq, core.dequantize) if blocks
                      else (core.rtn_rows, core.gptq_rows, core.dequantize_rows))
    rounded = h is None or not np.any(np.diag(h))
    if rounded:
        q, s = rtn(w)
    else:
        q, s = solve(w, h, hinv=hinv)
        rq, rs = rtn(w, clip=False)
        report["layers_gptq"] += 1
        report["weighted_error"]["gptq"] += core.weighted_error(w, dq(q, s), h)
        report["weighted_error"]["round_to_nearest"] += core.weighted_error(w, dq(rq, rs), h)
    if blocks:
        q, changed = core.make_recoverable(q, s, w)
        report["repaired_blocks"] += changed
    else:
        q, s, changed = core.make_recoverable_rows(q, s, w)
        report["repaired_rows"] += changed
    return dq(q, s), rounded


def put_on_grid(torch, np, core, targets, hessians, block=32):
    """GPTQ of each target onto its int4 grid (`gptq_one`), written into the module as float
    weights exactly on it; a target no frame reached is rounded to nearest on the same grid.
    Returns ({name: values}, report)."""
    grid = {}
    report = {"layers_gptq": 0, "layers_rounded": [], "repaired_blocks": 0, "repaired_rows": 0,
              "weighted_error": {"gptq": 0.0, "round_to_nearest": 0.0}}
    for name, module in targets.items():
        w = module.weight.detach().to(torch.float32).numpy().copy()
        values, rounded = gptq_one(np, core, w, hessians.get(name), block, report)
        if rounded:
            report["layers_rounded"].append(name)
        module.weight.data.copy_(torch.from_numpy(values))
        grid[name] = values
    return grid, report


# The largest change folding the norms may make to the actions of the trace inputs (normalized
# units): reassociated float32 arithmetic, no more. Anything larger is a fold that changed what
# the policy computes, and every fold is undone.
FOLD_TOLERANCE = 1e-4


def norm_consumers(torch, model, run):
    """Each LayerNorm with an affine whose output tensor is the input of one or more linear
    layers, found by running `run` once: {norm name: [linear names]}."""
    norms = {n: m for n, m in model.named_modules()
             if isinstance(m, torch.nn.LayerNorm) and m.weight is not None}
    linears = {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    # The norms' outputs are kept until the run ends, so an id in `made` is that output; a
    # linear layer's input is looked up when it is read, and not kept.
    made, read, alive = {}, {}, []

    def out_hook(name):
        def hook(module, inputs, output):
            alive.append(output)
            made[id(output)] = name
        return hook

    def in_hook(name):
        def hook(module, inputs):
            read.setdefault(name, set()).add(made.get(id(inputs[0])))
        return hook

    hooks = [m.register_forward_hook(out_hook(n)) for n, m in norms.items()]
    hooks += [m.register_forward_pre_hook(in_hook(n)) for n, m in linears.items()]
    try:
        with torch.no_grad():
            run()
    finally:
        for h in hooks:
            h.remove()
    pairs = {}
    for name, sources in read.items():
        # A linear layer fed by one norm on every call, and only by it (None: anything else).
        if len(sources) == 1 and None not in sources:
            pairs.setdefault(sources.pop(), []).append(name)
    alive.clear()
    return {k: sorted(v) for k, v in sorted(pairs.items())}


def fold_norms(torch, model, pairs):
    """Fold each norm's scale and shift into the linear layers it feeds -- W diag(gamma), and
    W beta added to the bias -- and leave the norm with scale 1 and shift 0. The policy computes
    the same function; litert-torch, which folds a norm's affine into the next layer's weight
    (2026-12-13: SmolVLM's vision q, k, v and fc1 came out of it off the grid), has nothing left
    to fold, so the file's weights are the ones GPTQ computes. Returns the undo."""
    modules = dict(model.named_modules())
    saved = []
    with torch.no_grad():
        for norm_name, linear_names in pairs.items():
            norm = modules[norm_name]
            gamma = norm.weight.detach().clone()
            beta = norm.bias.detach().clone() if norm.bias is not None else None
            for name in linear_names:
                linear = modules[name]
                saved.append((linear, linear.weight.detach().clone(),
                              None if linear.bias is None else linear.bias.detach().clone()))
                shift = linear.weight @ beta if beta is not None else None
                linear.weight.mul_(gamma[None, :])
                if shift is not None:
                    if linear.bias is None:
                        linear.bias = torch.nn.Parameter(shift)
                    else:
                        linear.bias.add_(shift)
            saved.append((norm, gamma, beta))
            norm.weight.fill_(1.0)
            if norm.bias is not None:
                norm.bias.zero_()

    def undo():
        with torch.no_grad():
            for module, weight, bias in reversed(saved):
                module.weight.copy_(weight)
                if bias is None:
                    if isinstance(module, torch.nn.Linear):
                        module.bias = None
                else:
                    module.bias.copy_(bias)

    return undo


def folded_norms(torch, np, policy, whole, trace):
    """`fold_norms` on the pairs `norm_consumers` finds, kept only when the trace inputs' actions
    move by at most FOLD_TOLERANCE. Returns the record."""
    def actions():
        with torch.no_grad():
            return whole(*trace).numpy()

    pairs = norm_consumers(torch, policy.model, actions)
    if not pairs:
        return {"norms": 0, "linears": 0, "max_abs": None, "kept": False}
    before = actions()
    undo = fold_norms(torch, policy.model, pairs)
    moved = float(np.abs(actions().astype(np.float64) - before).max())
    kept = moved <= FOLD_TOLERANCE
    if not kept:
        undo()
    return {"norms": len(pairs), "linears": sum(len(v) for v in pairs.values()),
            "max_abs": moved, "tolerance": FOLD_TOLERANCE, "kept": kept}


def int4_by_gptq(spec, torch, np, litert_torch, policy, whole, trace):
    """GPTQ for the int4 recipe, once: calibrate, put the block-32 weights on the grid in the
    torch policy, and export that policy as a second float file (`spec["gptq_float"]`). Returns
    {"method": "gptq", "grid", ...}, {"method": "round_to_nearest", "reason"} where GPTQ does not
    apply, or {"method": "gptq_unfinished", "reason"} for a step that fails. Runs after the
    float file and the parity references, so the other recipes never see these weights."""
    from pathlib import Path

    started = time.time()
    cal = spec["calibration"]
    try:
        core = gptq_core()
        targets = gptq_targets(torch, policy.model, cal["block"])
        if not targets:
            return {"method": "round_to_nearest",
                    "reason": "the policy has no linear layer"}
        episodes, tasks, rows, batches = calibration_batches(torch, policy, cal)
        if len(rows) < cal["min_frames"]:
            return {"method": "round_to_nearest",
                    "reason": f"{len(rows)} frames in the {len(episodes)} training episodes drawn, "
                              f"fewer than {cal['min_frames']}"}
        # Before the Hessians: GPTQ measures each layer's input as the folded layer reads it.
        norms = folded_norms(torch, np, policy, whole, trace)
        grid = {}
        report = {"layers_gptq": 0, "layers_rounded": [], "repaired_blocks": 0,
                  "repaired_rows": 0, "weighted_error": {"gptq": 0.0, "round_to_nearest": 0.0}}

        def quantise_group(names, h):
            live = h is not None and np.any(np.diag(h))
            hinv = core.inverse_factor(h) if live else None
            for name in names:
                module = targets[name]
                w = module.weight.detach().to(torch.float32).numpy().copy()
                values, rounded = gptq_one(np, core, w, h if live else None, cal["block"],
                                           report, hinv)
                if rounded:
                    report["layers_rounded"].append(name)
                module.weight.data.copy_(torch.from_numpy(values))
                grid[name] = values

        frames, counts, mode = sequential_gptq(
            torch, np, core, policy, targets, batches, cal["seed"], quantise_group,
            batch_size=cal["batch"])
        if not report["layers_gptq"]:
            return {"method": "round_to_nearest",
                    "reason": f"no calibration frame reached any of the {len(targets)} layers GPTQ "
                              "is for, so every one would be rounded to nearest"}
        path = Path(spec["gptq_float"])
        path.parent.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            converted = litert_torch.convert(whole, trace, enable_x64=False)
        converted.export(str(path))
        report["rescaled"] = rescale_off_grid(np, core, path, grid, cal["block"])
    except Exception as exc:  # noqa: BLE001 -- a step that fails is GPTQ unfinished, said
        return {"method": "gptq_unfinished",
                "reason": f"the GPTQ step failed: {type(exc).__name__}: {exc}"[:900]}
    return {"method": "gptq", "grid": grid,
            "episodes": len(episodes), "tasks": tasks, "frames": frames, "hessians": mode,
            "rows": {"min": min(counts.values()), "max": max(counts.values())},
            "norms_folded": norms, "seconds": time.time() - started, **report}


def norms_held(torch, model, run):
    """Every norm that feeds a linear layer (`norm_consumers`) followed by a maximum no value
    reaches, so the converter folds none of its scale into the layer's weight, which would take
    the weight off its grid. Returns (how many, the undo)."""
    modules = dict(model.named_modules())
    held = [modules[n] for n in norm_consumers(torch, model, run)]

    def after(forward):
        return lambda x: torch.maximum(forward(x), torch.tensor(-1e30))

    for m in held:
        m.forward = after(m.forward)

    def undo():
        for m in held:
            del m.forward

    return len(held), undo


def int4_tuned(spec, torch, np, litert_torch, policy, whole, trace, tuned, tuning):
    """The tuned policy (`tuned_int4`) exported as the file the readback rules quantize, every
    linear layer on its int4 grid (channelwise where blocks cannot hold it). The account is
    `int4_by_gptq`'s, with "tuning"; the policy is given back as it was."""
    from pathlib import Path

    started = time.time()
    core = gptq_core()
    layers, repaired = {}, 0
    for name, one in tuned["layers"].items():
        one = dict(one, b=one["b"].half().float())
        if "q" in one:
            s = core.stored_scale(one["s"])
            q, changed = core.make_recoverable(one["q"], s, core.dequantize(one["q"], s))
            repaired += changed
            one.update({"q": q, "s": s})
        layers[name] = one
    norms = {n: w.half().float() for n, w in tuned["norms"].items()}
    # A channelwise layer's values are its tuned ones: `grid_check` matches them by integers.
    grid = {n: core.dequantize(o["q"], o["s"]) if "q" in o
            else np.asarray(o["w"], np.float32) for n, o in layers.items()}
    undo = put_tuned(torch, np, core, policy, {"layers": layers, "norms": norms})
    try:
        def run():
            with torch.no_grad():
                whole(*trace)

        held, release = norms_held(torch, policy.model, run)
        try:
            path = Path(spec["gptq_float"])
            path.parent.mkdir(parents=True, exist_ok=True)
            with torch.no_grad():
                converted = litert_torch.convert(whole, trace, enable_x64=False)
            converted.export(str(path))
        finally:
            release()
    finally:
        undo()
    rescaled = rescale_off_grid(np, core, path, grid, spec["calibration"]["block"])
    return {"method": "gptq", "grid": grid,
            "episodes": tuning["hessian_episodes"], "tasks": tuning["tasks"],
            "frames": tuning["hessian_frames"], "hessians": "one pass over the float policy",
            "layers_gptq": len(grid), "layers_rounded": [], "repaired_blocks": repaired,
            "norms_held": held, "rescaled": rescaled, "tuning": tuning,
            "seconds": time.time() - started + tuning["seconds"]}


def tensor_bytes(np, model, raw, tensor):
    """A constant tensor's bytes, from its buffer or from the file at the buffer's offset."""
    buffer = model.Buffers(tensor.Buffer())
    if buffer.DataLength():
        return buffer.DataAsNumpy()
    if buffer.Offset() > 1:
        return np.frombuffer(raw, dtype=np.uint8, offset=buffer.Offset(), count=buffer.Size())
    raise ValueError(f"no data for tensor {tensor.Name()!r}")


def rescale_off_grid(np, core, path, grid, block):
    """The fully connected weights of `path` that are a constant times a GPTQ weight (the
    converter folded an attention or connector scale into them, or a negative step) written
    back as GPTQ's integers with each block's scale times the constant's size, the integers
    negated for a negative one, as a file stores it. Their values are added to `grid`. A
    negative constant on integers holding -8, which has no negation on four bits, is left as it
    is: off the grid, so the int4 check does not pass it. Returns what it changed."""
    from ai_edge_litert import schema_py_generated as schema

    with open(path, "rb") as f:
        raw = bytearray(f.read())
    model = schema.Model.GetRootAs(raw, 0)
    codes = [max(model.OperatorCodes(i).BuiltinCode(),
                 model.OperatorCodes(i).DeprecatedBuiltinCode())
             for i in range(model.OperatorCodesLength())]
    by_shape = {}
    for name, v in sorted(grid.items()):
        by_shape.setdefault(v.shape, []).append((name, v))
    done, seen = [], set()
    for g in range(model.SubgraphsLength()):
        sub = model.Subgraphs(g)
        for o in range(sub.OperatorsLength()):
            op = sub.Operators(o)
            if (codes[op.OpcodeIndex()] != schema.BuiltinOperator.FULLY_CONNECTED
                    or op.InputsLength() < 2 or op.Inputs(1) < 0):
                continue
            tensor = sub.Tensors(op.Inputs(1))
            shape = tuple(int(x) for x in tensor.ShapeAsNumpy()) if tensor.ShapeLength() else ()
            if (tensor.Buffer() <= 0 or tensor.Type() != schema.TensorType.FLOAT32
                    or tensor.Buffer() in seen or len(shape) != 2
                    or shape[1] % block or shape[1] <= block):
                continue
            seen.add(tensor.Buffer())
            stored = np.asarray(tensor_bytes(np, model, raw, tensor))
            values = np.frombuffer(stored.tobytes(), np.float32).reshape(shape)
            norm = float(np.linalg.norm(values))
            # Read once: is it one of GPTQ's as written?
            found = None
            for name, v in by_shape.get(shape, []):
                i = int(np.argmax(np.abs(v)))
                c = float(values.flat[i]) / float(v.flat[i]) if v.flat[i] else 0.0
                if c != 0 and np.abs(values[0] - c * v[0]).max() <= 1e-3 * np.abs(values[0]).max():
                    if float(np.linalg.norm(values - c * v)) <= 1e-3 * norm:
                        found = (name, v, c)
                        break
            if found is None or np.array_equal(found[1], values):
                continue
            name, v, c = found
            q, s = core.readback(v)
            if not np.array_equal(core.dequantize(q, s), v):
                raise ValueError(f"{name}: GPTQ's own weight does not read back")
            if c < 0:
                if (q == core.QMIN).any():
                    continue
                q = (-q.astype(np.int16)).astype(np.int8)
            s = core.stored_scale(s * np.float32(abs(c)))
            q, repaired = core.make_recoverable(q, s, values)
            new = core.dequantize(q, s)
            at = stored.__array_interface__["data"][0] - np.frombuffer(
                raw, np.uint8).__array_interface__["data"][0]
            if bytes(raw[at:at + 64]) != values.tobytes()[:64]:
                raise ValueError(f"{name}: its bytes were not found in the file")
            raw[at:at + new.nbytes] = new.tobytes()
            grid[f"{name} x {c:.6g}"] = new
            done.append({"weight": name, "factor": c, "repaired_blocks": int(repaired),
                         "relative_change": float(np.linalg.norm(new - values)) / norm})
    if done:
        with open(path, "wb") as f:
            f.write(raw)
    return done


def off_grid_fully_connected(np, core, path, grid, block):
    """The fully connected weights of the GPTQ float file the readback rule would reach (2-D
    float32, an input width `block` divides, wider than one block) whose values are not on the
    int4 grid: a constant the converter built from a layer's weight rather than the weight as
    GPTQ wrote it. The quantizer's readback refuses such a weight, so the int4 rule rounds it
    (`entry["gptq"]["off_grid_rule"]`), and each is named with the GPTQ weight of its shape it is
    closest to as a multiple (scale, relative residual). Same shape as
    `generated_fully_connected`'s answer, plus `tensors`, and `in_graph`: the GPTQ weights some
    fully connected op of the file reads exactly as GPTQ wrote them, whatever rule then takes
    them (`absent_explained`)."""
    import hashlib
    import re
    from ai_edge_litert import schema_py_generated as schema

    with open(path, "rb") as f:
        raw = f.read()
    model = schema.Model.GetRootAs(raw, 0)
    codes = [max(model.OperatorCodes(i).BuiltinCode(),
                 model.OperatorCodes(i).DeprecatedBuiltinCode())
             for i in range(model.OperatorCodesLength())]
    def digest(array):
        return hashlib.sha256(np.ascontiguousarray(array, np.float32).tobytes()).digest()

    weights, present, multiples = {}, set(), []
    named, op_names = {}, collections.Counter()
    for g in range(model.SubgraphsLength()):
        sub = model.Subgraphs(g)
        for o in range(sub.OperatorsLength()):
            op = sub.Operators(o)
            if codes[op.OpcodeIndex()] != schema.BuiltinOperator.FULLY_CONNECTED:
                continue
            op_names[(g, sub.Tensors(op.Outputs(0)).Name().decode("utf-8", "replace"))] += 1
            if op.InputsLength() < 2 or op.Inputs(1) < 0:
                continue
            tensor = sub.Tensors(op.Inputs(1))
            if tensor.Buffer() > 0:
                named.setdefault((g, tensor.Name().decode("utf-8", "replace")),
                                 set()).add(op.Inputs(1))
            shape = [int(x) for x in tensor.ShapeAsNumpy()] if tensor.ShapeLength() else []
            if (tensor.Buffer() <= 0 or tensor.Type() != schema.TensorType.FLOAT32
                    or len(shape) != 2):
                continue
            if (g, op.Inputs(1)) not in weights and (shape[1] % block or shape[1] <= block):
                # Not this rule's to read (int4 channelwise); whether it is a GPTQ weight as
                # written, or a constant times one (`multiples`: the factor `channelwise_reading`
                # may then find in its row scales, and no other).
                values = np.frombuffer(
                    np.asarray(tensor_bytes(np, model, raw, tensor)).tobytes(), np.float32)
                present.add(digest(values))
                bound = {"subgraph": g, "tensor": tensor.Name().decode("utf-8", "replace"),
                         "op": sub.Tensors(op.Outputs(0)).Name().decode("utf-8", "replace")}
                multiples += [{**m, **bound}
                              for m in constant_multiples(np, values.reshape(shape), grid)]
                continue
            entry = weights.setdefault((g, op.Inputs(1)), {
                "tensor": tensor.Name().decode("utf-8", "replace"), "shape": shape, "ops": [],
                "values": np.frombuffer(np.asarray(tensor_bytes(np, model, raw, tensor)).tobytes(),
                                        dtype=np.float32).reshape(shape)})
            entry["ops"].append((g, sub.Tensors(op.Outputs(0)).Name().decode()))
    present.update(digest(e["values"]) for e in weights.values())
    on_grid = {digest(v) for v in grid.values()}
    off = []
    for entry in weights.values():
        values = entry["values"]
        if digest(values) in on_grid:
            continue
        q, s = core.readback(values)
        if np.array_equal(core.dequantize(q, s), values):
            continue
        closest = None
        for name, g in grid.items():
            if tuple(g.shape) != tuple(values.shape):
                continue
            gg = float(np.vdot(g, g))
            scale = float(np.vdot(values, g)) / gg if gg else 0.0
            norm = float(np.linalg.norm(values)) or 1.0
            residual = float(np.linalg.norm(values - scale * g)) / norm
            if closest is None or residual < closest["residual"]:
                closest = {"closest": name, "scale": scale, "residual": residual}
        off.append({"tensor": entry["tensor"], "shape": entry["shape"], "ops": entry["ops"],
                    **(closest or {"closest": None})})
    # The int4 rule selects the ops by name, in every graph (`regex`); the check counts as
    # rounded only those of the graph the float file has them in (`rounded`).
    rounded = sorted({at for e in off for at in e["ops"]})
    ops = sorted({name for _, name in rounded})
    shapes = collections.Counter("x".join(map(str, e["shape"])) for e in off)
    regex = ("^(?:" + "|".join(re.escape(n) for n in ops) + ");$") if ops else None
    # A weight no multiple of a GPTQ weight (relative residual over 1e-3, `absent_explained`'s
    # test) is one GPTQ never computed, which the int4 rule would round to nearest.
    not_multiple = sum(1 for e in off
                       if e.get("closest") is None or e.get("residual", 1.0) > 1e-3)
    # A name two weights of one graph carry binds no constant to either (`multiples_of`).
    ambiguous = [{"subgraph": g, "tensor": n} for (g, n), held in sorted(named.items())
                 if len(held) > 1]
    # An op is known across files by its output's name (`multiples`' "op", `ops`): a name two
    # fully connected ops of one graph carry says of neither which weight it read.
    ops_not_unique = [{"subgraph": g, "op": n} for (g, n), k in sorted(op_names.items())
                      if k > 1]
    return {"select": "off_grid", "block": block, "ops": ops, "weights": len(off),
            "not_multiple": not_multiple, "multiples": multiples, "ambiguous": ambiguous,
            "ops_not_unique": ops_not_unique, "rounded": [list(at) for at in rounded],
            "weight_shapes": dict(sorted(shapes.items())), "regex": regex,
            "tensors": [{k: v for k, v in e.items() if k != "ops"} | {"ops": len(e["ops"])}
                        for e in off],
            "in_graph": sorted(n for n, v in grid.items() if digest(v) in present)}


def constant_multiples(np, values, grid):
    """The GPTQ weights of `grid` that `values` is a constant times, the constant not 1 (the
    converter folded an attention or connector scale into the weight, or SmolVLA's Euler step
    dt = -1/steps into its action projection: negative), as [{"weight", "factor"}]: the same
    test as `rescale_off_grid`'s."""
    found = []
    norm = float(np.linalg.norm(values))
    if not norm:
        return found
    for name, v in sorted(grid.items()):
        if tuple(v.shape) != tuple(values.shape) or np.array_equal(v, values):
            continue
        i = int(np.argmax(np.abs(v)))
        c = float(values.flat[i]) / float(v.flat[i]) if v.flat[i] else 0.0
        if c != 0 and float(np.linalg.norm(values - c * v)) <= 1e-3 * norm:
            found.append({"weight": name, "factor": c})
    return found


def multiples_of(off):
    """{(subgraph, tensor): {weight: [factors]}} from `off_grid_fully_connected`'s "multiples"
    of one file's account: each constant bound to the tensor of the graph it was folded into,
    the only one `channelwise_reading` may then find it in. A name more than one weight of a
    graph carries ("ambiguous") is None: no evidence, shared or not, and no int4 weight of that
    name is matched (`_file_readings`). Such a name that also carried a constant is listed under
    "not_bound", [(subgraph, tensor)]: a fold no one weight can be held to, which refuses the
    file. Each op that read a folded weight (a multiple's "op", its output's name) is listed under
    "consumers", {(subgraph, op): {"tensor", "factors": {weight: [factors]}}}: in the int4 file
    that op must read a weight matched at one of those factors (`_file_readings`). The ops whose
    name two fully connected ops of a graph carry ("ops_not_unique") are listed under
    "ops_not_unique", [(subgraph, op)]: such a name that the check would hold to anything refuses
    the file (`_file_readings`), as no one op can be told by it."""
    out = {}
    consumers = {}
    for m in (off or {}).get("multiples") or ():
        key = (int(m.get("subgraph", 0)), str(m.get("tensor")))
        out.setdefault(key, {}).setdefault(m["weight"], []).append(float(m["factor"]))
        if m.get("op") is not None:
            reader = consumers.setdefault((key[0], str(m["op"])),
                                          {"tensor": key[1], "factors": {}})
            reader["factors"].setdefault(m["weight"], []).append(float(m["factor"]))
    if consumers:
        out["consumers"] = consumers
    unbound = []
    for a in (off or {}).get("ambiguous") or ():
        key = (int(a.get("subgraph", 0)), str(a.get("tensor")))
        if out.get(key):
            unbound.append(key)
        out[key] = None
    if unbound:
        out["not_bound"] = sorted(unbound)
    repeated = sorted({(int(a.get("subgraph", 0)), str(a.get("op")))
                       for a in (off or {}).get("ops_not_unique") or ()})
    if repeated:
        out["ops_not_unique"] = repeated
    return out


def absent_explained(absent, off_grid):
    """Split the GPTQ weights the written file does not hold as GPTQ's int4: `scaled`, those an
    off-grid weight of the GPTQ float file is a multiple of (relative residual at most 1e-3: the
    converter folded a constant factor into it, and the int4 rule rounded the result);
    `not_in_graph`, those no fully connected op of the GPTQ float file reads as written, when
    every off-grid weight of it is such a multiple (the converter dropped what the actions never
    read: the head, a last layer's outputs); `unexplained`, the rest -- a GPTQ weight the float
    file holds as written and the written file does not hold as int4 (another rule took it), or
    any absent one while an off-grid weight is no multiple of a GPTQ weight."""
    tensors = off_grid.get("tensors", [])

    def multiple(e):
        return e.get("closest") is not None and e.get("residual", 1.0) <= 1e-3

    scaled = {e["closest"]: e for e in tensors if multiple(e)}
    # A constant times it is in the graph (a channelwise weight's `multiples`): it is there,
    # under the constant, so its absence is no dropped layer.
    in_graph = set(off_grid.get("in_graph", [])) | {
        m["weight"] for m in off_grid.get("multiples") or ()}
    # An off-grid weight that is no multiple of a GPTQ weight (a fused or reshaped constant,
    # say) may hold any absent one: then nothing is taken as dropped.
    accounted = all(multiple(e) for e in tensors)
    out = {"scaled": [], "not_in_graph": [], "unexplained": []}
    for name in absent:
        if name in scaled:
            out["scaled"].append({"weight": name, "scale": scaled[name]["scale"],
                                  "tensor": scaled[name]["tensor"]})
        elif accounted and name not in in_graph:
            out["not_in_graph"].append(name)
        else:
            out["unexplained"].append(name)
    return out


def grid_check(np, core, path, grid, block, rounded_ops=(), factors=None):
    """`grid_check_files` on one file, `factors` its `multiples_of`."""
    return grid_check_files(np, core, [(path, rounded_ops, factors)], grid, block)


def grid_check_files(np, core, files, grid, block):
    """Whether the int4 fully connected weights of `files`, [(path, rounded_ops[, factors])],
    are GPTQ's,
    value for value, every file's weights matched against `grid` together, so that a weight
    one graph holds is not absent for being missing from another (`core.match_exact`). In each
    file, those in blocks of `block` are compared as they are, the channelwise ones by their
    integers (`channelwise_reading`, under "channelwise"). Weights another rule wrote (int8)
    are counted, not compared, and so are those of `rounded_ops`, (subgraph, op name) pairs
    (`rounded_at`), the off-grid ones the int4
    rule rounded (`off_grid_fully_connected`); an int4 weight in blocks of another size, or
    with scales that are not float16 one per row and block, or a channelwise one whose scales
    are not one a row, or not finite and positive, is listed under `not_int4_block32`; an op
    reading a weight's integers with other scales than the first, to other values, under
    `readings_differ`, channelwise ones included, each tensor that reads a shared buffer decoded
    (`int4_gptq.judge` fails on each). A file's `factors` (`multiples_of` of its float file):
    the constants the converter folded into a GPTQ weight, each bound to its graph and tensor:
    a tensor with one on record is matched at that factor only, one with none at 1 only, and
    a channelwise weight whose name is not unique in its graph, in either file, is not matched
    (under `not_int4_block32`). Every constant on record must be held by the one channelwise
    int4 weight of its graph and name: one the file holds under no such name (the quantizer
    renamed it, and it would be read at 1), or bound to a name two float weights carry, is
    listed under `not_int4_block32` ("fold_not_found", "fold_not_bound"); so is each op that
    read a folded weight in the float file and here reads none matched at its constant
    ("fold_not_read": a second copy of a shared weight left unfolded reads GPTQ's values at 1,
    no duplicate of the folded one), and each op that read the weight as GPTQ wrote it in the
    float file and here reads it matched at a folded constant ("fold_read_unfolded"). An op is
    known across the files by its output's name, so a name two fully connected ops of a graph
    carry, in either file, that any of these holds to a fold or to the int4 rule's rounding is
    listed there too ("op_name_not_unique"), not matched to one of the ops."""
    from ai_edge_litert import schema_py_generated as schema

    shipped, other = [], []
    taken = set()
    rows_report = {"by_integers": 0, "scaled": []}
    differ = []
    by_other_rules = collections.Counter()
    rounded = 0
    for path, rounded_ops, *factors in files:
        got = _file_readings(np, core, schema, path, grid, block, rounded_at(rounded_ops), taken,
                             rows_report, (factors or [None])[0] or {})
        shipped += got["shipped"]
        other += [o for o in got["other"] if o not in other]
        differ += got["differ"]
        by_other_rules.update(got["by_other_rules"])
        rounded += got["rounded"]
    report = core.match_exact(shipped, grid)
    report["not_int4_block32"] = other
    report["by_other_rules"] = dict(by_other_rules)
    report["rounded_off_grid"] = rounded
    report["readings_differ"] = differ
    report["channelwise"] = rows_report
    report.pop("pairs", None)
    return report


def rounded_at(rounded_ops):
    """`grid_check_files`' rounded ops as a set of (subgraph, op name): an op is known by its
    output's name within its graph only (`off_grid_fully_connected`'s "rounded"). A bare name,
    which would count an op of that name in any graph as rounded, is refused."""
    out = set()
    for at in rounded_ops or ():
        if isinstance(at, str) or len(at) != 2:
            raise TypeError(f"a rounded op is (subgraph, name), not {at!r}")
        out.add((int(at[0]), str(at[1])))
    return out


def _file_readings(np, core, schema, path, grid, block, rounded_ops, taken, rows_report,
                   factors=None):
    """One file's part of `grid_check_files`: its int4 weights as read, and what is not."""
    with open(path, "rb") as f:
        raw = f.read()
    model = schema.Model.GetRootAs(raw, 0)
    codes = [max(model.OperatorCodes(i).BuiltinCode(),
                 model.OperatorCodes(i).DeprecatedBuiltinCode())
             for i in range(model.OperatorCodesLength())]
    shipped, other, seen, readings = [], [], set(), set()
    channelwise, channelwise_seen, first_channelwise = [], set(), {}
    # The folds on record that a channelwise int4 weight of their graph and name reads; each fully
    # connected op's weight, by its output's name; and the GPTQ weight and factor each
    # channelwise int4 weight was matched at.
    held_folds = set()
    op_reads, read_as_fold, fold_of_buffer = {}, {}, {}
    op_names = collections.Counter()
    first_reading, differ = {}, []
    by_other_rules = collections.Counter()
    rounded = 0
    for g in range(model.SubgraphsLength()):
        sub = model.Subgraphs(g)
        source = constant_source(schema, model, sub, codes)
        for o in range(sub.OperatorsLength()):
            op = sub.Operators(o)
            if codes[op.OpcodeIndex()] == schema.BuiltinOperator.BATCH_MATMUL:
                # A constant int4 operand of a batch matmul is a linear weight no GPTQ weight is
                # compared with here: the file is not GPTQ's as far as this can tell.
                for i in range(min(op.InputsLength(), 2)):
                    index = source(op.Inputs(i)) if op.Inputs(i) >= 0 else None
                    if index is not None and sub.Tensors(index).Type() == schema.TensorType.INT4:
                        bad = {"tensor": sub.Tensors(index).Name().decode("utf-8", "replace"),
                               "batch_matmul": True}
                        if bad not in other:
                            other.append(bad)
                continue
            if codes[op.OpcodeIndex()] != schema.BuiltinOperator.FULLY_CONNECTED:
                continue
            op_name = sub.Tensors(op.Outputs(0)).Name().decode("utf-8", "replace")
            op_names[(g, op_name)] += 1
            if op.InputsLength() < 2 or op.Inputs(1) < 0:
                continue
            moved = []
            index = source(op.Inputs(1), moved)
            if index is None:
                continue
            tensor = sub.Tensors(index)
            op_reads.setdefault((g, op_name), []).append((g, index))
            if moved and tensor.Type() == schema.TensorType.INT4:
                # An int4 constant read through a TRANSPOSE or RESHAPE: the audit counts it a
                # linear weight, and its values as the op reads them are not compared here.
                bad = {"tensor": tensor.Name().decode("utf-8", "replace"), "moved": True}
                if bad not in other:
                    other.append(bad)
                continue
            # Every op is judged on how it reads its weight, before any once-per-buffer skip:
            # one op reading a weight right must not hide another reading it otherwise
            # (as `int4_gptq`'s comparison does).
            q = tensor.Quantization()
            blockwise = (q is not None and q.DetailsType()
                         == schema.QuantizationDetails.BlockwiseQuantization)
            name = tensor.Name().decode("utf-8", "replace")
            details = None
            if tensor.Type() == schema.TensorType.INT4 and blockwise:
                details = schema.BlockwiseQuantization()
                details.Init(q.Details().Bytes, q.Details().Pos)
            first_time = (g, tensor.Buffer()) not in seen
            seen.add((g, tensor.Buffer()))
            # The int4 rule's own: int4 in blocks of `block` read like any other, its values the
            # quantizer's, so not compared with GPTQ's.
            by_rule = (g, op_name) in rounded_ops
            if by_rule and details is None:
                bad = {"tensor": name, "rounded_by_rule": True, "block": None,
                       "type": int(tensor.Type())}
                if bad not in other:
                    other.append(bad)
                continue
            if details is None and tensor.Type() == schema.TensorType.INT4:
                # Each tensor reading the buffer, its own scales with it: decoded below.
                if (g, index) not in channelwise_seen:
                    channelwise_seen.add((g, index))
                    channelwise.append((name, tensor, index))
                continue
            if details is None:
                if first_time:
                    by_other_rules[str(tensor.Type())] += 1
                continue
            if details.BlockSize() != block:
                bad = {"tensor": name, "block": int(details.BlockSize())}
                if by_rule:
                    bad = {"tensor": name, "rounded_by_rule": True,
                           "block": int(details.BlockSize()), "type": int(tensor.Type())}
                if bad not in other:
                    other.append(bad)
                continue
            scale_tensor = sub.Tensors(details.Scales())
            if scale_tensor.Type() != schema.TensorType.FLOAT16:
                bad = {"tensor": name, "scales_type": int(scale_tensor.Type())}
                if bad not in other:
                    other.append(bad)
                continue
            shape = tuple(int(x) for x in tensor.ShapeAsNumpy())
            read_as = (g, tensor.Buffer(), scale_tensor.Buffer(), shape)
            if read_as in readings:
                continue
            readings.add(read_as)
            rows, cols = shape
            ints = core.unpack_int4(tensor_bytes(np, model, raw, tensor), rows * cols)
            scale_bytes = tensor_bytes(np, model, raw, scale_tensor)
            scales = np.frombuffer(np.asarray(scale_bytes).tobytes(), dtype=np.float16)
            if scales.size != rows * (cols // block):
                other.append({"tensor": name, "scales": int(scales.size)})
                continue
            values = core.dequantize(ints.reshape(rows, cols),
                                     scales.astype(np.float32).reshape(rows, -1))
            # Each distinct reading of a weight is decoded: the first is matched against
            # GPTQ's, every later one (other scales on the same integers) must equal it.
            first = first_reading.setdefault((g, tensor.Buffer()), values)
            if first is not values:
                if not np.array_equal(first, values):
                    differ.append({"tensor": name})
                continue
            if by_rule:
                rounded += 1
                continue
            shipped.append((name, values))
        names = collections.Counter(name for name, _, _ in channelwise)
        for name, tensor, index in channelwise:
            if (factors or {}).get((g, name)):
                held_folds.add((g, name))
            if names[name] > 1 or (factors or {}).get((g, name), {}) is None:
                # Two weights of one name: what the float file holds for that name, folded
                # constant or none, is no evidence for either.
                bad = {"tensor": name, "name_not_unique": True}
                if bad not in other:
                    other.append(bad)
                continue
            got = channelwise_reading(np, core, model, raw, tensor, grid, taken,
                                      (factors or {}).get((g, name)))
            if isinstance(got, dict):
                other.append(got)
                continue
            values, matched, read = got
            first = first_channelwise.setdefault((g, tensor.Buffer()), read)
            if first is not read:
                # Another tensor on the same integers: it must read them to the same values,
                # as the file computes them, not as the GPTQ weight they matched.
                if not np.array_equal(first, read):
                    differ.append({"tensor": name})
                elif (g, tensor.Buffer()) in fold_of_buffer:
                    read_as_fold[(g, index)] = fold_of_buffer[(g, tensor.Buffer())]
                continue
            if matched is not None:
                read_as_fold[(g, index)] = fold_of_buffer[(g, tensor.Buffer())] = (
                    matched["weight"], matched["factor"])
            if matched is not None:
                rows_report["by_integers"] += 1
                if matched["factor"] != 1.0:
                    rows_report["scaled"].append(matched)
            shipped.append((name, values))
        channelwise.clear()
    for key in sorted(k for k, v in (factors or {}).items() if isinstance(k, tuple) and v):
        if key not in held_folds:
            other.append({"tensor": key[1], "subgraph": key[0], "fold_not_found": True})
    for g, name in (factors or {}).get("not_bound") or ():
        other.append({"tensor": name, "subgraph": g, "fold_not_bound": True})
    # An op is known across the two files by its output's name only: a name two fully connected
    # ops of a graph carry, in either file, that the check holds to a fold (a consumer, or an op
    # here reading a folded weight) or to the int4 rule's rounding, is refused, not matched to
    # one of the ops.
    consumers = (factors or {}).get("consumers") or {}

    def folded(at):
        factor = read_as_fold.get(at, (None, None))[1]
        return factor is not None and abs(factor - 1.0) > 1e-4

    repeated = {k for k, n in op_names.items() if n > 1} | {
        tuple(k) for k in (factors or {}).get("ops_not_unique") or ()}
    held_to = set(consumers) | {k for k, ats in op_reads.items() if any(map(folded, ats))}
    ambiguous = sorted(k for k in repeated if k in held_to or k in rounded_ops)
    for g, op_name in ambiguous:
        other.append({"subgraph": g, "op": op_name, "op_name_not_unique": True})
    # Every op that read a folded weight in the float file reads, here, a weight matched at one
    # of its constants: a second copy of the weight left unfolded (GPTQ's values at 1) is no
    # duplicate of the folded one.
    for (g, op_name), reader in sorted(consumers.items()):
        if (g, op_name) in ambiguous:
            continue
        weight, factor = read_as_fold.get((op_reads.get((g, op_name)) or [None])[0],
                                          (None, None))
        if factor is None or not any(abs(factor / c - 1.0) <= 1e-4
                                     for c in reader["factors"].get(weight, ())):
            other.append({"tensor": reader["tensor"], "subgraph": g, "op": op_name,
                          "fold_not_read": True})
    # And the other way: an op that read the weight as GPTQ wrote it in the float file reads no
    # folded copy here, or it computes what the float file did not.
    for (g, op_name), ats in sorted(op_reads.items()):
        at = ats[0]
        if (g, op_name) not in ambiguous and folded(at) and (g, op_name) not in consumers:
            other.append({"tensor": model.Subgraphs(at[0]).Tensors(at[1]).Name().decode(
                "utf-8", "replace"), "subgraph": g, "op": op_name, "fold_read_unfolded": True})
    return {"shipped": shipped, "other": other, "differ": differ,
            "by_other_rules": by_other_rules, "rounded": rounded}


def channelwise_reading(np, core, model, raw, tensor, grid, taken, folded=None):
    """A channelwise int4 weight of the file as `grid_check` compares it. The quantizer's
    min-max reads a GPTQ weight back to GPTQ's integers also when the converter folded a
    constant into it (the row scales take its size; a negative one, SmolVLA's Euler step folded
    into its action projection, negates the integers, as the scales stay positive), so the
    weight is matched by its integers: equal to those of a GPTQ weight of its shape (one no
    other took first), or to their negation, with each row's scale that weight's times one
    factor, it is that weight's values, and ({"weight", "factor"}) says which, the factor signed;
    otherwise its own values and None. Returned with the file's own reading of it (integers
    times scales). A weight whose scales are not one a row along its output dimension, or not
    finite and positive where its row holds an integer, is a dict for `not_int4_block32`. The
    factor is 1, or a constant the converter folded into this tensor's GPTQ weight in the float
    file (`folded`, {weight: [constants]}, this tensor's part of `multiples_of`); any other is
    no match: a file computing twice GPTQ's values, or minus them, does not hold them. Once a
    constant is on record for this tensor, its factor is that constant, for that weight, and 1
    is no match either: a file that lost the fold does not hold what the float file computes,
    and is a dict for `not_int4_block32` ("fold_not_held"), whatever its values equal."""
    name = tensor.Name().decode("utf-8", "replace")
    shape = tuple(int(x) for x in tensor.ShapeAsNumpy())
    quant = tensor.Quantization()
    scales = (np.asarray(quant.ScaleAsNumpy(), np.float32)
              if quant is not None and quant.ScaleLength() else np.zeros(0, np.float32))
    if (len(shape) != 2 or scales.size != shape[0]
            or quant.QuantizedDimension() != 0):
        return {"tensor": name, "channelwise_scales": int(scales.size), "shape": list(shape)}
    rows, cols = shape
    ints = core.unpack_int4(tensor_bytes(np, model, raw, tensor), rows * cols).reshape(rows, cols)
    used = np.any(ints != 0, axis=1)
    if not np.all(np.isfinite(scales)) or np.any(scales < 0) or np.any(scales[used] <= 0):
        return {"tensor": name, "channelwise_scales": int(scales.size), "shape": list(shape),
                "scales_not_positive": True}
    values = core.dequantize_rows(ints, scales)
    candidates = sorted((n for n, v in grid.items() if tuple(v.shape) == shape),
                        key=lambda n: n in taken)
    for weight in candidates:
        gq, gs = core.minmax_rows(grid[weight])
        if np.array_equal(gq, ints):
            sign = 1.0
        elif np.array_equal(gq, -ints.astype(np.int16)):
            sign = -1.0
        else:
            continue
        live = np.abs(grid[weight]).max(axis=1) > 0
        ratios = scales[live].astype(np.float64) / gs[live].astype(np.float64)
        size = float(np.median(ratios)) if ratios.size else 1.0
        if ratios.size and float(np.abs(ratios / size - 1).max()) > 1e-5:
            continue
        factor = sign * size
        if folded:
            if not any(abs(factor / c - 1.0) <= 1e-4 for c in folded.get(weight, ())):
                continue
        elif abs(factor - 1.0) > 1e-5:
            continue
        taken.add(weight)
        return grid[weight], {"weight": weight, "tensor": name, "factor": factor}, values
    if folded:
        # The float file computes a constant times a GPTQ weight here and the file holds none
        # at that factor: its values are not what the float file computes, even where they equal
        # a GPTQ weight's (the fold lost).
        return {"tensor": name, "fold_not_held": sorted(
            {float(c) for constants in folded.values() for c in constants})}
    return values, None, values


def build_recipe(spec, entry, src, rules, out, appended=None):
    """`rules` with the generated ones read off `src` and `appended`, (selection, rule), last,
    quantized into `out`; returns (seconds, generated)."""
    recipe = phase("recipe", lambda: quantizer_recipe(rules))
    generated = None
    if entry.get("generated"):
        generated = []
        for extra in entry["generated"]:
            one = phase("recipe", lambda: generated_fully_connected(
                src, extra["select"], extra["block"]))
            recipe = phase("recipe", lambda: with_generated(recipe, one, extra["rule"]))
            generated.append(one)
    if appended is not None:
        selection, rule = appended
        recipe = phase("recipe", lambda: with_generated(recipe, selection, rule))
    began = time.time()
    phase("quantize", lambda: quantize(src, out, recipe))
    return time.time() - began, generated


def recipe_answer(spec, entry, np, probes, refs, action_dim, gptq=None):
    import shutil
    from pathlib import Path

    started = time.time()
    out = Path(entry["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    quantize_seconds = None
    generated = None
    int4 = None

    if entry["quantizer"] is None:
        phase("quantize", lambda: shutil.copyfile(spec["float"], out))
    elif entry.get("gptq") and gptq is not None and gptq["method"] == "gptq":
        int4 = {k: v for k, v in gptq.items() if k != "grid"}
        core = gptq_core()
        # litetune's own reading of the GPTQ file: a failure here stops the recipe, it is not
        # the quantizer refusing GPTQ's weights.
        off = phase("recipe", lambda: off_grid_fully_connected(
            np, core, spec["gptq_float"], gptq["grid"], entry["weight_block"]))
        int4["off_grid"] = off
        try:
            quantize_seconds, generated = build_recipe(
                spec, entry, spec["gptq_float"], entry["gptq"]["readback"], out,
                (off, entry["gptq"]["off_grid_rule"]))
        except Stopped as exc:
            if exc.phase != "quantize":
                # litetune's own reading of the file (the generated rules): not the quantizer
                # refusing GPTQ's weights, so it stops the recipe.
                raise
            # The quantizer refused the readback: no int4 rounded to nearest in its place.
            return gptq_not_finished({
                "method": "round_to_nearest", "gptq_attempt": int4,
                "reason": f"the quantizer did not take GPTQ's weights ({exc.phase}): "
                          f"{str(exc)[:600]}"})
        else:
            held = phase("audit", lambda: grid_check(
                np, core, out, gptq["grid"], entry["weight_block"], off["rounded"],
                multiples_of(off)))
            # A weight the converter scaled is in the grid under its scaled name as well
            # (`rescale_off_grid`), and `grid_check` looks for that one too.
            rescaled = {d["weight"] for d in int4.get("rescaled") or ()}
            held["absent_rescaled"] = [n for n in held["absent"] if n in rescaled]
            split = absent_explained([n for n in held["absent"] if n not in rescaled], off)
            # Only what nothing explains stays absent (`int4_gptq.judge` fails on it).
            held.update({"absent": split["unexplained"], "absent_scaled": split["scaled"],
                         "absent_not_in_graph": split["not_in_graph"]})
            int4["bundle_check"] = held
    else:
        quantize_seconds, generated = build_recipe(
            spec, entry, spec["float"], entry["quantizer"], out)
        if entry.get("gptq") and gptq is not None:
            int4 = {k: v for k, v in gptq.items() if k != "grid"}
    block = phase("parity", lambda: parity(np, out, probes, refs, spec["seed"], action_dim,
                                           spec["threads"]))
    answer = {"ok": True, "parity": block,
              "dtype_audit": phase("audit", lambda: {
                  **audit(out), "weights": weight_audit(out, entry["weight_block"])}),
              "seconds": time.time() - started, "quantize_seconds": quantize_seconds,
              "generated": generated}
    if int4 is not None:
        answer["int4_weights"] = int4
    return answer


def other_weights(rows):
    """The kinds of weight (`weight_audit`'s rows) that are not what the tuned int4 file holds: a
    fully connected one int4, in blocks unless blocks do not fit it or it is one block wide, then
    channelwise; a constant batch matmul operand int4 channelwise; a convolution kernel float32
    (one the audit could not read back to a constant, UNRESOLVED_KERNEL, is not); every other
    one int8. The host's `expected_weight` refuses a file for the same (a test holds the two
    to each other over every op the audit reads)."""
    wrong = []
    for op, dtype, quantized, blockwise, unaligned, single, *_, count in rows:
        if op in CONVOLUTION_KINDS:
            wanted = ("FLOAT32", False, False)
        elif op == "BATCH_MATMUL":
            wanted = ("INT4", True, False)
        elif op != "FULLY_CONNECTED":
            wanted = ("INT8", True, False)
        else:
            wanted = ("INT4", True, not (single or unaligned))
        if (dtype, quantized, blockwise) != wanted:
            wrong.append(f"{count} {op} {dtype}")
    return wrong


def tuned_answer(spec, entry, np, probes, refs, action_dim, gptq):
    """`recipe_answer` for the tuned file, and what is wrong with it by the script's own reading,
    or None: what the host would refuse it for, where the untuned GPTQ file can still be made."""
    try:
        made = recipe_answer(spec, entry, np, probes, refs, action_dim, gptq)
    except Stopped as exc:
        return None, f"{exc.phase}: {exc}"
    int4 = made["int4_weights"]
    if int4["method"] != "gptq":
        return None, int4["reason"]
    held = int4["bundle_check"]
    # What `int4_gptq.judge` refuses the file for.
    wrong = {k: len(held.get(k) or ())
             for k in ("not_int4_block32", "unmatched", "absent", "readings_differ")}
    if any(wrong.values()) or not held["shipped"]:
        return None, f"its weights are not the tuned ones: {wrong}"
    other = other_weights(made["dtype_audit"]["weights"])
    if other:
        return None, f"weights the recipe does not write: {other}"
    problem = parity_problem(made["parity"])
    return (None, problem) if problem else (made, None)


def tuned_not_kept(tuning, why):
    """The int4 account once the tuned policy was made but its file is not kept: GPTQ
    unfinished, int4 not written. GPTQ is not run again without tuning: that pass is on the CPU
    (`int4_by_gptq`), and on SmolVLA it ran over 80 minutes after the tuned file (L4,
    2026-12-31). `why` is said on stderr at once, for a log read while the script runs."""
    print(f"litetune: int4: {why}", file=sys.stderr, flush=True)
    return {"method": "gptq_unfinished", "tuning": not_kept(tuning, why),
            "reason": f"{why}; int4 by GPTQ without tuning is not made after it (on the CPU it "
                      "takes hours): convert again with LITETUNE_DEVICE=cpu for that file"}


def main(spec, answer):
    from pathlib import Path

    torch = phase("import", lambda: __import__("torch"))
    np = phase("import", lambda: __import__("numpy"))
    litert_torch = phase("import", lambda: __import__("litert_torch"))
    phase("import", lambda: __import__("ai_edge_litert.compiled_model"))
    phase("import", lambda: __import__("litert_quantizer.quantizer"))
    policy = phase("load", lambda: load(spec["policy"]))
    iface = phase("interface", lambda: interface(policy))
    answer["interface"] = iface
    n_cam = len(iface["camera_keys"])
    action_dim = iface["action_dim"] or iface["max_action_dim"]
    generator = torch.Generator().manual_seed(spec["seed"])
    trace = phase("inputs", lambda: draw(torch, iface, generator, True))
    probes = phase("inputs", lambda: [draw(torch, iface, generator, False)
                                      for _ in range(spec["probe_inputs"])])
    whole = wrapper(torch, policy.model, n_cam)

    def reference():
        with torch.no_grad():
            return [whole(*args).numpy() for args in probes]

    unpatched = phase("reference", reference)
    tuned = tuning = None
    if spec.get("calibration") and any(e.get("gptq") for e in spec["recipes"]):
        # Before `apply_patches`, which rewrites the policy's classes for the whole process.
        tuned, tuning = tune_or_reason(torch, np, lambda: load(spec["policy"]),
                                       spec["calibration"], "litert",
                                       spec["calibration"]["block"])
    answer["patches"] = {"counts": phase("patch", lambda: apply_patches(policy.model))}
    refs = phase("reference", reference)
    effect = stats(np, [(p[..., :action_dim], u[..., :action_dim])
                        for p, u in zip(refs, unpatched)])
    answer["patches"]["effect"] = {
        **effect, "padded": stats(np, list(zip(refs, unpatched))),
        "over": "the first action_dims columns, torch with the rewrites against torch without",
        "action_dims": action_dim, "probe_inputs": len(probes), "seed": spec["seed"],
        "finite": all(bool(np.isfinite(r).all()) for r in refs + unpatched)}
    path = Path(spec["float"])
    path.parent.mkdir(parents=True, exist_ok=True)

    def export():
        with torch.no_grad():
            converted = litert_torch.convert(whole, trace, enable_x64=False)
        converted.export(str(path))

    started = time.time()
    phase("export", export)
    answer["export_seconds"] = time.time() - started
    gptq = None

    def untuned(tuning):
        made = int4_by_gptq(spec, torch, np, litert_torch, policy, whole, trace)
        return {**made, "tuning": tuning}

    if spec.get("calibration") and any(e.get("gptq") for e in spec["recipes"]):
        if tuned is not None:
            try:
                gptq = int4_tuned(spec, torch, np, litert_torch, policy, whole, trace, tuned,
                                  tuning)
            except Exception as exc:  # noqa: BLE001 -- int4 is not written, saying why
                gptq = tuned_not_kept(tuning, "the tuned policy was not exported: "
                                              f"{type(exc).__name__}: {exc}")
        if gptq is None:
            gptq = untuned(tuning)
    for entry in spec["recipes"]:
        try:
            if entry.get("gptq") and (gptq.get("tuning") or {}).get("tuned"):
                made, problem = tuned_answer(spec, entry, np, probes, refs, action_dim, gptq)
                if problem is None:
                    answer["recipes"][entry["name"]] = made
                    continue
                gptq = tuned_not_kept(gptq["tuning"], f"the tuned file was not kept: {problem}")
            if entry.get("gptq") and gptq is not None and gptq["method"] != "gptq":
                # No file for an int4 the host would not publish: no second quantization, no
                # parity run that could fail or time out in front of GPTQ's own reason.
                answer["recipes"][entry["name"]] = gptq_not_finished(gptq)
                continue
            answer["recipes"][entry["name"]] = recipe_answer(
                spec, entry, np, probes, refs, action_dim, gptq)
        except Stopped as exc:
            answer["recipes"][entry["name"]] = {"ok": False, "phase": exc.phase,
                                                "reason": str(exc)}
    return answer


if __name__ == "__main__":
    spec = json.load(open(sys.argv[1], encoding="utf-8"))
    answer = {"ok": True, "versions": versions(), "recipes": {}}
    try:
        answer = main(spec, answer)
    except Stopped as exc:
        answer.update({"ok": False, "phase": exc.phase, "reason": str(exc)})
    with open(spec["answer"], "w", encoding="utf-8") as f:
        json.dump(answer, f)
'''

# Runs inside envs.VLA_LITERT_EXPORT. Spec: `script_spec`. Writes the answer:
#   {"ok": true, "versions", "interface", "patches": {"effect"}, "export_seconds",
#    "recipes": {name: {"ok": true, "parity", "dtype_audit", "seconds", "quantize_seconds"}
#                     | {"ok": false, "phase", "reason"}}}
#   or {"ok": false, "phase", "reason", "versions"}; exits 0 once written.
# The dataset check tune and verify run (`vla_dataset.DATASET_CHECK_SOURCE`), first, so that
# `check_metadata` is defined when the GPTQ step loads the calibration frames.
EXPORT_SCRIPT: Final = (
    DATASET_CHECK_SOURCE
    + _SMOLVLA_SCRIPT_HEAD
    + SCRIPT_TOOLS
    + GPTQ_CALIBRATION_SOURCE
    + vla_int4_tune.TUNE_SOURCE
    + _SMOLVLA_SCRIPT_TAIL
)


def script_functions(source: str, names: Sequence[str]) -> str:
    """The top-level functions, classes and one-name assignments (a constant) `names` of a
    script's `source`, in that order, as their source text. Raises ValueError for a name the
    source does not define: a script built without one of its helpers must not be written."""
    import ast

    tree = ast.parse(source)
    found: dict[str, ast.stmt] = {
        node.name: node for node in tree.body if isinstance(node, ast.FunctionDef | ast.ClassDef)
    }
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            found.setdefault(node.targets[0].id, node)
    missing = [n for n in names if n not in found]
    if missing:
        raise ValueError(f"the script source defines no {', '.join(missing)}")
    parts = []
    for name in names:
        segment = ast.get_source_segment(source, found[name])
        if segment is None:
            raise ValueError(f"the source of {name} could not be read back")
        parts.append(segment)
    return "\n\n\n".join(parts) + "\n\n\n"


# The int4-by-GPTQ readers of the SmolVLA script that π0.5's and GR00T's LiteRT scripts share:
# GPTQ onto each weight's grid, the converter's scaled weights put back on it, the off-grid
# weights named, and the written files compared with GPTQ's weights.
GPTQ_FILE_SOURCE: Final = script_functions(
    _SMOLVLA_SCRIPT_TAIL,
    (
        "tensor_bytes",
        "in_blocks",
        "gptq_one",
        "rescale_off_grid",
        "off_grid_fully_connected",
        "constant_multiples",
        "multiples_of",
        "absent_explained",
        "grid_check",
        "grid_check_files",
        "rounded_at",
        "_file_readings",
        "channelwise_reading",
    ),
)


def graphs_int4_sources() -> str:
    """What a multi-graph script needs for int4 by GPTQ, ahead of its own body: the dataset
    check, the calibration frames and `sequential_gptq`, the file readers, `graphs_gptq`."""
    return DATASET_CHECK_SOURCE + GPTQ_CALIBRATION_SOURCE + GPTQ_FILE_SOURCE + GRAPHS_GPTQ_SOURCE
