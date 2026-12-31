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

`int4` differs: it is made total, and it keeps some layers at int8. litetune's
dynamic_wi4b32_emb8_afp32, the LLM's int4 up to 0.11.2 (fully connected weights int4 in blocks of
32, embeddings int8), stops on SmolVLA: "Quantized dimension
720 in tensor shape (720, 720) is not divisible by block size 32" (lerobot/smolvla_base,
2026-12-10). litert-quantizer 0.12.0 offers no block below 32, XNNPACK takes blocks that are
multiples of 32, and 720 is a multiple of none of 32, 64, 128 or 256. So on the VLA path `int4` is
`VLA_INT4`, dynamic_wi4b32_fb8_emb8_afp32: the LLM rules, then int8 channelwise for every fully
connected op whose weight's input dimension is not a multiple of 32 -- a list the script reads
off the float graph's shapes, not off names, and records. On lerobot/smolvla_base that is 66
weights, all 720 wide on the input side (the action expert's projections and MLP, and
action_out_proj and action_time_mlp_out), each used by the ten Euler steps: 660 ops. Then int8
channelwise for the layers `PROTECTED_INT8` names, 131 weights on lerobot/smolvla_libero, found in
the float graph by value (`protected_fully_connected`): LiteRT op scopes do not carry every
layer's module path.

Where the export environment sees a GPU, `int4` keeps none of the `PROTECTED_INT8` layers at int8:
they are int4 like the rest and the scales, biases and norms are tuned to the float policy's
actions (`vla_int4_tune`, `int4_tuned`). The int8 layers are what is made without one.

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

import hashlib
import json
import logging
import math
import os
import shutil
import subprocess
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
# GPTQ step 4798 s on a Mac mini's CPU (MEASUREMENTS.md, "int4 with int8 layers").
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
# - int4: the LLM's int4 rules, plus int8 channelwise for the fully connected weights a block of
#   32 does not divide (the quantizer refuses them), and int4 channelwise for those whose input
#   dimension is one block (LiteRT 2.3.0's Metal delegate refuses a blockwise weight of a single
#   block with constant_tensor_sharing: "Linear layout can not have more than one non-linear
#   dimension", 2026-12-12; channelwise int4 is the same granularity there and compiles);
# - int8: the quantizer's dynamic_wi8_afp32, plus float16 for the weights of the fully
#   connected ops that take a 3-D input and give a 2-D output (LiteRT's Metal GPU delegate cannot
#   build those as dynamic int8: "Unable to parse bc coord for BATCH axis", 2026-12-10);
# - fp16: litetune's weight_only_wf16_afp32 without its EMBEDDING_LOOKUP rule (the Metal GPU
#   delegate refuses a float16 embedding table: "EMBEDDING_LOOKUP: Empty quantization params").
VLA_INT4: Final = "dynamic_wi4b32_fb8_emb8_afp32"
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
_INT8_CHANNELWISE: Final[Mapping[str, Any]] = {
    "weight_tensor_config": {
        "num_bits": 8,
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
UNALIGNED_INT8_RULE: Final[Mapping[str, Any]] = {
    "regex": "<generated: the FULLY_CONNECTED ops whose weight's input dimension is not a "
    f"multiple of {INT4_BLOCK}>",
    "operation": "FULLY_CONNECTED",
    "algorithm_key": "min_max_uniform_quantize",
    "op_config": dict(_INT8_CHANNELWISE),
}
SINGLE_BLOCK_INT4_RULE: Final[Mapping[str, Any]] = {
    "regex": "<generated: the FULLY_CONNECTED ops whose weight's input dimension is one block, "
    f"{INT4_BLOCK}>",
    "operation": "FULLY_CONNECTED",
    "algorithm_key": "min_max_uniform_quantize",
    "op_config": {
        **_INT8_CHANNELWISE,
        "weight_tensor_config": {
            "num_bits": 4,
            "symmetric": True,
            "granularity": "CHANNELWISE",
            "dtype": "INT",
        },
    },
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
# SmolVLA's linear layers int4 keeps at int8, in LiteRT (`PROTECTED_INT8_RULE`, channelwise) and in
# ONNX (8-bit MatMulNBits), as regular expressions over the policy's module names: the vision
# encoder, the first eight text layers and three projections of the action path. With every other
# layer at int4 by GPTQ, lerobot/smolvla_libero completed 0.8450 (LiteRT) and 0.8400 (ONNX) of 400
# LIBERO episodes against 0.8350 for float32 (MEASUREMENTS.md, "int4 with int8 layers").
PROTECTED_INT8: Final[tuple[str, ...]] = (
    r"\.vision_model\.",
    r"\.text_model\.layers\.[0-7]\.",
    r"^state_proj$",
    r"^action_in_proj$",
    r"^action_time_mlp_in$",
)
PROTECTED_INT8_RULE: Final[Mapping[str, Any]] = {
    "regex": "<generated: the FULLY_CONNECTED ops of the layers PROTECTED_INT8 names>",
    "operation": "FULLY_CONNECTED",
    "algorithm_key": "min_max_uniform_quantize",
    "op_config": dict(_INT8_CHANNELWISE),
}
# A recipe whose last rules the script generates, in order: which weights each selects, and the
# rule. The selections of one recipe are disjoint (an unaligned weight is never one block).
GENERATED: Final[Mapping[str, tuple[tuple[str, Mapping[str, Any]], ...]]] = {
    VLA_INT4: (("unaligned", UNALIGNED_INT8_RULE), ("single_block", SINGLE_BLOCK_INT4_RULE)),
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


def resolve(recipe: str) -> str:
    """The recipe a name stands for on the VLA path: `recipes.resolve`, but the precision names
    stand for the VLA recipes (`ALIASES`)."""
    return ALIASES.get(recipe, recipe)


def source_of(recipe: str) -> str:
    resolved = resolve(recipe)
    return recipes.LITETUNE if resolved in VLA_RECIPES else recipes.source_of(resolved)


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
        base = (
            recipes.without_head_rule(recipes.readback_definition(LLM_INT4))
            if readback
            else recipes.definition_of(LLM_INT4)
        )
        return [
            *(base or []),
            dict(UNALIGNED_INT8_RULE),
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
    protected: Any = None,
) -> list[dict[str, Any]] | None:
    """The rules a recipe was quantized with: `definition_of`, with each generated regex the
    script reported in place of its placeholder, a generated rule no weight needed left out (the
    script did not append it), the placeholder kept where the script reported nothing, and any
    protected-int8 and off-grid rules appended in the order the script applied them."""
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
    prot_regex = protected.get("regex") if isinstance(protected, dict) else None
    if prot_regex:
        out.append({**PROTECTED_INT8_RULE, "regex": prot_regex})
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

    def local(self) -> list[Path | str]:
        """The local paths the report must not name: the split file and its dataset root."""
        found: list[Path | str] = [self.path] if self.path is not None else []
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
    the script's account, or rounded to nearest for want of a split."""
    said = got.get("int4_weights")
    if isinstance(said, dict) and said.get("method") in (
        int4_gptq.GPTQ,
        int4_gptq.ROUND_TO_NEAREST,
    ):
        record = dict(said)
    elif calibration is None or calibration.split is None:
        reason = calibration.detail if calibration is not None else "no calibration was attempted"
        record = {"method": int4_gptq.ROUND_TO_NEAREST, "reason": reason}
    else:
        record = {
            "method": int4_gptq.ROUND_TO_NEAREST,
            "reason": "the export script gave no account of the int4 weights, so they are taken "
            "as rounded to nearest",
        }
    record["calibration"] = calibration.as_dict() if calibration is not None else None
    return record


def protected_missing(layers: Sequence[Any]) -> str:
    """What a report says of the layers int4 keeps at int8 that were not found in the graph."""
    shown = ", ".join(map(str, layers[:3])) + (", ..." if len(layers) > 3 else "")
    return (
        f"{len(layers)} layer(s) int4 keeps at int8 were not found in the exported graph and may "
        f"be int4 in this file: {shown}"
    )


def int4_verdict(recipe: str, record: Mapping[str, Any]) -> Check:
    """GPTQ's weights must be the file's, one to one (`int4_gptq.judge` on the script's
    comparison); a file that does not hold them fails. Rounded to nearest passes, saying why."""
    name = INT4_CHECK.format(recipe=recipe)
    if record.get("method") != int4_gptq.GPTQ:
        reason = record.get("reason")
        return replace(
            Check.passed(name, f"int4 weights rounded to nearest, GPTQ skipped: {reason}"),
            caveat=int4_gptq.rounded_caveat(reason if isinstance(reason, str) else None),
        )
    held = record.get("bundle_check")
    if not isinstance(held, dict):
        return Check.unchecked(name, "the script did not compare the file with GPTQ's weights")
    verdict = int4_gptq.judge(held)
    if not verdict.passed:
        return Check.failed(name, f"{MODEL_FILE} does not hold GPTQ's weights: {verdict.detail}")
    rounded = record.get("layers_rounded") or []
    said = record.get("off_grid")
    off: Mapping[str, Any] = said if isinstance(said, dict) else {}
    return Check.passed(
        name,
        f"int4 weights by GPTQ on {record.get('frames')} frames of "
        f"{record.get('episodes')} training episodes of {record.get('tasks')} task(s); "
        f"{verdict.detail}"
        + (f"; {len(rounded)} rounded to nearest, never reached" if rounded else "")
        + (
            f"; {len(held['absent_scaled'])} a constant multiple of in the graph, rounded by the "
            "int4 rule"
            if held.get("absent_scaled")
            else ""
        )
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
        + (
            f"; {off['weights']} weight(s) of the exported graph not on the grid, rounded by "
            "the int4 rule"
            if off.get("weights")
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
# block wide or not, and flattening or not (`weight_audit`). Read from the rules, and checked
# against the files lerobot/smolvla_libero converted to on 2026-12-10 and 2026-12-12 (298
# weights each).
def expected_weight(
    resolved: str,
    op: str,
    unaligned: bool,
    single_block: bool,
    flattening: bool,
    protected: bool = False,
) -> tuple[str, bool, bool] | None:
    """The weight a VLA recipe must have written, or None for a recipe this table does not hold."""
    if resolved == recipes.NO_QUANTIZATION:
        return ("FLOAT32", False, False)
    if resolved == VLA_FP16:
        return ("FLOAT16", False, False) if op == "FULLY_CONNECTED" else ("FLOAT32", False, False)
    if resolved == VLA_INT8:
        if op == "FULLY_CONNECTED" and flattening:
            return ("FLOAT16", False, False)
        return ("INT8", True, False)
    if resolved == VLA_INT4:
        if op != "FULLY_CONNECTED" or unaligned or protected:
            return ("INT8", True, False)
        if single_block:
            return ("INT4", True, False)
        return ("INT4", True, True)
    return None


def weight_problems(resolved: str, weights: Any, require_marked: bool = False) -> list[str] | None:
    """Each kind of weight whose dtype is not what the recipe selects, with its count; [] when
    every weight is; None when the audit has no weights a VLA recipe can be checked against.
    Rows have 8 fields (shape-selected only) or 9 fields (with a boolean `protected` mark before
    the count); `require_marked` insists on 9-field rows."""
    if not isinstance(weights, list) or not weights:
        return None
    problems = []
    for row in weights:
        if isinstance(row, list) and len(row) == 8 and not require_marked:
            op, dtype, quantized, blockwise, unaligned, single_block, flattening, count = row
            protected = False
        elif isinstance(row, list) and len(row) == 9:
            (
                op,
                dtype,
                quantized,
                blockwise,
                unaligned,
                single_block,
                flattening,
                protected,
                count,
            ) = row
        else:
            return None
        wanted = expected_weight(
            resolved,
            op,
            bool(unaligned),
            bool(single_block),
            bool(flattening),
            bool(protected),
        )
        if wanted is None:
            return None
        if (dtype, bool(quantized), bool(blockwise)) != wanted:
            flags = (
                ("unaligned", unaligned),
                ("single block", single_block),
                ("flattening", flattening),
                ("protected", protected),
            )
            what = ", ".join([w for w, on in flags if on])
            problems.append(
                f"{count} {op} weight(s){f' ({what})' if what else ''} are {dtype}"
                f"{' quantized' if quantized else ''}{' blockwise' if blockwise else ''}, "
                f"not {wanted[0]}{' quantized' if wanted[1] else ''}"
                f"{' blockwise' if wanted[2] else ''}"
            )
    return problems


def audit_verdict(recipe: str, audit: Any, protected: bool = False) -> Check:
    """The written file's constant tensors against the recipe it resolves to (`EXPECTED_WEIGHTS`).

    A quantizing recipe must have written constants of its type (quantized, for an integer type);
    no quantization must have written no quantized and no 16-bit float constant; a recipe not
    in the table must have written at least one narrow (`NARROW_DTYPES`) or quantized constant.
    `protected`: require the 9-field `weight_audit` rows that mark protected int8 weights."""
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
        problems = weight_problems(resolved, audit.get("weights"), require_marked=protected)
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
    def readback_file(self) -> Path:
        return self.root / "readback_rules.json"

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
    readback = recipes.readback_recipe(LLM_INT4)
    if readback is not None:
        # The LLM's readback rules without its output-projection rule, as `definition_of` names
        # them: a policy's rules stay what they were, and the report says what the file was given.
        readback = staging.readback_file
        readback.parent.mkdir(parents=True, exist_ok=True)
        readback.write_text(
            json.dumps(recipes.without_head_rule(recipes.readback_definition(LLM_INT4)), indent=2),
            encoding="utf-8",
        )
    return {
        "policy": str(source.policy_dir.absolute()),
        "float": str(staging.float_file),
        "gptq_float": str(staging.gptq_float_file),
        "calibration": cal,
        "protected_layers": list(PROTECTED_INT8),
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
                # The layers PROTECTED_INT8 names, kept at int8 channelwise under VLA_INT4.
                "protected": (
                    {
                        "layers": list(PROTECTED_INT8),
                        "rule": dict(PROTECTED_INT8_RULE),
                    }
                    if resolve(recipe) == VLA_INT4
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
        prot = got.get("protected")
        has_protected = isinstance(prot, dict) and bool(prot.get("ops"))
        for check in (
            parity_verdict(recipe, export.parity, result.interface),
            audit_verdict(recipe, export.dtype_audit, protected=has_protected),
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
            "unaligned": "int8 channelwise",
            "single_block": "int4 channelwise",
            "flattening": "float16",
        }.get(str(one.get("select")), "by the generated rule")
        how += (
            f", with {one['weights']} fully connected weight(s) {chosen} "
            f"({len(one.get('ops') or [])} ops) as {written}"
        )
    protected = got.get("protected")
    if isinstance(protected, dict) and _count(protected.get("weights")) and protected["weights"]:
        how += (
            f", with {protected['weights']} protected fully connected weight(s) "
            f"({len(protected.get('ops') or [])} ops) as int8 channelwise"
        )
    built = Check.passed(name, how)
    missing = protected.get("missing_layers") if isinstance(protected, dict) else None
    if missing:
        caveat = protected_missing(missing)
        built = replace(built, caveat=caveat)
        export.limitations.append(caveat)
    _add(export.checks, events, built)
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
            protected=got.get("protected"),
        ),
        "generated_rule": got.get("generated"),
        "protected_int8": got.get("protected"),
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
        # The longest first: a folder inside the home folder goes whole, not as its tail.
        for needle in sorted(needles, key=len, reverse=True):
            text = needle.decode("utf-8", "replace")
            if text:
                value = value.replace(text, "<local path>")
        return value
    if isinstance(value, dict):
        return {k: _no_local(v, needles) for k, v in value.items()}
    if isinstance(value, list):
        return [_no_local(v, needles) for v in value]
    return value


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
    "recipe_problem",
    "run_vla_litert_export",
    "summarise",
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
    """Every weight a FULLY_CONNECTED, EMBEDDING_LOOKUP or GATHER op reads (a GATHER's table is
    its first input, the others' weight their second), as the file holds it, counted
    by kind: [op, dtype, quantized, blockwise, unaligned, single_block, flattening, count]. A weight
    read through a DEQUANTIZE is that DEQUANTIZE's constant input. `unaligned` is a 2-D weight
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
               schema.BuiltinOperator.GATHER: ("GATHER", 0)}
    found = {}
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
                kind, slot = read_by.get(codes[op.OpcodeIndex()], (None, None))
                if kind is None or op.InputsLength() < 2 or op.Inputs(slot) < 0:
                    continue
                index = dequantized.get(op.Inputs(slot), op.Inputs(slot))
                weight = sub.Tensors(index)
                if weight.Buffer() <= 0:
                    continue
                q = weight.Quantization()
                quantized = q is not None and (q.ScaleLength() > 0 or q.DetailsType() != 0)
                blockwise = bool(quantized and q.DetailsType()
                                 == schema.QuantizationDetails.BlockwiseQuantization)
                shape = dims(weight)
                flattening = (kind == "FULLY_CONNECTED"
                              and len(dims(sub.Tensors(op.Inputs(0)))) == 3
                              and len(dims(sub.Tensors(op.Outputs(0)))) == 2)
                entry = found.setdefault((g, index), [
                    kind, names.get(weight.Type(), f"TYPE_{weight.Type()}"), quantized, blockwise,
                    len(shape) == 2 and shape[1] % block != 0,
                    len(shape) == 2 and shape[1] == block, False,
                    *(() if marked is None else (False,))])
                entry[6] = entry[6] or flattening
                if marked is not None:
                    entry[7] = entry[7] or sub.Tensors(op.Outputs(0)).Name().decode() in marked
    counts = collections.Counter(tuple(v) for v in found.values())
    return [[*k, n] for k, n in sorted(counts.items(), key=str)]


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


def calibration_batches(torch, policy, cal):
    """The policy's own preprocessor on `cal["frames"]` frames of the split's training episodes:
    drawn with the seed, evenly over the tasks those episodes perform (`episodes_by_task`,
    `frames_by_task`). Returns (episodes, tasks covered, rows, the batches)."""
    import random
    from torch.utils.data import default_collate

    rng = random.Random(cal["seed"])
    dataset_of, pre, task_of, pool = calibration_dataset(torch, policy, cal)
    episodes = episodes_by_task(rng, pool, task_of, cal["min_episodes"], cal["frames"])
    dataset = dataset_of(episodes)
    row_tasks = [task_of[int(e)] for e in dataset.hf_dataset["episode_index"]]
    rows = frames_by_task(rng, row_tasks, cal["frames"])
    return (episodes, len({task_of[e] for e in episodes}), rows,
            (pre(default_collate([dataset[r]])) for r in rows))


def protected_layers(torch, model, patterns):
    """The linear layers of `model` whose names `patterns` (`PROTECTED_INT8`) match, each pattern
    at least one."""
    import re

    linear = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]
    found = {p: [n for n in linear if re.search(p, n)] for p in patterns}
    empty = [p for p, names in found.items() if not names]
    if empty:
        raise ValueError(f"int4 keeps {empty} at int8, and they name no linear layer of the policy")
    return sorted({n for names in found.values() for n in names})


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
                    progress=None, batch_size=1):
    """Sequential group-by-group GPTQ over `targets`: each shared-input group (`core.in_groups`)
    is measured on the current policy and quantized in place via `quantise_group(names, h)` before
    the next group is measured, so downstream layers see upstream quantization error.

    Verified accelerations (each checked on frame 0 and falling back to full-model sequential
    passes if verification fails):
    - Stage A: any `torch.nn.ModuleList` whose children's `forward()` are called directly in order
      with contiguous targets (SmolVLA's vision encoder) captures layer-0 inputs once and replays
      layer-by-layer, advancing quantized `hidden`.
    - Stage B: once all targets inside `policy.model.embed_prefix` are quantized, `embed_prefix`
      outputs are memoized per frame (cloned on read).
    - Stage C: once all targets inside call #0 of `policy.model.vlm_with_expert.forward` are
      quantized, call #0's output (including its KV cache) is deep-cloned and memoized per frame
      after a two-call frame-0 check catches in-place cache mutation.
    - Single-call groups (`call_counts == 1`) stop the forward immediately after reading their
      input; multi-call groups (e.g. Euler denoising steps) run the full frame.

    Restores modified target weights and temporary wrappers on any exception.
    Returns `(frames, counts, mode_description)`."""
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
        if hasattr(m, "weight") and m.weight is not None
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

        # 2. Match qualifying ModuleLists to contiguous spans of `groups`.
        ml_by_start = {}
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

        def measure_full(names, stop_early):
            leader = names[0]
            total = None
            rows = 0

            def hook(mod, inputs):
                nonlocal total, rows
                x = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).to(torch.float32)
                part = (x.T @ x).to(torch.float64)
                total = part if total is None else total + part
                rows += int(x.shape[0])
                if stop_early:
                    raise _Stop()

            h = targets[leader].register_forward_pre_hook(hook)
            try:
                with torch.no_grad():
                    for f in range(frames):
                        try:
                            call_policy(f)
                        except _Stop:
                            pass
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
            next_idx = g_indices[-1] + 1
            stop_target = groups[next_idx][0] if next_idx < len(groups) else None

            def stop_hook(mod, inputs):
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
            if stop_target is not None:
                v_hooks.append(targets[stop_target].register_forward_pre_hook(stop_hook))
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

            # Capture layer-0 inputs across all frames, stopping at first target after ml.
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
            if stop_target is not None:
                c_hooks.append(targets[stop_target].register_forward_pre_hook(stop_hook))
            try:
                with torch.no_grad():
                    for f in range(frames):
                        try:
                            call_policy(f)
                        except _Stop:
                            pass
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
            h_mat = measure_full(group, stop_early=call_counts.get(group[0], 0) == 1)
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


def extract_weights(torch, model, names):
    """Float32 copies of the named linear layers' weights from `model`, in torch's (N, K) layout."""
    wanted = set(names)
    if not wanted:
        return {}
    return {
        n: m.weight.detach().to(torch.float32).numpy().copy()
        for n, m in model.named_modules()
        if n in wanted and isinstance(m, torch.nn.Linear)
    }


def gptq_targets(torch, model, block, exclude=()):
    """The linear layers whose weights the int4 rules write in blocks: an input width `block`
    divides and that is wider than one block, excluding layers protected at int8
    (`PROTECTED_INT8`)."""
    skip = set(exclude)
    return {n: m for n, m in model.named_modules()
            if isinstance(m, torch.nn.Linear) and n not in skip
            and m.in_features % block == 0 and m.in_features > block}


def put_on_grid(torch, np, core, targets, hessians):
    """GPTQ of each target onto the int4 block-32 grid, written into the module as float
    weights exactly on it (`core.make_recoverable`, the quantizer's readback reads them back);
    a target no frame reached is rounded to nearest on the same grid. Returns ({name: values},
    report)."""
    grid = {}
    report = {"layers_gptq": 0, "layers_rounded": [], "repaired_blocks": 0,
              "weighted_error": {"gptq": 0.0, "round_to_nearest": 0.0}}
    for name, module in targets.items():
        w = module.weight.detach().to(torch.float32).numpy().copy()
        h = hessians.get(name)
        if h is None or not np.any(np.diag(h)):
            q, s = core.rtn(w)
            report["layers_rounded"].append(name)
        else:
            q, s = core.gptq(w, h)
            rq, rs = core.rtn(w, clip=False)
            report["layers_gptq"] += 1
            report["weighted_error"]["gptq"] += core.weighted_error(w, core.dequantize(q, s), h)
            report["weighted_error"]["round_to_nearest"] += core.weighted_error(
                w, core.dequantize(rq, rs), h)
        q, changed = core.make_recoverable(q, s, w)
        report["repaired_blocks"] += changed
        values = core.dequantize(q, s)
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
    {"method": "gptq", "grid", ...} or {"method": "round_to_nearest", "reason"}: a step that
    fails leaves int4 rounded to nearest, saying why. Runs after the float file and the parity
    references, so the other recipes never see these weights."""
    from pathlib import Path

    started = time.time()
    cal = spec["calibration"]
    protected_names = protected_layers(torch, policy.model, spec["protected_layers"])
    try:
        core = gptq_core()
        targets = gptq_targets(torch, policy.model, cal["block"], protected_names)
        if not targets:
            return {"method": "round_to_nearest",
                    "reason": f"no linear layer wider than one block of {cal['block']}"}
        episodes, tasks, rows, batches = calibration_batches(torch, policy, cal)
        if len(rows) < cal["min_frames"]:
            return {"method": "round_to_nearest",
                    "reason": f"{len(rows)} frames in the {len(episodes)} training episodes drawn, "
                              f"fewer than {cal['min_frames']}"}
        # Before the Hessians: GPTQ measures each layer's input as the folded layer reads it.
        norms = folded_norms(torch, np, policy, whole, trace)
        protected_weights = extract_weights(torch, policy.model, protected_names)
        grid = {}
        report = {"layers_gptq": 0, "layers_rounded": [], "repaired_blocks": 0,
                  "weighted_error": {"gptq": 0.0, "round_to_nearest": 0.0}}

        def quantise_group(names, h):
            hinv = None if h is None or not np.any(np.diag(h)) else core.inverse_factor(h)
            for name in names:
                module = targets[name]
                w = module.weight.detach().to(torch.float32).numpy().copy()
                if hinv is None:
                    q, s = core.rtn(w)
                    report["layers_rounded"].append(name)
                else:
                    q, s = core.gptq(w, h, hinv=hinv)
                    rq, rs = core.rtn(w, clip=False)
                    report["layers_gptq"] += 1
                    report["weighted_error"]["gptq"] += core.weighted_error(
                        w, core.dequantize(q, s), h)
                    report["weighted_error"]["round_to_nearest"] += core.weighted_error(
                        w, core.dequantize(rq, rs), h)
                q, changed = core.make_recoverable(q, s, w)
                report["repaired_blocks"] += changed
                values = core.dequantize(q, s)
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
    except Exception as exc:  # noqa: BLE001 -- any failure means: round to nearest, said
        return {"method": "round_to_nearest",
                "reason": f"the GPTQ step failed: {type(exc).__name__}: {exc}"[:900]}
    return {"method": "gptq", "grid": grid, "protected_weights": protected_weights,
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
    """The tuned policy (`tuned_int4`) exported as the file the readback rules quantize, with no
    layer kept at int8 but the ones blocks cannot hold. The account is `int4_by_gptq`'s, with
    "tuning"; the policy is given back as it was."""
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
    grid = {n: core.dequantize(o["q"], o["s"]) for n, o in layers.items() if "q" in o}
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
    return {"method": "gptq", "grid": grid, "protected_weights": {},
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
    converter folded an attention or connector scale into them) written back as GPTQ's integers
    with each block's scale times that constant, as a file stores it. Their values are added to
    `grid`. Returns what it changed."""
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
                if c > 0 and np.abs(values[0] - c * v[0]).max() <= 1e-3 * np.abs(values[0]).max():
                    if float(np.linalg.norm(values - c * v)) <= 1e-3 * norm:
                        found = (name, v, c)
                        break
            if found is None or np.array_equal(found[1], values):
                continue
            name, v, c = found
            q, s = core.readback(v)
            if not np.array_equal(core.dequantize(q, s), v):
                raise ValueError(f"{name}: GPTQ's own weight does not read back")
            s = core.stored_scale(s * np.float32(c))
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


# A weight of fewer rows is not matched column by column: one row is a multiple of any other.
MIN_ROWS_BY_COLUMN = 16


def protected_fully_connected(np, path, weights):
    """The FULLY_CONNECTED ops of the float file whose 2-D float32 weight equals one of `weights`
    (the protected torch linear layers), or within relative residual 1e-3 is a positive multiple of
    one, or one with each input column scaled (the converter folds a constant scale, and a
    LayerNorm's per-column scale, into the weight after it). `missing_layers` are those not found.
    Matched by weight value because LiteRT op scopes do not carry module paths for every layer."""
    import hashlib
    import re
    from ai_edge_litert import schema_py_generated as schema

    def digest(array):
        return hashlib.sha256(np.ascontiguousarray(array, np.float32).tobytes()).digest()

    by_digest = {}
    by_shape = {}
    for layer, arr in sorted(weights.items()):
        a = np.ascontiguousarray(arr, dtype=np.float32)
        by_digest.setdefault(digest(a), layer)
        by_shape.setdefault(tuple(a.shape), []).append((layer, a))

    with open(path, "rb") as f:
        raw = f.read()
    model = schema.Model.GetRootAs(raw, 0)
    codes = [max(model.OperatorCodes(i).BuiltinCode(),
                 model.OperatorCodes(i).DeprecatedBuiltinCode())
             for i in range(model.OperatorCodesLength())]
    fc_weights = {}
    for g in range(model.SubgraphsLength()):
        sub = model.Subgraphs(g)
        for o in range(sub.OperatorsLength()):
            op = sub.Operators(o)
            if codes[op.OpcodeIndex()] != schema.BuiltinOperator.FULLY_CONNECTED:
                continue
            if op.InputsLength() < 2 or op.Inputs(1) < 0:
                continue
            tensor = sub.Tensors(op.Inputs(1))
            shape = [int(x) for x in tensor.ShapeAsNumpy()] if tensor.ShapeLength() else []
            if (tensor.Buffer() <= 0 or tensor.Type() != schema.TensorType.FLOAT32
                    or len(shape) != 2):
                continue
            entry = fc_weights.setdefault((g, op.Inputs(1)), {
                "tensor": tensor.Name().decode("utf-8", "replace"), "shape": shape, "ops": [],
                "values": np.frombuffer(np.asarray(tensor_bytes(np, model, raw, tensor)).tobytes(),
                                        dtype=np.float32).reshape(shape)})
            entry["ops"].append(sub.Tensors(op.Outputs(0)).Name().decode())
    hits = []
    for entry in fc_weights.values():
        values = entry["values"]
        exact = by_digest.get(digest(values))
        if exact is not None:
            match = {"layer": exact, "scale": 1.0, "residual": 0.0}
        else:
            match = None
            norm = float(np.linalg.norm(values)) or 1.0
            candidates = by_shape.get(tuple(values.shape), ())
            for layer, ref in candidates:
                gg = float(np.vdot(ref, ref))
                scale = float(np.vdot(values, ref)) / gg if gg else 0.0
                if scale <= 0.0:
                    continue
                residual = float(np.linalg.norm(values - scale * ref)) / norm
                if residual <= 1e-3 and (match is None or residual < match["residual"]):
                    match = {"layer": layer, "scale": scale, "residual": residual}
            if match is None and values.shape[0] >= MIN_ROWS_BY_COLUMN:
                for layer, ref in candidates:
                    gg = np.einsum("ij,ij->j", ref, ref)
                    by_column = np.einsum("ij,ij->j", values, ref) / np.where(gg > 0, gg, 1.0)
                    residual = float(np.linalg.norm(values - ref * by_column)) / norm
                    if residual <= 1e-3 and (match is None or residual < match["residual"]):
                        match = {"layer": layer, "scale": "by input column", "residual": residual}
        if match is not None:
            hits.append({"tensor": entry["tensor"], "shape": entry["shape"],
                         "ops": entry["ops"], **match})
    ops = sorted({s for e in hits for s in e["ops"]})
    matched = sorted({e["layer"] for e in hits})
    missing = sorted(set(weights) - set(matched))
    shapes = collections.Counter("x".join(map(str, e["shape"])) for e in hits)
    regex = ("^(?:" + "|".join(re.escape(n) for n in ops) + ");$") if ops else None
    return {"select": "protected", "layers": sorted(weights), "matched_layers": matched,
            "missing_layers": missing, "ops": ops, "weights": len(hits),
            "weight_shapes": dict(sorted(shapes.items())), "regex": regex,
            "tensors": [{k: v for k, v in e.items() if k != "ops"} | {"ops": len(e["ops"])}
                        for e in hits]}


def off_grid_fully_connected(np, core, path, grid, block, exclude_ops=()):
    """The fully connected weights of the GPTQ float file the readback rule would reach (2-D
    float32, an input width `block` divides, wider than one block) whose values are not on the
    int4 grid: a constant the converter built from a layer's weight rather than the weight as
    GPTQ wrote it. The quantizer's readback refuses such a weight, so the int4 rule rounds it
    (`entry["gptq"]["off_grid_rule"]`), and each is named with the GPTQ weight of its shape it is
    closest to as a multiple (scale, relative residual). Weights whose ops are in `exclude_ops`
    (protected int8 weights) are left to their own rule. Same shape as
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

    excluded = set(exclude_ops)
    weights, present = {}, set()
    for g in range(model.SubgraphsLength()):
        sub = model.Subgraphs(g)
        for o in range(sub.OperatorsLength()):
            op = sub.Operators(o)
            if codes[op.OpcodeIndex()] != schema.BuiltinOperator.FULLY_CONNECTED:
                continue
            if op.InputsLength() < 2 or op.Inputs(1) < 0:
                continue
            tensor = sub.Tensors(op.Inputs(1))
            shape = [int(x) for x in tensor.ShapeAsNumpy()] if tensor.ShapeLength() else []
            if (tensor.Buffer() <= 0 or tensor.Type() != schema.TensorType.FLOAT32
                    or len(shape) != 2):
                continue
            if (g, op.Inputs(1)) not in weights and (shape[1] % block or shape[1] <= block):
                # Not this rule's to read; only whether it is a GPTQ weight as written.
                present.add(digest(np.frombuffer(
                    np.asarray(tensor_bytes(np, model, raw, tensor)).tobytes(), np.float32)))
                continue
            entry = weights.setdefault((g, op.Inputs(1)), {
                "tensor": tensor.Name().decode("utf-8", "replace"), "shape": shape, "ops": [],
                "values": np.frombuffer(np.asarray(tensor_bytes(np, model, raw, tensor)).tobytes(),
                                        dtype=np.float32).reshape(shape)})
            entry["ops"].append(sub.Tensors(op.Outputs(0)).Name().decode())
    present.update(digest(e["values"]) for e in weights.values())
    on_grid = {digest(v) for v in grid.values()}
    off = []
    for entry in weights.values():
        if excluded and any(op_name in excluded for op_name in entry["ops"]):
            continue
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
    ops = sorted({s for e in off for s in e["ops"]})
    shapes = collections.Counter("x".join(map(str, e["shape"])) for e in off)
    regex = ("^(?:" + "|".join(re.escape(n) for n in ops) + ");$") if ops else None
    return {"select": "off_grid", "block": block, "ops": ops, "weights": len(off),
            "weight_shapes": dict(sorted(shapes.items())), "regex": regex,
            "tensors": [{k: v for k, v in e.items() if k != "ops"} | {"ops": len(e["ops"])}
                        for e in off],
            "in_graph": sorted(n for n, v in grid.items() if digest(v) in present)}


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
    in_graph = set(off_grid.get("in_graph", []))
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


def grid_check(np, core, path, grid, block, rounded_ops=()):
    """Whether the file's int4 block-`block` fully connected weights are GPTQ's, value for value
    (`core.match_exact`). Weights another rule wrote (int8, or int4 channelwise) are counted, not
    compared, and so are those of `rounded_ops`, the off-grid ones the int4 rule rounded
    (`off_grid_fully_connected`); an int4 weight in blocks of another size, or with scales that
    are not float16 one per row and block, is listed under `not_int4_block32`; an op reading a
    weight's integers with other scales than the first, to other values, under
    `readings_differ` (`int4_gptq.judge` fails on each)."""
    from ai_edge_litert import schema_py_generated as schema

    with open(path, "rb") as f:
        raw = f.read()
    model = schema.Model.GetRootAs(raw, 0)
    codes = [max(model.OperatorCodes(i).BuiltinCode(),
                 model.OperatorCodes(i).DeprecatedBuiltinCode())
             for i in range(model.OperatorCodesLength())]
    shipped, other, seen, readings = [], [], set(), set()
    first_reading, differ = {}, []
    by_other_rules = collections.Counter()
    rounded_ops = set(rounded_ops)
    rounded = 0
    for g in range(model.SubgraphsLength()):
        sub = model.Subgraphs(g)
        dequantized = {}
        for o in range(sub.OperatorsLength()):
            op = sub.Operators(o)
            if codes[op.OpcodeIndex()] == schema.BuiltinOperator.DEQUANTIZE:
                dequantized[op.Outputs(0)] = op.Inputs(0)
        for o in range(sub.OperatorsLength()):
            op = sub.Operators(o)
            if codes[op.OpcodeIndex()] != schema.BuiltinOperator.FULLY_CONNECTED:
                continue
            if op.InputsLength() < 2 or op.Inputs(1) < 0:
                continue
            index = dequantized.get(op.Inputs(1), op.Inputs(1))
            tensor = sub.Tensors(index)
            if tensor.Buffer() <= 0:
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
            by_rule = sub.Tensors(op.Outputs(0)).Name().decode() in rounded_ops
            if by_rule and details is None:
                bad = {"tensor": name, "rounded_by_rule": True, "block": None,
                       "type": int(tensor.Type())}
                if bad not in other:
                    other.append(bad)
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
    report = core.match_exact(shipped, grid)
    report["not_int4_block32"] = other
    report["by_other_rules"] = dict(by_other_rules)
    report["rounded_off_grid"] = rounded
    report["readings_differ"] = differ
    report.pop("pairs", None)
    return report


def build_recipe(spec, entry, src, rules, out, appended=None, protected=None):
    """`rules` with the generated ones read off `src` (excluding `protected` ops, then appending
    the protected-int8 rule and `appended`, (selection, rule), last), quantized into `out`;
    returns (seconds, generated)."""
    recipe = phase("recipe", lambda: quantizer_recipe(rules))
    excluded = set(protected["ops"]) if protected and protected.get("ops") else set()
    generated = None
    if entry.get("generated"):
        generated = []
        for extra in entry["generated"]:
            if excluded:
                one = phase("recipe", lambda: generated_fully_connected(
                    src, extra["select"], extra["block"], exclude=excluded))
            else:
                one = phase("recipe", lambda: generated_fully_connected(
                    src, extra["select"], extra["block"]))
            recipe = phase("recipe", lambda: with_generated(recipe, one, extra["rule"]))
            generated.append(one)
    if protected is not None and entry.get("protected"):
        recipe = phase("recipe", lambda: with_generated(
            recipe, protected, entry["protected"]["rule"]))
    if appended is not None:
        selection, rule = appended
        recipe = phase("recipe", lambda: with_generated(recipe, selection, rule))
    began = time.time()
    phase("quantize", lambda: quantize(src, out, recipe))
    return time.time() - began, generated


def recipe_answer(spec, entry, np, probes, refs, action_dim, gptq=None, protected_weights=None):
    import shutil
    from pathlib import Path

    started = time.time()
    out = Path(entry["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    quantize_seconds = None
    generated = None
    protected = None
    int4 = None

    def select_protected(src, weights):
        if not (entry.get("protected") and weights):
            return None
        return phase("recipe", lambda: protected_fully_connected(np, src, weights))

    if entry["quantizer"] is None:
        phase("quantize", lambda: shutil.copyfile(spec["float"], out))
    elif entry.get("gptq") and gptq is not None and gptq["method"] == "gptq":
        int4 = {k: v for k, v in gptq.items() if k not in ("grid", "protected_weights")}
        core = gptq_core()
        pweights = (gptq["protected_weights"] if gptq.get("protected_weights") is not None
                    else protected_weights)
        protected = select_protected(spec["gptq_float"], pweights)
        # litetune's own reading of the GPTQ file: a failure here stops the recipe, it is not
        # the quantizer refusing GPTQ's weights.
        if protected and protected["ops"]:
            off = phase("recipe", lambda: off_grid_fully_connected(
                np, core, spec["gptq_float"], gptq["grid"], entry["weight_block"],
                exclude_ops=protected["ops"]))
        else:
            off = phase("recipe", lambda: off_grid_fully_connected(
                np, core, spec["gptq_float"], gptq["grid"], entry["weight_block"]))
        int4["off_grid"] = off
        try:
            quantize_seconds, generated = build_recipe(
                spec, entry, spec["gptq_float"], entry["gptq"]["readback"], out,
                (off, entry["gptq"]["off_grid_rule"]), protected=protected)
        except Stopped as exc:
            if exc.phase != "quantize":
                # litetune's own reading of the file (the generated rules): not the quantizer
                # refusing GPTQ's weights, so it stops the recipe.
                raise
            # The quantizer refused the readback: int4 as it was before, said plainly.
            int4 = {"method": "round_to_nearest", "gptq_attempt": int4,
                    "reason": f"the quantizer did not take GPTQ's weights ({exc.phase}): "
                              f"{str(exc)[:600]}"}
            protected = select_protected(spec["float"], protected_weights)
            quantize_seconds, generated = build_recipe(
                spec, entry, spec["float"], entry["quantizer"], out, protected=protected)
        else:
            held = phase("audit", lambda: grid_check(
                np, core, out, gptq["grid"], entry["weight_block"], off["ops"]))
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
        protected = select_protected(spec["float"], protected_weights)
        quantize_seconds, generated = build_recipe(
            spec, entry, spec["float"], entry["quantizer"], out, protected=protected)
        if entry.get("gptq") and gptq is not None:
            int4 = {k: v for k, v in gptq.items() if k not in ("grid", "protected_weights")}
    block = phase("parity", lambda: parity(np, out, probes, refs, spec["seed"], action_dim,
                                           spec["threads"]))
    answer = {"ok": True, "parity": block,
              "dtype_audit": phase("audit", lambda: {
                  **audit(out),
                  "weights": (
                      weight_audit(out, entry["weight_block"], set(protected["ops"]))
                      if protected and protected["ops"]
                      else weight_audit(out, entry["weight_block"])
                  )}),
              "seconds": time.time() - started, "quantize_seconds": quantize_seconds,
              "generated": generated}
    if protected is not None:
        answer["protected"] = protected
    if int4 is not None:
        answer["int4_weights"] = int4
    return answer


def other_weights(rows):
    """The kinds of weight (`weight_audit`'s rows) that are not what the tuned int4 file holds: a
    fully connected one int4, in blocks unless it is one block wide, and int8 where blocks do not
    fit; every other one int8. The host's `expected_weight` refuses a file for the same."""
    wrong = []
    for op, dtype, quantized, blockwise, unaligned, single, *_, count in rows:
        if op != "FULLY_CONNECTED" or unaligned:
            wanted = ("INT8", True, False)
        else:
            wanted = ("INT4", True, not single)
        if (dtype, quantized, blockwise) != wanted:
            wrong.append(f"{count} {op} {dtype}")
    return wrong


def tuned_answer(spec, entry, np, probes, refs, action_dim, gptq, protected_weights):
    """`recipe_answer` for the tuned file, and what is wrong with it by the script's own reading,
    or None: what the host would refuse it for, where the int4/int8 mix can still be made."""
    try:
        made = recipe_answer(spec, entry, np, probes, refs, action_dim, gptq,
                             protected_weights=protected_weights)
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
    protected_weights = {}
    if any(e.get("protected") for e in spec["recipes"]):
        protected_weights = phase("recipe", lambda: extract_weights(
            torch, policy.model, protected_layers(torch, policy.model, spec["protected_layers"])))
    gptq = None

    def mix(tuning):
        made = int4_by_gptq(spec, torch, np, litert_torch, policy, whole, trace)
        return {**made, "tuning": tuning}

    if spec.get("calibration") and any(e.get("gptq") for e in spec["recipes"]):
        if tuned is not None:
            try:
                gptq = int4_tuned(spec, torch, np, litert_torch, policy, whole, trace, tuned,
                                  tuning)
            except Exception as exc:  # noqa: BLE001 -- the mix is made instead, saying why
                tuning = not_kept(tuning, "the tuned policy was not exported: "
                                          f"{type(exc).__name__}: {exc}")
        if gptq is None:
            gptq = mix(tuning)
    for entry in spec["recipes"]:
        try:
            if entry.get("gptq") and (gptq.get("tuning") or {}).get("tuned"):
                made, problem = tuned_answer(spec, entry, np, probes, refs, action_dim, gptq,
                                             protected_weights)
                if problem is None:
                    answer["recipes"][entry["name"]] = made
                    continue
                gptq = mix(not_kept(gptq["tuning"], f"the tuned file was not kept: {problem}"))
            answer["recipes"][entry["name"]] = recipe_answer(
                spec, entry, np, probes, refs, action_dim, gptq,
                protected_weights=protected_weights)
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
