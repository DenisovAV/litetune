"""Quantization recipes litetune defines itself.

Every other recipe name is the export toolchain's own preset, and litetune hands
it to `litert-torch export_hf --quantization_recipe` as given. A recipe defined
here is a quantizer recipe file shipped next to this module. Its name is what a
caller passes to `--recipe` and what the output directory, the check and the
report carry; its file is what the toolchain receives -- the pinned exporter
reads a `--quantization_recipe` ending in `.json` as a recipe file
(`export_lib.quantize_model`, litert-torch 0.11.1).

Four short names stand for a precision rather than a recipe: `fp32`, `fp16`,
`int8` and `int4` (`ALIASES`). Each is resolved here to the recipe it names, and
everything after that -- the argument the toolchain receives, the rules recorded,
where a recipe's rules came from -- follows the resolved name, while the output
directory and the report keep the name as given beside it.

This is the one place that knows which names are litetune's: `export` asks it
what to pass the toolchain and what to record, and `cli` what to offer.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any

# What a report's `recipe_source` says about where the rules of a recipe came from.
LITETUNE = "litetune"
TOOLCHAIN = "toolchain"

_HERE = Path(str(files(__name__)))


class RecipeDefinitionError(ValueError):
    """A recipe litetune defines could not be read from the installed package."""


@dataclass(frozen=True)
class DefinedRecipe:
    """A recipe file litetune ships, and the one line `--help` says about it."""

    name: str
    describes: str
    path: Path


# `weight_only_wf16_afp32`: fully connected and embedding weights cast to 16-bit
# float (the quantizer's `float_casting`), computed in float. Measured 2026-12-08
# on a gemma-3-270m-it tuned on banking77, 600 held-out rows, litetune 0.11.0, a
# Mac M5 Pro: 0.0017 ±0.0033 cost on the CPU and on the GPU (agreement 0.998), a
# bundle of 879,416,800 bytes against 1,750,881,556 for `none`. On the GPU
# litetune stamps prefer_activation_type=fp32 (`export.GPU_ACTIVATION`), so the
# 16-bit weights compute with fp32 activations.
#
# `dynamic_wi4b32_emb8_afp32`: fully connected weights int4 in blocks of 32
# with OCTAV, embedding lookup int8 channelwise, float activations -- the
# layout Google's quantization guide gives a decoder ("int4 blockwise-32 +
# OCTAV, embeddings int8. Never channelwise for a decoder"). On the banking77
# checkpoints both channelwise 4-bit presets failed their gates, and the
# block-wise preset, which keeps embeddings at 4 bits, cost gemma-3-270m
# +0.3483 ±0.0503.
DEFINED_RECIPES: dict[str, DefinedRecipe] = {
    recipe.name: recipe
    for recipe in (
        DefinedRecipe(
            name="weight_only_wf16_afp32",
            describes="16-bit float weights, float activations",
            path=_HERE / "weight_only_wf16_afp32.json",
        ),
        DefinedRecipe(
            name="dynamic_wi4b32_emb8_afp32",
            describes="int4 weights in blocks of 32 with int8 embeddings",
            path=_HERE / "dynamic_wi4b32_emb8_afp32.json",
        ),
    )
}


# The toolchain's name for no quantization: litert-torch 0.11.1 reads it as no recipe
# (`export_hf/core/quantization.py`).
NO_QUANTIZATION = "none"

# Precision names `--recipe` takes, and the recipe each one stands for. `fp32`
# and `fp16` were measured 2026-12-08 on a gemma-3-270m-it tuned on banking77,
# 600 held-out rows, litetune 0.11.0, a Mac M5 Pro: `none` cost 0.0000 ±0.0000
# on the CPU and the GPU (agreement 1.000); `weight_only_wf16_afp32` above.
# `int4` is block-32 int4 everywhere, the embedding table too (the toolchain preset; under
# `convert litertlm` its fully connected weights by GPTQ, `int4_gptq`): measured 2026-12-13
# against `dynamic_wi4b32_emb8_afp32`, the int4 before it, on five tuned models and two tasks,
# 600 held-out rows each, no paired difference resolved on the CPU, files 11 to 24% smaller
# (MEASUREMENTS.md, "int4 embeddings").
#
# `int4-tuned` is the same layout as `int4`, its weights GPTQ's integers at scales tuned on a GPU
# toward the float model's answers (`int4_tune`). It stands for the same toolchain
# recipe, so it is told apart by its name (`tuned`), not by what it resolves to.
ALIASES: dict[str, str] = {
    "fp32": NO_QUANTIZATION,
    "fp16": "weight_only_wf16_afp32",
    "int8": "dynamic_wi8_afp32",
    "int4": "dynamic_wi4b32_afp32",
    "int4-tuned": "dynamic_wi4b32_afp32",
}

# The names whose int4 weights are tuned after GPTQ (`int4_tune`).
TUNED_RECIPES: tuple[str, ...] = ("int4-tuned",)


def tuned(recipe: str) -> bool:
    """Whether `recipe` names int4 tuned after GPTQ."""
    return recipe.strip() in TUNED_RECIPES


def tuned_int4_problem(
    *, policy: bool = False, lora_base: bool = False, npu: bool = False, embedding: bool = False
) -> str | None:
    """Why `--recipe int4-tuned` is refused for this `convert litertlm`, or None: it is the
    language model path's (`int4_tune`), for a checkpoint of one task."""
    if policy:
        return (
            "--recipe int4-tuned is for language models; a VLA policy's int4 is tuned already "
            "where the export environment sees a GPU: --recipe int4"
        )
    if lora_base:
        return (
            "--recipe int4-tuned tunes a checkpoint to its own float answers on its task's rows; "
            "a LoRA base is shared by adapters of other tasks, and is not tuned"
        )
    if npu:
        return "--recipe int4-tuned is block-32 int4, which --npu does not build"
    if embedding:
        return "--recipe int4-tuned is for language models, not an embedding checkpoint"
    return None


def resolve(recipe: str) -> str:
    """The recipe a name stands for: an alias's recipe, any other name as given."""
    return ALIASES.get(recipe, recipe)


# The block-32 int4 recipes `convert litertlm` runs GPTQ for (`int4_gptq`), and the rules
# the toolchain then receives in their place: fully connected weights read back from a
# checkpoint whose weights already sit on the int4 grid (litert-quantizer's
# `dequantized_weight_recovery`), everything else as the recipe asked. Not recipes a caller
# can name: on a checkpoint off the grid the readback refuses every weight.
#
# `readback_dynamic_wi4b32_emb8_afp32.json`: the fully connected rule replaced, embedding
# lookup int8 channelwise as in `dynamic_wi4b32_emb8_afp32`.
# `readback_dynamic_wi4b32_afp32.json`: the toolchain preset's own rule (every supported op
# min-max int4 block 32, litert-quantizer `recipe.py`), then the fully
# connected rule, which wins for those ops (`recipe_manager.py:166-183`).
READBACK_RECIPES: dict[str, Path] = {
    "dynamic_wi4b32_emb8_afp32": _HERE / "readback_dynamic_wi4b32_emb8_afp32.json",
    "dynamic_wi4b32_afp32": _HERE / "readback_dynamic_wi4b32_afp32.json",
}

# The same, for a checkpoint whose tied embedding table GPTQ put on the grid (the embedding
# exported inside the language model, `int4_gptq.Int4Weights.shared_table`): the lookup is read
# back by the rule the projection is, so the quantizer gives both one int4 tensor. A lookup
# rounded to nearest instead would get its own scales, and the table would be stored twice.
# Only where the recipe has the lookup at int4 too: `dynamic_wi4b32_emb8_afp32` keeps its int8
# lookup, which cannot share the projection's int4 table, and keeps its rules above.
SHARED_READBACK_RECIPES: dict[str, Path] = {
    "dynamic_wi4b32_afp32": _HERE / "readback_shared_dynamic_wi4b32_afp32.json",
}


def readback_recipe(recipe: str, *, shared_table: bool = False) -> Path | None:
    """The readback rules file for a block-32 int4 recipe (or its alias); None for any other."""
    resolved = resolve(recipe)
    if shared_table and resolved in SHARED_READBACK_RECIPES:
        return SHARED_READBACK_RECIPES[resolved]
    return READBACK_RECIPES.get(resolved)


def readback_definition(recipe: str, *, shared_table: bool = False) -> list[dict[str, Any]] | None:
    """The rules `readback_recipe` names, read from the installed package; None for no file."""
    path = readback_recipe(recipe, shared_table=shared_table)
    if path is None:
        return None
    try:
        rules = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RecipeDefinitionError(
            f"the readback rules for {recipe} at {path} could not be read: {exc}"
        ) from None
    if not (isinstance(rules, list) and rules and all(isinstance(r, dict) for r in rules)):
        raise RecipeDefinitionError(f"the readback rules for {recipe} at {path} are not a list")
    return rules


def source_of(recipe: str) -> str:
    """`litetune` for a recipe defined here, `toolchain` for a name passed through as given."""
    return LITETUNE if resolve(recipe) in DEFINED_RECIPES else TOOLCHAIN


def toolchain_argument(recipe: str) -> str:
    """What `--quantization_recipe` receives: the packaged file, or the resolved name."""
    resolved = resolve(recipe)
    defined = DEFINED_RECIPES.get(resolved)
    return str(defined.path) if defined is not None else resolved


def definition_of(recipe: str) -> list[dict[str, Any]] | None:
    """The rules a defined recipe hands the toolchain; None for a toolchain name.

    Raises `RecipeDefinitionError` when the file of a defined recipe is missing,
    unreadable, or not a list of quantization rules.
    """
    defined = DEFINED_RECIPES.get(resolve(recipe))
    if defined is None:
        return None
    path = defined.path
    try:
        rules = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise RecipeDefinitionError(
            f"the definition of {recipe} is missing from this installation: {path}"
        ) from None
    except (OSError, ValueError) as exc:
        raise RecipeDefinitionError(
            f"the definition of {recipe} at {path} could not be read: {exc}"
        ) from None
    if not (
        isinstance(rules, list)
        and rules
        and all(isinstance(rule, dict) and "operation" in rule for rule in rules)
    ):
        raise RecipeDefinitionError(
            f"the definition of {recipe} at {path} is not a list of quantization rules"
        )
    return rules
