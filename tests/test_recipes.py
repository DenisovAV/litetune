"""Recipes litetune defines itself, shipped as quantizer recipe files.

The file is what the export toolchain loads, so it is tested as the file: read
through the installed package's resources, not the source tree, and held to
the rules Google's quantization guide gives a decoder -- "int4 blockwise-32 +
OCTAV, embeddings int8" -- rather than to whatever the file happens to say.
"""

from __future__ import annotations

import json
import re
from importlib.resources import files
from pathlib import Path

import pytest

from litetune.recipes import (
    ALIASES,
    DEFINED_RECIPES,
    LITETUNE,
    TOOLCHAIN,
    definition_of,
    readback_definition,
    readback_recipe,
    resolve,
    source_of,
    toolchain_argument,
)

OWNED = "dynamic_wi4b32_emb8_afp32"
FP16 = "weight_only_wf16_afp32"
ROOT = Path(__file__).resolve().parents[1]


def _rules(name: str = OWNED) -> list[dict]:
    text = (files("litetune.recipes") / f"{name}.json").read_text(encoding="utf-8")
    rules = json.loads(text)
    assert isinstance(rules, list)
    return rules


def _rule(operation: str) -> dict:
    (rule,) = [r for r in _rules() if r["operation"] == operation]
    return rule


def test_the_recipe_has_one_rule_for_linear_layers_and_one_for_embeddings():
    assert sorted(r["operation"] for r in _rules()) == ["EMBEDDING_LOOKUP", "FULLY_CONNECTED"]
    assert all(r["regex"] == ".*" for r in _rules())


def test_linear_layers_are_4_bit_block_32_with_octav():
    rule = _rule("FULLY_CONNECTED")
    weights = rule["op_config"]["weight_tensor_config"]
    assert rule["algorithm_key"] == "OCTAV"
    assert weights["num_bits"] == 4
    assert weights["granularity"] == "BLOCKWISE_32"
    # LiteRT's dynamic integer kernels require symmetric weights.
    assert weights["symmetric"] is True
    assert rule["op_config"]["compute_precision"] == "INTEGER"
    assert rule["op_config"]["explicit_dequantize"] is False


def test_embeddings_stay_8_bit_channelwise():
    rule = _rule("EMBEDDING_LOOKUP")
    weights = rule["op_config"]["weight_tensor_config"]
    assert weights["num_bits"] == 8
    assert weights["granularity"] == "CHANNELWISE"
    assert weights["symmetric"] is True
    assert rule["op_config"]["compute_precision"] == "INTEGER"


def test_every_defined_recipe_hands_the_toolchain_its_own_packaged_file():
    assert OWNED in DEFINED_RECIPES
    for name, recipe in DEFINED_RECIPES.items():
        assert recipe.name == name
        assert recipe.describes
        packaged = files("litetune.recipes") / f"{name}.json"
        assert toolchain_argument(name) == str(recipe.path) == str(packaged)
        assert source_of(name) == LITETUNE
        assert definition_of(name) == json.loads(packaged.read_text(encoding="utf-8"))


def test_a_toolchain_preset_passes_through_with_no_definition():
    preset = "dynamic_wi8_afp32"
    assert source_of(preset) == TOOLCHAIN
    assert toolchain_argument(preset) == preset
    assert definition_of(preset) is None


# ---------------------------------------------------------------------------
# fp16: weights cast to 16-bit float
# ---------------------------------------------------------------------------

# The file measured 2026-12-08 (lora_project/measurements/2026-12-08-onnx-accel/litertlm/),
# rule for rule: the quantizer's `float_casting` on both weight-carrying operations.
_FLOAT_CASTING = {
    "algorithm_key": "float_casting",
    "op_config": {
        "weight_tensor_config": {"num_bits": 16, "dtype": "FLOAT"},
        "compute_precision": "FLOAT",
        "explicit_dequantize": False,
        "skip_checks": False,
        "min_weight_elements": 0,
    },
}


def test_fp16_is_the_measured_float_casting_file_rule_for_rule():
    assert _rules(FP16) == [
        {"regex": ".*", "operation": "FULLY_CONNECTED", **_FLOAT_CASTING},
        {"regex": ".*", "operation": "EMBEDDING_LOOKUP", **_FLOAT_CASTING},
    ]
    assert definition_of(FP16) == _rules(FP16)


def test_both_defined_recipes_are_in_the_package_the_wheel_ships():
    """hatch ships `src/litetune` whole (`[tool.hatch.build.targets.wheel]`) less what
    .gitignore excludes, so a recipe file is in the wheel when it lies in that tree and no
    ignore pattern takes it. Checked statically: building a wheel needs hatchling."""
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'^packages = \["src/litetune"\]$', pyproject, re.M)
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").split()
    for name, recipe in DEFINED_RECIPES.items():
        assert recipe.path.parent == Path(str(files("litetune.recipes")))
        assert recipe.path.is_file(), name
        assert not any(recipe.path.match(pattern) for pattern in ignored), name


# ---------------------------------------------------------------------------
# Precision names
# ---------------------------------------------------------------------------


def test_the_precision_names_stand_for_these_recipes():
    assert ALIASES == {
        "fp32": "none",
        "fp16": FP16,
        "int8": "dynamic_wi8_afp32",
        # Every fully connected weight int4, the table and the head int8 per channel.
        "int4": "dynamic_wi4b32_emb8_afp32",
        # The same layout, its scales and norms tuned on a GPU (`int4_tune`); told apart by name.
        "int4-tuned": "dynamic_wi4b32_emb8_afp32",
    }


@pytest.mark.parametrize(
    ("alias", "argument", "source"),
    [
        ("fp32", "none", TOOLCHAIN),
        ("int8", "dynamic_wi8_afp32", TOOLCHAIN),
        ("fp16", str(DEFINED_RECIPES[FP16].path), LITETUNE),
        ("int4", str(DEFINED_RECIPES["dynamic_wi4b32_emb8_afp32"].path), LITETUNE),
    ],
)
def test_a_precision_name_hands_the_toolchain_its_recipe(alias, argument, source):
    assert toolchain_argument(alias) == argument
    assert source_of(alias) == source
    assert definition_of(alias) == definition_of(resolve(alias))


@pytest.mark.parametrize("name", ["none", "dynamic_wi8_afp32", OWNED, "experimental_wi2", "FP16"])
def test_any_other_name_resolves_to_itself(name):
    assert resolve(name) == name


# ---------------------------------------------------------------------------
# One table for the lookup and the projection
# ---------------------------------------------------------------------------


def test_a_shared_table_reads_the_lookup_back_as_the_projection_is_read():
    rules = readback_definition("dynamic_wi4b32_afp32", shared_table=True)
    assert rules is not None
    assert [r["operation"] for r in rules] == ["*", "FULLY_CONNECTED", "EMBEDDING_LOOKUP"]
    by_op = {r["operation"]: r for r in rules}
    # The lookup's rule is the projection's, op for op: the quantizer stores one tensor only
    # when both read it with the same parameters.
    assert {**by_op["EMBEDDING_LOOKUP"], "operation": "FULLY_CONNECTED"} == by_op["FULLY_CONNECTED"]
    assert by_op["FULLY_CONNECTED"]["algorithm_key"] == "dequantized_weight_recovery"
    assert by_op["EMBEDDING_LOOKUP"]["algorithm_key"] == "dequantized_weight_recovery"
    for op in ("FULLY_CONNECTED", "EMBEDDING_LOOKUP"):
        assert by_op[op]["op_config"]["weight_tensor_config"] == {
            "num_bits": 4,
            "symmetric": True,
            "granularity": "BLOCKWISE_32",
            "dtype": "INT",
        }
    # Everything else as the toolchain preset has it.
    assert (
        by_op["*"] == {r["operation"]: r for r in readback_definition("dynamic_wi4b32_afp32")}["*"]
    )


def test_the_lookup_is_read_back_only_where_the_table_is_shared():
    plain = readback_definition("dynamic_wi4b32_afp32")
    assert plain is not None
    assert "EMBEDDING_LOOKUP" not in {r["operation"] for r in plain}
    # An int8 lookup keeps its rules with or without a shared table: it cannot read int4.
    assert readback_recipe(OWNED, shared_table=True) == readback_recipe(OWNED)
    assert readback_recipe("dynamic_wi8_afp32", shared_table=True) is None


def test_the_int4_layout_keeps_the_head_at_int8_and_its_rule_reaches_it():
    from litetune.recipes import head_int8, readback_definition

    assert head_int8("int4") and head_int8("int4-tuned")
    assert not head_int8("dynamic_wi4b32_afp32")
    rules = readback_definition("int4")
    fc = [r for r in rules if r["operation"] == "FULLY_CONNECTED"]
    # The quantizer applies the last rule that matches an op's output name: the head's comes
    # after the readback of every other fully connected weight, and matches the names the
    # exporter gives the projection's output.
    head = fc[-1]
    assert head["algorithm_key"] == "min_max_uniform_quantize"
    assert head["op_config"]["weight_tensor_config"] == {
        "num_bits": 8,
        "symmetric": True,
        "granularity": "CHANNELWISE",
        "dtype": "INT",
    }
    import re

    assert re.fullmatch(head["regex"], "decode_logits_output")
    assert re.fullmatch(head["regex"], "a/torch.nn.modules.linear.Linear_lm_head;")
    assert not re.fullmatch(head["regex"], "a/torch.nn.modules.linear.Linear_in_proj;1")
    assert fc[0]["algorithm_key"] == "dequantized_weight_recovery"
