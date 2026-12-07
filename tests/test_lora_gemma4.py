"""Session LoRA on Gemma 4 E2B: slots sized per layer, none for k and v on KV-shared layers.

Gemma 4's text decoder gives its full-attention layers their own head size
(`global_head_dim`, 512 on E2B against 256 on its sliding layers), and its last
`num_kv_shared_layers` layers compute no keys or values: they reuse those of
the last earlier layer of their type, and have no k_proj or v_proj
(transformers 5.16.1 `Gemma4TextAttention`, `is_kv_shared_layer`). The config
below is google/gemma-4-E2B-it's text_config at 3e22461f, cut to the fields read
here. The fixture is the decode signature of that checkpoint exported with
rank-16 slots on 2026-12-07, so the expected slots are what the exporter wrote,
not what this file computes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from litetune.lora import AttentionGeometry, LoraError, peft_keys, slot_shapes

SLIDING, FULL = "sliding_attention", "full_attention"

GEMMA4_E2B_TEXT: dict[str, Any] = {
    "attention_k_eq_v": False,
    "global_head_dim": 512,
    "head_dim": 256,
    "hidden_size": 1536,
    "intermediate_size": 6144,
    "layer_types": ([SLIDING] * 4 + [FULL]) * 7,
    "model_type": "gemma4_text",
    "num_attention_heads": 8,
    "num_global_key_value_heads": None,
    "num_hidden_layers": 35,
    "num_key_value_heads": 1,
    "num_kv_shared_layers": 20,
    "use_double_wide_mlp": True,
}

FIXTURE = Path(__file__).parent / "fixtures" / "gemma4-e2b-lora16-slots.json"


def e2b() -> AttentionGeometry:
    return AttentionGeometry.from_config({"text_config": GEMMA4_E2B_TEXT})


def test_geometry_reads_the_full_layers_their_head_size_and_the_kv_shared_layers():
    geometry = e2b()

    assert geometry.layers == 35
    assert geometry.attention_layers is None
    assert geometry.full_layers == (4, 9, 14, 19, 24, 29, 34)
    assert geometry.global_head_dim == 512
    assert geometry.kv_shared_from == 15


def test_slot_shapes_are_the_ones_the_exporter_wrote():
    expected = {k: tuple(v) for k, v in json.loads(FIXTURE.read_text())["slots"].items()}

    assert slot_shapes(e2b(), 16) == expected


def test_kv_shared_layers_get_q_and_o_slots_only():
    shapes = slot_shapes(e2b(), 16)

    assert "lora_atten_k_a_prime_weight_14" in shapes
    assert "lora_atten_v_b_prime_weight_14" in shapes
    for layer in range(15, 35):
        assert f"lora_atten_q_a_prime_weight_{layer}" in shapes
        assert f"lora_atten_o_b_prime_weight_{layer}" in shapes
        assert f"lora_atten_k_a_prime_weight_{layer}" not in shapes
        assert f"lora_atten_v_a_prime_weight_{layer}" not in shapes
    assert len(shapes) == 2 * (35 * 2 + 15 * 2)


def test_a_full_layer_uses_the_global_head_size():
    shapes = slot_shapes(e2b(), 16)

    assert shapes["lora_atten_q_b_prime_weight_4"] == (16, 8 * 512)
    assert shapes["lora_atten_o_a_prime_weight_4"] == (8 * 512, 16)
    assert shapes["lora_atten_k_b_prime_weight_4"] == (16, 512)
    assert shapes["lora_atten_q_b_prime_weight_3"] == (16, 8 * 256)
    assert shapes["lora_atten_k_b_prime_weight_3"] == (16, 256)


def test_global_key_value_heads_size_k_and_v_on_full_layers():
    text = {**GEMMA4_E2B_TEXT, "num_global_key_value_heads": 2}
    shapes = slot_shapes(AttentionGeometry.from_config({"text_config": text}), 16)

    assert shapes["lora_atten_k_b_prime_weight_4"] == (16, 2 * 512)
    assert shapes["lora_atten_k_b_prime_weight_3"] == (16, 256)


def test_peft_keys_expect_k_and_v_on_the_layers_that_compute_them():
    geometry = e2b()
    keys = [
        f"base_model.model.model.language_model.layers.{i}.self_attn.{p}_proj.lora_{h}.weight"
        for i in range(35)
        for p in "qkvo"
        for h in "AB"
        if p in "qo" or i < 15
    ]

    found = peft_keys(keys, geometry.layers, kv_layers=geometry.kv_layer_indices)

    assert len(found) == 200
    assert ("k", "a", 14) in found
    assert ("k", "a", 15) not in found


def test_peft_keys_refuse_k_on_a_kv_shared_layer():
    geometry = e2b()
    keys = [
        f"base_model.model.model.language_model.layers.{i}.self_attn.{p}_proj.lora_{h}.weight"
        for i in range(35)
        for p in "qkvo"
        for h in "AB"
        if p in "qo" or i < 16
    ]

    with pytest.raises(LoraError, match="share"):
        peft_keys(keys, geometry.layers, kv_layers=geometry.kv_layer_indices)


def test_peft_keys_refuse_a_missing_k_on_a_layer_that_computes_keys():
    geometry = e2b()
    keys = [
        f"base_model.model.model.language_model.layers.{i}.self_attn.{p}_proj.lora_{h}.weight"
        for i in range(35)
        for p in "qkvo"
        for h in "AB"
        if p in "qo" or i < 14
    ]

    with pytest.raises(LoraError, match="missing"):
        peft_keys(keys, geometry.layers, kv_layers=geometry.kv_layer_indices)


def test_the_geometry_round_trips_through_its_dict():
    geometry = e2b()

    assert AttentionGeometry.from_dict(json.loads(json.dumps(geometry.as_dict()))) == geometry


def test_a_geometry_without_gemma4_fields_writes_the_dict_it_always_did():
    plain = AttentionGeometry(layers=2, hidden_size=8, num_heads=2, num_kv_heads=1, head_dim=4)

    assert set(plain.as_dict()) == {
        "layers",
        "hidden_size",
        "num_heads",
        "num_kv_heads",
        "head_dim",
    }


def test_keys_and_values_shared_across_attention_is_refused():
    """`attention_k_eq_v` drops v_proj on full layers; no checkpoint here has been read with it."""
    text = {**GEMMA4_E2B_TEXT, "attention_k_eq_v": True}

    with pytest.raises(LoraError, match="attention_k_eq_v"):
        AttentionGeometry.from_config({"text_config": text})


def test_mlp_slots_on_a_double_wide_mlp_are_refused():
    """E2B's KV-shared layers have a twice-as-wide MLP: one intermediate size does not fit."""
    with pytest.raises(LoraError, match="double"):
        slot_shapes(e2b(), 16, mlp=True)


@pytest.mark.parametrize("value", [0, -1, 36, True, "15"])
def test_a_kv_shared_start_no_config_gives_is_refused(value):
    with pytest.raises(LoraError, match="kv_shared_from"):
        AttentionGeometry(
            layers=35, hidden_size=8, num_heads=2, num_kv_heads=1, head_dim=4, kv_shared_from=value
        )


def test_full_layers_without_a_global_head_size_are_refused():
    with pytest.raises(LoraError, match="global_head_dim"):
        AttentionGeometry(
            layers=5, hidden_size=8, num_heads=2, num_kv_heads=1, head_dim=4, full_layers=(4,)
        )


def test_every_layer_sharing_keys_is_refused_from_config():
    text = {**GEMMA4_E2B_TEXT, "num_kv_shared_layers": 35}

    with pytest.raises(LoraError, match="kv"):
        AttentionGeometry.from_config({"text_config": text})
