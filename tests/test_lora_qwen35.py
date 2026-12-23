"""Session LoRA on Qwen 3.5: slots on the full-attention layers only, q twice as wide.

Qwen 3.5's text decoder interleaves `linear_attention` layers (a gated delta
net, projecting through in_proj_* and out_proj) with `full_attention` layers
that carry `self_attn.{q,k,v,o}_proj`; `layer_types` in its config says which
is which. Its full attention gates its output, so q_proj writes the query and
the gate together: `2 * num_attention_heads * head_dim` wide (transformers
5.16.1's Qwen3_5Attention sizes it so whatever the config says). The config
below is Qwen/Qwen3.5-0.8B's text_config at 2fc06364, cut to the fields read
here.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from litetune.lora import AttentionGeometry, LoraError, peft_keys, slot_shapes, slots_digest

LINEAR, FULL = "linear_attention", "full_attention"

QWEN35_08B_TEXT: dict[str, Any] = {
    "attn_output_gate": True,
    "head_dim": 256,
    "hidden_size": 1024,
    "intermediate_size": 3584,
    "layer_types": ([LINEAR] * 3 + [FULL]) * 6,
    "model_type": "qwen3_5_text",
    "num_attention_heads": 8,
    "num_hidden_layers": 24,
    "num_key_value_heads": 2,
}

TINY = AttentionGeometry(
    layers=4,
    hidden_size=8,
    num_heads=2,
    num_kv_heads=1,
    head_dim=4,
    intermediate_size=16,
    attention_layers=(1, 3),
    query_gate=True,
)


def test_geometry_reads_the_full_attention_layers_and_the_query_gate():
    geometry = AttentionGeometry.from_config({"text_config": QWEN35_08B_TEXT})

    assert geometry.layers == 24
    assert geometry.attention_layers == (3, 7, 11, 15, 19, 23)
    assert geometry.query_gate is True


def test_the_moe_sizes_query_also_carries_its_output_gate():
    """Qwen3.5-35B-A3B's text decoder is `qwen3_5_moe_text`, whose q_proj is as wide again."""
    text = {**QWEN35_08B_TEXT, "model_type": "qwen3_5_moe_text"}

    geometry = AttentionGeometry.from_config({"text_config": text})

    assert geometry.query_gate is True


def test_sliding_and_full_attention_layers_all_carry_attention():
    """Gemma 3 names its layers sliding_attention and full_attention: both have q, k, v, o."""
    config = {
        "hidden_size": 8,
        "num_attention_heads": 2,
        "num_hidden_layers": 3,
        "layer_types": ["sliding_attention", "sliding_attention", FULL],
    }

    geometry = AttentionGeometry.from_config(config)

    assert geometry.attention_layers is None
    assert geometry.query_gate is False


def test_a_layer_type_litetune_does_not_know_is_refused():
    config = {
        "hidden_size": 8,
        "num_attention_heads": 2,
        "num_hidden_layers": 2,
        "layer_types": [FULL, "mamba"],
    }

    with pytest.raises(LoraError, match="mamba"):
        AttentionGeometry.from_config(config)


def test_layer_types_of_another_length_than_the_layers_are_refused():
    config = {**QWEN35_08B_TEXT, "layer_types": [FULL] * 3}

    with pytest.raises(LoraError, match="layer_types"):
        AttentionGeometry.from_config(config)


def test_a_geometry_without_the_new_fields_writes_the_dict_it_always_did():
    """Bases already exported carry this dict, and their digests must not move."""
    plain = AttentionGeometry(layers=2, hidden_size=8, num_heads=2, num_kv_heads=1, head_dim=4)

    assert plain.as_dict() == {
        "layers": 2,
        "hidden_size": 8,
        "num_heads": 2,
        "num_kv_heads": 1,
        "head_dim": 4,
    }


def test_the_geometry_round_trips_through_its_dict():
    """A base section is JSON: the layer list comes back a list."""
    again = AttentionGeometry(**json.loads(json.dumps(TINY.as_dict())))

    assert again == TINY
    assert again.attention_layers == (1, 3)


def test_attention_slots_exist_only_on_the_attention_layers_under_their_own_index():
    shapes = slot_shapes(TINY, rank=2)

    layers = sorted({int(name.rsplit("_", 1)[1]) for name in shapes})
    assert layers == [1, 3]
    assert len(shapes) == 2 * 4 * 2


def test_q_is_twice_as_wide_when_the_attention_gates_its_output():
    shapes = slot_shapes(TINY, rank=2)

    # q writes the query and the gate; o reads the attention's output only.
    assert shapes["lora_atten_q_b_prime_weight_1"] == (2, 2 * 2 * 4)
    assert shapes["lora_atten_o_a_prime_weight_1"] == (2 * 4, 2)
    assert shapes["lora_atten_k_b_prime_weight_3"] == (2, 1 * 4)


def test_mlp_slots_cover_every_layer_when_attention_covers_some():
    shapes = slot_shapes(TINY, rank=2, mlp=True)

    indices = [int(name.rsplit("_", 1)[1]) for name in shapes]
    # gate's slots sit at 1000 + layer (lora.MLP_SLOT_OFFSETS).
    assert sorted({i - 1000 for i in indices if 1000 <= i < 2000}) == [0, 1, 2, 3]
    assert sorted({i for i in indices if i < 1000}) == [1, 3]


def test_the_new_fields_change_the_slots_digest():
    plain = AttentionGeometry(layers=4, hidden_size=8, num_heads=2, num_kv_heads=1, head_dim=4)

    assert slots_digest(slot_shapes(TINY, 2)) != slots_digest(slot_shapes(plain, 2))


def _key(layer: int, proj: str, half: str) -> str:
    kind = "mlp" if proj in ("gate", "up", "down") else "self_attn"
    return f"base_model.model.model.layers.{layer}.{kind}.{proj}_proj.lora_{half}.weight"


def test_peft_keys_expect_attention_on_the_attention_layers_only():
    keys = [_key(i, p, h) for i in (1, 3) for p in "qkvo" for h in "AB"]

    found = peft_keys(keys, 4, attention_layers=(1, 3))

    assert sorted({layer for _, _, layer in found}) == [1, 3]


def test_peft_keys_refuse_attention_on_a_linear_attention_layer():
    keys = [_key(i, p, h) for i in (0, 1, 3) for p in "qkvo" for h in "AB"]

    with pytest.raises(LoraError, match=r"on layers without attention .*\[1, 3\]"):
        peft_keys(keys, 4, attention_layers=(1, 3))


def test_peft_keys_with_the_mlp_expect_it_on_every_layer():
    keys = [_key(i, p, h) for i in (1, 3) for p in "qkvo" for h in "AB"]
    keys += [_key(i, p, h) for i in range(4) for p in ("gate", "up", "down") for h in "AB"]

    found = peft_keys(keys, 4, ("q", "k", "v", "o", "gate", "up", "down"), attention_layers=(1, 3))

    assert len(found) == len(keys)


def test_q_is_gated_on_qwen_3_5_whatever_attn_output_gate_says():
    """transformers sizes Qwen3_5Attention's q_proj twice the heads' width unconditionally;
    a config saved from defaults carries no attn_output_gate at all."""
    text = {k: v for k, v in QWEN35_08B_TEXT.items() if k != "attn_output_gate"}

    assert AttentionGeometry.from_config(text).query_gate is True
    assert AttentionGeometry.from_config({**text, "attn_output_gate": False}).query_gate is True


def test_attn_output_gate_on_another_model_type_widens_nothing():
    config = {"hidden_size": 8, "num_attention_heads": 2, "num_hidden_layers": 2}

    assert AttentionGeometry.from_config({**config, "attn_output_gate": True}).query_gate is False


def test_layer_types_with_no_attention_layer_are_refused():
    config = {**QWEN35_08B_TEXT, "layer_types": [LINEAR] * 24}

    with pytest.raises(LoraError, match="no layer with attention"):
        AttentionGeometry.from_config(config)


@pytest.mark.parametrize(
    ("value", "said"),
    [
        ("13", "not a list"),
        ([], "non-empty, increasing"),
        ([3, 1], "non-empty, increasing"),
        ([1, 1], "non-empty, increasing"),
        ([1, 4], "below 4"),
        # Four entries on four layers, but not the four layers: not every layer.
        ([-1, 0, 1, 2], "from 0"),
        ([1.0, 3], "not a layer index"),
        ([True, 3], "not a layer index"),
    ],
)
def test_attention_layers_no_config_gives_are_refused(value, said):
    with pytest.raises(LoraError, match=said):
        AttentionGeometry(**{**TINY.as_dict(), "attention_layers": value})


def test_attention_layers_naming_every_layer_are_every_layer():
    every = AttentionGeometry(**{**TINY.as_dict(), "attention_layers": [0, 1, 2, 3]})

    assert every.attention_layers is None
    assert every == AttentionGeometry(**{**TINY.as_dict(), "attention_layers": None})


def test_a_query_gate_that_is_not_a_boolean_is_refused():
    with pytest.raises(LoraError, match="query_gate"):
        AttentionGeometry(**{**TINY.as_dict(), "query_gate": "false"})


def test_a_geometry_key_this_litetune_does_not_know_is_refused_by_name():
    with pytest.raises(LoraError, match="future_field"):
        AttentionGeometry.from_dict({**TINY.as_dict(), "future_field": 1})


def test_a_geometry_missing_a_field_is_refused():
    incomplete = {k: v for k, v in TINY.as_dict().items() if k != "head_dim"}

    with pytest.raises(LoraError, match="incomplete"):
        AttentionGeometry.from_dict(incomplete)
