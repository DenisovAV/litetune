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


def test_a_config_saved_by_transformers_names_the_full_layers_in_per_layer_config():
    """transformers 5.16.1 turns `global_head_dim` into `per_layer_config` and saves only that,
    keyed by the layer index as a zero-padded string (a tuned checkpoint's config.json)."""
    text = {k: v for k, v in GEMMA4_E2B_TEXT.items() if k != "global_head_dim"}
    text["per_layer_config"] = {f"{i:02d}": {"head_dim": 512} for i in (4, 9, 14, 19, 24, 29, 34)}

    assert AttentionGeometry.from_config({"text_config": text}) == e2b()


def test_without_either_key_the_full_layers_take_transformers_default():
    """`Gemma4TextConfig.__post_init__` pops `global_head_dim` with a default of 512."""
    text = {k: v for k, v in GEMMA4_E2B_TEXT.items() if k != "global_head_dim"}

    assert AttentionGeometry.from_config({"text_config": text}).global_head_dim == 512


def test_global_key_value_heads_are_ignored_as_transformers_ignores_them():
    """transformers applies num_global_key_value_heads only with attention_k_eq_v, refused here."""
    text = {**GEMMA4_E2B_TEXT, "num_global_key_value_heads": 2}

    assert AttentionGeometry.from_config({"text_config": text}) == e2b()


def test_a_per_layer_override_other_than_the_head_size_is_refused():
    text = {k: v for k, v in GEMMA4_E2B_TEXT.items() if k != "global_head_dim"}
    text["per_layer_config"] = {"04": {"head_dim": 512, "num_key_value_heads": 2}}

    with pytest.raises(LoraError, match="per_layer_config"):
        AttentionGeometry.from_config({"text_config": text})


def test_a_gemma_3_config_gets_no_full_layer_head_size():
    """The 512 default is Gemma 4's: a Gemma 3 config names full layers and no global head."""
    text = {
        "model_type": "gemma3_text",
        "hidden_size": 8,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "num_hidden_layers": 2,
        "layer_types": [SLIDING, FULL],
    }

    assert AttentionGeometry.from_config(text).full_layers is None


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

    with pytest.raises(LoraError, match="share") as raised:
        peft_keys(keys, geometry.layers, kv_layers=geometry.kv_layer_indices)
    assert "without attention" not in str(raised.value)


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


def test_a_double_wide_mlp_without_kv_shared_layers_is_not_double_wide():
    """transformers widens the MLP of the KV-shared layers only."""
    text = {**GEMMA4_E2B_TEXT, "num_kv_shared_layers": 0}

    assert AttentionGeometry.from_config({"text_config": text}).double_wide_mlp is False


def test_mlp_slots_on_a_double_wide_mlp_are_refused():
    """E2B's KV-shared layers have a twice-as-wide MLP: one intermediate size does not fit."""
    with pytest.raises(LoraError, match="double"):
        slot_shapes(e2b(), 16, mlp=True)


@pytest.mark.parametrize("value", [0, -1, 35, 36, True, "15"])
def test_a_kv_shared_start_no_config_gives_is_refused(value):
    with pytest.raises(LoraError, match="kv_shared_from"):
        AttentionGeometry(
            layers=35, hidden_size=8, num_heads=2, num_kv_heads=1, head_dim=4, kv_shared_from=value
        )


def test_a_global_kv_head_count_is_no_longer_a_field():
    with pytest.raises(LoraError, match="global_kv_heads"):
        AttentionGeometry.from_dict({**e2b().as_dict(), "global_kv_heads": 2})


def test_full_layers_without_a_global_head_size_are_refused():
    with pytest.raises(LoraError, match="global_head_dim"):
        AttentionGeometry(
            layers=5, hidden_size=8, num_heads=2, num_kv_heads=1, head_dim=4, full_layers=(4,)
        )


def test_every_layer_sharing_keys_is_refused_from_config():
    text = {**GEMMA4_E2B_TEXT, "num_kv_shared_layers": 35}

    with pytest.raises(LoraError, match="no layer would compute"):
        AttentionGeometry.from_config({"text_config": text})


def test_transformers_makes_the_last_layer_full_attention_whatever_layer_types_says():
    text = {**GEMMA4_E2B_TEXT, "layer_types": ([SLIDING] * 4 + [FULL]) * 6 + [SLIDING] * 5}

    assert e2b().full_layers is not None
    assert AttentionGeometry.from_config({"text_config": text}).full_layers == (
        4,
        9,
        14,
        19,
        24,
        29,
        34,
    )


def test_a_gemma4_config_without_layer_types_is_refused():
    text = {k: v for k, v in GEMMA4_E2B_TEXT.items() if k != "layer_types"}

    with pytest.raises(LoraError, match="layer_types"):
        AttentionGeometry.from_config({"text_config": text})


def test_a_double_wide_flag_that_is_not_a_boolean_is_refused():
    with pytest.raises(LoraError, match="double_wide_mlp"):
        AttentionGeometry.from_dict({**e2b().as_dict(), "double_wide_mlp": "yes"})


def test_a_global_head_size_without_full_layers_is_refused():
    with pytest.raises(LoraError, match="without full_layers"):
        AttentionGeometry(
            layers=5, hidden_size=8, num_heads=2, num_kv_heads=1, head_dim=4, global_head_dim=8
        )


def test_k_outside_the_targets_on_a_shared_layer_is_reported_once():
    geometry = e2b()
    keys = [
        f"base_model.model.model.language_model.layers.{i}.self_attn.{p}_proj.lora_{h}.weight"
        for i in range(35)
        for p in "qko"
        for h in "AB"
        if p != "k" or i == 20
    ]

    with pytest.raises(LoraError) as raised:
        peft_keys(keys, geometry.layers, ("q", "o"), kv_layers=geometry.kv_layer_indices)

    assert "outside" in str(raised.value)
    assert "share" not in str(raised.value)


@pytest.mark.parametrize("value", [0, -1, True, "512"])
def test_a_global_head_size_no_config_gives_is_refused(value):
    with pytest.raises(LoraError, match="global_head_dim"):
        AttentionGeometry(
            layers=5,
            hidden_size=8,
            num_heads=2,
            num_kv_heads=1,
            head_dim=4,
            full_layers=(4,),
            global_head_dim=value,
        )


def test_the_rule_says_the_gemma4_e2b_base_takes_pictures_and_no_mlp_slots():
    from litetune import models

    e2b_rules = models.identify("google/gemma-4-E2B-it")
    e4b_rules = models.identify("google/gemma-4-E4B-it")
    assert e2b_rules is not None and e4b_rules is not None

    assert e2b_rules.as_dict()["lora_base_vision"] is True
    assert e2b_rules.as_dict()["lora_mlp_refused"]
    assert e4b_rules.as_dict()["lora_base_vision"] is False
    assert e4b_rules.as_dict()["lora_mlp_refused"] == ""


# tune scopes a LoRA run on a multimodal checkpoint to the text tower with this regex
# (tune.py, `target_modules = r"(?:.*\.)?%s\..*\.(%s)"`), and peft writes it as is.
SCOPED = r"(?:.*\.)?language_model\..*\.(q_proj|k_proj|v_proj|o_proj)"


def adapter_config(targets: Any) -> dict[str, Any]:
    return {"peft_type": "LORA", "r": 16, "lora_alpha": 32, "target_modules": targets}


def test_an_adapter_scoped_to_the_text_tower_converts():
    from litetune.lora import check_adapter_config

    adapter = check_adapter_config(adapter_config(SCOPED), 16)

    assert adapter.rank == 16
    assert adapter.targets == ("q", "k", "v", "o")


@pytest.mark.parametrize(
    "targets",
    [
        r"(?:.*\.)?language_model\..*\.(q_proj|k_proj|v_proj)",
        r"(?:.*\.)?language_model\..*\.(q_proj|k_proj|v_proj|o_proj|gate_proj)",
        r".*\.(q_proj|k_proj|v_proj|o_proj)",
        r"(?:.*\.)?language_model\..*\.(q_proj|k_proj|v_proj|o_proj).*",
        "q_proj",
    ],
)
def test_a_regex_of_another_shape_or_set_is_refused(targets):
    from litetune.lora import check_adapter_config

    with pytest.raises(LoraError, match="target_modules"):
        check_adapter_config(adapter_config(targets), 16)
