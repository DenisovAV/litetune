"""Session-level LoRA: the slot contract, PEFT checks, identity, and the adapter file.

The adapter script runs for real, with the host interpreter, numpy and
flatbuffers (the export env's pins are in pyproject's dev extra), on
safetensors files written here byte by byte. The geometries are tiny -- two
layers, hidden 8 -- so each file is a few 64 KiB blocks.

The numeric check in the end-to-end tests is the one that matters most. The
runtime copies an adapter tensor into its slot after checking nothing but its
byte size, so an `a_prime` written as `A` instead of `A.T`, or padded along the
wrong axis, loads and runs; only `x @ a_prime @ b_prime` against PEFT's own
`scale * B(A(x))` tells it apart.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from litetune import lora
from litetune.lora import (
    ADAPTER_FORMAT,
    ADAPTER_METADATA_MAX,
    ALIGNMENT,
    BASE_FORMAT,
    AttentionGeometry,
    LoraError,
    PeftAdapter,
    adapter_metadata,
    base_payload,
    check_adapter_config,
    check_adapter_file,
    compare_slots,
    lineage_id,
    match,
    peft_keys,
    read_adapter,
    slot_shapes,
    slots_digest,
)
from litetune.lora_adapter import adapter_spec, write_adapter
from litetune.storage import hash_file

# One KV group (Gemma 3 270M's shape, shrunk) and grouped-query attention, where
# k and v are narrower than q -- the case litert-torch's own sizing gets wrong.
MHA1 = AttentionGeometry(layers=2, hidden_size=8, num_heads=2, num_kv_heads=1, head_dim=4)
GQA = AttentionGeometry(layers=2, hidden_size=8, num_heads=4, num_kv_heads=2, head_dim=4)
# Qwen 3.5's shape, shrunk: attention on some layers only, q wide enough for its gate.
GATED = AttentionGeometry(
    layers=3,
    hidden_size=8,
    num_heads=2,
    num_kv_heads=1,
    head_dim=4,
    attention_layers=(1, 2),
    query_gate=True,
)

PLAIN_CONFIG: dict[str, Any] = {
    "peft_type": "LORA",
    "r": 2,
    "lora_alpha": 6,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "bias": "none",
    "use_dora": False,
    "use_rslora": False,
    "rank_pattern": {},
    "alpha_pattern": {},
    "modules_to_save": None,
    "layers_to_transform": None,
    "layers_pattern": None,
    "base_model_name_or_path": "google/gemma-3-270m",
}


def peft_key(layer: int, projection: str, half: str) -> str:
    return f"base_model.model.model.layers.{layer}.self_attn.{projection}_proj.lora_{half}.weight"


def all_peft_keys(layers: int) -> list[str]:
    return [peft_key(i, p, h) for i in range(layers) for p in "qkvo" for h in "AB"]


def make_base(
    geometry: AttentionGeometry = MHA1,
    rank: int = 4,
    *,
    revision: str | None = "abc123",
    weights_digest: str = "sha256:" + "1" * 64,
    exporter: dict[str, str] | None = None,
) -> dict[str, Any]:
    return base_payload(
        base_model="google/gemma-3-270m",
        revision=revision,
        family="gemma3",
        recipe="gemma3_270m",
        rank=rank,
        geometry=geometry,
        weights_digest=weights_digest,
        exporter=exporter or {"litetune": "0.10.0"},
    )


# ---------------------------------------------------------------------------
# The slots
# ---------------------------------------------------------------------------


def test_slot_names_follow_the_runtime_pattern_layer_by_layer():
    shapes = slot_shapes(MHA1, 4)

    assert len(shapes) == MHA1.layers * 8
    assert list(shapes)[:8] == [
        "lora_atten_q_a_prime_weight_0",
        "lora_atten_q_b_prime_weight_0",
        "lora_atten_k_a_prime_weight_0",
        "lora_atten_k_b_prime_weight_0",
        "lora_atten_v_a_prime_weight_0",
        "lora_atten_v_b_prime_weight_0",
        "lora_atten_o_a_prime_weight_0",
        "lora_atten_o_b_prime_weight_0",
    ]
    assert all(lora.SLOT_NAME_RE.fullmatch(name) for name in shapes)
    assert list(shapes)[-1] == "lora_atten_o_b_prime_weight_1"


def test_slot_shapes_with_one_kv_group():
    shapes = slot_shapes(MHA1, 4)

    # q: 2 heads x 4; k, v: one group x 4; o: back from q's width to hidden.
    assert shapes["lora_atten_q_a_prime_weight_1"] == (8, 4)
    assert shapes["lora_atten_q_b_prime_weight_1"] == (4, 8)
    assert shapes["lora_atten_k_a_prime_weight_1"] == (8, 4)
    assert shapes["lora_atten_k_b_prime_weight_1"] == (4, 4)
    assert shapes["lora_atten_v_b_prime_weight_1"] == (4, 4)
    assert shapes["lora_atten_o_a_prime_weight_1"] == (8, 4)
    assert shapes["lora_atten_o_b_prime_weight_1"] == (4, 8)


def test_slot_shapes_size_k_and_v_for_every_kv_group():
    """With two KV groups k's and v's output is 2 x head_dim, not one group's head_dim."""
    shapes = slot_shapes(GQA, 8)

    assert shapes["lora_atten_q_a_prime_weight_0"] == (8, 8)
    assert shapes["lora_atten_q_b_prime_weight_0"] == (8, 16)
    assert shapes["lora_atten_k_b_prime_weight_0"] == (8, 8)
    assert shapes["lora_atten_v_b_prime_weight_0"] == (8, 8)
    assert shapes["lora_atten_o_a_prime_weight_0"] == (16, 8)
    assert shapes["lora_atten_o_b_prime_weight_0"] == (8, 8)


def test_geometry_from_config_defaults_kv_heads_and_head_dim():
    geometry = AttentionGeometry.from_config(
        {"hidden_size": 8, "num_attention_heads": 2, "num_hidden_layers": 3}
    )

    assert geometry == AttentionGeometry(3, 8, 2, 2, 4)


def test_geometry_from_config_takes_explicit_kv_heads_and_head_dim():
    """Gemma's head_dim is not hidden // heads, so an explicit one must win."""
    geometry = AttentionGeometry.from_config(
        {
            "hidden_size": 640,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "head_dim": 256,
            "num_hidden_layers": 18,
        }
    )

    assert geometry == AttentionGeometry(18, 640, 4, 1, 256)


def test_geometry_from_config_reads_a_multimodal_text_config():
    geometry = AttentionGeometry.from_config(
        {
            "model_type": "gemma3",
            "text_config": {
                "hidden_size": 8,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 4,
                "num_hidden_layers": 2,
            },
        }
    )

    assert geometry == GQA


def test_geometry_from_config_without_the_attention_fields_is_refused():
    with pytest.raises(LoraError, match="attention geometry"):
        AttentionGeometry.from_config({"hidden_size": 8, "num_hidden_layers": 2})


def test_slots_digest_does_not_depend_on_order():
    shapes = slot_shapes(MHA1, 4)
    reversed_shapes = dict(reversed(list(shapes.items())))

    assert slots_digest(shapes) == slots_digest(reversed_shapes)
    assert slots_digest(shapes).startswith("sha256:")


def test_slots_digest_changes_with_one_shape_or_the_dtype():
    shapes = slot_shapes(MHA1, 4)
    changed = {**shapes, "lora_atten_k_b_prime_weight_1": (4, 8)}

    assert slots_digest(changed) != slots_digest(shapes)
    assert slots_digest(shapes, dtype="float16") != slots_digest(shapes)


def test_compare_slots_names_missing_extra_and_reshaped_slots():
    expected = slot_shapes(MHA1, 4)
    found = dict(expected)
    del found["lora_atten_v_a_prime_weight_1"]
    found["lora_atten_q_a_prime_weight_9"] = (8, 4)
    found["lora_atten_k_b_prime_weight_0"] = (4, 8)

    problems = compare_slots(expected, found)

    assert compare_slots(expected, expected) == []
    assert problems == [
        "1 slots missing, e.g. lora_atten_v_a_prime_weight_1",
        "1 unexpected slots, e.g. lora_atten_q_a_prime_weight_9",
        "lora_atten_k_b_prime_weight_0 is [4, 8], expected [4, 4]",
    ]


def test_lineage_id_is_stable_and_follows_revision_and_rank():
    one = lineage_id("google/gemma-3-270m", "abc", "gemma3", 16, 18)

    assert one == lineage_id("google/gemma-3-270m", "abc", "gemma3", 16, 18)
    assert one != lineage_id("google/gemma-3-270m", "def", "gemma3", 16, 18)
    assert one != lineage_id("google/gemma-3-270m", "abc", "gemma3", 32, 18)
    assert one != lineage_id("google/gemma-3-1b-it", "abc", "gemma3", 16, 18)


def test_a_toolchain_bump_keeps_the_lineage():
    """The exporter's version is not lineage: a bump must not orphan every adapter."""
    old = make_base(exporter={"litetune": "0.10.0", "litert-torch": "0.8.0"})
    new = make_base(exporter={"litetune": "0.11.0", "litert-torch": "0.9.0"})

    assert old["lineage_id"] == new["lineage_id"]
    assert old["slots_digest"] == new["slots_digest"]
    assert old["exporter"] != new["exporter"]


# ---------------------------------------------------------------------------
# adapter_config.json
# ---------------------------------------------------------------------------


def test_plain_qkvo_lora_is_accepted_with_alpha_over_r():
    adapter = check_adapter_config(PLAIN_CONFIG, slot_rank=4)

    assert adapter == PeftAdapter(rank=2, alpha=6.0, scale=3.0, base_model="google/gemma-3-270m")


def test_target_modules_order_does_not_matter():
    config = {**PLAIN_CONFIG, "target_modules": ["o_proj", "v_proj", "q_proj", "k_proj"]}

    assert check_adapter_config(config, slot_rank=4).rank == 2


@pytest.mark.parametrize(
    ("patch", "reason"),
    [
        ({"use_dora": True}, "use_dora is set"),
        ({"use_rslora": True}, "use_rslora is set"),
        ({"rank_pattern": {"layers.0.self_attn.q_proj": 4}}, "rank_pattern is set"),
        ({"alpha_pattern": {"layers.0.self_attn.q_proj": 8}}, "alpha_pattern is set"),
        ({"modules_to_save": ["lm_head"]}, "modules_to_save is"),
        ({"bias": "lora_only"}, "bias is 'lora_only'"),
        ({"layers_to_transform": [0]}, "only some layers"),
        (
            {"target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"]},
            "target_modules is",
        ),
        ({"target_modules": ["q_proj", "v_proj"]}, "target_modules is"),
        # PEFT accepts a regex string; one cannot tell which modules it matched.
        ({"target_modules": "q_proj|k_proj|v_proj|o_proj"}, "target_modules is"),
        ({"r": 8}, "rank 8 is above the base's slot rank 4"),
        ({"peft_type": "IA3"}, "peft_type is 'IA3'"),
        ({"lora_alpha": None}, "r or lora_alpha is missing"),
    ],
)
def test_configurations_that_would_compute_something_else_are_refused(patch, reason):
    with pytest.raises(LoraError, match="cannot be delivered") as info:
        check_adapter_config({**PLAIN_CONFIG, **patch}, slot_rank=4)

    assert reason in str(info.value)


def test_rank_zero_is_refused_rather_than_divided_by():
    """Regression: `r: 0` passed every check and then raised ZeroDivisionError on alpha / r."""
    with pytest.raises(LoraError, match="rank 0 is not positive"):
        check_adapter_config({**PLAIN_CONFIG, "r": 0}, slot_rank=4)


def test_every_reason_is_named_at_once():
    with pytest.raises(LoraError) as info:
        check_adapter_config({**PLAIN_CONFIG, "use_dora": True, "r": 64}, slot_rank=16)

    assert "use_dora is set" in str(info.value)
    assert "rank 64 is above" in str(info.value)


# ---------------------------------------------------------------------------
# PEFT tensor keys
# ---------------------------------------------------------------------------


def test_peft_keys_map_every_projection_half_and_layer():
    found = peft_keys(all_peft_keys(2), layers=2)

    assert len(found) == 16
    assert found[("q", "a", 0)] == peft_key(0, "q", "A")
    assert found[("o", "b", 1)] == peft_key(1, "o", "B")


def test_peft_keys_refuse_a_missing_layer():
    with pytest.raises(LoraError, match=r"8 missing, e\.g\. \('k', 'a', 2\)"):
        peft_keys(all_peft_keys(2), layers=3)


def test_peft_keys_refuse_a_layer_beyond_the_base():
    with pytest.raises(LoraError, match="8 beyond the base's 1 layers"):
        peft_keys(all_peft_keys(2), layers=1)


def test_peft_keys_refuse_one_missing_tensor():
    keys = [k for k in all_peft_keys(2) if k != peft_key(1, "v", "B")]

    with pytest.raises(LoraError, match=r"1 missing, e\.g\. \('v', 'b', 1\)"):
        peft_keys(keys, layers=2)


def test_peft_keys_refuse_stray_mlp_tensors():
    keys = [*all_peft_keys(2), "base_model.model.model.layers.0.mlp.gate_proj.lora_A.weight"]

    with pytest.raises(LoraError, match="1 tensors of projections outside"):
        peft_keys(keys, layers=2)


def test_peft_keys_refuse_layers_under_two_prefixes():
    keys = all_peft_keys(2)
    keys[0] = keys[0].replace("base_model.model.model.", "base_model.model.language_model.")

    with pytest.raises(LoraError, match="more than one prefix"):
        peft_keys(keys, layers=2)


# ---------------------------------------------------------------------------
# match()
# ---------------------------------------------------------------------------


def adapter_meta_for(base: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    return adapter_metadata(base, check_adapter_config(PLAIN_CONFIG, base["rank"]), **kwargs)


def test_an_adapter_built_for_the_base_matches_it():
    base = make_base()

    assert match(base, adapter_meta_for(base)) == []


@pytest.mark.parametrize("key", ["slots_digest", "lineage_id"])
def test_match_refuses_another_digest_or_lineage(key):
    base = make_base()
    adapter = {**adapter_meta_for(base), key: "sha256:" + "f" * 64}

    problems = match(base, adapter)

    assert len(problems) == 1
    assert problems[0].startswith(f"{key}: base {base[key]}")


def test_match_refuses_another_slot_rank():
    base = make_base()
    adapter = {**adapter_meta_for(base), "rank_slots": 8}

    assert match(base, adapter) == ["rank: base 4, adapter 8"]


@pytest.mark.parametrize(
    ("base_key", "adapter_key"),
    [("slots_digest", "slots_digest"), ("lineage_id", "lineage_id"), ("rank", "rank_slots")],
)
def test_an_identity_field_missing_on_both_sides_is_not_a_match(base_key, adapter_key):
    """Two absent values are not an agreement: each side must name the field."""
    base = make_base()
    adapter = adapter_meta_for(base)
    del base[base_key]
    del adapter[adapter_key]

    problems = match(base, adapter)

    assert problems == [f"{base_key} is missing from the base and the adapter"]


def test_an_identity_field_missing_on_one_side_is_named():
    base = make_base()
    adapter = adapter_meta_for(base)
    del adapter["lineage_id"]

    assert match(base, adapter) == ["lineage_id is missing from the adapter"]


def test_match_refuses_wrong_formats():
    base = make_base()
    adapter = adapter_meta_for(base)

    problems = match({**base, "format": "x"}, {**adapter, "format": "y"})

    assert f"not {BASE_FORMAT}" in problems[0]
    assert f"not {ADAPTER_FORMAT}" in problems[1]


def test_calibration_verified_on_another_build_of_the_base_is_refused():
    """Same lineage, other bytes: the calibration was measured on a different quantised base."""
    base = make_base(weights_digest="sha256:" + "1" * 64)
    other_build = "sha256:" + "2" * 64

    adapter = adapter_meta_for(base, verified_against={"weights_digest": other_build})
    same = adapter_meta_for(base, verified_against={"weights_digest": base["weights_digest"]})

    problems = match(base, adapter)
    assert len(problems) == 1
    assert "verified on another build" in problems[0]
    assert other_build in problems[0]
    assert match(base, same) == []


# ---------------------------------------------------------------------------
# The adapter file, written by the real script
# ---------------------------------------------------------------------------


class HostEnv:
    """A stage environment that runs the command with this interpreter (numpy, flatbuffers)."""

    name = "export"

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def provision(self, events=None, force: bool = False):
        raise AssertionError("auto_provision=False must not provision")

    def run(self, argv, timeout=None, env=None):
        self.calls.append(list(argv))
        return subprocess.run(
            [sys.executable, *argv[1:]],
            capture_output=True,
            text=True,
            timeout=timeout,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )


def to_bf16(values: np.ndarray) -> np.ndarray:
    """float32 to bfloat16's bits by truncation, as `<u2`."""
    return (np.ascontiguousarray(values, dtype="<f4").view("<u4") >> 16).astype("<u2")


def from_bf16(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def write_safetensors(path: Path, tensors: dict[str, np.ndarray], dtype: str) -> None:
    """A safetensors file by hand: u64 LE header length, JSON header, raw bytes."""
    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    chunks = []
    offset = 0
    for key, value in tensors.items():
        if dtype == "BF16":
            raw = to_bf16(value).tobytes()
        elif dtype == "F16":
            raw = np.ascontiguousarray(value, dtype="<f2").tobytes()
        else:
            raw = np.ascontiguousarray(value, dtype="<f4").tobytes()
        header[key] = {
            "dtype": dtype,
            "shape": list(value.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    encoded = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"".join(chunks))


def peft_weights(geometry: AttentionGeometry, r: int, seed: int = 0) -> dict[str, np.ndarray]:
    """PEFT's tensors: lora_A `(r, in)`, lora_B `(out, r)`, for every layer and projection."""
    rng = np.random.default_rng(seed)
    heads_out = geometry.num_heads * geometry.head_dim
    kv_out = geometry.num_kv_heads * geometry.head_dim
    io = {
        "q": (geometry.hidden_size, heads_out * (2 if geometry.query_gate else 1)),
        "k": (geometry.hidden_size, kv_out),
        "v": (geometry.hidden_size, kv_out),
        "o": (heads_out, geometry.hidden_size),
    }
    out = {}
    for layer in geometry.attention_layer_indices:
        for projection, (fan_in, fan_out) in io.items():
            out[peft_key(layer, projection, "A")] = rng.standard_normal((r, fan_in)).astype("<f4")
            out[peft_key(layer, projection, "B")] = rng.standard_normal((fan_out, r)).astype("<f4")
    return out


def built_metadata(
    base: dict[str, Any],
    peft: PeftAdapter,
    safetensors: Path,
    decision: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """What `convert litertlm --for-base` writes: task `intent`, and the PEFT file's digest."""
    return {
        **adapter_metadata(base, peft, task="intent", decision=decision),
        "source_sha256": hash_file(safetensors),
    }


def build_adapter(
    tmp_path: Path,
    geometry: AttentionGeometry = MHA1,
    *,
    slot_rank: int = 4,
    r: int = 2,
    dtype: str = "F32",
    decision: dict[str, Any] | None = None,
) -> tuple[Path, Any, dict[str, Any], dict[str, np.ndarray], PeftAdapter]:
    """Write a PEFT adapter and convert it with the real script. Returns what the checks need."""
    base = make_base(geometry, slot_rank)
    weights = peft_weights(geometry, r)
    if dtype == "BF16":
        # What the script will read back is the bf16-rounded value.
        weights = {k: from_bf16(to_bf16(v)) for k, v in weights.items()}
    elif dtype == "F16":
        weights = {k: v.astype(np.float16).astype(np.float32) for k, v in weights.items()}
    safetensors = tmp_path / "adapter_model.safetensors"
    write_safetensors(safetensors, weights, dtype)
    peft = check_adapter_config({**PLAIN_CONFIG, "r": r}, slot_rank)
    output = tmp_path / "task.lora"
    spec = adapter_spec(
        safetensors=safetensors,
        keys=peft_keys(list(weights), geometry.layers, attention_layers=geometry.attention_layers),
        base=base,
        adapter=peft,
        metadata=built_metadata(base, peft, safetensors, decision=decision),
        output=output,
    )
    written = write_adapter(spec, env=HostEnv(), auto_provision=False)  # type: ignore[arg-type]
    assert written.written, written.reason
    return output, written, base, weights, peft


def tensor_of(path: Path, tensor: lora.AdapterTensor) -> np.ndarray:
    with path.open("rb") as fh:
        fh.seek(tensor.offset)
        raw = fh.read(tensor.size)
    return np.frombuffer(raw, dtype="<f4").reshape(tensor.shape)


@pytest.mark.parametrize(
    "geometry", [MHA1, GQA, GATED], ids=["one-kv-group", "gqa", "gated-some-layers"]
)
@pytest.mark.parametrize("dtype", ["F32", "BF16", "F16"])
def test_the_written_adapter_computes_peft_s_delta(tmp_path, geometry, dtype):
    output, written, base, weights, peft = build_adapter(tmp_path, geometry, dtype=dtype)

    adapter = read_adapter(output)

    assert adapter.size == output.stat().st_size
    assert adapter.size % ALIGNMENT == 0
    assert written.report["bytes"] == adapter.size
    assert written.report["tensors"] == len(geometry.attention_layer_indices) * 8
    assert adapter.rank == 4
    assert adapter.shapes() == slot_shapes(geometry, 4)
    assert adapter.metadata == built_metadata(
        base, peft, output.parent / "adapter_model.safetensors"
    )
    assert min(t.offset for t in adapter.tensors.values()) == written.report["data_offset"]

    rng = np.random.default_rng(1)
    for layer in geometry.attention_layer_indices:
        for projection in "qkvo":
            a_prime = tensor_of(output, adapter.tensors[lora.slot_name(projection, "a", layer)])
            b_prime = tensor_of(output, adapter.tensors[lora.slot_name(projection, "b", layer)])
            lora_a = weights[peft_key(layer, projection, "A")]
            lora_b = weights[peft_key(layer, projection, "B")]
            x = rng.standard_normal((5, lora_a.shape[1])).astype(np.float32)

            expected = peft.scale * (x @ lora_a.T @ lora_b.T)
            np.testing.assert_allclose(x @ a_prime @ b_prime, expected, rtol=1e-5, atol=1e-5)
            # Both pads zero, not just one: the product above hides a non-zero pad
            # in one factor when the other's is zero.
            assert not a_prime[:, peft.rank :].any()
            assert not b_prime[peft.rank :, :].any()


def test_the_written_adapter_passes_against_its_base(tmp_path):
    output, _, base, _, _ = build_adapter(tmp_path)

    assert check_adapter_file(read_adapter(output), base) == []


def test_a_base_of_another_slot_rank_is_reported(tmp_path):
    output, _, _, _, _ = build_adapter(tmp_path)

    problems = check_adapter_file(read_adapter(output), make_base(MHA1, 8))

    assert "lora_rank is 4, the base's slots are rank 8" in problems
    assert any("lora_atten_q_a_prime_weight_0 is [8, 4], expected [8, 8]" in p for p in problems)
    assert "rank: base 8, adapter 4" in problems


def test_a_base_of_another_geometry_is_reported(tmp_path):
    output, _, _, _, _ = build_adapter(tmp_path)
    three_layers = AttentionGeometry(3, 8, 2, 1, 4)

    problems = check_adapter_file(read_adapter(output), make_base(three_layers, 4))

    assert "8 slots missing, e.g. lora_atten_k_a_prime_weight_2" in problems
    assert any(p.startswith("slots_digest:") for p in problems)
    assert any(p.startswith("lineage_id:") for p in problems)


def test_an_adapter_of_another_lineage_is_reported(tmp_path):
    """Same slots, other checkpoint revision: it would bind and run as another model."""
    output, _, _, _, _ = build_adapter(tmp_path)

    problems = check_adapter_file(read_adapter(output), make_base(revision="other"))

    assert len(problems) == 1
    assert problems[0].startswith("lineage_id:")


def test_a_file_not_ending_on_a_block_boundary_is_reported(tmp_path):
    output, _, base, _, _ = build_adapter(tmp_path)
    with output.open("ab") as fh:
        fh.write(b"\0")

    problems = check_adapter_file(read_adapter(output), base)

    assert len(problems) == 1
    assert "not a multiple of 65536" in problems[0]


def test_large_metadata_moves_the_tensors_to_the_next_block(tmp_path):
    """Over 64 KiB of flatbuffer: data_offset is the next boundary, and it all reads back."""
    decision = {"labels": "x" * (100 * 1024)}
    output, written, base, weights, peft = build_adapter(tmp_path, decision=decision)

    adapter = read_adapter(output)

    assert written.report["header_bytes"] > ALIGNMENT
    assert written.report["data_offset"] == 2 * ALIGNMENT
    assert min(t.offset for t in adapter.tensors.values()) == 2 * ALIGNMENT
    assert adapter.metadata is not None
    assert adapter.metadata["decision"] == decision
    assert check_adapter_file(adapter, base) == []
    a_prime = tensor_of(output, adapter.tensors["lora_atten_q_a_prime_weight_0"])
    lora_a = weights[peft_key(0, "q", "A")]
    np.testing.assert_allclose(a_prime[:, : peft.rank], peft.scale * lora_a.T, rtol=1e-6)


def test_metadata_at_the_cap_still_reads_back(tmp_path):
    """Regression: `adapter_spec` allows 1 MiB of metadata, `read_adapter` read only 1 MiB.

    The flatbuffer is the metadata plus the tables, so an adapter the writer
    accepted was unreadable by the reader.
    """
    base = make_base()
    peft = check_adapter_config(PLAIN_CONFIG, 4)
    empty = {
        **adapter_metadata(base, peft, task="intent", decision={"labels": ""}),
        # `build_adapter`'s digest: a different value of the same length.
        "source_sha256": "sha256:" + "0" * 64,
    }
    # As `adapter_spec` measures it, so the metadata is exactly at the cap.
    framing = len(json.dumps(empty, ensure_ascii=False, separators=(",", ":")).encode())
    decision = {"labels": "x" * (ADAPTER_METADATA_MAX - framing)}
    output, written, base, _, _ = build_adapter(tmp_path, decision=decision)

    adapter = read_adapter(output)

    assert written.report["header_bytes"] > 16 * ALIGNMENT
    assert adapter.metadata is not None
    assert adapter.metadata["decision"] == decision
    assert check_adapter_file(adapter, base) == []


def test_metadata_past_the_bytes_read_is_refused_not_cut_short(tmp_path):
    """A field running past what was read is an error; slicing would return it truncated."""
    output, written, _, _, _ = build_adapter(tmp_path, decision={"labels": "x" * (100 * 1024)})

    with pytest.raises(LoraError, match="runs past the bytes read"):
        read_adapter(output, header_bytes=written.report["header_bytes"] - 1024)


def test_metadata_over_the_cap_is_refused_before_the_script_runs(tmp_path):
    base = make_base()
    peft = check_adapter_config(PLAIN_CONFIG, 4)
    metadata = adapter_metadata(base, peft, decision={"labels": "x" * ADAPTER_METADATA_MAX})

    with pytest.raises(LoraError, match="metadata is"):
        adapter_spec(
            safetensors=tmp_path / "a.safetensors",
            keys=peft_keys(all_peft_keys(2), 2),
            base=base,
            adapter=peft,
            metadata=metadata,
            output=tmp_path / "task.lora",
        )


# ---------------------------------------------------------------------------
# read_adapter refusals
# ---------------------------------------------------------------------------


def test_a_file_that_is_not_a_tflite_flatbuffer_is_refused(tmp_path):
    path = tmp_path / "not.lora"
    path.write_bytes(b"\x10\x00\x00\x00LITERTLM" + b"\0" * 64)

    with pytest.raises(LoraError, match="no TFL3 identifier"):
        read_adapter(path)


def test_a_file_too_short_for_an_identifier_is_refused(tmp_path):
    path = tmp_path / "short.lora"
    path.write_bytes(b"TFL")

    with pytest.raises(LoraError, match="no TFL3 identifier"):
        read_adapter(path)


def test_a_truncated_file_is_refused(tmp_path):
    output, written, _, _, _ = build_adapter(tmp_path)
    truncated = tmp_path / "truncated.lora"
    truncated.write_bytes(output.read_bytes()[: written.report["data_offset"] + 16])

    with pytest.raises(LoraError, match="runs past the end of the file"):
        read_adapter(truncated)


def test_a_file_cut_inside_the_flatbuffer_is_refused(tmp_path):
    output, _, _, _, _ = build_adapter(tmp_path)
    cut = tmp_path / "cut.lora"
    cut.write_bytes(output.read_bytes()[:64])

    with pytest.raises(LoraError, match="not a readable LoRA flatbuffer"):
        read_adapter(cut)


# ---------------------------------------------------------------------------
# write_adapter
# ---------------------------------------------------------------------------


def spec_for(tmp_path: Path) -> dict[str, Any]:
    base = make_base()
    weights = peft_weights(MHA1, 2)
    safetensors = tmp_path / "adapter_model.safetensors"
    write_safetensors(safetensors, weights, "F32")
    peft = check_adapter_config(PLAIN_CONFIG, 4)
    return adapter_spec(
        safetensors=safetensors,
        keys=peft_keys(list(weights), 2),
        base=base,
        adapter=peft,
        metadata=adapter_metadata(base, peft),
        output=tmp_path / "task.lora",
    )


def test_write_adapter_runs_the_script_with_the_spec_and_reports_it(tmp_path):
    env = HostEnv()

    written = write_adapter(spec_for(tmp_path), env=env, auto_provision=False)

    assert written.written
    assert written.reason is None
    assert written.path == tmp_path / "task.lora"
    assert written.path.is_file()
    assert written.report["sha256"]
    assert env.calls[0][0] == "python"
    # The work directory beside the output is gone, and no partial file is left.
    assert sorted(p.name for p in tmp_path.iterdir()) == ["adapter_model.safetensors", "task.lora"]


def test_a_failing_script_is_not_written_and_says_why(tmp_path):
    """The script's own refusal -- a slot the base does not have -- with its exit code."""
    spec = spec_for(tmp_path)
    spec["slots"][0]["shape"] = [8, 8]

    written = write_adapter(spec, env=HostEnv(), auto_provision=False)

    assert not written.written
    assert written.reason == (
        "the adapter script exited 1: lora_atten_q_a_prime_weight_0: built [8, 4], "
        "the base's slot is [8, 8]"
    )
    assert written.report == {}
    assert not (tmp_path / "task.lora").exists()


def test_an_environment_that_cannot_provision_is_the_reason(tmp_path):
    class BrokenEnv(HostEnv):
        def provision(self, events=None, force: bool = False):
            raise RuntimeError("pip could not resolve flatbuffers")

    env = BrokenEnv()

    written = write_adapter(spec_for(tmp_path), env=env)

    assert not written.written
    assert written.reason == (
        "the export environment could not be provisioned: pip could not resolve flatbuffers"
    )
    assert env.calls == []


def test_a_script_that_times_out_is_the_reason(tmp_path):
    class SlowEnv(HostEnv):
        def run(self, argv, timeout=None, env=None):
            raise subprocess.TimeoutExpired(argv, timeout)

    written = write_adapter(spec_for(tmp_path), env=SlowEnv(), auto_provision=False, timeout=7)

    assert not written.written
    assert written.reason == "no result after 7 s (timeout)"
