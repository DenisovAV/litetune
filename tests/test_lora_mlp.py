"""MLP LoRA slots: gate, up and down under attention slot names (`lora.MLP_SLOT_OFFSETS`).

LiteRT-LM binds a LoRA input by its name and byte size alone, so a base can
carry the MLP's projections as `lora_atten_q_{a,b}_prime_weight_<offset +
layer>`. This file covers the contract (shapes, names, identity), the PEFT
checks with seven targets, the adapter file written by the real
`ADAPTER_SCRIPT` on the host interpreter, and the flags and checks that
consume it. Nothing heavy runs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from test_lora import (
    MHA1,
    PLAIN_CONFIG,
    HostEnv,
    all_peft_keys,
    built_metadata,
    peft_weights,
    tensor_of,
    write_safetensors,
)
from test_lora_paths import _refusal, check_lora, lora_job

from litetune import lora
from litetune.checks import Check, CheckSet
from litetune.cli import main
from litetune.lora import (
    ALL_TARGETS,
    MLP_SLOT_OFFSETS,
    PROJECTIONS,
    AttentionGeometry,
    LoraError,
    PeftAdapter,
    adapter_metadata,
    base_payload,
    check_adapter_config,
    check_adapter_file,
    has_mlp_slots,
    lineage_id,
    mlp_slot_name,
    peft_keys,
    read_adapter,
    slot_name,
    slot_shapes,
    slot_target,
)
from litetune.lora_adapter import adapter_spec, write_adapter
from litetune.lora_export import LoraBaseRequest, LoraBaseResult
from litetune.tune import ADAPTER_LORA_TARGETS, DEFAULT_LORA_TARGETS, TuneError, TuneRequest

INTER = 12
# MHA1 with the MLP's width: gate and up go 8 -> 12, down 12 -> 8.
MLP1 = AttentionGeometry(
    layers=2, hidden_size=8, num_heads=2, num_kv_heads=1, head_dim=4, intermediate_size=INTER
)
SEVEN_CONFIG: dict[str, Any] = {
    **PLAIN_CONFIG,
    "target_modules": [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
}


def mlp_key(layer: int, projection: str, half: str) -> str:
    return f"base_model.model.model.layers.{layer}.mlp.{projection}_proj.lora_{half}.weight"


def all_mlp_keys(layers: int) -> list[str]:
    return [mlp_key(i, p, h) for i in range(layers) for p in ("gate", "up", "down") for h in "AB"]


def make_mlp_base(geometry: AttentionGeometry = MLP1, rank: int = 4, *, mlp: bool = True):
    return base_payload(
        base_model="google/gemma-3-270m",
        revision="abc123",
        family="gemma3",
        recipe="gemma3_270m",
        rank=rank,
        geometry=geometry,
        weights_digest="sha256:" + "1" * 64,
        exporter={"litetune": "0.10.0"},
        mlp=mlp,
    )


def mlp_weights(geometry: AttentionGeometry, r: int, seed: int = 2) -> dict[str, np.ndarray]:
    """PEFT's MLP tensors: lora_A `(r, in)`, lora_B `(out, r)`."""
    assert geometry.intermediate_size is not None
    rng = np.random.default_rng(seed)
    hidden, inter = geometry.hidden_size, geometry.intermediate_size
    io = {"gate": (hidden, inter), "up": (hidden, inter), "down": (inter, hidden)}
    out = {}
    for layer in range(geometry.layers):
        for projection, (fan_in, fan_out) in io.items():
            out[mlp_key(layer, projection, "A")] = rng.standard_normal((r, fan_in)).astype("<f4")
            out[mlp_key(layer, projection, "B")] = rng.standard_normal((fan_out, r)).astype("<f4")
    return out


def build_mlp_adapter(
    tmp_path: Path, *, seven: bool, slot_rank: int = 4, r: int = 2, base_mlp: bool = True
) -> tuple[Path, dict[str, Any], dict[str, np.ndarray], PeftAdapter]:
    """A PEFT adapter (seven projections or attention only) converted for an MLP base
    (or, with `base_mlp=False`, an attention adapter for an attention-only base)."""
    base = make_mlp_base(MLP1, slot_rank, mlp=base_mlp)
    weights = peft_weights(MLP1, r)
    if seven:
        weights.update(mlp_weights(MLP1, r))
    safetensors = tmp_path / "adapter_model.safetensors"
    write_safetensors(safetensors, weights, "F32")
    config = SEVEN_CONFIG if seven else PLAIN_CONFIG
    peft = check_adapter_config({**config, "r": r}, slot_rank, tuple(base["targets"]))
    output = tmp_path / "task.lora"
    spec = adapter_spec(
        safetensors=safetensors,
        keys=peft_keys(list(weights), MLP1.layers, peft.targets),
        base=base,
        adapter=peft,
        metadata=built_metadata(base, peft, safetensors),
        output=output,
    )
    written = write_adapter(spec, env=HostEnv(), auto_provision=False)  # type: ignore[arg-type]
    assert written.written, written.reason
    return output, base, weights, peft


# ---------------------------------------------------------------------------
# The slots
# ---------------------------------------------------------------------------


def test_mlp_slots_follow_the_attention_ones_under_their_offsets():
    shapes = slot_shapes(MLP1, 4, mlp=True)

    assert len(shapes) == MLP1.layers * 8 + MLP1.layers * 6
    names = list(shapes)
    assert names[: MLP1.layers * 8] == list(slot_shapes(MLP1, 4))
    assert names[MLP1.layers * 8 : MLP1.layers * 8 + 6] == [
        "lora_atten_q_a_prime_weight_1000",
        "lora_atten_q_b_prime_weight_1000",
        "lora_atten_q_a_prime_weight_2000",
        "lora_atten_q_b_prime_weight_2000",
        "lora_atten_q_a_prime_weight_3000",
        "lora_atten_q_b_prime_weight_3000",
    ]
    assert names[-1] == "lora_atten_q_b_prime_weight_3001"
    # Every one a name the runtime admits.
    assert all(lora.SLOT_NAME_RE.fullmatch(name) for name in shapes)


@pytest.mark.parametrize("layer", [0, 1])
def test_mlp_slot_shapes_are_gate_up_down_s(layer):
    shapes = slot_shapes(MLP1, 4, mlp=True)

    assert shapes[f"lora_atten_q_a_prime_weight_{1000 + layer}"] == (8, 4)
    assert shapes[f"lora_atten_q_b_prime_weight_{1000 + layer}"] == (4, INTER)
    assert shapes[f"lora_atten_q_a_prime_weight_{2000 + layer}"] == (8, 4)
    assert shapes[f"lora_atten_q_b_prime_weight_{2000 + layer}"] == (4, INTER)
    assert shapes[f"lora_atten_q_a_prime_weight_{3000 + layer}"] == (INTER, 4)
    assert shapes[f"lora_atten_q_b_prime_weight_{3000 + layer}"] == (4, 8)


def test_mlp_slot_name_uses_the_offsets():
    for projection, offset in MLP_SLOT_OFFSETS.items():
        assert mlp_slot_name(projection, "b", 1) == slot_name("q", "b", offset + 1)


def test_mlp_slots_without_intermediate_size_are_refused():
    with pytest.raises(LoraError, match="intermediate_size"):
        slot_shapes(MHA1, 4, mlp=True)


def test_attention_slots_do_not_need_intermediate_size():
    assert slot_shapes(MHA1, 4) == slot_shapes(MLP1, 4)


def test_slot_target_round_trips_every_name():
    shapes = slot_shapes(MLP1, 4, mlp=True)

    seen = set()
    for name in shapes:
        projection, half, layer = slot_target(name)
        if projection in PROJECTIONS:
            assert slot_name(projection, half, layer) == name
        else:
            assert mlp_slot_name(projection, half, layer) == name
        seen.add((projection, half, layer))
    assert seen == {(p, h, i) for p in ALL_TARGETS for h in "ab" for i in range(MLP1.layers)}


def test_slot_target_refuses_a_name_the_runtime_does_not_admit():
    with pytest.raises(LoraError, match="not a LoRA slot name"):
        slot_target("lora_mlp_gate_a_prime_weight_0")


def test_geometry_from_config_reads_intermediate_size_and_as_dict_carries_it_when_set():
    config = {
        "num_hidden_layers": 2,
        "hidden_size": 8,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "intermediate_size": INTER,
    }
    geometry = AttentionGeometry.from_config(config)

    assert geometry == MLP1
    assert geometry.as_dict()["intermediate_size"] == INTER
    assert "intermediate_size" not in MHA1.as_dict()
    assert AttentionGeometry(**geometry.as_dict()) == geometry


# ---------------------------------------------------------------------------
# Identity: an MLP base is another lineage
# ---------------------------------------------------------------------------


def test_an_mlp_base_has_its_own_lineage_and_slots_digest():
    attention = make_mlp_base(mlp=False)
    mlp = make_mlp_base(mlp=True)

    assert attention["lineage_id"] != mlp["lineage_id"]
    assert attention["slots_digest"] != mlp["slots_digest"]
    assert lineage_id("google/gemma-3-270m", "abc123", "gemma3", 4, 2) == attention["lineage_id"]
    assert mlp["lineage_id"] == lineage_id(
        "google/gemma-3-270m", "abc123", "gemma3", 4, 2, ALL_TARGETS
    )


def test_base_payload_records_the_targets_and_the_scheme():
    attention = make_mlp_base(mlp=False)
    mlp = make_mlp_base(mlp=True)

    assert attention["targets"] == list(PROJECTIONS)
    assert attention["mlp_slots"] is None
    assert not has_mlp_slots(attention)
    assert mlp["targets"] == list(ALL_TARGETS)
    assert mlp["mlp_slots"]["offsets"] == MLP_SLOT_OFFSETS
    assert has_mlp_slots(mlp)
    assert mlp["geometry"]["intermediate_size"] == INTER


# ---------------------------------------------------------------------------
# adapter_config.json and the tensors' keys with seven targets
# ---------------------------------------------------------------------------


def test_seven_targets_are_refused_on_an_attention_base():
    with pytest.raises(LoraError, match="target_modules is"):
        check_adapter_config(SEVEN_CONFIG, 4)
    with pytest.raises(LoraError, match="the base's slots") as refused:
        check_adapter_config(SEVEN_CONFIG, 4, PROJECTIONS)
    # tune's default since MLP slots became convert's: the refusal names both ways out.
    assert "Export the base again with convert litertlm --lora-slots" in str(refused.value)
    assert "--adapter-targets attention" in str(refused.value)


@pytest.mark.parametrize(
    "targets",
    [
        ["q_proj", "gate_proj"],
        ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj"],
        [*SEVEN_CONFIG["target_modules"], "lm_head"],
        "all-linear",
    ],
)
def test_other_target_sets_are_refused_without_the_seven_projection_advice(targets):
    for slot_targets in (PROJECTIONS, ALL_TARGETS):
        with pytest.raises(LoraError, match="target_modules is") as refused:
            check_adapter_config({**PLAIN_CONFIG, "target_modules": targets}, 4, slot_targets)
        assert "Export the base again" not in str(refused.value)


def test_seven_targets_for_a_family_without_mlp_slots_are_told_to_train_attention():
    """Gemma 4 E2B's base takes attention slots only: exporting it again would not help."""
    with pytest.raises(LoraError, match="the base's slots") as refused:
        check_adapter_config(SEVEN_CONFIG, 4, PROJECTIONS, mlp_refused="its MLP is twice as wide")
    assert "this family's base takes attention slots only" in str(refused.value)
    assert "--adapter-targets attention" in str(refused.value)
    assert "Export the base again" not in str(refused.value)


def test_seven_targets_are_accepted_on_an_mlp_base():
    peft = check_adapter_config(SEVEN_CONFIG, 4, ALL_TARGETS)

    assert peft.targets == ALL_TARGETS
    assert peft.scale == 3.0


@pytest.mark.parametrize("slot_targets", [PROJECTIONS, ALL_TARGETS], ids=["attention", "mlp"])
def test_attention_only_is_accepted_on_either_base(slot_targets):
    assert check_adapter_config(PLAIN_CONFIG, 4, slot_targets).targets == PROJECTIONS


def test_an_mlp_subset_is_refused_on_an_mlp_base():
    config = {**PLAIN_CONFIG, "target_modules": [*PLAIN_CONFIG["target_modules"], "gate_proj"]}

    with pytest.raises(LoraError, match="target_modules is"):
        check_adapter_config(config, 4, ALL_TARGETS)


def test_peft_keys_with_seven_targets_map_every_projection():
    keys = all_peft_keys(2) + all_mlp_keys(2)

    found = peft_keys(keys, layers=2, targets=ALL_TARGETS)

    assert set(found) == {(p, h, i) for p in ALL_TARGETS for h in "ab" for i in range(2)}
    assert found[("down", "b", 1)] == mlp_key(1, "down", "B")


def test_peft_keys_with_seven_targets_refuse_a_missing_mlp_layer():
    keys = all_peft_keys(2) + [k for k in all_mlp_keys(2) if ".layers.1.mlp." not in k]

    with pytest.raises(LoraError, match="6 missing"):
        peft_keys(keys, layers=2, targets=ALL_TARGETS)


def test_mlp_keys_with_attention_targets_are_outside():
    keys = all_peft_keys(2) + all_mlp_keys(2)

    with pytest.raises(LoraError, match="12 tensors of projections outside") as raised:
        peft_keys(keys, layers=2, targets=PROJECTIONS)
    assert "beyond" not in str(raised.value)


def test_a_layer_beyond_the_base_is_still_told_apart_from_an_outside_projection():
    keys = all_peft_keys(2) + all_mlp_keys(2) + [mlp_key(2, "gate", "A")]

    with pytest.raises(LoraError, match="1 beyond the base's 2 layers") as raised:
        peft_keys(keys, layers=2, targets=ALL_TARGETS)
    assert "outside" not in str(raised.value)


# ---------------------------------------------------------------------------
# The adapter file, written by the real script
# ---------------------------------------------------------------------------


def _slot(output: Path, adapter: lora.AdapterFile, name: str) -> np.ndarray:
    return tensor_of(output, adapter.tensors[name])


def test_a_seven_projection_adapter_computes_peft_s_delta_in_every_slot(tmp_path):
    output, base, weights, peft = build_mlp_adapter(tmp_path, seven=True)

    adapter = read_adapter(output)

    assert adapter.shapes() == slot_shapes(MLP1, 4, mlp=True)
    assert adapter.metadata is not None
    assert adapter.metadata["targets"] == list(ALL_TARGETS)
    assert check_adapter_file(adapter, base) == []

    rng = np.random.default_rng(1)
    for layer in range(MLP1.layers):
        for projection in ALL_TARGETS:
            if projection in PROJECTIONS:
                a_name = slot_name(projection, "a", layer)
                b_name = slot_name(projection, "b", layer)
                key = f"base_model.model.model.layers.{layer}.self_attn.{projection}_proj"
            else:
                a_name = mlp_slot_name(projection, "a", layer)
                b_name = mlp_slot_name(projection, "b", layer)
                key = f"base_model.model.model.layers.{layer}.mlp.{projection}_proj"
            a_prime, b_prime = _slot(output, adapter, a_name), _slot(output, adapter, b_name)
            lora_a = weights[f"{key}.lora_A.weight"]
            lora_b = weights[f"{key}.lora_B.weight"]
            x = rng.standard_normal((5, lora_a.shape[1])).astype(np.float32)

            expected = peft.scale * (x @ lora_a.T @ lora_b.T)
            np.testing.assert_allclose(x @ a_prime @ b_prime, expected, rtol=1e-5, atol=1e-5)
            assert not a_prime[:, peft.rank :].any()
            assert not b_prime[peft.rank :, :].any()


def test_an_attention_only_adapter_on_an_mlp_base_zero_fills_the_mlp_slots(tmp_path):
    output, base, weights, peft = build_mlp_adapter(tmp_path, seven=False)

    adapter = read_adapter(output)

    assert adapter.shapes() == slot_shapes(MLP1, 4, mlp=True)
    assert adapter.metadata is not None
    assert adapter.metadata["targets"] == list(PROJECTIONS)
    assert check_adapter_file(adapter, base) == []
    for layer in range(MLP1.layers):
        for projection in ("gate", "up", "down"):
            for half in "ab":
                assert not _slot(output, adapter, mlp_slot_name(projection, half, layer)).any()

    rng = np.random.default_rng(1)
    for layer in range(MLP1.layers):
        for projection in PROJECTIONS:
            a_prime = _slot(output, adapter, slot_name(projection, "a", layer))
            b_prime = _slot(output, adapter, slot_name(projection, "b", layer))
            key = f"base_model.model.model.layers.{layer}.self_attn.{projection}_proj"
            lora_a, lora_b = weights[f"{key}.lora_A.weight"], weights[f"{key}.lora_B.weight"]
            x = rng.standard_normal((3, lora_a.shape[1])).astype(np.float32)
            np.testing.assert_allclose(
                x @ a_prime @ b_prime,
                peft.scale * (x @ lora_a.T @ lora_b.T),
                rtol=1e-5,
                atol=1e-5,
            )


def test_an_attention_base_s_adapter_is_reported_against_an_mlp_base(tmp_path):
    """The slots differ: an attention-only file lacks every MLP slot of the base."""
    output, _, _, _ = build_mlp_adapter(tmp_path, seven=False)
    adapter = read_adapter(output)

    problems = check_adapter_file(adapter, make_mlp_base(mlp=False))

    assert problems
    assert any("slots_digest" in p or "extra" in p or "lora_atten_q" in p for p in problems)


# ---------------------------------------------------------------------------
# tune --adapter-targets
# ---------------------------------------------------------------------------


def _tune(tmp_path: Path, **kwargs: Any) -> TuneRequest:
    data = tmp_path / "train.jsonl"
    data.write_text("", encoding="utf-8")
    return TuneRequest(
        model="google/gemma-3-270m-it", data=data, output_dir=tmp_path / "out", **kwargs
    )


def test_adapter_targets_all_trains_the_seven_projections(tmp_path):
    request = _tune(tmp_path, method="lora", delivery="adapter", adapter_targets="all")

    assert tuple(request.lora_targets) == DEFAULT_LORA_TARGETS
    assert len(request.lora_targets) == 7


def test_adapter_targets_attention_trains_four(tmp_path):
    request = _tune(tmp_path, method="lora", delivery="adapter", adapter_targets="attention")

    assert tuple(request.lora_targets) == ADAPTER_LORA_TARGETS


def test_adapter_targets_without_adapter_delivery_are_refused(tmp_path):
    with pytest.raises(TuneError, match="--adapter-targets is read only with --delivery adapter"):
        _tune(tmp_path, method="lora", adapter_targets="all")


def test_an_unknown_adapter_targets_is_refused(tmp_path):
    with pytest.raises(TuneError, match="attention or all"):
        _tune(tmp_path, method="lora", delivery="adapter", adapter_targets="mlp")


class _Asked(Exception):
    pass


@pytest.mark.parametrize(
    ("flag", "declared", "targets"),
    [
        (None, None, DEFAULT_LORA_TARGETS),
        ("attention", "attention", ADAPTER_LORA_TARGETS),
        ("all", "all", DEFAULT_LORA_TARGETS),
    ],
)
def test_cli_tune_adapter_delivery_trains_the_seven_projections_unless_asked(
    tmp_path, monkeypatch, flag, declared, targets
):
    data = tmp_path / "train.jsonl"
    data.write_text("", encoding="utf-8")
    seen: list[TuneRequest] = []

    def capture(request, events=None):
        seen.append(request)
        raise _Asked

    monkeypatch.setattr("litetune.cli.run_tune", capture)
    extra = ["--adapter-targets", flag] if flag else []

    # `main` reports the exception as a failed run; the request is what is asked here.
    main(
        [
            "tune",
            "--model",
            "google/gemma-3-270m-it",
            "--data",
            str(data),
            "--output-dir",
            str(tmp_path / "out"),
            "--method",
            "lora",
            "--delivery",
            "adapter",
            *extra,
        ]
    )

    (request,) = seen
    assert request.adapter_targets == declared
    assert tuple(request.lora_targets) == targets


def test_cli_tune_adapter_targets_without_adapter_delivery_exits_4(tmp_path, capsys):
    data = tmp_path / "train.jsonl"
    data.write_text("", encoding="utf-8")

    code = main(
        [
            "tune",
            "--model",
            "google/gemma-3-270m-it",
            "--data",
            str(data),
            "--output-dir",
            str(tmp_path / "out"),
            "--method",
            "lora",
            "--adapter-targets",
            "all",
        ]
    )

    assert code == 4
    assert "--adapter-targets is read only with --delivery adapter" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# convert litertlm --lora-slot-targets
# ---------------------------------------------------------------------------


def test_mlp_slots_with_rank_zero_are_refused(tmp_path):
    with pytest.raises(LoraError, match="MLP slots need a slot rank"):
        LoraBaseRequest(
            model="google/gemma-3-270m", output_dir=tmp_path, recipe="none", rank=0, mlp=True
        )


@pytest.mark.parametrize(("flag", "mlp"), [("all", True), ("attention", False), (None, None)])
def test_lora_slot_targets_reaches_the_export_request(tmp_path, monkeypatch, capsys, flag, mlp):
    requests: list[LoraBaseRequest] = []

    def fake_export(request, events=None):
        requests.append(request)
        checks = CheckSet(name="lora-base")
        checks.add(Check.passed("export", "written"))
        return LoraBaseResult(request=request, checks=checks, record={"artifact": "b.litertlm"})

    monkeypatch.setattr("litetune.cli.export_lora_base", fake_export)
    extra = ["--lora-slot-targets", flag] if flag else []

    code = main(
        [
            "convert",
            "litertlm",
            "--model",
            "google/gemma-3-270m",
            "--lora-slots",
            "16",
            "--recipe",
            "none",
            "--output-dir",
            str(tmp_path),
            "--no-provision",
            *extra,
        ]
    )

    assert code == 0, capsys.readouterr().err
    assert [r.mlp for r in requests] == [mlp]


def test_lora_slot_targets_without_lora_slots_is_refused_not_ignored(tmp_path, capsys):
    code = main(
        [
            "convert",
            "litertlm",
            "--model",
            "google/gemma-3-270m",
            "--recipe",
            "none",
            "--lora-slot-targets",
            "all",
            "--output-dir",
            str(tmp_path),
            "--no-provision",
        ]
    )

    assert code == 4
    assert "--lora-slot-targets is read only with --lora-slots" in capsys.readouterr().err


def test_lora_slot_targets_with_for_base_is_refused_not_ignored(tmp_path, capsys):
    code = main(
        [
            "convert",
            "litertlm",
            "--model",
            str(tmp_path / "adapter"),
            "--for-base",
            "b.litertlm",
            "--lora-slot-targets",
            "all",
            "--output-dir",
            str(tmp_path),
            "--no-provision",
        ]
    )

    assert code == 4
    assert "--lora-slot-targets is read only with --lora-slots" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# verify --lora-file: an MLP base needs the float twin
# ---------------------------------------------------------------------------


@pytest.fixture
def mlp_adapter(tmp_path) -> tuple[Path, dict[str, Any]]:
    where = tmp_path / "adapter"
    where.mkdir()
    output, base, _, _ = build_mlp_adapter(where, seven=True)
    return output, base


def test_an_mlp_base_without_a_float_twin_is_refused(tmp_path, mlp_adapter):
    lora_file, base = mlp_adapter

    detail = _refusal(check_lora(lora_job(tmp_path, lora_file, [base])))

    assert "MLP slots" in detail
    assert "--float-twin" in detail


def test_an_mlp_base_with_its_float_twin_passes(tmp_path, mlp_adapter):
    lora_file, base = mlp_adapter
    twin = tmp_path / "twin.litertlm"
    twin.write_bytes(b"float")
    job = lora_job(tmp_path, lora_file, [base], float_twin=twin)
    job.export_env.sections[str(twin.absolute())] = [{**base, "recipe": "none"}]

    checked = check_lora(job)

    assert not isinstance(checked, Check), checked
    rank, record = checked
    assert rank == 4
    assert record["base"] == base
    assert record["adapter"]["targets"] == list(ALL_TARGETS)


def test_an_attention_twin_for_an_mlp_base_is_refused(tmp_path, mlp_adapter):
    lora_file, base = mlp_adapter
    twin = tmp_path / "twin.litertlm"
    twin.write_bytes(b"float")
    job = lora_job(tmp_path, lora_file, [base], float_twin=twin)
    attention = make_mlp_base(mlp=False)
    job.export_env.sections[str(twin.absolute())] = [{**attention, "recipe": "none"}]

    detail = _refusal(check_lora(job))

    assert "the float twin's slots_digest is not the base's" in detail
    assert "the float twin has attention slots only and the base MLP slots" in detail
    assert "export both with the same --lora-slot-targets" in detail


def test_the_adapter_spec_names_no_key_for_an_untrained_slot(tmp_path):
    base = make_mlp_base()
    keys = peft_keys(all_peft_keys(2), 2)
    peft = check_adapter_config(PLAIN_CONFIG, 4, tuple(base["targets"]))

    spec = adapter_spec(
        safetensors=tmp_path / "w.safetensors",
        keys=keys,
        base=base,
        adapter=peft,
        metadata=adapter_metadata(base, peft, task="intent"),
        output=tmp_path / "a.lora",
    )

    by_name = {slot["name"]: slot for slot in spec["slots"]}
    assert len(by_name) == len(slot_shapes(MLP1, 4, mlp=True))
    assert by_name[mlp_slot_name("gate", "a", 0)]["key"] is None
    assert by_name[slot_name("q", "a", 0)]["key"] == keys[("q", "a", 0)]
    assert json.loads(spec["metadata"])["targets"] == list(PROJECTIONS)


# ---------------------------------------------------------------------------
# A file written for one kind of base, checked against the other
# ---------------------------------------------------------------------------


def test_a_file_for_an_attention_only_base_on_an_mlp_base_says_to_write_it_again(tmp_path):
    """The routine case once MLP slots are the default: the base was exported again."""
    output, _, _, _ = build_mlp_adapter(tmp_path, seven=False, base_mlp=False)

    problems = check_adapter_file(read_adapter(output), make_mlp_base(mlp=True))

    assert any("slots missing" in p for p in problems)
    assert any(
        "written for a base with attention slots only and this base has MLP slots" in p
        and "convert litertlm --for-base" in p
        for p in problems
    )


def test_a_file_for_an_mlp_base_on_an_attention_only_base_says_to_write_it_again(tmp_path):
    output, _, _, _ = build_mlp_adapter(tmp_path, seven=False)

    problems = check_adapter_file(read_adapter(output), make_mlp_base(mlp=False))

    (advice,) = [p for p in problems if "written for a base with MLP slots" in p]
    assert "write the adapter again for this base" in advice
    assert "export the base again" not in advice


def test_a_seven_projection_file_on_an_attention_only_base_is_not_told_to_write_it_again(
    tmp_path,
):
    """convert --for-base would refuse the seven projections on this base."""
    output, _, _, _ = build_mlp_adapter(tmp_path, seven=True)

    problems = check_adapter_file(read_adapter(output), make_mlp_base(mlp=False))

    (advice,) = [p for p in problems if "written for a base with MLP slots" in p]
    assert "trained the seven projections" in advice
    assert "export the base again with convert litertlm --lora-slots" in advice
    assert "--adapter-targets attention" in advice
    assert "write the adapter again" not in advice


def test_a_geometry_without_an_mlp_slot_set_gets_slot_lines_and_no_advice(tmp_path):
    """slot_shapes refuses MLP slots where the MLP cannot be sized; no advice, no exception."""
    import dataclasses

    output, _, _, _ = build_mlp_adapter(tmp_path, seven=False, base_mlp=False)
    base = make_mlp_base(mlp=False)
    no_mlp = dataclasses.replace(MLP1, intermediate_size=None)
    base = {**base, "geometry": no_mlp.as_dict(), "rank": 8}

    problems = check_adapter_file(read_adapter(output), base)

    assert problems
    assert not any("written for a base" in p for p in problems)


def test_the_advice_comes_before_the_slot_lines_a_report_may_cut(tmp_path):
    output, _, _, _ = build_mlp_adapter(tmp_path, seven=False, base_mlp=False)

    problems = check_adapter_file(read_adapter(output), make_mlp_base(mlp=True))

    advice = next(i for i, p in enumerate(problems) if "written for a base" in p)
    first_slots = next(i for i, p in enumerate(problems) if "slots missing" in p)
    assert advice < first_slots


@pytest.mark.parametrize("keep", [0, 2], ids=["empty", "partial"])
@pytest.mark.parametrize("base_mlp", [True, False], ids=["mlp-base", "attention-base"])
def test_a_broken_file_is_not_said_to_be_written_for_another_base(tmp_path, keep, base_mlp):
    """Only a file whose slots are exactly the other kind's is told which base it was for."""
    import dataclasses

    output, _, _, _ = build_mlp_adapter(tmp_path, seven=False, base_mlp=not base_mlp)
    whole = read_adapter(output)
    broken = dataclasses.replace(whole, tensors=dict(list(whole.tensors.items())[:keep]))

    problems = check_adapter_file(broken, make_mlp_base(mlp=base_mlp))

    assert any("slots missing" in p for p in problems)
    assert not any("written for a base" in p for p in problems)


def test_a_file_for_its_own_kind_of_base_gets_no_advice(tmp_path):
    output, base, _, _ = build_mlp_adapter(tmp_path, seven=True)

    problems = check_adapter_file(read_adapter(output), base)

    assert not any("write the adapter again" in p for p in problems)


def test_an_mlp_twin_for_an_attention_only_base_is_refused(tmp_path):
    """A twin exported with the new default beside an attention-only base."""
    where = tmp_path / "adapter"
    where.mkdir()
    lora_file, base, _, _ = build_mlp_adapter(where, seven=False, base_mlp=False)
    twin = tmp_path / "twin.litertlm"
    twin.write_bytes(b"float")
    job = lora_job(tmp_path, lora_file, [base], float_twin=twin)
    job.export_env.sections[str(twin.absolute())] = [{**make_mlp_base(mlp=True), "recipe": "none"}]

    detail = _refusal(check_lora(job))

    assert "the float twin has MLP slots and the base attention slots only" in detail
