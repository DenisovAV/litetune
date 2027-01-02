"""int4 by GPTQ: the arithmetic (`gptq_core`), the calibration source and the convert path.

`gptq_core` runs for real with the host interpreter's numpy. The GPTQ and comparison scripts
need torch and ai-edge-quantizer, which the test environment does not have, so their part of
`StageEnv.run` is faked here (`GptqFake`), on top of `test_export`'s fake exporter.
"""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from test_export import FakeToolchain, RecipeRun, request_for, toolchain  # noqa: F401

from litetune import envs, gptq_core, int4_gptq, models
from litetune.checks import Outcome
from litetune.events import Event, EventStream
from litetune.export import HUB_EXPORT_TIMEOUT_S, ExportRequest, run_export
from litetune.recipes import readback_recipe

G = gptq_core.GROUP


# ---------------------------------------------------------------------------
# gptq_core
# ---------------------------------------------------------------------------


def correlated(rows: int = 64, cols: int = 128, seed: int = 0):
    """A weight and the Hessian of inputs whose columns differ in scale and correlate."""
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 0.05, (rows, cols)).astype(np.float32)
    mix = rng.normal(0, 1, (cols, cols)) * 0.3 + np.diag(rng.uniform(0.2, 3.0, cols))
    x = rng.normal(0, 1, (4 * cols, cols)) @ mix
    return w, 2.0 / len(x) * (x.T @ x)


def test_stored_scale_keeps_a_bf16_mantissa_in_fp16():
    # 0.751953125 = 385/512 needs nine significant bits; a bf16 mantissa keeps eight.
    assert gptq_core.stored_scale(np.array([0.751953125], np.float32))[0] == np.float32(0.75)
    values = np.random.default_rng(1).uniform(1e-4, 1.0, 1000).astype(np.float32)
    once = gptq_core.stored_scale(values)
    assert np.array_equal(gptq_core.stored_scale(once), once)


def test_round_to_nearest_lands_on_the_grid():
    w, _ = correlated()
    q, s = gptq_core.rtn(w, clip=False)
    assert q.dtype == np.int8 and q.min() >= -8 and q.max() <= 7
    assert s.shape == (w.shape[0], w.shape[1] // G)
    # min-max: the largest magnitude of each group sits at +-7 steps
    first = np.abs(w[:, :G]).argmax(axis=1)
    assert np.all(np.abs(q[np.arange(w.shape[0]), first]) == 7)


def test_gptq_beats_rounding_on_the_error_the_hessian_weighs():
    w, h = correlated()
    q, s = gptq_core.gptq(w, h)
    # The same scale rule (clip search) rounded without the error feedback: what is left
    # between the two is GPTQ's update of the columns not yet quantised.
    qr, sr = gptq_core.rtn(w, clip=True)
    err_gptq = gptq_core.weighted_error(w, gptq_core.dequantize(q, s), h)
    err_rtn = gptq_core.weighted_error(w, gptq_core.dequantize(qr, sr), h)
    assert err_gptq < 0.7 * err_rtn
    assert q.min() >= -8 and q.max() <= 7


def test_gptq_carries_the_error_across_its_column_blocks():
    # Lazy column blocks are an implementation detail: the result must not depend on them,
    # which holds only if each block's error reaches the columns of the blocks after it.
    w, h = correlated(cols=256)
    hinv = gptq_core.inverse_factor(h)
    q32, s32 = gptq_core.gptq(w, h, blocksize=32, hinv=hinv)
    q128, s128 = gptq_core.gptq(w, h, blocksize=128, hinv=hinv)
    assert np.array_equal(q32, q128) and np.array_equal(s32, s128)


def test_gptq_zeroes_columns_the_inputs_never_reached():
    w, h = correlated()
    h[5, :] = 0
    h[:, 5] = 0
    q, _ = gptq_core.gptq(w, h)
    assert not q[:, 5].any()


@pytest.mark.parametrize("cols", [40, 100])
def test_a_width_without_whole_blocks_is_refused(cols):
    with pytest.raises(ValueError, match="whole blocks"):
        gptq_core.rtn(np.zeros((4, cols), np.float32))


def blocks(*rows: list[int], scale: float = 0.0625) -> tuple[np.ndarray, np.ndarray]:
    q = np.zeros((len(rows), G), np.int8)
    for i, row in enumerate(rows):
        q[i, : len(row)] = row
    return q, np.full((len(rows), 1), scale, np.float32)


def test_readback_gives_back_ordinary_blocks_exactly():
    w, h = correlated()
    q, s = gptq_core.gptq(w, h)
    q, _ = gptq_core.make_recoverable(q, s, w)
    q2, s2 = gptq_core.readback(gptq_core.dequantize(q, s))
    assert np.array_equal(gptq_core.dequantize(q2, s2), gptq_core.dequantize(q, s))


def test_readback_misreads_a_block_without_a_one_step_gap():
    # |q| in {2, 5}: the least gap is 2 steps, and 5 is not a multiple of it.
    q, s = blocks([2, -5, 2, 5])
    assert not gptq_core.readable(q, s).any()


def test_readback_misreads_a_lone_value_whose_scale_loses_bits():
    # The one non-zero value becomes the scale: 7 * 0.107421875 has more bits than bf16 keeps.
    q, s = blocks([7], scale=0.107421875)
    assert not gptq_core.readable(q, s).any()
    # A lone power of two times the scale stays exact.
    assert gptq_core.readable(*blocks([4], scale=0.107421875)).all()


def test_make_recoverable_changes_one_element_of_each_bad_block_only():
    q, s = blocks([2, -5, 2, 5], [1, 2, 3, -7], [7] + [0] * 31, scale=0.107421875)
    w = gptq_core.dequantize(q, s)
    w[2, 9] = -0.45 * 0.107421875  # the zero closest to rounding away, negative
    fixed, changed = gptq_core.make_recoverable(q, s, w)
    assert changed == 2
    assert gptq_core.readable(fixed, s).all()
    assert np.array_equal(fixed[1], q[1])
    assert (fixed[0] != q[0]).sum() == 1 and (fixed[2] != q[2]).sum() == 1
    assert fixed[2, 9] == -1


def test_make_recoverable_without_zeros_moves_the_least_level():
    q, s = blocks([2, 5] * 16)
    fixed, changed = gptq_core.make_recoverable(q, s)
    assert changed == 1 and gptq_core.readable(fixed, s).all()
    assert sorted(np.abs(fixed[0]).tolist()).count(1) == 1


def test_unpack_int4_reads_the_low_nibble_first_and_signs_it():
    raw = np.array([0x8F, 0x71], np.uint8)  # (lo, hi): (15, 8), (1, 7)
    assert gptq_core.unpack_int4(raw, 4).tolist() == [-1, -8, 1, 7]
    assert gptq_core.unpack_int4(raw, 3).tolist() == [-1, -8, 1]


def test_match_exact_pairs_one_to_one_and_names_the_rest():
    a = np.arange(64, dtype=np.float32).reshape(2, 32)
    b = a + 1
    checkpoint = {"x.weight": a, "y.weight": b, "z.weight": a * 3}
    report = gptq_core.match_exact(
        [("t0", b.copy()), ("t1", a.copy()), ("t2", a.copy()), ("t3", a + 0.5)], checkpoint
    )
    # t2 is t1 stored twice: counted once, as a duplicate, not as a second match of x
    assert [d["tensor"] for d in report["duplicates"]] == ["t2"]
    assert report["shipped"] == 3 and report["equal"] == 2
    assert [p["weight"] for p in report["pairs"]] == ["y.weight", "x.weight"]
    assert report["unmatched"][0]["tensor"] == "t3"
    assert report["unmatched"][0]["max_abs_diff"] == 0.5
    assert report["absent"] == ["z.weight"]


def test_one_checkpoint_weight_cannot_stand_for_two_different_shipped_ones():
    # k shipped where v belongs: equal to k, so it may not take k a second time.
    k = np.arange(64, dtype=np.float32).reshape(2, 32)
    v = k * 2
    report = gptq_core.match_exact([("k", k), ("v-slot", k.copy())], {"k.weight": k, "v.weight": v})
    verdict = int4_gptq.judge(report | {"not_int4_block32": []})
    assert not verdict.passed and "v.weight" in verdict.detail


def test_a_checkpoint_weight_is_taken_once_even_by_values_equal_but_not_identical():
    # -0.0 equals 0.0 but is other bytes: not a duplicate, and still not a second match of x.
    a = np.zeros((2, 32), dtype=np.float32)
    a[0, 1] = 0.5
    negative_zero = a.copy()
    negative_zero[1, 3] = -0.0
    report = gptq_core.match_exact(
        [("t0", a), ("t1", negative_zero)], {"x.weight": a, "y.weight": a + 1}
    )
    assert report["equal"] == 1 and report["unmatched"][0]["tensor"] == "t1"


def test_two_equal_checkpoint_weights_shipped_twice_are_both_matched():
    # Two distinct weights GPTQ wrote with equal values, and a bundle holding both: correct.
    a = np.arange(64, dtype=np.float32).reshape(2, 32)
    report = gptq_core.match_exact(
        [("t0", a.copy()), ("t1", a.copy())], {"x.weight": a, "y.weight": a.copy()}
    )
    assert report["equal"] == 2 and report["duplicates"] == [] and report["absent"] == []
    assert int4_gptq.judge(report | {"not_int4_block32": []}).passed


def test_two_checkpoint_weights_with_equal_values_are_each_matched_once():
    a = np.arange(64, dtype=np.float32).reshape(2, 32)
    report = gptq_core.match_exact([("t0", a.copy())], {"x.weight": a, "y.weight": a.copy()})
    # the bundle stored one tensor for both: one of the two is absent, and that is said
    assert report["equal"] == 1 and len(report["absent"]) == 1


def test_saved_keys_are_found_by_value_whatever_transformers_named_them():
    keys, missing = gptq_core.keys_by_value(
        {"model.layers.0.q_proj": "d1", "model.layers.0.k_proj": "d2", "lm_head": "d3"},
        [
            ("model.language_model.layers.0.q_proj.weight", "d1"),
            ("model.language_model.embed_tokens.weight", "dx"),
            ("lm_head.weight", "d3"),
        ],
    )
    assert keys == ["model.language_model.layers.0.q_proj.weight", "lm_head.weight"]
    assert missing == ["model.layers.0.k_proj"]


def test_weights_with_equal_values_take_one_saved_key_each():
    keys, missing = gptq_core.keys_by_value(
        {"a": "d", "b": "d"}, [("a.weight", "d"), ("b.weight", "d"), ("c.weight", "d")]
    )
    assert keys == ["a.weight", "b.weight"] and missing == []


# ---------------------------------------------------------------------------
# Within a layer, in order
# ---------------------------------------------------------------------------


def test_only_the_language_model_s_weights_are_gptq_s():
    """Gemma 4 E2B: the decoder stack sits in `model.language_model`; the towers beside it
    are exported into no text bundle."""
    owner = "model.language_model"
    assert gptq_core.within("model.language_model.layers.0.mlp.down_proj", owner)
    assert gptq_core.within("model.language_model", owner)
    assert not gptq_core.within(
        "model.audio_tower.layers.0.feed_forward1.ffw_layer_1.linear", owner
    )
    assert not gptq_core.within(
        "model.vision_tower.encoder.layers.0.self_attn.q_proj.linear", owner
    )
    assert not gptq_core.within("model.language_model_extra.proj", owner)
    # A text-only model whose stack hangs off the root keeps every weight.
    assert gptq_core.within("model.layers.0.self_attn.q_proj", "")


def _on_grid(seed: int = 0, rows: int = 16, cols: int = 64):
    """A weight GPTQ could have written: integers the readback reads back, and their scales."""
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 0.05, (rows, cols)).astype(np.float32)
    q, s = gptq_core.rtn(w)
    q, _ = gptq_core.make_recoverable(q, s, w)
    return q, s


GRANITE_FOLDS = [{"key": "residual_multiplier", "factor": 0.22, "modules": ["o_proj", "down_proj"]}]


def _folded(scale: float, seed: int = 0):
    q, s = _on_grid(seed)
    written = gptq_core.dequantize(q, s)
    return written, gptq_core.dequantize(q, gptq_core.stored_scale(np.float32(scale) * s))


def test_a_declared_fold_is_gptq_s_integers_at_the_declared_constant():
    """Granite: the exporter folds the residual multiplier into o_proj and down_proj, so the
    bundle holds GPTQ's integers at scales that constant times GPTQ's."""
    written, folded = _folded(0.22)
    report = gptq_core.match_exact(
        [("o_proj", folded)], {"model.layers.0.self_attn.o_proj.weight": written}, GRANITE_FOLDS
    )
    assert report["equal"] == report["shipped"] == report["written_matched"] == 1
    assert report["unmatched"] == [] and report["absent"] == []
    ((scaled),) = report["scaled"]
    assert scaled["weight"] == "model.layers.0.self_attn.o_proj.weight"
    assert abs(scaled["factor"] - 0.22) < 0.22 * gptq_core.SCALE_FACTOR_TOLERANCE
    verdict = int4_gptq.judge(report)
    assert verdict.passed and "multiplied by a constant (0.2" in verdict.detail


def test_a_weight_with_its_scales_halved_and_no_fold_declared_fails():
    """Qwen: nothing folded in, so a q_proj with GPTQ's integers and halved scales is a broken
    export, not a fold."""
    written, folded = _folded(0.5)
    report = gptq_core.match_exact(
        [("q_proj", folded)], {"model.layers.0.self_attn.q_proj.weight": written}
    )
    assert report["scaled"] == [] and len(report["unmatched"]) == 1
    assert not int4_gptq.judge(report).passed


def test_a_fold_into_a_module_it_does_not_name_fails():
    written, folded = _folded(0.22)
    report = gptq_core.match_exact(
        [("q_proj", folded)], {"model.layers.0.self_attn.q_proj.weight": written}, GRANITE_FOLDS
    )
    assert report["scaled"] == [] and len(report["unmatched"]) == 1


def test_a_constant_other_than_the_declared_one_fails():
    """Granite with its o_proj at 0.25 times GPTQ's where its config says 0.22."""
    written, folded = _folded(0.25)
    report = gptq_core.match_exact(
        [("o_proj", folded)], {"model.layers.0.self_attn.o_proj.weight": written}, GRANITE_FOLDS
    )
    assert report["scaled"] == [] and len(report["unmatched"]) == 1


@pytest.mark.parametrize(
    "config, folds",
    [
        ({"residual_multiplier": 0.22}, GRANITE_FOLDS),
        ({"text_config": {"residual_multiplier": 0.22}}, GRANITE_FOLDS),
        ({"residual_multiplier": 1.0}, []),
        ({"residual_multiplier": True}, []),
        ({"model_type": "qwen3"}, []),
    ],
)
def test_the_folds_a_config_declares(config, folds):
    assert gptq_core.declared_folds(config) == folds


def test_other_integers_at_a_constant_multiple_are_no_match():
    q, s = _on_grid()
    other = q.copy()
    other[0, 0] = 7 if other[0, 0] != 7 else 6
    folded = gptq_core.dequantize(other, gptq_core.stored_scale(np.float32(0.22) * s))
    report = gptq_core.match_exact(
        [("o", folded)], {"x.o_proj.weight": gptq_core.dequantize(q, s)}, GRANITE_FOLDS
    )
    assert report["scaled"] == [] and len(report["unmatched"]) == 1
    assert not int4_gptq.judge(report).passed


def test_scales_that_are_no_single_constant_multiple_are_no_match():
    q, s = _on_grid()
    factors = np.where(np.arange(s.shape[1]) % 2 == 0, 0.22, 0.25).astype(np.float32)
    folded = gptq_core.dequantize(q, gptq_core.stored_scale(s * factors[None, :]))
    report = gptq_core.match_exact(
        [("o", folded)], {"x.o_proj.weight": gptq_core.dequantize(q, s)}, GRANITE_FOLDS
    )
    assert report["scaled"] == [] and len(report["unmatched"]) == 1


def test_scales_that_no_one_constant_rounds_to_are_no_match():
    """Codex's counterexample: equal GPTQ scales cannot become two different stored scales
    under one constant, however close both are to half of them."""
    q = np.ones((1, 64), np.int8)
    written = (q, np.array([[1.0, 1.0]], np.float32))
    shipped = (q, np.array([[0.498046875, 0.501953125]], np.float32))
    assert gptq_core.scaled_match(shipped, written, 0.5) is None
    assert gptq_core.scaled_match((q, np.array([[0.5, 0.5]], np.float32)), written, 0.5) == (
        pytest.approx(0.5, rel=2**-8)
    )


def test_a_stored_scale_at_a_power_of_two_rounds_from_the_finer_binade_below():
    """bf16's spacing halves below a power of two: 0.4985 rounds to 0.498046875, not to 0.5,
    so no one constant takes GPTQ scales 1.0 and 1.0005 to 0.5 and 0.498046875."""
    q = np.ones((1, 64), np.int8)
    written = (q, np.array([[1.0, 1.0005]], np.float32))
    shipped = (q, np.array([[0.5, 0.498046875]], np.float32))
    assert gptq_core.scaled_match(shipped, written, 0.4987) is None


def test_a_block_of_zeros_says_nothing_of_the_constant():
    q, s = _on_grid()
    q = q.copy()
    q[:, :32] = 0  # the first block of every row: no integer to read its scale by
    s = s.copy()
    folded_scales = gptq_core.stored_scale(np.float32(0.25) * s)
    folded_scales[:, 0] = 123.0  # whatever the converter left there
    factor = gptq_core.scaled_match((q, folded_scales), (q, s), 0.25)
    assert factor == pytest.approx(0.25, rel=2**-8)


def test_a_weight_32_does_not_divide_stays_unmatched():
    odd = np.ones((4, 48), np.float32)
    report = gptq_core.match_exact(
        [("odd", odd)], {"x.o_proj.weight": np.zeros((4, 48), np.float32)}, GRANITE_FOLDS
    )
    assert len(report["unmatched"]) == 1 and report["scaled"] == []


def test_scales_off_by_their_rounding_alone_are_no_constant_folded_in():
    """A factor within the tolerance of 1 is a readback gone wrong, never accepted."""
    q, s = _on_grid()
    nudged = gptq_core.dequantize(q, gptq_core.stored_scale(np.float32(1.004) * s))
    assert (
        gptq_core.scaled_match(
            gptq_core.readback(nudged), gptq_core.readback(gptq_core.dequantize(q, s)), 1.004
        )
        is None
    )
    zeros = np.zeros_like(q)
    assert gptq_core.scaled_match((zeros, s), (zeros, s), 0.5) is None


def test_the_output_projection_is_kept_beside_the_decoder_and_the_towers_left_out():
    names = [
        "model.language_model.layers.0.self_attn.q_proj",
        "model.language_model.per_layer_model_projection",
        "model.audio_tower.layers.0.feed_forward1.ffw_layer_1.linear",
        "model.embed_vision.embedding_projection",
        "lm_head",
    ]
    kept, outside = gptq_core.language_model_weights(names, "model.language_model", "lm_head")
    assert kept == {names[0], names[1], "lm_head"} and outside == 2
    # Gemma 3 or Qwen: the stack under `model`, the head at the root.
    kept, outside = gptq_core.language_model_weights(
        ["model.layers.0.mlp.down_proj", "lm_head"], "model", "lm_head"
    )
    assert kept == {"model.layers.0.mlp.down_proj", "lm_head"} and outside == 0
    kept, _ = gptq_core.language_model_weights(["lm_head"], "model", None)
    assert kept == set()


def test_weights_reading_one_input_are_grouped_in_forward_order():
    groups = gptq_core.in_groups(
        ["q", "k", "v", "o", "gate", "up", "down"],
        {"q": 1, "k": 1, "v": 1, "o": 2, "gate": 3, "up": 3, "down": 4},
    )
    assert groups == [["q", "k", "v"], ["o"], ["gate", "up"], ["down"]]


def test_each_group_is_measured_after_the_groups_before_it_are_quantised():
    events: list[str] = []
    gptq_core.sequential(
        [["q", "k", "v"], ["o"]],
        lambda names: events.append("measure " + names[0]) or names[0],
        lambda names, h: events.append(f"quantise {','.join(names)} with {h}"),
    )
    assert events == ["measure q", "quantise q,k,v with q", "measure o", "quantise o with o"]


# ---------------------------------------------------------------------------
# Calibration source
# ---------------------------------------------------------------------------


def tuned(tmp_path: Path, data: str | None = "train.jsonl", model_dir: str | None = None) -> Path:
    """A checkpoint as `tune` leaves it: <out>/model/litetune.json and <out>/tune.json."""
    out = tmp_path / "tuned"
    model = out / "model"
    model.mkdir(parents=True)
    (model / "litetune.json").write_text("{}", encoding="utf-8")
    request: dict = {"model_dir": model_dir or str(model)}
    if data is not None:
        request["data"] = data
    (out / "tune.json").write_text(json.dumps({"request": request}), encoding="utf-8")
    return model


def test_calibration_from_the_tune_record(tmp_path):
    split = tmp_path / "train.jsonl"
    split.write_text("{}\n", encoding="utf-8")
    model = tuned(tmp_path, data=str(split))
    source = int4_gptq.calibration_source(str(model), None)
    assert source.path == split and source.origin == int4_gptq.FROM_TUNE


def test_a_relative_recorded_split_is_read_beside_the_record(tmp_path):
    model = tuned(tmp_path, data="split.jsonl")
    (model.parent / "split.jsonl").write_text("{}\n", encoding="utf-8")
    source = int4_gptq.calibration_source(str(model), None)
    assert source.path == model.parent / "split.jsonl"


def test_a_relative_recorded_split_is_never_read_from_the_working_directory(tmp_path, monkeypatch):
    model = tuned(tmp_path, data="split.jsonl")
    elsewhere = tmp_path / "another-project"
    elsewhere.mkdir()
    (elsewhere / "split.jsonl").write_text("{}\n", encoding="utf-8")
    monkeypatch.chdir(elsewhere)
    source = int4_gptq.calibration_source(str(model), None)
    assert source.path is None and "not on this machine" in source.detail


def test_the_calibration_record_carries_the_file_digest(tmp_path):
    split = tmp_path / "train.jsonl"
    split.write_bytes(b'{"prompt": "p"}\n')
    model = tuned(tmp_path, data=str(split))
    shown = int4_gptq.calibration_source(str(model), None).as_dict()
    assert shown["path"] == str(split)
    assert shown["sha256"] == "sha256:" + hashlib.sha256(b'{"prompt": "p"}\n').hexdigest()


def test_the_rendering_comes_from_tunes_own_config(tmp_path):
    model = tuned(tmp_path)
    tools = [{"type": "function", "function": {"name": "f"}}]
    (model.parent / "train_config.json").write_text(
        json.dumps(
            {
                "model_dir": str(model),
                "prompt_mode": "runtime_rendered",
                "tools": tools,
                "call_probe": {"name": "probe", "text": "call:probe{}"},
            }
        ),
        encoding="utf-8",
    )
    shown = int4_gptq.rendering_of(str(model), "prerendered")
    assert shown["runtime_rendered"] is True and shown["tools"] == tools
    assert shown["call_probe"] == {"name": "probe", "text": "call:probe{}"}
    assert shown["source"] == "train_config.json"


def test_without_tunes_config_the_recorded_mode_renders(tmp_path):
    model = tuned(tmp_path)
    shown = int4_gptq.rendering_of(str(model), "prerendered")
    assert shown["runtime_rendered"] is False and shown["tools"] is None
    assert int4_gptq.rendering_of("Qwen/Qwen3-0.6B", None)["runtime_rendered"] is None


def test_the_flag_wins_over_the_record(tmp_path):
    split = tmp_path / "train.jsonl"
    split.write_text("{}\n", encoding="utf-8")
    model = tuned(tmp_path, data=str(split))
    given = tmp_path / "other.jsonl"
    source = int4_gptq.calibration_source(str(model), given)
    assert source.path == given.absolute() and source.origin == int4_gptq.FROM_FLAG


@pytest.mark.parametrize(
    ("data", "model_dir", "said"),
    [
        ("missing.jsonl", None, "not on this machine"),
        (None, None, "records no training data"),
        ("train.jsonl", "/elsewhere/other-model", "not of"),
    ],
)
def test_no_calibration_when_the_record_does_not_lead_to_a_split(tmp_path, data, model_dir, said):
    model = tuned(tmp_path, data=data, model_dir=model_dir)
    (tmp_path / "train.jsonl").write_text("{}\n", encoding="utf-8")
    source = int4_gptq.calibration_source(str(model), None)
    assert source.path is None and source.origin is None
    assert said in source.detail and "--calibration-data" in source.detail


def test_no_calibration_for_a_checkpoint_tune_did_not_write(tmp_path):
    source = int4_gptq.calibration_source("Qwen/Qwen3-0.6B", None)
    assert source.path is None and "litetune.json" in source.detail


@pytest.mark.parametrize(
    "flags, carried",
    [
        (("--task=image_text_to_text", "--export_vision_encoder=True"), True),
        (("--task=multimodal_lm", "--export_audio_encoder=True"), True),
        (("--export_audio_encoder=True", "--export_vision_encoder=False"), True),
        (("--export_vision_encoder=False",), False),
        (("--export-vision-encoder=1",), True),
        (("--export_audio_encoder",), True),
        (("--export_vision_encoder=True", "--export_vision_encoder=False"), False),
        ((), False),
    ],
)
def test_the_bundle_carries_encoders_by_its_flags(request_for, flags, carried):  # noqa: F811
    plan = request_for(("int4",), extra_flags=flags)
    assert plan.exports_encoders is carried


# ---------------------------------------------------------------------------
# The bundle check's verdict
# ---------------------------------------------------------------------------


def test_judge_fails_a_bundle_with_nothing_to_compare():
    assert not int4_gptq.judge({"shipped": 0, "equal": 0, "unmatched": []}).passed


def test_judge_fails_a_bundle_with_one_foreign_weight():
    verdict = int4_gptq.judge(
        {
            "shipped": 3,
            "equal": 2,
            "unmatched": [{"tensor": "t", "closest": "w", "max_abs_diff": 1}],
        }
    )
    assert not verdict.passed and "1 of 3" in verdict.detail


def test_judge_passes_a_bundle_whose_weights_all_match():
    verdict = int4_gptq.judge(
        {"shipped": 3, "equal": 3, "unmatched": [], "absent": [], "pairs": [1, 2, 3]}
    )
    assert verdict.passed and "pairs" not in verdict.observed


def test_judge_fails_a_bundle_missing_a_weight_gptq_wrote():
    verdict = int4_gptq.judge(
        {"shipped": 2, "equal": 2, "unmatched": [], "absent": ["model.layers.0.v_proj.weight"]}
    )
    assert not verdict.passed and "v_proj" in verdict.detail


def test_judge_fails_a_fully_connected_weight_left_off_the_int4_grid():
    verdict = int4_gptq.judge(
        {
            "shipped": 3,
            "equal": 3,
            "unmatched": [],
            "absent": [],
            "not_int4_block32": [{"tensor": "lm_head", "type": 9}],
        }
    )
    assert not verdict.passed and "not int4" in verdict.detail


MATCHED = {"shipped": 2, "equal": 2, "unmatched": [], "absent": []}


def test_judge_fails_a_weight_two_signatures_read_differently():
    verdict = int4_gptq.judge(MATCHED | {"readings_differ": [{"tensor": "head2x"}]})
    assert not verdict.passed and "(first: head2x)" in verdict.detail


def test_judge_fails_a_shared_table_expected_and_no_lookup_in_the_model():
    verdict = int4_gptq.judge(MATCHED | {"shared_table_expected": True, "lookup_tables": []})
    assert not verdict.passed and "has no embedding lookup" in verdict.detail


def test_judge_fails_one_lookup_of_two_with_a_table_of_its_own():
    tables = [
        {"tensor": "a", "type": 17, "shares_projection": True},
        {"tensor": "b", "type": 9, "shares_projection": False},
    ]
    verdict = int4_gptq.judge(MATCHED | {"shared_table_expected": True, "lookup_tables": tables})
    assert not verdict.passed and "1 of its 2 embedding lookups" in verdict.detail
    assert "(first: b)" in verdict.detail


def test_judge_passes_lookups_that_all_read_the_projections_table():
    tables = [{"tensor": "a", "type": 17, "shares_projection": True}] * 2
    verdict = int4_gptq.judge(MATCHED | {"shared_table_expected": True, "lookup_tables": tables})
    assert verdict.passed and "(2 lookup tables, stored once)" in verdict.detail


@pytest.mark.parametrize(
    ("method", "head", "shared"),
    [
        ("gptq", {"tied": True, "untied": False, "shared_table": True}, True),
        ("gptq", {"tied": True, "untied": True, "shared_table": False}, False),
        ("gptq", {"tied": False}, False),
        ("gptq", None, False),
        ("round_to_nearest", {"shared_table": True}, False),
    ],
)
def test_the_table_is_shared_only_where_gptq_put_a_tied_one_on_the_grid(method, head, shared):
    weights = int4_gptq.Int4Weights(method=method, report={"head": head} if head else {})
    assert weights.shared_table is shared


# ---------------------------------------------------------------------------
# The convert path, with the GPTQ and comparison scripts faked
# ---------------------------------------------------------------------------


class GptqFake:
    """`StageEnv.run` for the GPTQ and comparison scripts; the rest goes to `FakeToolchain`."""

    def __init__(self, exporter: FakeToolchain) -> None:
        self.toolchain = exporter
        self.gptq_runs: list[dict] = []
        self.compares: list[dict] = []
        self.gptq_returncode = 0
        self.gptq_raises: BaseException | None = None
        # What a GPTQ step that exits non-zero says on stderr.
        self.gptq_stderr = "Traceback\nBoom"
        self.gptq_report: dict = {
            "method": "gptq",
            "rows": 256,
            "tokens": 1000,
            "layers_gptq": 3,
            "layers_rounded": [],
            "on_grid": ["model.language_model.layers.0.q_proj.weight"],
            "seconds": 1.0,
            "peak_rss_bytes": 1,
        }
        self.write_checkpoint = True
        self.compare_report: dict = {
            "shipped": 3,
            "equal": 3,
            "unmatched": [],
            "absent": [],
            "pairs": [],
        }
        self.compare_raises: BaseException | None = None
        self.compare_timeouts: list[int | None] = []
        self.partial_checkpoint = False
        # What the step writes to the progress file its spec names, a line each.
        self.progress_lines: list[str] = []

    def __call__(self, args, timeout: int = 3600, **kwargs) -> subprocess.CompletedProcess:
        if args[0] == "python" and Path(args[1]).name == "litetune_gptq.py":
            spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
            self.gptq_runs.append(spec | {"timeout": timeout})
            if spec.get("progress_out") and self.progress_lines:
                Path(spec["progress_out"]).write_text(
                    "".join(line + "\n" for line in self.progress_lines), encoding="utf-8"
                )
            if self.partial_checkpoint:
                Path(spec["out"]).mkdir(parents=True)
                (Path(spec["out"]) / "model.safetensors").write_bytes(b"half")
            if self.gptq_raises is not None:
                raise self.gptq_raises
            if self.gptq_returncode:
                code = self.gptq_returncode
                return subprocess.CompletedProcess(args, code, "", self.gptq_stderr)
            if self.write_checkpoint and self.gptq_report.get("method") == "gptq":
                Path(spec["out"]).mkdir(parents=True)
                (Path(spec["out"]) / "config.json").write_text("{}", encoding="utf-8")
            Path(args[3]).write_text(json.dumps(self.gptq_report), encoding="utf-8")
            return subprocess.CompletedProcess(args, 0, "", "")
        if args[0] == "python" and Path(args[1]).name == "litetune_int4_compare.py":
            self.compares.append(json.loads(Path(args[2]).read_text(encoding="utf-8")))
            self.compare_timeouts.append(timeout)
            if self.compare_raises is not None:
                raise self.compare_raises
            Path(args[3]).write_text(json.dumps(self.compare_report), encoding="utf-8")
            return subprocess.CompletedProcess(args, 0, "", "")
        return self.toolchain(args, timeout, **kwargs)


@pytest.fixture
def gptq_fake(toolchain, monkeypatch) -> GptqFake:  # noqa: F811
    fake = GptqFake(toolchain)
    monkeypatch.setattr(envs.StageEnv, "run", fake)
    return fake


@pytest.fixture
def split(tmp_path) -> Path:
    path = tmp_path / "train.jsonl"
    path.write_text('{"prompt": "p", "completion": "c"}\n', encoding="utf-8")
    return path


def gptq_request(request_for, split, recipes=("int4",)) -> ExportRequest:  # noqa: F811
    return request_for(recipes, gptq=True, calibration_data=split)


def test_int4_exports_gptq_weights_with_the_readback_rules(gptq_fake, request_for, split):  # noqa: F811
    result = run_export(gptq_request(request_for, split))
    (export,) = result.exports
    assert export.ok, export.check.detail
    (call,) = gptq_fake.toolchain.exports
    flags = dict(a.removeprefix("--").split("=", 1) for a in call.argv[2:] if "=" in a)
    assert flags["model"] == gptq_fake.gptq_runs[0]["out"]
    assert flags["quantization_recipe"] == str(readback_recipe("int4"))
    assert export.toolchain_recipe == "readback_dynamic_wi4b32_emb8_afp32.json"
    # The head is left to the readback rules' int8, and the bundle check holds it to that.
    assert gptq_fake.gptq_runs[0]["head_int8"] is True
    assert export.int4 is not None and export.int4["method"] == "gptq"
    assert export.int4["bundle_check"]["passed"] is True
    assert "by GPTQ on 256 calibration rows" in export.check.detail
    assert gptq_fake.gptq_runs[0]["data"] == str(split)
    assert export.as_dict()["int4"]["calibration"]["origin"] == int4_gptq.FROM_FLAG


@pytest.mark.parametrize("int4", ["dynamic_wi4b32_afp32", "int4"])
def test_gptq_runs_for_the_int4_recipe_alone_and_its_checkpoint_is_removed(
    gptq_fake,
    request_for,  # noqa: F811
    split,
    int4,
):
    # Two int4 recipes of one head policy are one (`int4` is `dynamic_wi4b32_emb8_afp32`), and
    # of two policies are refused: GPTQ serves one int4 recipe a convert.
    result = run_export(gptq_request(request_for, split, (int4, "dynamic_wi8_afp32")))
    assert all(e.ok for e in result.exports)
    assert len(gptq_fake.gptq_runs) == 1
    assert len(gptq_fake.compares) == 1
    assert result.exports[1].int4 is None and "int4" not in result.exports[1].as_dict()
    assert not Path(gptq_fake.gptq_runs[0]["out"]).exists()


def test_a_bundle_without_the_gptq_weights_fails_loudly(gptq_fake, request_for, split):  # noqa: F811
    gptq_fake.compare_report = {
        "shipped": 2,
        "equal": 1,
        "unmatched": [{"tensor": "t", "closest": "a.weight", "max_abs_diff": 0.01}],
    }
    result = run_export(gptq_request(request_for, split))
    (export,) = result.exports
    assert export.check.outcome is Outcome.FAILED
    assert "does not hold the int4 weights GPTQ wrote" in export.check.detail
    assert export.artifact is None
    assert len(gptq_fake.toolchain.exports) == 1  # no rounded export in its place


def test_a_refused_readback_fails_the_recipe_and_is_not_exported_again_rounded(
    gptq_fake,
    request_for,  # noqa: F811
    split,
):
    gptq_fake.toolchain.runs = {
        str(readback_recipe("int4")): RecipeRun(returncode=1, stderr="RuntimeError: recover")
    }
    result = run_export(gptq_request(request_for, split))
    (export,) = result.exports
    assert export.check.outcome is Outcome.FAILED and result.outcome is Outcome.FAILED
    assert len(gptq_fake.toolchain.exports) == 1  # nothing exported again in GPTQ's place
    assert export.check.detail.startswith("int4 weights could not be computed by GPTQ: ")
    assert "exited 1: RuntimeError: recover" in export.check.detail
    assert export.artifact is None
    assert not any("rounded to nearest" in line for line in result.limitations)


def test_an_export_of_gptq_weights_out_of_memory_is_not_repeated_rounded(
    gptq_fake,
    request_for,  # noqa: F811
    split,
):
    gptq_fake.toolchain.runs = {
        str(readback_recipe("int4")): RecipeRun(
            returncode=1, writes=(), stderr="Traceback\nMemoryError: Unable to allocate 2.0 GiB"
        )
    }
    result = run_export(gptq_request(request_for, split))
    (export,) = result.exports
    assert export.check.outcome is Outcome.UNCHECKED
    assert "ran out of memory or disk (exit 1)" in export.check.detail
    assert len(gptq_fake.toolchain.exports) == 1 and export.artifact is None
    assert not any("rounded to nearest" in line for line in result.limitations)


def test_a_gptq_step_that_reports_failing_on_the_way_exports_nothing(gptq_fake, request_for, split):  # noqa: F811
    gptq_fake.gptq_report = {
        "method": "gptq_unfinished",
        "reason": "the checkpoint did not load as a causal LM: MemoryError: ",
    }
    result = run_export(gptq_request(request_for, split))
    int4 = refused_for_want_of_gptq(result, gptq_fake)
    assert int4["reason"].startswith("the checkpoint did not load as a causal LM: MemoryError")
    assert int4["report"] is not None and not gptq_fake.toolchain.exports


@pytest.mark.parametrize(
    "text, said",
    [
        ("Traceback\nMemoryError", True),
        ("RuntimeError: DefaultCPUAllocator: can't allocate memory: you tried 9 GB", True),
        ("torch.OutOfMemoryError: CUDA out of memory.", True),
        ("OSError: [Errno 28] No space left on device", True),
        (
            "terminate called after throwing an instance of 'std::bad_alloc'\n"
            "  what():  std::bad_alloc",
            True,
        ),
        ("OSError: [WinError 8] Not enough memory resources are available", True),
        ("OSError: [WinError 112] There is not enough space on the disk", True),
        ("OSError: [Errno 122] Disk quota exceeded", True),
        # Wrapped: the resource failure is an earlier exception of the chain, both forms.
        (
            'Traceback (most recent call last):\n  File "x.py", line 3, in save\nMemoryError\n'
            "\nThe above exception was the direct cause of the following exception:\n\n"
            'Traceback (most recent call last):\n  File "x.py", line 9, in main\n'
            "RuntimeError: conversion failed",
            True,
        ),
        (
            'Traceback (most recent call last):\n  File "x.py", line 3, in save\n'
            "OSError: [Errno 28] Sin espacio en el dispositivo\n"
            "\nDuring handling of the above exception, another exception occurred:\n\n"
            'Traceback (most recent call last):\n  File "x.py", line 9, in main\n'
            "RuntimeError: conversion failed",
            True,
        ),
        # A chain of refusals, nothing about memory or disk.
        (
            'Traceback (most recent call last):\n  File "x.py", line 3, in r\n'
            "KeyError: 'q_proj'\n"
            "\nThe above exception was the direct cause of the following exception:\n\n"
            'Traceback (most recent call last):\n  File "x.py", line 9, in main\n'
            "ValueError: readback refused a weight",
            False,
        ),
        # A frame's source line holds the words; it is indented, not an exception.
        (
            'Traceback (most recent call last):\n  File "x.py", line 3, in r\n'
            '    raise ValueError("out of memory is not this")\n'
            "ValueError: readback refused a weight",
            False,
        ),
        ("ValueError: readback refused a weight", False),
        # A path holding the words, before the line that names the failure.
        ("loading /models/out of memory/model.bin\nValueError: readback refused a weight", False),
        (
            "loading /models/out of memory/model.bin\nTraceback (most recent call last):\n"
            '  File "x.py", line 1, in <module>\nValueError: readback refused a weight',
            False,
        ),
        # A warning printed after the traceback does not hide the failure it names.
        (
            'Traceback (most recent call last):\n  File "x.py", line 1, in <module>\nMemoryError\n'
            "/usr/lib/python3.12/multiprocessing/resource_tracker.py:254: UserWarning: "
            "resource_tracker: There appear to be 1 leaked semaphore objects",
            True,
        ),
        ("", False),
    ],
)
def test_out_of_memory_or_disk_is_told_from_a_refusal(text, said):
    assert int4_gptq.exhausted(text) is said


def test_the_gptq_script_tells_the_machine_s_failures_from_the_checkpoint_s(gptq_script_module):
    failure = gptq_script_module.resource_failure
    assert failure(MemoryError())
    assert failure(OSError(28, "No space left on device"))
    assert failure(OSError(12, "Cannot allocate memory"))
    assert failure(RuntimeError("DefaultCPUAllocator: can't allocate memory: you tried 9 GB"))
    assert not failure(ValueError("Unrecognized configuration class for AutoModelForCausalLM"))
    assert not failure(OSError(2, "No such file or directory"))
    assert failure(OSError(28, "localised wording"))  # by errno, whatever the words
    assert failure(OSError(122, "localised wording"))  # EDQUOT
    # An OSError is judged by its code: its file name may hold any words.
    assert not failure(FileNotFoundError(2, "No such file", "/models/out of memory/config.json"))
    winerror = OSError(22, "localised wording")
    winerror.winerror = 8  # ERROR_NOT_ENOUGH_MEMORY, as Windows sets it
    assert failure(winerror)
    # Raised from one: a loader that wraps the allocator's failure in its own exception.
    try:
        try:
            raise MemoryError()
        except MemoryError as inner:
            raise ValueError("could not load the weights") from inner
    except ValueError as outer:
        assert failure(outer)


@pytest.mark.parametrize(
    "raised, method",
    [
        (MemoryError(), "gptq_unfinished"),
        (
            RuntimeError("DefaultCPUAllocator: can't allocate memory: you tried 9 GB"),
            "gptq_unfinished",
        ),
        (ValueError("Unrecognized configuration class"), "round_to_nearest"),
        # A file cut short: its JSON does not parse, which is this run's, not the checkpoint's.
        (json.JSONDecodeError("Expecting value", "{", 1), "gptq_unfinished"),
        (OSError(122, "Disk quota exceeded"), "gptq_unfinished"),
        # This run's, not the checkpoint's: the Hub out of reach, a package missing.
        (OSError("We couldn't connect to 'https://huggingface.co'"), "gptq_unfinished"),
        (ImportError("requires the protobuf library"), "gptq_unfinished"),
    ],
)
def test_a_load_that_fails_for_want_of_memory_is_unfinished_not_rounded(
    gptq_script_module, tmp_path, monkeypatch, raised, method
):
    """The script's own sorting: the machine's failure is `gptq_unfinished`, which `convert`
    exports nothing for; a checkpoint that is no causal LM is GPTQ not applying."""
    import types

    class Loader:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            raise raised

    torch = types.ModuleType("torch")
    torch.manual_seed = lambda seed: None
    torch.float32 = "float32"
    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = Loader
    transformers.AutoModelForCausalLM = Loader
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    data = tmp_path / "rows.jsonl"
    data.write_text('{"prompt": "p", "completion": "c"}\n' * 20, encoding="utf-8")
    spec = tmp_path / "spec.json"
    spec.write_text(
        json.dumps({"model": "m", "data": str(data), "min_rows": 16, "rows": 256, "seed": 0}),
        encoding="utf-8",
    )
    result = tmp_path / "gptq.json"
    with pytest.raises(SystemExit):
        gptq_script_module.main(str(spec), str(result))
    report = json.loads(result.read_text(encoding="utf-8"))
    assert report["method"] == method
    assert report["reason"].startswith("the checkpoint did not load as a causal LM: ")


@pytest.mark.parametrize("may_generate", [True, False])
def test_too_few_rows_are_replaced_by_the_model_s_own_where_it_may_write_them(
    gptq_script_module, tmp_path, monkeypatch, may_generate
):
    """Three rows are too few to calibrate on: the model writes its own instead (stopped here
    at the writing, which this stand-in refuses), or, where it may not, the step rounds."""
    import types

    class Loaded:
        def eval(self):
            return self

    class Loader:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return Loaded()

    def generated_rows(*args, **kwargs):
        raise ValueError("the stand-in writes no rows")

    torch = types.ModuleType("torch")
    torch.manual_seed = lambda seed: None
    torch.float32 = "float32"
    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = Loader
    transformers.AutoModelForCausalLM = Loader
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr(gptq_script_module, "generated_rows", generated_rows)
    data = tmp_path / "rows.jsonl"
    data.write_text('{"prompt": "p", "completion": "c"}\n' * 3, encoding="utf-8")
    spec = tmp_path / "spec.json"
    generate = {"out": str(tmp_path / "generated.jsonl")} if may_generate else None
    spec.write_text(
        json.dumps(
            {
                "model": "m",
                "data": str(data),
                "min_rows": 16,
                "rows": 256,
                "seed": 0,
                "generate": generate,
                "rendering": {"runtime_rendered": True},
            }
        ),
        encoding="utf-8",
    )
    result = tmp_path / "gptq.json"
    with pytest.raises(SystemExit):
        gptq_script_module.main(str(spec), str(result))
    reason = json.loads(result.read_text(encoding="utf-8"))["reason"]
    if may_generate:
        assert reason.startswith("the model could not write its own calibration rows")
    else:
        assert reason.startswith("3 usable rows (a prompt and a completion)")


def test_a_bundle_that_carries_encoders_gets_gptq_and_its_encoder_sections_read(
    gptq_fake,
    request_for,  # noqa: F811
    split,
):
    result = run_export(
        request_for(
            ("int4",),
            gptq=True,
            calibration_data=split,
            extra_flags=("--export_vision_encoder=True",),
        )
    )
    (export,) = result.exports
    assert export.ok and export.check.caveat is None and len(gptq_fake.gptq_runs) == 1
    assert gptq_fake.compares[0]["encoders"] is True
    run_export(gptq_request(request_for, split))
    assert gptq_fake.compares[1]["encoders"] is False


@pytest.mark.parametrize("thinking", [False, None])
def test_the_model_writes_its_rows_prompted_as_training_rendered_them(
    gptq_script_module, tmp_path, monkeypatch, thinking
):
    """The reply to each sampled turn is prompted with the setting training rendered with."""
    import types

    class Model:
        def eval(self):
            return self

    class Loader:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return Model()

    handed: list = []

    def generated_rows(*args, **kwargs):
        handed.append(args[6] if len(args) > 6 else kwargs.get("enable_thinking"))
        raise ValueError("the stand-in writes no rows")

    torch = types.ModuleType("torch")
    torch.manual_seed = lambda seed: None
    torch.float32 = "float32"
    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = Loader
    transformers.AutoModelForCausalLM = Loader
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr(gptq_script_module, "generated_rows", generated_rows)
    spec = tmp_path / "spec.json"
    spec.write_text(
        json.dumps(
            {
                "model": "m",
                "data": None,
                "min_rows": 16,
                "rows": 256,
                "seed": 0,
                "generate": {"out": str(tmp_path / "generated.jsonl")},
                "rendering": {"runtime_rendered": True, "enable_thinking": thinking},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        gptq_script_module.main(str(spec), str(tmp_path / "gptq.json"))
    assert handed == [thinking]


@pytest.mark.parametrize("thinking", [False, True])
def test_generated_replies_are_prompted_with_the_setting(gptq_script_module, tmp_path, thinking):
    """The sampled user turn is rendered bare; each reply's prompt is handed the setting."""
    import contextlib
    import types

    class Tensor(list):
        def __setitem__(self, key, value):
            pass

    class Tok:
        eos_token_id = 9
        pad_token_id = 0

        def __init__(self) -> None:
            self.calls: list[dict] = []

        def apply_chat_template(self, messages, tokenize=False, **kwargs):
            self.calls.append(kwargs)
            return "<u>" + messages[0]["content"] + "</u>"

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [5]}

        def decode(self, ids, **kwargs):
            return "said"

    class Model:
        def generate(self, input_ids, **kwargs):
            return [[5, 7] for _ in input_ids]

    torch = types.SimpleNamespace(
        full=lambda shape, value, dtype=None: Tensor([0] * shape[0]),
        zeros=lambda shape, dtype=None: Tensor([0] * shape[0]),
        tensor=lambda values: values,
        long="long",
        no_grad=contextlib.nullcontext,
    )
    tok = Tok()
    gen = {"batch": 1, "max_new_prompt": 1, "max_new_completion": 1, "temperature": 1.0, "top_k": 0}
    made = gptq_script_module.generated_rows(
        tok, Model(), torch, gen, 2, str(tmp_path / "out.jsonl"), thinking
    )
    assert made == [{"prompt": "said", "completion": "said"}] * 2
    assert "enable_thinking" not in tok.calls[0]
    replies = [c for c in tok.calls if c.get("add_generation_prompt")]
    assert len(replies) == 2
    assert all(c["enable_thinking"] is thinking for c in replies)


@pytest.mark.parametrize(
    "raised, method",
    [
        (MemoryError(), "gptq_unfinished"),
        (ValueError("the chat template does not render a user turn"), "round_to_nearest"),
    ],
)
def test_rows_the_model_cannot_write_for_want_of_memory_are_unfinished(
    gptq_script_module, tmp_path, monkeypatch, raised, method
):
    import types

    class Model:
        def eval(self):
            return self

    class Loader:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return Model()

    def generated_rows(*args, **kwargs):
        raise raised

    torch = types.ModuleType("torch")
    torch.manual_seed = lambda seed: None
    torch.float32 = "float32"
    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = Loader
    transformers.AutoModelForCausalLM = Loader
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr(gptq_script_module, "generated_rows", generated_rows)
    spec = tmp_path / "spec.json"
    spec.write_text(
        json.dumps(
            {
                "model": "m",
                "data": None,
                "min_rows": 16,
                "rows": 256,
                "seed": 0,
                "generate": {"out": str(tmp_path / "generated.jsonl")},
                "rendering": {"runtime_rendered": True},
            }
        ),
        encoding="utf-8",
    )
    result = tmp_path / "gptq.json"
    with pytest.raises(SystemExit):
        gptq_script_module.main(str(spec), str(result))
    report = json.loads(result.read_text(encoding="utf-8"))
    assert report["method"] == method
    assert report["reason"].startswith("the model could not write its own calibration rows: ")


def _template_error():
    from jinja2.exceptions import TemplateError

    return TemplateError("the template refuses a system turn")


@pytest.mark.parametrize(
    "raised, method",
    [
        (MemoryError(), "gptq_unfinished"),
        (ValueError("no template"), "round_to_nearest"),
        # The chat template's own refusal (`raise_exception`) is the checkpoint's.
        (_template_error(), "round_to_nearest"),
    ],
)
def test_rows_that_cannot_be_rendered_for_want_of_memory_are_unfinished(
    gptq_script_module, tmp_path, monkeypatch, raised, method
):
    import types

    class Loaded:
        chat_template = "t"

        def eval(self):
            return self

    class Loader:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return Loaded()

    def calibration_ids(*args, **kwargs):
        raise raised

    torch = types.ModuleType("torch")
    torch.manual_seed = lambda seed: None
    torch.float32 = "float32"
    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = Loader
    transformers.AutoModelForCausalLM = Loader
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr(gptq_script_module, "calibration_ids", calibration_ids)
    data = tmp_path / "rows.jsonl"
    data.write_text('{"prompt": "p", "completion": "c"}\n' * 20, encoding="utf-8")
    spec = tmp_path / "spec.json"
    spec.write_text(
        json.dumps(
            {
                "model": "m",
                "data": str(data),
                "min_rows": 16,
                "rows": 256,
                "seed": 0,
                "max_tokens": 512,
                "rendering": {"runtime_rendered": True},
            }
        ),
        encoding="utf-8",
    )
    result = tmp_path / "gptq.json"
    with pytest.raises(SystemExit):
        gptq_script_module.main(str(spec), str(result))
    report = json.loads(result.read_text(encoding="utf-8"))
    assert report["method"] == method
    assert report["reason"].startswith("the calibration rows could not be rendered as training")


def test_a_model_that_writes_too_few_rows_of_its_own_rounds(
    gptq_script_module, tmp_path, monkeypatch
):
    import types

    class Loaded:
        def eval(self):
            return self

    class Loader:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return Loaded()

    torch = types.ModuleType("torch")
    torch.manual_seed = lambda seed: None
    torch.float32 = "float32"
    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = Loader
    transformers.AutoModelForCausalLM = Loader
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr(
        gptq_script_module,
        "generated_rows",
        lambda *a, **k: [{"prompt": "p", "completion": "c"}] * 3,
    )
    spec = tmp_path / "spec.json"
    spec.write_text(
        json.dumps(
            {
                "model": "m",
                "data": None,
                "min_rows": 16,
                "rows": 256,
                "seed": 0,
                "generate": {
                    "out": str(tmp_path / "generated.jsonl"),
                    "temperature": 1.0,
                    "top_k": 64,
                    "max_new_prompt": 64,
                    "max_new_completion": 128,
                },
                "rendering": {"runtime_rendered": True},
            }
        ),
        encoding="utf-8",
    )
    result = tmp_path / "gptq.json"
    with pytest.raises(SystemExit):
        gptq_script_module.main(str(spec), str(result))
    report = json.loads(result.read_text(encoding="utf-8"))
    assert report["method"] == "round_to_nearest"
    assert report["reason"] == "the model wrote 3 usable rows of its own, fewer than 16"


def test_rows_the_model_wrote_in_place_of_a_file_are_said_on_the_pass(
    gptq_fake,
    request_for,  # noqa: F811
    split,
):
    gptq_fake.gptq_report = dict(
        gptq_fake.gptq_report,
        generated={"asked": 256, "kept": 256, "instead_of": "3 usable rows in rows.jsonl"},
    )
    result = run_export(gptq_request(request_for, split))
    (export,) = result.exports
    assert (
        "calibration rows (self-generated, in place of 3 usable rows in rows.jsonl)"
        in export.check.detail
    )


def test_a_gptq_step_that_cannot_be_set_up_is_unfinished(tmp_path, split):
    work = tmp_path / "w"
    work.write_text("a file where the work directory goes", encoding="utf-8")
    source = int4_gptq.calibration_source("m", split)
    weights = int4_gptq.run_gptq(
        envs.EXPORT, "m", source, work, rendering={}, untie_head=False, timeout=None
    )
    assert weights.unfinished
    assert weights.reason is not None and weights.reason.startswith(
        "the GPTQ step could not be set up: "
    )


def test_a_comparison_that_cannot_be_set_up_fails_the_check(tmp_path):
    work = tmp_path / "w"
    work.write_text("a file where the work directory goes", encoding="utf-8")
    weights = int4_gptq.Int4Weights(method=int4_gptq.GPTQ, checkpoint=tmp_path / "ck")
    held = int4_gptq.check_bundle(envs.EXPORT, tmp_path / "b.litertlm", weights, work, timeout=5)
    assert not held.passed and held.detail.startswith("the comparison could not be set up: ")


@pytest.mark.parametrize("method", [int4_gptq.HEAD_INT8_METHOD, "gptq"])
def test_the_comparison_is_told_which_projection_is_to_be_int8(tmp_path, method):
    """The compare script reads the projection to hold at int8 from its spec; a head GPTQ put
    on the grid is held as any other int4 weight, and none is named."""
    import types

    class Env:
        def run(self, argv, timeout=None, env=None):
            return types.SimpleNamespace(returncode=1, stderr="stopped here")

    weights = int4_gptq.Int4Weights(
        method=int4_gptq.GPTQ,
        checkpoint=tmp_path / "ck",
        report={"head": {"method": method, "name": "model.lm_head", "rows": 96}},
    )
    work = tmp_path / "w"
    int4_gptq.check_bundle(Env(), tmp_path / "b.litertlm", weights, work, timeout=5)
    spec = json.loads((work / "compare_spec.json").read_text(encoding="utf-8"))
    expected = (
        {"name": "model.lm_head", "module": "lm_head", "rows": 96}
        if method == int4_gptq.HEAD_INT8_METHOD
        else None
    )
    assert spec["head_int8"] == expected


def test_a_killed_export_of_gptq_weights_is_not_repeated_rounded(gptq_fake, request_for, split):  # noqa: F811
    """A kill says something about the machine, not that the exporter refuses the readback."""
    gptq_fake.toolchain.runs = {
        str(readback_recipe("int4")): RecipeRun(returncode=-9, writes=(), stderr="")
    }
    result = run_export(gptq_request(request_for, split))
    (export,) = result.exports
    assert export.check.outcome is Outcome.UNCHECKED
    assert len(gptq_fake.toolchain.exports) == 1
    assert export.int4 is not None and export.int4["method"] == "gptq"
    assert not any("rounded to nearest" in line for line in result.limitations)


def test_without_calibration_rows_int4_is_calibrated_on_general_text(gptq_fake, request_for):  # noqa: F811
    from litetune import general_text

    result = run_export(request_for(("int4",), gptq=True))
    (export,) = result.exports
    assert export.ok, export.check.detail
    (run,) = gptq_fake.gptq_runs
    assert run["data"] == str(general_text.rows_path())
    assert export.int4 is not None and export.int4["method"] == "gptq"
    assert export.int4["calibration"]["origin"] == int4_gptq.GENERAL_TEXT
    assert "(general text)" in export.check.detail
    (call,) = gptq_fake.toolchain.exports
    assert "--quantization_recipe=" + str(readback_recipe("int4")) in call.argv


def test_general_text_that_cannot_be_had_exports_no_int4(gptq_fake, request_for, monkeypatch):  # noqa: F811
    from litetune import general_text

    monkeypatch.setattr(
        general_text, "ensure", lambda **_: (None, "the general-text rows were not built")
    )
    result = run_export(request_for(("int4",), gptq=True))
    (export,) = result.exports
    assert export.check.outcome is Outcome.UNCHECKED
    assert "the general-text rows were not built" in export.check.detail
    assert not gptq_fake.gptq_runs and not gptq_fake.toolchain.exports


def test_without_general_text_int4_is_not_written_and_the_sweeps_other_recipes_are(
    gptq_fake,
    request_for,  # noqa: F811
    monkeypatch,
):
    # No network on a cold cache: int4 of a base model is not exported, on rows the model would
    # write itself or otherwise; int8 of the same convert is, and the reason names the way out.
    from litetune import general_text

    reason = general_text._without("the general-text calibration rows were not built")[1]
    asked = []
    monkeypatch.setattr(
        general_text, "ensure", lambda **kw: asked.append(kw["provision"]) or (None, reason)
    )
    result = run_export(request_for(("int4", "dynamic_wi8_afp32"), gptq=True))
    by = {e.recipe: e for e in result.exports}
    assert by["dynamic_wi8_afp32"].ok, by["dynamic_wi8_afp32"].check.detail
    assert by["int4"].artifact is None and not by["int4"].attempted
    assert "--calibration-data FILE" in by["int4"].check.detail
    assert not gptq_fake.gptq_runs and len(gptq_fake.toolchain.exports) == 1
    assert asked == [True]


def test_no_provision_reaches_the_general_text_build(gptq_fake, request_for, monkeypatch):  # noqa: F811
    from litetune import general_text

    asked = []
    monkeypatch.setattr(
        general_text, "ensure", lambda **kw: asked.append(kw["provision"]) or (None, "no")
    )
    from conftest import mark_provisioned

    request = request_for(("int4",), gptq=True, auto_provision=False)
    mark_provisioned(request.env)
    result = run_export(request)
    assert asked == [False], result.as_dict()


def refused_for_want_of_gptq(result, gptq_fake) -> dict:
    """The int4 recipe was not exported at all, and the record says the GPTQ step did not
    finish: no bundle, no rounded one in its place, and the run is not a success."""
    export = next(e for e in result.exports if e.recipe == "int4")
    assert export.check.outcome is Outcome.UNCHECKED, export.check
    assert export.check.detail.startswith("GPTQ did not finish: ")
    assert "Nothing was exported for this recipe" in export.check.detail
    assert export.artifact is None and not export.attempted
    assert "int4" in result.not_attempted
    assert export.int4 is not None and export.int4["method"] == int4_gptq.GPTQ_UNFINISHED
    # Neither GPTQ's weights nor rounded ones went to the exporter for it.
    assert not any("readback" in a for c in gptq_fake.toolchain.exports for a in c.argv)
    assert not any("rounded to nearest, not computed by GPTQ" in t for t in result.limitations)
    assert result.outcome is Outcome.UNCHECKED
    return export.int4


def test_a_failed_gptq_step_exports_nothing_and_records_its_exit(gptq_fake, request_for, split):  # noqa: F811
    gptq_fake.gptq_returncode = 3
    result = run_export(gptq_request(request_for, split))
    int4 = refused_for_want_of_gptq(result, gptq_fake)
    assert "exited 3: Boom" in int4["reason"] and int4["returncode"] == 3
    assert not gptq_fake.toolchain.exports


GPTQ_TRACEBACK = (
    "Traceback (most recent call last):\n"
    '  File "/work/gptq/litetune_gptq.py", line 1598, in <module>\n'
    "    main(sys.argv[1], sys.argv[2])\n"
    '  File "/work/gptq/litetune_gptq.py", line 1481, in main\n'
    '    report["linears_outside_it"] = list(report["linears_outside_it"]) + [name]\n'
    "                                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n"
    "TypeError: 'int' object is not iterable\n"
)
GPTQ_RAISED = "TypeError: 'int' object is not iterable (litetune_gptq.py line 1481, in main)"


def test_a_gptq_step_that_raised_says_where_in_its_reason(gptq_fake, request_for, split):  # noqa: F811
    """The exception alone does not find the line; the work directory the traceback was
    written in may be gone by the time the reason is read. The file is named without its
    directory, which is this machine's."""
    gptq_fake.gptq_returncode = 1
    gptq_fake.gptq_stderr = GPTQ_TRACEBACK
    result = run_export(gptq_request(request_for, split))
    int4 = refused_for_want_of_gptq(result, gptq_fake)
    assert int4["reason"] == f"the GPTQ step exited 1: {GPTQ_RAISED}"


@pytest.mark.parametrize(
    "stderr, said",
    [
        (GPTQ_TRACEBACK, GPTQ_RAISED),
        # No traceback: the last line, as it always was.
        ("loading\nKilled\n", "Killed"),
        ("", "no stderr"),
        # A frame in a library: named by its file too.
        (
            'Traceback (most recent call last):\n  File "C:\\env\\Lib\\torch\\nn\\m.py", line 7, '
            "in forward\nRuntimeError: shapes\n",
            "RuntimeError: shapes (m.py line 7, in forward)",
        ),
        # Text after the traceback (a warning printed at exit): the traceback's own exception.
        (GPTQ_TRACEBACK + "warning: leaked semaphore\n", GPTQ_RAISED),
    ],
)
def test_a_failed_steps_stderr_is_said_with_the_line_that_raised(stderr, said):
    assert int4_gptq.failure_line(stderr) == said


def test_a_gptq_step_that_cannot_start_exports_nothing(gptq_fake, request_for, split):  # noqa: F811
    gptq_fake.gptq_raises = OSError("no interpreter")
    result = run_export(gptq_request(request_for, split))
    int4 = refused_for_want_of_gptq(result, gptq_fake)
    assert int4["reason"] == "the GPTQ step could not be started: no interpreter"


def test_a_killed_gptq_step_exports_nothing_and_says_it_was_killed(gptq_fake, request_for, split):  # noqa: F811
    gptq_fake.gptq_returncode = -9
    result = run_export(gptq_request(request_for, split))
    int4 = refused_for_want_of_gptq(result, gptq_fake)
    assert "was killed by signal 9" in int4["reason"]


def test_a_gptq_step_has_no_time_limit_by_default(gptq_fake, request_for, split):  # noqa: F811
    """The export's own default is not GPTQ's: a limit that ends GPTQ ends the recipe."""
    result = run_export(gptq_request(request_for, split))
    assert result.exports[0].ok
    assert gptq_fake.gptq_runs[0]["timeout"] is None
    assert gptq_fake.compare_timeouts == [None]


def test_a_gptq_step_out_of_the_time_given_exports_nothing(gptq_fake, request_for, split):  # noqa: F811
    gptq_fake.gptq_raises = subprocess.TimeoutExpired(["python"], 5)
    result = run_export(
        request_for(
            ("int4", "dynamic_wi8_afp32"), gptq=True, calibration_data=split, gptq_timeout_s=900
        )
    )
    assert gptq_fake.gptq_runs[0]["timeout"] == 900
    int4 = refused_for_want_of_gptq(result, gptq_fake)
    assert int4["reason"] == (
        "the GPTQ step did not finish within --timeout-s (900 s); without --timeout-s it runs "
        "to completion"
    )
    # The other recipe is exported as ever.
    (other,) = [e for e in result.exports if e.recipe == "dynamic_wi8_afp32"]
    assert other.ok and other.int4 is None
    assert len(gptq_fake.toolchain.exports) == 1


@pytest.mark.parametrize("written", ["{not json", "[1, 2]"])
def test_an_unreadable_gptq_report_exports_nothing_and_leaves_no_checkpoint(
    gptq_fake,
    request_for,  # noqa: F811
    split,
    written,
):
    gptq_fake.gptq_report = {"method": "gptq"}  # the fake writes a checkpoint ...
    original = GptqFake.__call__

    def call(self, args, timeout=3600, **kwargs):
        done = original(self, args, timeout, **kwargs)
        if Path(args[1]).name == "litetune_gptq.py":
            Path(args[3]).write_text(written, encoding="utf-8")  # ... and a broken report
        return done

    gptq_fake.__class__ = type("Broken", (GptqFake,), {"__call__": call})
    result = run_export(gptq_request(request_for, split))
    int4 = refused_for_want_of_gptq(result, gptq_fake)
    assert "could not be read" in int4["reason"] or "not a JSON object" in int4["reason"]
    assert not Path(gptq_fake.gptq_runs[0]["out"]).exists()
    assert not gptq_fake.toolchain.exports


def test_a_gptq_report_naming_no_method_it_knows_exports_nothing(gptq_fake, request_for, split):  # noqa: F811
    gptq_fake.gptq_report = {"method": "awq", "reason": "made up"}
    result = run_export(gptq_request(request_for, split))
    int4 = refused_for_want_of_gptq(result, gptq_fake)
    assert "names no method it knows: 'awq'" in int4["reason"]


def test_a_gptq_step_that_raises_still_leaves_no_checkpoint(gptq_fake, request_for, split):  # noqa: F811
    gptq_fake.partial_checkpoint = True
    gptq_fake.gptq_raises = RuntimeError("the environment broke")
    result = run_export(gptq_request(request_for, split))
    assert result.exports[0].check.outcome is not Outcome.PASSED
    assert not Path(gptq_fake.gptq_runs[0]["out"]).exists()


def test_a_gptq_step_that_declines_gives_its_reason(gptq_fake, request_for, split):  # noqa: F811
    gptq_fake.gptq_report = {"method": "round_to_nearest", "reason": "no stack of decoder layers"}
    result = run_export(gptq_request(request_for, split))
    (export,) = result.exports
    assert export.int4 is not None and export.int4["reason"] == "no stack of decoder layers"


def test_a_gptq_step_that_writes_no_checkpoint_is_not_believed(gptq_fake, request_for, split):  # noqa: F811
    gptq_fake.write_checkpoint = False
    result = run_export(gptq_request(request_for, split))
    int4 = refused_for_want_of_gptq(result, gptq_fake)
    assert "wrote no checkpoint" in int4["reason"]


def test_the_comparison_is_given_the_keys_gptq_saved(gptq_fake, request_for, split):  # noqa: F811
    run_export(gptq_request(request_for, split))
    assert gptq_fake.compares[0]["on_grid"] == ["model.language_model.layers.0.q_proj.weight"]


def test_a_comparison_out_of_time_fails_the_bundle_and_cleans_up(gptq_fake, request_for, split):  # noqa: F811
    gptq_fake.compare_raises = subprocess.TimeoutExpired(["python"], 5)
    result = run_export(
        request_for(("int4",), gptq=True, calibration_data=split, gptq_timeout_s=600)
    )
    (export,) = result.exports
    assert gptq_fake.compare_timeouts == [600]
    assert export.check.outcome is Outcome.FAILED
    assert "could not be compared within 600 s" in export.check.detail
    out = Path(gptq_fake.gptq_runs[0]["out"])
    # nothing unchecked where a bundle would be, and no float copy of the model left behind
    assert not list(request_for(("int4",)).dir_for("int4").glob("*.litertlm"))
    assert not out.exists()


def test_a_comparison_that_cannot_start_fails_the_bundle(gptq_fake, request_for, split):  # noqa: F811
    gptq_fake.compare_raises = OSError("no interpreter")
    result = run_export(gptq_request(request_for, split))
    assert "could not be started: no interpreter" in result.exports[0].check.detail


def test_the_checkpoint_goes_even_when_the_sweep_is_interrupted(
    gptq_fake,
    request_for,  # noqa: F811
    split,
):
    gptq_fake.compare_raises = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        run_export(gptq_request(request_for, split))
    assert not Path(gptq_fake.gptq_runs[0]["out"]).exists()


@pytest.mark.parametrize("how", ["exit", "timeout"])
def test_a_failed_gptq_step_leaves_no_partial_checkpoint(gptq_fake, request_for, split, how):  # noqa: F811
    gptq_fake.partial_checkpoint = True
    if how == "exit":
        gptq_fake.gptq_returncode = 2
    else:
        gptq_fake.gptq_raises = subprocess.TimeoutExpired(["python"], 5)
    result = run_export(gptq_request(request_for, split))
    refused_for_want_of_gptq(result, gptq_fake)
    assert not Path(gptq_fake.gptq_runs[0]["out"]).exists()


def test_an_export_of_gptq_weights_out_of_time_still_says_how_they_were_made(
    gptq_fake,
    request_for,  # noqa: F811
    split,
):
    gptq_fake.toolchain.runs = {
        str(readback_recipe("int4")): RecipeRun(raises=subprocess.TimeoutExpired(["x"], 5))
    }
    result = run_export(gptq_request(request_for, split))
    (export,) = result.exports
    assert export.check.outcome is not Outcome.PASSED
    assert export.int4 is not None and export.int4["method"] == "gptq"


def test_other_callers_and_other_recipes_get_no_gptq(gptq_fake, request_for, split):  # noqa: F811
    result = run_export(request_for(("int4", "dynamic_wi8_afp32"), calibration_data=split))
    assert all(e.ok and e.int4 is None for e in result.exports)
    assert not gptq_fake.gptq_runs and not gptq_fake.compares


def test_the_untie_follows_the_externalized_embedder(gptq_fake, request_for, split):  # noqa: F811
    recipes = ("dynamic_wi4b32_afp32",)  # int4 everywhere: the one layout that can keep one table
    run_export(request_for(recipes, gptq=True, calibration_data=split))
    run_export(request_for(recipes, gptq=True, calibration_data=split, externalize_embedder=False))
    assert [r["untie_head"] for r in gptq_fake.gptq_runs] == [True, False]


@pytest.mark.parametrize(
    ("recipes", "externalize", "untie"),
    [
        (("dynamic_wi4b32_afp32",), False, False),
        # `int4` keeps its lookup at int8 (`dynamic_wi4b32_emb8_afp32`), a table of its own.
        (("int4",), False, True),
        (("dynamic_wi4b32_emb8_afp32",), False, True),
        (("int4", "dynamic_wi4b32_emb8_afp32"), False, True),
        (("int4",), None, True),
        (("int4",), True, True),
    ],
)
def test_the_head_stays_tied_only_where_every_int4_recipe_reads_one_table(
    gptq_fake,
    request_for,  # noqa: F811
    split,
    recipes,
    externalize,
    untie,
):
    """GPTQ keeps a tied projection tied only with the embedding inside the language model and
    every int4 recipe of the sweep reading its lookup from that table: an int8 lookup has a
    table of its own, and the GPTQ run is shared by the sweep."""
    run_export(
        request_for(recipes, gptq=True, calibration_data=split, externalize_embedder=externalize)
    )
    assert [r["untie_head"] for r in gptq_fake.gptq_runs] == [untie]


SHARED_HEAD = {"name": "lm_head", "tied": True, "untied": False, "shared_table": True}


def test_a_shared_table_is_read_back_for_the_lookup_and_the_projection_alike(
    gptq_fake,
    request_for,  # noqa: F811
    split,
):
    gptq_fake.gptq_report["head"] = SHARED_HEAD
    request = request_for(
        ("dynamic_wi4b32_afp32",), gptq=True, calibration_data=split, externalize_embedder=False
    )
    (export,) = run_export(request).exports
    assert export.ok, export.check.detail
    shared = readback_recipe("dynamic_wi4b32_afp32", shared_table=True)
    assert shared is not None and shared != readback_recipe("dynamic_wi4b32_afp32")
    (call,) = gptq_fake.toolchain.exports
    assert f"--quantization_recipe={shared}" in call.argv
    assert export.toolchain_recipe == shared.name
    assert {r["operation"]: r["algorithm_key"] for r in export.recipe_definition or []}[
        "EMBEDDING_LOOKUP"
    ] == "dequantized_weight_recovery"
    assert gptq_fake.compares[0]["shared_table"] is True
    assert (
        "the output projection lm_head, tied to the embedding table, rounded to nearest with the "
        "table, which both read" in export.check.detail
    )


def test_an_int8_lookup_is_not_read_back_from_a_shared_table(gptq_fake, request_for, split):  # noqa: F811
    """A caller who keeps the embedder inside with `dynamic_wi4b32_emb8_afp32` gets its rules:
    an int8 lookup cannot read the projection's int4 table."""
    gptq_fake.gptq_report["head"] = SHARED_HEAD
    request = request_for(
        ("dynamic_wi4b32_emb8_afp32",),
        gptq=True,
        calibration_data=split,
        externalize_embedder=False,
    )
    run_export(request)
    (call,) = gptq_fake.toolchain.exports
    assert f"--quantization_recipe={readback_recipe('dynamic_wi4b32_emb8_afp32')}" in call.argv


def test_the_check_expects_one_table_only_where_the_recipe_read_the_lookup_back(
    gptq_fake,
    request_for,  # noqa: F811
    split,
):
    """A GPTQ report of a shared table beside an int8-lookup recipe (whose rules give the lookup
    a table of its own) does not hold that bundle to one table."""
    gptq_fake.gptq_report["head"] = SHARED_HEAD
    request = request_for(
        ("dynamic_wi4b32_emb8_afp32",),
        gptq=True,
        calibration_data=split,
        externalize_embedder=False,
    )
    (export,) = run_export(request).exports
    assert export.ok, export.check.detail
    assert gptq_fake.compares[0]["shared_table"] is False


def test_rounded_weights_fail_the_recipe_whatever_the_head(gptq_fake, request_for, split):  # noqa: F811
    gptq_fake.gptq_report = {
        "method": "round_to_nearest",
        "reason": "few rows",
        "head": SHARED_HEAD,
    }
    request = request_for(
        ("dynamic_wi4b32_afp32",), gptq=True, calibration_data=split, externalize_embedder=False
    )
    (export,) = run_export(request).exports
    assert export.check.outcome is Outcome.FAILED
    assert "could not be computed by GPTQ: few rows" in export.check.detail
    assert not gptq_fake.toolchain.exports and not gptq_fake.compares


# ---------------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------------


def convert(tmp_path: Path, *extra: str) -> int:
    from litetune.cli import main

    return main(
        [
            "convert",
            "litertlm",
            "--model",
            "google/functiongemma-270m-it",
            "--output-dir",
            str(tmp_path / "out"),
            *extra,
        ]
    )


def test_convert_runs_gptq_for_int4_on_the_rows_it_is_given(gptq_fake, tmp_path, split, capsys):
    assert convert(tmp_path, "--recipe", "int4", "--calibration-data", str(split)) == 0
    (run,) = gptq_fake.gptq_runs
    assert run["data"] == str(split.absolute())
    assert "by GPTQ" in capsys.readouterr().err


def test_convert_runs_gptq_for_int4_by_default(gptq_fake, tmp_path, capsys):
    """No rows named and none recorded: GPTQ calibrates on general text (`general_text`)."""
    from litetune import general_text

    assert convert(tmp_path, "--recipe", "int4") == 0
    (run,) = gptq_fake.gptq_runs
    assert run["data"] == str(general_text.rows_path())
    assert "(general text)" in capsys.readouterr().err


def test_convert_with_a_rows_file_lets_the_model_write_rows_where_it_has_too_few(
    gptq_fake, tmp_path, split
):
    assert convert(tmp_path, "--recipe", "int4", "--calibration-data", str(split)) == 0
    (run,) = gptq_fake.gptq_runs
    assert run["data"] == str(split.absolute()) and run["generate"] is not None


def test_an_int4_recipe_gptq_cannot_give_fails_and_is_not_rounded(
    gptq_fake,
    request_for,  # noqa: F811
    split,
):
    gptq_fake.gptq_report = {"method": "round_to_nearest", "reason": "no stack of decoder layers"}
    result = run_export(gptq_request(request_for, split))
    (export,) = result.exports
    assert export.check.outcome is Outcome.FAILED and result.outcome is Outcome.FAILED
    assert export.check.detail.startswith(
        "int4 weights could not be computed by GPTQ: no stack of decoder layers. Nothing was "
        "exported for this recipe"
    )
    assert export.artifact is None and not gptq_fake.toolchain.exports


def test_a_gptq_int4_recipe_passes_with_a_plain_tick(gptq_fake, request_for, split):  # noqa: F811
    result = run_export(gptq_request(request_for, split))
    (export,) = result.exports
    assert export.check.caveat is None and "caveat" not in export.check.as_dict()


def test_convert_int4_keeps_the_table_and_the_head_at_int8_with_the_embedder_apart(
    gptq_fake, tmp_path, split
):
    """`int4` is every fully connected weight int4, the table and the head int8 per channel
    (`dynamic_wi4b32_emb8_afp32`), the embedder a section of its own: GPTQ unties the head and
    leaves it in float, and the readback rules round the table and the head."""
    convert(tmp_path, "--recipe", "int4", "--calibration-data", str(split))
    (call,) = gptq_fake.toolchain.exports
    assert "--externalize_embedder" in call.argv
    assert f"--quantization_recipe={readback_recipe('dynamic_wi4b32_emb8_afp32')}" in call.argv
    assert gptq_fake.gptq_runs[0]["untie_head"] is True
    assert gptq_fake.gptq_runs[0]["head_int8"] is True


def test_calibration_data_without_an_int4_recipe_is_refused(gptq_fake, tmp_path, split, capsys):
    assert convert(tmp_path, "--recipe", "int8", "--calibration-data", str(split)) == 4
    assert "--calibration-data is read with --npu, or by the int4" in capsys.readouterr().err
    assert gptq_fake.toolchain.calls == [] and not gptq_fake.gptq_runs


def test_convert_gives_gptq_no_time_limit_without_timeout_s(gptq_fake, tmp_path, split, capsys):
    assert convert(tmp_path, "--recipe", "int4", "--calibration-data", str(split)) == 0
    assert gptq_fake.gptq_runs[0]["timeout"] is None
    assert gptq_fake.compare_timeouts == [None]
    # The exporter keeps its own default.
    assert {c.timeout for c in gptq_fake.toolchain.exports} == {HUB_EXPORT_TIMEOUT_S}
    err = capsys.readouterr().err
    assert "int4: GPTQ computes the weights on the CPU, layer by layer (no time limit)" in err


def test_convert_json_records_a_recipe_gptq_did_not_finish(gptq_fake, tmp_path, split, capsys):
    gptq_fake.gptq_raises = subprocess.TimeoutExpired(["python"], 900)
    code = convert(
        tmp_path,
        "--recipe",
        "int4",
        "--calibration-data",
        str(split),
        "--timeout-s",
        "900",
        "--json",
    )
    record = json.loads(capsys.readouterr().out)
    assert code == 4 and record["outcome"] == "could_not_check"
    assert record["not_attempted"] == ["int4"]
    (export,) = record["exports"]
    assert export["int4"]["method"] == "gptq_unfinished"
    assert export["check"]["outcome"] == "could_not_check"


def test_convert_whose_gptq_runs_out_of_timeout_s_exits_could_not_check(
    gptq_fake, tmp_path, split, capsys
):
    gptq_fake.gptq_raises = subprocess.TimeoutExpired(["python"], 900)
    code = convert(
        tmp_path, "--recipe", "int4", "--calibration-data", str(split), "--timeout-s", "900"
    )
    assert code == 4
    assert gptq_fake.gptq_runs[0]["timeout"] == 900
    assert not gptq_fake.toolchain.exports
    shown = capsys.readouterr()
    text = shown.out + shown.err
    assert "export: could_not_check" in text
    assert "GPTQ did not finish: the GPTQ step did not finish within --timeout-s (900 s)" in text
    assert "int4: GPTQ computes the weights on the CPU, layer by layer (at most 900 s)" in text
    assert "rounded to nearest, GPTQ skipped" not in text


# ---------------------------------------------------------------------------
# Progress: each decoder layer the GPTQ step finishes is an event
# ---------------------------------------------------------------------------


def progress_events() -> tuple[EventStream, list[Event]]:
    seen: list[Event] = []
    stream = EventStream(io.StringIO(), echo_json=False)
    stream.subscribe(seen.append)
    return stream, seen


GPTQ_PROGRESS = [
    '{"stage": "decoder layers", "seconds": 100}',
    '{"layer": 1, "layers": 4, "seconds": 160}',
    '{"layer": 2, "layers": 4, "seconds": 220}',
    '{"layer": 4, "layers": 4, "seconds": 340}',
    '{"stage": "output projection", "seconds": 341.5}',
]


def test_each_layer_the_gptq_step_finishes_is_a_progress_event_with_the_time_left(tmp_path):
    path = tmp_path / "progress.jsonl"
    path.write_text("\n".join(GPTQ_PROGRESS) + "\n", encoding="utf-8")
    stream, seen = progress_events()

    with int4_gptq.GptqProgressWatcher(path, stream, poll_s=60) as watcher:
        pass

    assert watcher.records == 5 and watcher.malformed == 0
    progress = [e for e in seen if e.kind == "progress"]
    assert [e.data["message"] for e in progress] == [
        "GPTQ: decoder layers, 2 min in",
        # Paced from the stage record: (160 - 100) s for one layer, three to go.
        "GPTQ: decoder layer 1/4 done, 3 min in; about 3 min more for the layers at this pace",
        "GPTQ: decoder layer 2/4 done, 4 min in; about 2 min more for the layers at this pace",
        "GPTQ: decoder layer 4/4 done, 6 min in",
        "GPTQ: output projection, 6 min in",
    ]
    assert progress[1].data["eta_seconds"] == 180.0 and progress[3].data["eta_seconds"] is None
    assert seen[-1].kind == "progress_end"


def test_a_layer_before_the_stage_record_has_no_time_left(tmp_path):
    path = tmp_path / "progress.jsonl"
    path.write_text('{"layer": 1, "layers": 4, "seconds": 45}\n', encoding="utf-8")
    stream, seen = progress_events()

    with int4_gptq.GptqProgressWatcher(path, stream, poll_s=60):
        pass

    assert seen[0].data["message"] == "GPTQ: decoder layer 1/4 done, 45 s in"


@pytest.mark.parametrize(
    "line",
    [
        "not json",
        "[1, 2]",
        '{"stage": "warming up", "seconds": 1}',
        '{"layer": 5, "layers": 4, "seconds": 1}',
        '{"layer": 0, "layers": 4, "seconds": 1}',
        '{"layer": true, "layers": 4, "seconds": 1}',
        '{"layer": 1, "layers": 4}',
        '{"layer": 1, "layers": 4, "seconds": -1}',
        '{"layer": 1, "layers": 4, "seconds": true}',
        '{"seconds": 3}',
    ],
)
def test_a_line_that_is_no_gptq_record_is_skipped_and_counted(tmp_path, line):
    path = tmp_path / "progress.jsonl"
    path.write_text(line + "\n" + GPTQ_PROGRESS[1] + "\n", encoding="utf-8")
    stream, seen = progress_events()

    with int4_gptq.GptqProgressWatcher(path, stream, poll_s=60) as watcher:
        pass

    assert (watcher.malformed, watcher.records) == (1, 1)
    assert [e.data["message"] for e in seen if e.kind == "progress"] == [
        "GPTQ: decoder layer 1/4 done, 3 min in"
    ]


def test_convert_shows_the_gptq_steps_progress(gptq_fake, request_for, split):  # noqa: F811
    gptq_fake.progress_lines = GPTQ_PROGRESS
    stream, seen = progress_events()

    run_export(gptq_request(request_for, split), events=stream)

    spec = gptq_fake.gptq_runs[0]
    assert Path(spec["progress_out"]).name == "progress.jsonl"
    messages = [e.data["message"] for e in seen if e.kind in ("progress", "note")]
    start = messages.index(
        "int4: GPTQ computes the weights on the CPU, layer by layer (no time limit)"
    )
    assert messages[start + 1 : start + 3] == [
        "GPTQ: decoder layers, 2 min in",
        "GPTQ: decoder layer 1/4 done, 3 min in; about 3 min more for the layers at this pace",
    ]


def test_a_gptq_step_run_without_events_is_given_no_progress_file(tmp_path, monkeypatch, split):
    calls: list[dict] = []

    def run(self, args, timeout=3600, env=None):
        calls.append(json.loads(Path(args[2]).read_text(encoding="utf-8")) | {"timeout": timeout})
        return subprocess.CompletedProcess(args, 7, "", "no")

    monkeypatch.setattr(envs.StageEnv, "run", run)
    source = int4_gptq.calibration_source("m", split)
    weights = int4_gptq.run_gptq(
        envs.EXPORT, "m", source, tmp_path, rendering={}, untie_head=False, timeout=None
    )
    assert calls[0]["progress_out"] is None and calls[0]["timeout"] is None
    assert weights.unfinished and weights.reason == "the GPTQ step exited 7: no"


def test_the_gptq_script_writes_progress_records_and_never_fails_on_them(
    gptq_script_module, tmp_path, capsys
):
    path = tmp_path / "progress.jsonl"
    gptq_script_module.PROGRESS["path"] = str(path)
    gptq_script_module.progress(layer=1, layers=3)
    gptq_script_module.progress(stage="saving")
    first, second = (json.loads(x) for x in path.read_text(encoding="utf-8").splitlines())
    assert first["layer"] == 1 and first["layers"] == 3 and first["seconds"] >= 0
    assert second["stage"] == "saving"

    gptq_script_module.PROGRESS["path"] = str(tmp_path)  # a directory: cannot be appended to
    gptq_script_module.progress(layer=2, layers=3)
    gptq_script_module.progress(layer=3, layers=3)
    assert gptq_script_module.PROGRESS["broken"] is True
    assert capsys.readouterr().err.count("progress records stopped") == 1


def test_the_gptq_script_adds_up_each_phases_seconds(gptq_script_module):
    import time

    started = time.time() - 2.0
    now = gptq_script_module.timed("layers_solve", started)
    gptq_script_module.timed("layers_solve", now - 1.0)
    assert 2.9 < gptq_script_module.PHASES["layers_solve"] < 3.5


def test_the_record_carries_where_the_gptq_steps_seconds_went():
    weights = int4_gptq.Int4Weights(
        method=int4_gptq.GPTQ,
        report={
            "phase_seconds": {"load": 1.0, "layers": 9.0},
            "language_model": "model.language_model",
            "linears_outside_it": 249,
        },
    )
    record = weights.as_dict()
    assert record["phase_seconds"] == {"load": 1.0, "layers": 9.0}
    assert record["language_model"] == "model.language_model"
    assert record["linears_outside_it"] == 249


# ---------------------------------------------------------------------------
# The comparison script itself, with stand-ins for ai-edge-quantizer and safetensors
# ---------------------------------------------------------------------------

FAKE_LITERTLM = r"""
import json
from types import SimpleNamespace as NS

import numpy as np


class LiteRTLMFile:
    def __init__(self, path):
        self.spec = json.load(open(path))
        self.sections = self.spec["sections"]

    def get_model_type(self, i):
        return self.sections[i]["type"]

    def get_section_buffer(self, i):
        raise AssertionError("every buffer of the fake bundle is inline")

    def read_model(self, i):
        sec = self.sections[i]
        buffers, tensors, ops = [], [], []
        for w in sec["weights"]:
            buffers.append(NS(data=np.array(w["ints"], np.uint8), offset=0, size=0))
            scale_bytes = np.frombuffer(bytes.fromhex(w["scales"]), np.uint8)
            buffers.append(NS(data=scale_bytes, offset=0, size=0))
            scales = len(tensors) + 1
            q = NS(detailsType=2, details=NS(blockSize=32, scales=scales))
            tensors.append(NS(type=w["type"], shape=w["shape"], buffer=len(buffers) - 2,
                              name=w["name"].encode(), quantization=q))
            tensors.append(NS(type=w.get("scales_type", 1),
                              shape=[w["shape"][0], w["shape"][1] // 32],
                              buffer=len(buffers) - 1, name=b"s", quantization=None))
            if w.get("lookup_only"):  # an embedding table no fully connected op reads
                ops.append(NS(opcodeIndex=1, inputs=[-1, len(tensors) - 2]))
                continue
            ops.append(NS(opcodeIndex=0, inputs=[-1, len(tensors) - 2]))
            ops.append(NS(opcodeIndex=0, inputs=[-1, len(tensors) - 2]))  # a second signature
            if w.get("embedding"):  # the table an embedding lookup reads too: a tied head
                ops.append(NS(opcodeIndex=1, inputs=[-1, len(tensors) - 2]))
            lookup = w.get("lookup")
            if lookup == "shared":  # the lookup reads the projection's own tensor
                ops.insert(0, NS(opcodeIndex=1, inputs=[-1, len(tensors) - 2]))
            elif lookup in ("type9", "block64", "shape"):  # one property off, buffers shared
                sc = len(tensors) - 1
                q3 = NS(detailsType=2,
                        details=NS(blockSize=64 if lookup == "block64" else 32, scales=sc))
                shape = list(reversed(w["shape"])) if lookup == "shape" else w["shape"]
                tensors.append(NS(type=9 if lookup == "type9" else w["type"], shape=shape,
                                  buffer=len(buffers) - 2, name=b"table", quantization=q3))
                ops.insert(0, NS(opcodeIndex=1, inputs=[-1, len(tensors) - 1]))
            elif lookup == "badsig_lookup":  # the shared lookup; another on its buffers as int8
                ops.insert(0, NS(opcodeIndex=1, inputs=[-1, len(tensors) - 2]))
                q8 = NS(detailsType=2, details=NS(blockSize=32, scales=len(tensors) - 1))
                tensors.append(NS(type=9, shape=w["shape"], buffer=len(buffers) - 2,
                                  name=b"table8", quantization=q8))
                ops.insert(0, NS(opcodeIndex=1, inputs=[-1, len(tensors) - 1]))  # read first
            elif lookup == "badsig_fc":  # a second signature's FC reads the weight as int8
                tensors.append(NS(type=9, shape=w["shape"], buffer=len(buffers) - 2,
                                  name=b"head8", quantization=None))
                ops.append(NS(opcodeIndex=0, inputs=[-1, len(tensors) - 1]))
            elif lookup in ("split2x", "shared+split2x"):  # a second signature: its own
                # scales, twice as large (with "shared+", a lookup reads the first op's tensor)
                if lookup == "shared+split2x":
                    ops.insert(0, NS(opcodeIndex=1, inputs=[-1, len(tensors) - 2]))
                doubled = (np.frombuffer(scale_bytes.tobytes(), np.float16) * 2).astype(np.float16)
                raw2 = np.frombuffer(doubled.tobytes(), np.uint8)
                buffers.append(NS(data=raw2, offset=0, size=0))
                tensors.append(NS(type=1, shape=[w["shape"][0], w["shape"][1] // 32],
                                  buffer=len(buffers) - 1, name=b"s2", quantization=None))
                q2 = NS(detailsType=2, details=NS(blockSize=32, scales=len(tensors) - 1))
                tensors.append(NS(type=w["type"], shape=w["shape"], buffer=len(buffers) - 3,
                                  name=b"head2x", quantization=q2))
                ops.append(NS(opcodeIndex=0, inputs=[-1, len(tensors) - 1]))
            elif lookup == "fc32":  # a second signature's FC reads the scale bytes as FLOAT32
                tensors.append(NS(type=0, shape=[w["shape"][0], w["shape"][1] // 64],
                                  buffer=len(buffers) - 1, name=b"s32", quantization=None))
                q32 = NS(detailsType=2, details=NS(blockSize=32, scales=len(tensors) - 1))
                tensors.append(NS(type=w["type"], shape=w["shape"], buffer=len(buffers) - 2,
                                  name=b"head32", quantization=q32))
                ops.append(NS(opcodeIndex=0, inputs=[-1, len(tensors) - 1]))
            elif lookup == "scaleshape":  # the projection's buffers, its scales shaped otherwise
                tensors.append(NS(type=1, shape=[w["shape"][1] // 32, w["shape"][0]],
                                  buffer=len(buffers) - 1, name=b"sT", quantization=None))
                qT = NS(detailsType=2, details=NS(blockSize=32, scales=len(tensors) - 1))
                tensors.append(NS(type=w["type"], shape=w["shape"], buffer=len(buffers) - 2,
                                  name=b"table", quantization=qT))
                ops.insert(0, NS(opcodeIndex=1, inputs=[-1, len(tensors) - 1]))
            elif lookup == "scales32":  # the projection's buffers, its scales typed FLOAT32
                tensors.append(NS(type=0, shape=[w["shape"][0], w["shape"][1] // 32],
                                  buffer=len(buffers) - 1, name=b"s32", quantization=None))
                q32 = NS(detailsType=2, details=NS(blockSize=32, scales=len(tensors) - 1))
                tensors.append(NS(type=w["type"], shape=w["shape"], buffer=len(buffers) - 2,
                                  name=b"table", quantization=q32))
                ops.insert(0, NS(opcodeIndex=1, inputs=[-1, len(tensors) - 1]))
            elif lookup in ("zeropoints", "blockshape"):  # the projection's buffers, read with
                # block zero points, or a block shape, of its own
                ints_buffer, sc = len(buffers) - 2, len(tensors) - 1
                zp = -1
                if lookup == "zeropoints":
                    buffers.append(NS(data=np.zeros(2, np.uint8), offset=0, size=0))
                    tensors.append(NS(type=9, shape=[1], buffer=len(buffers) - 1, name=b"zp",
                                      quantization=None))
                    zp = len(tensors) - 1
                shape = [1, 32] if lookup == "blockshape" else None
                qz = NS(detailsType=2,
                        details=NS(blockSize=32, scales=sc, zeroPoints=zp, blockShape=shape))
                tensors.append(NS(type=w["type"], shape=w["shape"], buffer=ints_buffer,
                                  name=b"table", quantization=qz))
                ops.insert(0, NS(opcodeIndex=1, inputs=[-1, len(tensors) - 1]))
            elif lookup in ("fc_blockshape", "fc_emptyshape", "fc_qdim"):  # the weight's
                # layout, and the lookup that reads it alike, are not rows of blocks along the input
                weight = len(tensors) - 2
                details = tensors[weight].quantization.details
                if lookup in ("fc_blockshape", "fc_emptyshape"):
                    details.blockShape = [32, 1] if lookup == "fc_blockshape" else []
                else:
                    tensors[weight].quantization.quantizedDimension = 1
                ops.insert(0, NS(opcodeIndex=1, inputs=[-1, weight]))
            elif lookup == "fc_zeropoints":  # the weight itself is read with block zero points
                weight = len(tensors) - 2
                buffers.append(NS(data=np.zeros(2, np.uint8), offset=0, size=0))
                tensors.append(NS(type=9, shape=[1], buffer=len(buffers) - 1, name=b"zp",
                                  quantization=None))
                tensors[weight].quantization.details.zeroPoints = len(tensors) - 1
            elif lookup == "split":  # a second signature: its own scales, its FC and lookup
                buffers.append(NS(data=scale_bytes.copy(), offset=0, size=0))
                tensors.append(NS(type=1, shape=[w["shape"][0], w["shape"][1] // 32],
                                  buffer=len(buffers) - 1, name=b"s2", quantization=None))
                q2 = NS(detailsType=2, details=NS(blockSize=32, scales=len(tensors) - 1))
                tensors.append(NS(type=w["type"], shape=w["shape"], buffer=len(buffers) - 3,
                                  name=w["name"].encode(), quantization=q2))
                ops.append(NS(opcodeIndex=0, inputs=[-1, len(tensors) - 1]))
                ops.insert(0, NS(opcodeIndex=1, inputs=[-1, len(tensors) - 1]))
            elif lookup == "scales":  # the projection's integers, scales of its own
                buffers.append(NS(data=scale_bytes.copy(), offset=0, size=0))
                tensors.append(NS(type=1, shape=[w["shape"][0], w["shape"][1] // 32],
                                  buffer=len(buffers) - 1, name=b"s2", quantization=None))
                q2 = NS(detailsType=2, details=NS(blockSize=32, scales=len(tensors) - 1))
                tensors.append(NS(type=w["type"], shape=w["shape"], buffer=len(buffers) - 3,
                                  name=b"table", quantization=q2))
                ops.insert(0, NS(opcodeIndex=1, inputs=[-1, len(tensors) - 1]))
            elif lookup == "own":  # a table of its own: another buffer with the same shape
                buffers.append(NS(data=np.array(w["ints"], np.uint8), offset=0, size=0))
                tensors.append(NS(type=9, shape=w["shape"], buffer=len(buffers) - 1,
                                  name=b"table", quantization=None))
                ops.insert(0, NS(opcodeIndex=1, inputs=[-1, len(tensors) - 1]))
        graph = NS(operators=ops, tensors=tensors)
        codes = [NS(builtinCode=9), NS(builtinCode=7)]
        return NS(subgraphs=[graph], buffers=buffers, operatorCodes=codes)
"""


def pack_int4(q: np.ndarray) -> list[int]:
    flat = q.reshape(-1).astype(np.int16) & 0x0F
    if len(flat) % 2:
        flat = np.append(flat, 0)
    return (flat[0::2] | (flat[1::2] << 4)).astype(np.uint8).tolist()


def run_compare(
    tmp_path: Path,
    shipped,
    checkpoint: dict[str, np.ndarray],
    on_grid: Sequence[str] = (),
    tied_table: str | None = None,
    embedding: Sequence[str] = (),
    lookup_only: Sequence[str] = (),
    *,
    lookups: dict[str, str] | None = None,
    shared_table: bool = False,
    scales_types: dict[str, int] | None = None,
    vision: Sequence = (),
    encoders: bool = False,
    encoder_type: str = "tf_lite_vision_encoder",
    config: dict | None = None,
) -> dict:
    """`COMPARE_SCRIPT` on a fake bundle of `shipped` (name, ints, scales[, type]); the names in
    `embedding` are also read by an embedding lookup, those in `lookup_only` by nothing else."""
    fake = tmp_path / "fake"
    (fake / "litert_quantizer" / "utils").mkdir(parents=True)
    (fake / "safetensors").mkdir()
    (fake / "litert_quantizer" / "__init__.py").write_text("")
    (fake / "litert_quantizer" / "utils" / "__init__.py").write_text("")
    (fake / "litert_quantizer" / "utils" / "litertlm_utils.py").write_text(FAKE_LITERTLM)
    (fake / "litert_quantizer" / "utils" / "tfl_flatbuffer_utils.py").write_text(
        "TFL_OP_CODE_TO_NAME = {9: 'FULLY_CONNECTED', 7: 'EMBEDDING_LOOKUP'}\n"
    )
    (fake / "safetensors" / "__init__.py").write_text(FAKE_SAFE_OPEN)
    (fake / "safetensors" / "numpy.py").write_text(
        "import numpy as np\n\n\ndef load_file(path):\n    return dict(np.load(path))\n"
    )
    ckpt = tmp_path / "checkpoint"
    ckpt.mkdir()
    if config is not None:
        (ckpt / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with open(ckpt / "model.safetensors", "wb") as handle:
        savez: Any = np.savez  # numpy's stubs type **kwds as its keyword options
        savez(handle, **checkpoint)

    def described(name, q, s, *kind):
        return {
            "name": name,
            "shape": list(q.shape),
            "ints": pack_int4(q),
            # TensorType 0 is FLOAT32: those scales are written as float32 bytes.
            "scales": s.astype(np.float32 if (scales_types or {}).get(name) == 0 else np.float16)
            .tobytes()
            .hex(),
            "scales_type": (scales_types or {}).get(name, 1),
            "type": kind[0] if kind else 17,
            "embedding": name in embedding,
            "lookup_only": name in lookup_only,
            "lookup": (lookups or {}).get(name),
        }

    weights = [described(*w) for w in shipped]
    bundle = tmp_path / "model.litertlm"
    bundle.write_text(
        json.dumps(
            {
                "sections": [
                    {"type": "tf_lite_embedder", "weights": []},
                    {"type": "tf_lite_prefill_decode", "weights": weights},
                    {"type": encoder_type, "weights": [described(*w) for w in vision]},
                ]
            }
        )
    )
    work = tmp_path / "work"
    work.mkdir()
    (work / "gptq_core.py").write_bytes(int4_gptq.CORE_FILE.read_bytes())
    script = work / "litetune_int4_compare.py"
    script.write_text(int4_gptq.COMPARE_SCRIPT, encoding="utf-8")
    spec = work / "spec.json"
    spec.write_text(
        json.dumps(
            {
                "bundle": str(bundle),
                "checkpoint": str(ckpt),
                "on_grid": list(on_grid),
                "tied_table": tied_table,
                "shared_table": shared_table,
                "encoders": encoders,
            }
        )
    )
    result = work / "result.json"
    import os
    import sys

    env = dict(os.environ, PYTHONPATH=str(fake))
    proc = subprocess.run(
        [sys.executable, str(script), str(spec), str(result)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(result.read_text(encoding="utf-8"))


def grid_weight(seed: int, rows: int = 8, cols: int = 64):
    w, h = correlated(rows, cols, seed)
    q, s = gptq_core.gptq(w, h)
    q, _ = gptq_core.make_recoverable(q, s, w)
    return q, s, gptq_core.dequantize(q, s)


def test_the_comparison_passes_a_bundle_holding_exactly_the_saved_grid_weights(tmp_path):
    q0, s0, w0 = grid_weight(0)
    q1, s1, w1 = grid_weight(1)
    qkv = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
    report = run_compare(
        tmp_path,
        [("exporter/layer0/Linear_in_proj_qkv;", q0, s0), ("exporter/lm_head;", q1, s1)],
        # beside a float table GPTQ did not touch, which is not among the saved grid keys
        {qkv: w0, "lm_head.weight": w1, "model.language_model.embed_tokens.weight": w1 + 1},
        on_grid=[qkv, "lm_head.weight"],
    )
    assert int4_gptq.judge(report).passed, report
    assert report["shipped"] == 2 and report["equal"] == 2 and report["absent"] == []


def test_an_encoder_section_s_own_quantization_is_not_the_checks(tmp_path):
    """The exporter quantizes an encoder it keeps itself (int8 on Gemma 4 E2B's vision
    encoder); GPTQ leaves the towers alone, so their weights are none of the check's."""
    q0, s0, w0 = grid_weight(0)
    q1, s1, _ = grid_weight(1)
    report = run_compare(
        tmp_path,
        [("decoder/q_proj;", q0, s0)],
        {"model.language_model.layers.0.q_proj.weight": w0},
        on_grid=["model.language_model.layers.0.q_proj.weight"],
        vision=[("vision/q;", q1, s1, 9)],  # TensorType 9: INT8
        encoders=True,
    )
    assert int4_gptq.judge(report).passed, report
    assert report["equal"] == 1 and report["not_int4_block32"] == []


@pytest.mark.parametrize("section", ["tf_lite_vision_encoder", "tf_lite_audio_encoder_hw"])
@pytest.mark.parametrize("encoders", [True, False])
@pytest.mark.parametrize("same_as_decoder", [True, False])
def test_an_int4_weight_in_an_encoder_section_fails_the_check(
    tmp_path, encoders, section, same_as_decoder
):
    """GPTQ writes no encoder weight, so an int4 block-32 one there is one the readback rules
    reached -- even one equal to a decoder weight GPTQ wrote: failed where the bundle carries
    encoders (whose sections are read), unread where it does not."""
    q0, s0, w0 = grid_weight(0)
    q1, s1, _ = (q0, s0, w0) if same_as_decoder else grid_weight(1)
    report = run_compare(
        tmp_path,
        [("decoder/q_proj;", q0, s0)],
        {"model.language_model.layers.0.q_proj.weight": w0},
        on_grid=["model.language_model.layers.0.q_proj.weight"],
        vision=[("encoder/q;", q1, s1)],
        encoders=encoders,
        encoder_type=section,
    )
    verdict = int4_gptq.judge(report)
    if encoders:
        assert report["encoder_int4"] == [{"tensor": "encoder/q;"}]
        assert not verdict.passed and "in the encoders' sections" in verdict.detail
    else:
        assert verdict.passed, report


@pytest.mark.parametrize("multiplier, passed", [(0.22, True), (None, False), (0.3, False)])
def test_the_comparison_reads_the_fold_from_the_checkpoint_s_config(tmp_path, multiplier, passed):
    """Granite's o_proj at 0.22 times GPTQ's scales passes only where the GPTQ checkpoint's
    config.json declares residual_multiplier 0.22."""
    q0, s0, w0 = grid_weight(0)
    folded = gptq_core.stored_scale(np.float32(0.22) * s0)
    config = {"model_type": "granite"}
    if multiplier is not None:
        config["residual_multiplier"] = multiplier
    name = "model.layers.0.self_attn.o_proj.weight"
    report = run_compare(
        tmp_path, [("o_proj;", q0, folded)], {name: w0}, on_grid=[name], config=config
    )
    assert int4_gptq.judge(report).passed is passed, report
    assert len(report["scaled"]) == (1 if passed else 0)


def test_the_comparison_fails_one_integer_off(tmp_path):
    q0, s0, w0 = grid_weight(0)
    shipped = q0.copy()
    shipped[3, 5] = shipped[3, 5] + (1 if shipped[3, 5] < 7 else -1)
    report = run_compare(tmp_path, [("t", shipped, s0)], {"w.weight": w0}, on_grid=["w.weight"])
    verdict = int4_gptq.judge(report)
    assert not verdict.passed
    assert report["unmatched"][0]["closest"] == "w.weight"
    assert report["unmatched"][0]["max_abs_diff"] == pytest.approx(float(s0[3, 0]))


def test_the_comparison_fails_one_weight_shipped_in_place_of_another(tmp_path):
    qk, sk, wk = grid_weight(0)
    _, _, wv = grid_weight(1)
    report = run_compare(
        tmp_path,
        [("k_proj;", qk, sk), ("v_proj;", qk.copy(), sk)],
        {"k.weight": wk, "v.weight": wv},
        on_grid=["k.weight", "v.weight"],
    )
    verdict = int4_gptq.judge(report)
    assert not verdict.passed and "v.weight" in verdict.detail


def test_the_comparison_fails_a_fully_connected_weight_not_int4(tmp_path):
    q0, s0, w0 = grid_weight(0)
    report = run_compare(
        tmp_path,
        [("t", q0, s0), ("head;", q0, s0, 9)],
        {"w.weight": w0},
        on_grid=["w.weight"],
    )
    verdict = int4_gptq.judge(report)
    assert not verdict.passed and "not int4" in verdict.detail


def test_an_encoder_s_own_table_is_not_one_of_the_language_model_s_lookups(tmp_path):
    """The shared table is the language model's: a lookup inside an encoder's section reads a
    table of the encoder's, which the one-table rule is not about."""
    q0, s0, w0 = grid_weight(0)
    q1, s1, w1 = grid_weight(1)
    q2, s2, _ = grid_weight(2)
    report = run_compare(
        tmp_path,
        [("layer0;", q0, s0), ("lm_head;", q1, s1)],
        {"q.weight": w0, "model.embed_tokens.weight": w1},
        on_grid=["q.weight", "model.embed_tokens.weight"],
        lookups={"lm_head;": "shared"},
        lookup_only=["vision/patch_table;"],
        shared_table=True,
        vision=[("vision/patch_table;", q2, s2)],
        encoders=True,
    )
    verdict = int4_gptq.judge(report)
    assert verdict.passed, verdict.detail
    assert [t["tensor"] for t in report["lookup_tables"]] == ["lm_head;"]


def test_the_comparison_passes_a_lookup_reading_the_projections_table(tmp_path):
    q0, s0, w0 = grid_weight(0)
    q1, s1, w1 = grid_weight(1)
    report = run_compare(
        tmp_path,
        [("layer0;", q0, s0), ("lm_head;", q1, s1)],
        {"q.weight": w0, "model.embed_tokens.weight": w1},
        on_grid=["q.weight", "model.embed_tokens.weight"],
        lookups={"lm_head;": "shared"},
        shared_table=True,
    )
    verdict = int4_gptq.judge(report)
    assert verdict.passed, verdict.detail
    assert report["lookup_tables"] == [
        {"tensor": "lm_head;", "type": 17, "block": 32, "shares_projection": True}
    ]
    assert "stored once" in verdict.detail


def test_the_comparison_fails_a_lookup_with_a_table_of_its_own(tmp_path):
    q1, s1, w1 = grid_weight(1)
    report = run_compare(
        tmp_path,
        [("lm_head;", q1, s1)],
        {"model.embed_tokens.weight": w1},
        on_grid=["model.embed_tokens.weight"],
        lookups={"lm_head;": "own"},
        shared_table=True,
    )
    verdict = int4_gptq.judge(report)
    assert not verdict.passed
    assert "1 of its 1 embedding lookups read a table of their own (first: table)" in (
        verdict.detail
    )


def test_the_comparison_fails_a_lookup_with_the_projections_integers_and_scales_of_its_own(
    tmp_path,
):
    q1, s1, w1 = grid_weight(1)
    report = run_compare(
        tmp_path,
        [("lm_head;", q1, s1)],
        {"model.embed_tokens.weight": w1},
        on_grid=["model.embed_tokens.weight"],
        lookups={"lm_head;": "scales"},
        shared_table=True,
    )
    assert not int4_gptq.judge(report).passed
    assert report["lookup_tables"][0]["shares_projection"] is False


def test_the_comparison_compares_every_reading_of_a_weight(tmp_path):
    """A second signature reading the projection's integers with its scale bytes typed FLOAT32
    reads another weight: half as many scales as the grid has blocks."""
    q1, s1, w1 = grid_weight(1, rows=8, cols=128)
    report = run_compare(
        tmp_path,
        [("lm_head;", q1, s1)],
        {"lm_head.weight": w1},
        on_grid=["lm_head.weight"],
        lookups={"lm_head;": "fc32"},
    )
    assert report["not_int4_block32"] == [{"tensor": "head32", "scales": 16}]
    assert not int4_gptq.judge(report).passed


def test_a_second_reading_with_other_scales_fails_and_takes_no_checkpoint_weight(tmp_path):
    """Two equal weights GPTQ wrote, one stored: a second reading of that one buffer neither
    stands in for the missing weight nor passes when its scales make another weight."""
    q1, s1, w1 = grid_weight(1)
    report = run_compare(
        tmp_path,
        [("lm_head;", q1, s1)],
        {"a.weight": w1, "b.weight": w1.copy()},
        on_grid=["a.weight", "b.weight"],
        lookups={"lm_head;": "split2x"},
    )
    assert report["readings_differ"] == [{"tensor": "head2x"}]
    assert len(report["absent"]) == 1
    assert not int4_gptq.judge(report).passed


def test_an_equal_second_reading_takes_no_checkpoint_weight(tmp_path):
    q1, s1, w1 = grid_weight(1)
    report = run_compare(
        tmp_path,
        [("lm_head;", q1, s1)],
        {"a.weight": w1, "b.weight": w1.copy()},
        on_grid=["a.weight", "b.weight"],
        lookups={"lm_head;": "split"},
    )
    assert report["readings_differ"] == [] and len(report["absent"]) == 1
    assert not int4_gptq.judge(report).passed


def test_the_comparison_reads_scales_by_their_tensors_type(tmp_path):
    """FLOAT32 scales are read as float32: read as float16 the weight would not match."""
    q1, s1, w1 = grid_weight(1)
    report = run_compare(
        tmp_path,
        [("lm_head;", q1, s1)],
        {"lm_head.weight": w1},
        on_grid=["lm_head.weight"],
        scales_types={"lm_head;": 0},
    )
    assert int4_gptq.judge(report).passed, report


def test_the_comparison_fails_scales_of_a_type_the_quantizer_does_not_write(tmp_path):
    q1, s1, w1 = grid_weight(1)
    report = run_compare(
        tmp_path,
        [("lm_head;", q1, s1)],
        {"lm_head.weight": w1},
        on_grid=["lm_head.weight"],
        scales_types={"lm_head;": 9},
    )
    assert report["not_int4_block32"] == [{"tensor": "lm_head;", "scales_type": 9}]
    assert not int4_gptq.judge(report).passed


@pytest.mark.parametrize("variant", ["type9", "block64", "shape", "scales32", "scaleshape"])
def test_the_comparison_fails_a_lookup_on_the_projections_buffers_read_otherwise(tmp_path, variant):
    """The same integers and scales buffers read as another type, block or shape, or the scales
    read as another type (FLOAT32 over the projection's FLOAT16 bytes), are not the projection's
    table."""
    q1, s1, w1 = grid_weight(1)
    report = run_compare(
        tmp_path,
        [("lm_head;", q1, s1)],
        {"model.embed_tokens.weight": w1},
        on_grid=["model.embed_tokens.weight"],
        lookups={"lm_head;": variant},
        shared_table=True,
    )
    assert report["lookup_tables"][0]["shares_projection"] is False
    assert not int4_gptq.judge(report).passed


def test_the_comparison_fails_one_signatures_lookup_read_otherwise(tmp_path):
    q1, s1, w1 = grid_weight(1)
    report = run_compare(
        tmp_path,
        [("lm_head;", q1, s1)],
        {"model.embed_tokens.weight": w1},
        on_grid=["model.embed_tokens.weight"],
        lookups={"lm_head;": "badsig_lookup"},
        shared_table=True,
    )
    assert [t["shares_projection"] for t in report["lookup_tables"]].count(False) == 1
    assert not int4_gptq.judge(report).passed


def test_the_comparison_fails_one_signatures_projection_read_otherwise(tmp_path):
    """A weight read right by one signature and as int8 by another is not on the int4 grid."""
    q1, s1, w1 = grid_weight(1)
    report = run_compare(
        tmp_path,
        [("lm_head;", q1, s1)],
        {"lm_head.weight": w1},
        on_grid=["lm_head.weight"],
        lookups={"lm_head;": "badsig_fc"},
    )
    assert report["not_int4_block32"] == [{"tensor": "head8", "type": 9}]
    assert not int4_gptq.judge(report).passed


def test_the_comparison_pairs_each_signatures_lookup_with_its_own_scales(tmp_path):
    """A second signature reading the shared weight with scales of its own, and its lookup with
    them, still reads the one table: the pairing counts every fully connected op."""
    q1, s1, w1 = grid_weight(1)
    report = run_compare(
        tmp_path,
        [("lm_head;", q1, s1)],
        {"model.embed_tokens.weight": w1},
        on_grid=["model.embed_tokens.weight"],
        lookups={"lm_head;": "split"},
        shared_table=True,
    )
    assert report["lookup_tables"][0]["shares_projection"] is True
    assert int4_gptq.judge(report).passed


def test_the_comparison_reads_a_lookup_apart_as_fine_when_no_table_was_shared(tmp_path):
    """The embedder externalized, or a model without a tie: a lookup of its own is the layout."""
    q1, s1, w1 = grid_weight(1)
    report = run_compare(
        tmp_path,
        [("lm_head;", q1, s1)],
        {"lm_head.weight": w1},
        on_grid=["lm_head.weight"],
        lookups={"lm_head;": "own"},
    )
    verdict = int4_gptq.judge(report)
    assert verdict.passed, verdict.detail
    assert report["shared_table_expected"] is False and "stored once" not in verdict.detail


# ---------------------------------------------------------------------------
# The calibration rows are the sequences training saw
# ---------------------------------------------------------------------------


class WordTokenizer:
    """Splits on spaces, so a prompt and a completion tokenized together differ from apart."""

    eos_token_id = 2

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {"<bos>": 1, "<eos>": 2}

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict:
        ids = [self.vocab.setdefault(w, len(self.vocab) + 1) for w in text.split()]
        return {"input_ids": ([1] if add_special_tokens else []) + ids}

    def decode(self, ids) -> str:
        words = {v: k for k, v in self.vocab.items()}
        return " ".join(words[i] for i in ids)

    def apply_chat_template(
        self, messages, tools=None, tokenize=False, add_generation_prompt=False, **_
    ):
        text = "<bos>"
        if tools:
            text += " <tools> " + " ".join(t["function"]["name"] for t in tools)
        for m in messages:
            if m["role"] == "user":
                text += f" <user> {m['content']} <end>"
            else:
                text += f" <model>{m['content']} <end>"
        return text + (" <model>" if add_generation_prompt else "")


@pytest.fixture
def gptq_script_module(tmp_path):
    import importlib.util

    (tmp_path / "gptq_core.py").write_bytes(int4_gptq.CORE_FILE.read_bytes())
    path = tmp_path / "litetune_gptq.py"
    path.write_text(int4_gptq.gptq_script(), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("_litetune_gptq_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_calibration_rows_are_rendered_and_tokenized_as_training_does(gptq_script_module):
    tok = WordTokenizer()
    tools = [{"type": "function", "function": {"name": "lookup"}}]
    rows = [{"prompt": "card declined", "completion": "card_declined"}]
    ids, terminator = gptq_script_module.calibration_ids(
        tok, rows, {"runtime_rendered": True, "tools": tools, "call_probe": None}, 512
    )
    prompt = tok("<bos> <tools> lookup <user> card declined <end> <model>", False)["input_ids"]
    answer = tok("card_declined", False)["input_ids"]  # on its own, not joined to "<model>"
    end = tok("<end>", False)["input_ids"]  # the turn's terminator, from the template
    assert ids == [prompt + answer + end]
    assert terminator["source"] == "chat_template"


def test_prerendered_calibration_rows_are_the_prompt_as_given(gptq_script_module):
    tok = WordTokenizer()
    rows = [{"prompt": "<start> card declined", "completion": "card_declined"}]
    ids, _ = gptq_script_module.calibration_ids(
        tok, rows, {"runtime_rendered": False, "tools": None, "call_probe": None}, 3
    )
    assert ids == [tok("<start> card declined", True)["input_ids"][:3]]


class CharTokenizer:
    "One id a character, a BOS where special tokens are asked: the seam of two halves shows."

    bos_token_id, eos_token_id, pad_token_id, chat_template = 1, 2, 0, None

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": ([1] if add_special_tokens else []) + [ord(c) for c in text]}

    def decode(self, ids, **_):
        return "".join(chr(i) for i in ids if i > 2)


@pytest.mark.parametrize("whole", [True, False])
def test_general_text_without_a_template_is_one_paragraph_tokenized_once(gptq_script_module, whole):
    """A checkpoint whose rows are raw text calibrates on general text as the paragraph reads:
    its halves joined by the space `general_text` split them at, tokenized once, BOS first and
    the EOS last. Without `whole_rows` (rows of a task) the halves stay as training reads them."""
    tok = CharTokenizer()
    rows = [{"prompt": "Tower Bridge crosses", "completion": "the Thames in London"}]
    rendering = {"runtime_rendered": False, "whole_rows": whole}
    ids, terminator = gptq_script_module.calibration_ids(tok, rows, rendering, 512)
    paragraph = [1] + [ord(c) for c in "Tower Bridge crosses the Thames in London"] + [2]
    halves = [1] + [ord(c) for c in "Tower Bridge crossesthe Thames in London"] + [2]
    assert ids == [paragraph if whole else halves]
    assert terminator["ids"] == [2]


def test_general_text_with_a_template_is_a_turn_and_its_reply_as_before(gptq_script_module):
    """With a chat template general text's halves are a user turn and a reply: `whole_rows`
    changes nothing, so the rows and the files built from them stay what they were."""
    tok = WordTokenizer()
    rows = [{"prompt": "card declined", "completion": "card_declined"}]
    given = {"runtime_rendered": True, "tools": None, "call_probe": None}
    assert gptq_script_module.calibration_ids(
        tok, rows, given | {"whole_rows": True}, 512
    ) == gptq_script_module.calibration_ids(tok, rows, given, 512)


def test_general_text_is_marked_whole_in_gptqs_spec_and_no_other_rows_are(tmp_path):
    source = int4_gptq.CalibrationSource(tmp_path / "rows.jsonl", int4_gptq.GENERAL_TEXT, "x")
    rendering: dict[str, Any] = {"runtime_rendered": None}

    def spec(given: int4_gptq.CalibrationSource) -> dict[str, Any]:
        return int4_gptq._spec_dict(
            model="m",
            source=given,
            work=tmp_path,
            checkpoint=tmp_path / "out",
            rendering=rendering,
            untie_head=False,
            keep_tied_head=False,
            progress_out=None,
        )

    assert spec(source)["rendering"] == {"runtime_rendered": None, "whole_rows": True}
    task = int4_gptq.CalibrationSource(tmp_path / "rows.jsonl", int4_gptq.FROM_FLAG, "x")
    assert spec(task)["rendering"] == {"runtime_rendered": None}


def test_a_calibration_row_holding_a_line_separator_is_read_whole(tmp_path):
    import time

    from litetune.int4_gptq import GPTQ_SCRIPT

    namespace = {"__name__": "gptq_under_test", "json": json, "Path": Path, "time": time}
    exec(compile(GPTQ_SCRIPT, "gptq_script.py", "exec"), namespace)  # noqa: S102
    path = tmp_path / "calibration.jsonl"
    path.write_text(
        json.dumps({"prompt": "a b", "completion": "c\u0085d"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    rows = namespace["rows_of"](path)

    assert [(r["prompt"], r["completion"]) for r in rows] == [("a b", "c\u0085d")]


def test_a_base_named_by_base_model_alone_is_converted_with_its_thinking(
    gptq_fake, split, tmp_path
):  # noqa: F811
    """A local Qwen3.5-4B in a folder whose name gives no size, converted with `--base-model
    Qwen/Qwen3.5-4B`: GPTQ's rows and the bundle's template are both rendered with thinking
    off, read from the flag (`models.trained_thinking`)."""
    from test_export import GENERIC_MODEL, QWEN35_4B_TEMPLATE, _chat_template_check

    base = tmp_path / "qwen-big"
    base.mkdir()
    (base / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5", "architectures": ["Qwen3_5ForConditionalGeneration"]}),
        encoding="utf-8",
    )
    fake = gptq_fake.toolchain
    fake.chat_template = QWEN35_4B_TEMPLATE
    fake.special_tokens = {"eos_token": "<|im_end|>", "pad_token": "<|endoftext|>"}
    fake.metadata_extra = GENERIC_MODEL
    fake.repack_metadata_span = (0, 16)

    result = run_export(
        ExportRequest(
            model=str(base),
            base_model="Qwen/Qwen3.5-4B",
            output_dir=tmp_path / "out",
            recipes=("int4",),
            gptq=True,
            calibration_data=split,
        )
    )

    assert gptq_fake.gptq_runs, result.checks
    assert gptq_fake.gptq_runs[0]["rendering"]["enable_thinking"] is False
    assert _chat_template_check(result).observed.get("enable_thinking") is False


# -- which key holds which module's values (`key_of_each`) ----------------------------------------


def test_equal_values_go_to_the_key_their_name_ends_as():
    # Gemma 4's q_norm of seventeen layers hold one value; each is its own layer's.
    wanted = {f"model.language_model.layers.{i}.self_attn.q_norm": "d" for i in (13, 15, 16)}
    saved = [
        (f"model.language_model.layers.{i}.self_attn.q_norm.weight", "d") for i in (16, 13, 15)
    ]
    found, left = gptq_core.key_of_each(wanted, saved)
    assert left == []
    assert all(key == f"{name}.weight" for name, key in found.items())


def test_a_name_saved_under_another_prefix_is_found_by_its_end():
    found, left = gptq_core.key_of_each(
        {"model.layers.1.input_layernorm": "a", "model.layers.2.input_layernorm": "a"},
        [
            ("model.language_model.layers.2.input_layernorm.weight", "a"),
            ("model.language_model.layers.1.input_layernorm.weight", "a"),
        ],
    )
    assert left == [] and found["model.layers.1.input_layernorm"].endswith(
        "layers.1.input_layernorm.weight"
    )


def test_equal_values_whose_names_do_not_tell_them_apart_are_not_placed():
    found, left = gptq_core.key_of_each(
        {"a.x": "d", "b.x": "d"}, [("p.x.weight", "d"), ("q.x.weight", "d")]
    )
    assert found == {} and left == ["a.x", "b.x"]


def test_two_modules_never_take_one_key():
    found, left = gptq_core.key_of_each({"a.norm": "d", "b.norm": "d"}, [("c.norm.weight", "d")])
    assert found == {} and left == ["a.norm", "b.norm"]


def test_a_module_with_values_of_its_own_takes_its_key_whatever_its_name():
    found, left = gptq_core.key_of_each(
        {"m.q_proj": "1", "m.k_proj": "2"}, [("x", "2"), ("y", "1")]
    )
    assert found == {"m.q_proj": "y", "m.k_proj": "x"} and left == []


def test_one_module_whose_values_two_keys_hold_alike_is_not_placed():
    found, left = gptq_core.key_of_each({"a.x": "d"}, [("p.x.weight", "d"), ("q.x.weight", "d")])
    assert found == {} and left == ["a.x"]


class _Module:
    def __init__(self, *children):
        self.children_ = list(children)

    def modules(self):
        yield self
        for child in self.children_:
            yield from child.modules()


class _Linear(_Module):
    pass


class _ModuleList(_Module):
    def __len__(self):
        return len(self.children_)

    def __iter__(self):
        return iter(self.children_)


class _Model(_Module):
    def __init__(self, tower, decoder):
        super().__init__(tower, decoder)
        self.decoder = decoder

    def get_decoder(self):
        return self.decoder


_FAKE_TORCH = SimpleNamespace(nn=SimpleNamespace(ModuleList=_ModuleList, Linear=_Linear))


def _stack(n):
    return _ModuleList(*(_Module(_Linear()) for _ in range(n)))


def test_gptq_takes_the_decoders_stack_when_a_tower_is_as_deep(gptq_script_module):
    """InternVL3-1B: InternViT's 24 layers come first and are as many as Qwen2's 24."""
    tower, layers = _stack(24), _stack(24)
    model = _Model(_Module(tower), _Module(layers))

    assert gptq_script_module.decoder_layers(model, _FAKE_TORCH) is layers


def test_gptq_takes_the_decoders_stack_when_a_tower_is_deeper(gptq_script_module):
    tower, layers = _stack(12), _stack(32)
    assert gptq_script_module.decoder_layers(_Model(tower, layers), _FAKE_TORCH) is layers
    tower, layers = _stack(32), _stack(12)
    assert gptq_script_module.decoder_layers(_Model(tower, layers), _FAKE_TORCH) is layers


def test_gptq_finds_no_stack_where_the_decoder_holds_none(gptq_script_module):
    # A tower beside a decoder with no stack in it: not the tower in the decoder's place, and
    # the decoder missed, which `main` ends unfinished rather than rounds.
    model = _Model(_stack(24), _Module(_Linear()))
    assert gptq_script_module.decoder_layers(model, _FAKE_TORCH) is None
    assert gptq_script_module.decoder_missed(model, _FAKE_TORCH) is True


def test_gptq_finds_no_stack_where_get_decoder_gives_none(gptq_script_module):
    model = _Model(_stack(24), None)
    model.children_ = [model.children_[0]]
    assert gptq_script_module.decoder_layers(model, _FAKE_TORCH) is None
    assert gptq_script_module.decoder_missed(model, _FAKE_TORCH) is True


def test_a_model_with_no_stack_anywhere_is_no_decoder_missed(gptq_script_module):
    # Rounded to nearest, as it always was: GPTQ found nothing it applies to.
    model = _Model(_Module(_Linear()), _Module(_Linear()))
    assert gptq_script_module.decoder_layers(model, _FAKE_TORCH) is None
    assert gptq_script_module.decoder_missed(model, _FAKE_TORCH) is False
    assert gptq_script_module.decoder_missed(_Module(_Linear()), _FAKE_TORCH) is False


def test_gptq_takes_the_longest_stack_without_a_decoder_to_ask(gptq_script_module):
    first, second = _stack(24), _stack(32)
    assert gptq_script_module.decoder_layers(_Module(first, second), _FAKE_TORCH) is second
    first, second = _stack(24), _stack(24)
    assert gptq_script_module.decoder_layers(_Module(first, second), _FAKE_TORCH) is first
    assert gptq_script_module.decoder_layers(_Module(_Linear()), _FAKE_TORCH) is None


@pytest.mark.parametrize(
    ("entry", "named"),
    [
        ({"tensor": "t3", "block": 64}, "first: t3)"),
        ({"subgraph": 1, "op": "w;out", "op_name_not_unique": True}, "first: op w;out (graph 1))"),
    ],
)
def test_the_verdict_names_what_the_first_entry_not_in_blocks_of_32_is_about(entry, named):
    # An entry about an op (an output name two fully connected ops share) carries no tensor:
    # the op is named instead.
    a = np.arange(64, dtype=np.float32).reshape(2, 32)
    report = gptq_core.match_exact([("t0", a)], {"x.weight": a})
    verdict = int4_gptq.judge(report | {"not_int4_block32": [entry]})
    assert not verdict.passed and named in verdict.detail


# ---------------------------------------------------------------------------
# The output projection at int8 per channel (`recipes.head_int8`)
# ---------------------------------------------------------------------------


def _head_report(found) -> dict:
    a = np.arange(64, dtype=np.float32).reshape(2, 32)
    report = gptq_core.match_exact([("t0", a.copy())], {"x.weight": a})
    expected = {"name": "lm_head", "module": "lm_head", "rows": 8}
    return report | {"not_int4_block32": [], "head_int8": {"expected": expected, "found": found}}


INT8_HEAD = {
    "tensor": "m/torch.nn.modules.linear.Linear_lm_head;",
    "type": int4_gptq.INT8,
    "blockwise": False,
    "scales": 8,
    "rows": 8,
    "quantized_dimension": 0,
    "zero_points": 0,
    "values": {"equal": True, "values_off": 0, "scale_max_rel": 0.0},
}


def test_a_head_stored_int8_per_channel_passes_and_is_said():
    verdict = int4_gptq.judge(_head_report([INT8_HEAD, dict(INT8_HEAD)]))
    assert verdict.passed, verdict.detail
    assert "the output projection lm_head is int8 per channel" in verdict.detail


@pytest.mark.parametrize(
    "wrong",
    [
        {"type": 17},  # int4: GPTQ's grid or the toolchain's, not the int8 the layout keeps
        {"type": 0},  # float: the rule reached nothing
        {"blockwise": True},
        {"scales": 1},  # one scale for the tensor, not one a row
        {"quantized_dimension": 1},
        {"zero_points": 3},
        # Laid out right, its integers or scales not the checkpoint's projection rounded per row.
        {"values": {"equal": False, "values_off": 8192, "scale_max_rel": 0.0}},
        {"values": {"equal": False, "detail": "no checkpoint weight of its shape [8, 32]"}},
        {"values": None},
    ],
)
def test_a_head_stored_otherwise_fails(wrong):
    verdict = int4_gptq.judge(_head_report([INT8_HEAD, INT8_HEAD | wrong]))
    assert not verdict.passed
    assert "is to be int8 per channel, and the bundle stores it otherwise" in verdict.detail


def test_a_bundle_without_the_head_fails():
    verdict = int4_gptq.judge(_head_report([]))
    assert not verdict.passed and "no fully connected weight of the bundle is it" in verdict.detail


def test_the_head_is_expected_at_int8_only_where_gptq_left_it_to_the_quantizer():
    left = int4_gptq.Int4Weights(
        method="gptq",
        report={"head": {"name": "model.lm_head", "method": int4_gptq.HEAD_INT8_METHOD, "rows": 9}},
    )
    assert int4_gptq.head_int8_expected(left) == {
        "name": "model.lm_head",
        "module": "lm_head",
        "rows": 9,
    }
    gptqd = int4_gptq.Int4Weights(
        method="gptq", report={"head": {"name": "lm_head", "method": "gptq", "rows": 9}}
    )
    assert int4_gptq.head_int8_expected(gptqd) is None


def test_gptq_leaves_the_head_to_the_quantizer_in_the_script():
    """The step's own branch: with `head_int8` it computes no Hessian for the projection."""
    script = int4_gptq.gptq_script()
    branch = script[script.index('elif spec.get("head_int8"):') :]
    branch = branch[: branch.index("else:")]
    assert "method = HEAD_INT8_METHOD" in branch and "hessians" not in branch
    assert 'HEAD_INT8_METHOD = "quantizer int8 channelwise"' in script
    assert int4_gptq.HEAD_INT8_METHOD == "quantizer int8 channelwise"


def _table(kind: int = 9, blockwise: bool = False, scales: int = 96, values: bool = True) -> dict:
    return {
        "tensor": "embedder/table",
        "type": kind,
        "blockwise": blockwise,
        "scales": scales,
        "rows": 96,
        "quantized_dimension": 0,
        "zero_points": 0,
        "values": {"equal": values},
    }


@pytest.mark.parametrize(
    "found, passed",
    [
        ([_table(), _table()], True),
        ([], False),  # no lookup read at all: the embedder section was not reached
        ([_table(), _table(kind=17, blockwise=True, scales=96 * 2)], False),  # an int4 table
        ([_table(scales=1)], False),  # one scale for the whole table
        ([_table(), _table(values=False)], False),  # its integers or scales not the table's
    ],
)
def test_an_int8_table_recipe_holds_every_embedding_lookup_to_int8_per_channel(found, passed):
    report = {"shipped": 4, "equal": 4, "tables_int8": {"found": found}}
    held = int4_gptq.judge(report)
    assert held.passed is passed, held.detail
    if not passed:
        assert held.detail.startswith("the embedding table is to be int8 per channel, and ")


def _beside(tmp_path: Path, provenance: bool, record: Any) -> Path:
    model = tmp_path / "models" / "base"
    model.mkdir(parents=True)
    if provenance:
        (model / models.PROVENANCE_NAME).write_text("{}", encoding="utf-8")
    if record is not None:
        text = record if isinstance(record, str) else json.dumps(record)
        (model.parent / int4_gptq.TRAIN_CONFIG).write_text(text, encoding="utf-8")
    return model


@pytest.mark.parametrize(
    "provenance, record, origin",
    [
        # A base model beside another checkpoint's record: general text, as with none.
        (False, {"model_dir": "/models/other", "data": "/data/x.jsonl"}, int4_gptq.GENERAL_TEXT),
        (True, {"model_dir": "/models/other", "data": "/data/x.jsonl"}, int4_gptq.GENERAL_TEXT),
        (False, None, int4_gptq.GENERAL_TEXT),
        # Its own record, whose split is not here, or one that cannot be read: not general text.
        (
            True,
            {"model_dir": "/elsewhere/base", "data": "/nowhere.jsonl"},
            int4_gptq.SELF_GENERATED,
        ),
        (True, "{not json", int4_gptq.SELF_GENERATED),
    ],
)
def test_general_text_follows_whose_record_is_beside_the_checkpoint(
    tmp_path, provenance, record, origin
):
    model = _beside(tmp_path, provenance, record)
    source = int4_gptq.calibration_source(model, None, self_generated=True, general=True)
    assert source.origin == origin, source.detail


def _compare_namespace() -> dict:
    "`COMPARE_SCRIPT`'s functions, without running its main (it needs litert-quantizer)."
    source = int4_gptq.COMPARE_SCRIPT
    space: dict = {"__name__": "_compare_under_test", "__file__": str(int4_gptq.CORE_FILE)}
    exec(source[: source.index("\ndef main(")], space)  # noqa: S102
    return space


def _rounded(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    "`weight` as the quantizer stores it int8 per channel."
    scales = (np.maximum(np.abs(weight).max(axis=1), 1e-9) / 127.0).astype(np.float32)
    return np.clip(np.rint(weight / scales[:, None]), -128, 127).astype(np.int8), scales


@pytest.mark.parametrize(
    "wrong", ["none", "negated", "zeros", "scale", "scale_slightly", "one_code"]
)
def test_the_compare_script_holds_int8_codes_and_scales_to_the_checkpoints_weight(wrong):
    """The int8 projection and tables are the checkpoint's weight rounded per row: negated
    integers, a table of zeros, a wrong scale (even one whose values all stay within half a step)
    or one integer off fail; the right rounding passes."""
    check = _compare_namespace()["per_channel_check"]
    rng = np.random.default_rng(0)
    weight = rng.normal(size=(16, 64)).astype(np.float32)
    weight[3] = 0.0  # a row of zeros: the quantizer's 1e-9 floor
    # A row on the grid itself: a scale a thousandth off keeps every value within half a step.
    weight[5] = np.concatenate([[127.0], rng.integers(-127, 128, size=63)]).astype(np.float32) / 64
    codes, scales = _rounded(weight)
    if wrong == "negated":
        codes = -codes
    elif wrong == "zeros":
        codes = np.zeros_like(codes)
    elif wrong == "scale":
        scales = scales.copy()
        scales[5] *= 1.01
    elif wrong == "scale_slightly":
        # Every value within half a step still, the scale not the quantizer's.
        scales = scales.copy()
        scales[5] *= 1.001
    elif wrong == "one_code":
        codes = codes.copy()
        codes[7, 9] += 2 if codes[7, 9] < 120 else -2
    got = check(codes, scales, weight)
    assert got["equal"] is (wrong == "none"), got


def test_the_compare_script_reads_int8_values_against_the_weight_of_their_shape():
    """Among the checkpoint's candidates the one of the stored tensor's shape is read; none of
    its shape fails."""
    space = _compare_namespace()
    weight = np.random.default_rng(1).normal(size=(8, 32)).astype(np.float32)
    codes, scales = _rounded(weight)
    space["stored_int8"] = lambda *a: (codes, scales)
    space["VALUES_READ"].clear()
    tensor = type("T", (), {"buffer": 1})()
    q = type("Q", (), {"scale": list(scales)})()
    got = space["int8_values"](None, None, 0, tensor, q, {"other": np.zeros((4, 4)), "t": weight})
    assert got["equal"] and got["weight"] == "t"
    space["VALUES_READ"].clear()
    got = space["int8_values"](None, None, 0, tensor, q, {"other": np.zeros((4, 4))})
    assert not got["equal"] and "no checkpoint weight of its shape" in got["detail"]


# `safetensors.safe_open` over the fake checkpoint, an .npz: its names, a tensor whole, and a
# tensor's slice with its shape, as the compare script reads them.
FAKE_SAFE_OPEN = """
import numpy as np


class _Slice:
    def __init__(self, value):
        self.value = value

    def get_shape(self):
        return list(self.value.shape)

    def __getitem__(self, key):
        return self.value[key]


class _Open:
    def __init__(self, path):
        self.data = dict(np.load(path))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def keys(self):
        return list(self.data)

    def get_tensor(self, name):
        return self.data[name]

    def get_slice(self, name):
        return _Slice(self.data[name])


def safe_open(path, framework="numpy"):
    return _Open(path)
"""


def _values_of(space, codes, scales, candidates):
    space["stored_int8"] = lambda *a: (codes, scales)
    space["VALUES_READ"].clear()
    tensor = type("T", (), {"buffer": 1})()
    q = type("Q", (), {"scale": list(scales)})()
    return space["int8_values"](None, None, 0, tensor, q, candidates)


@pytest.mark.parametrize("stored", ["head", "table"])
def test_an_untied_head_and_table_are_each_held_to_their_own_weight(stored):
    """With the projection a weight of its own (tie_word_embeddings false), the head rounds that
    weight and the table its own: a head storing the table's rounding fails, and a table storing
    the head's, though each equals a weight of its shape."""
    space = _compare_namespace()
    rng = np.random.default_rng(2)
    weights = {
        "model.embed_tokens.weight": rng.normal(size=(8, 32)).astype(np.float32),
        "lm_head.weight": rng.normal(size=(8, 32)).astype(np.float32),
    }
    heads, tables = space["int8_roles"](weights, "lm_head.weight")
    assert set(heads) == {"lm_head.weight"} and set(tables) == {"model.embed_tokens.weight"}
    own = "lm_head.weight" if stored == "head" else "model.embed_tokens.weight"
    other = "model.embed_tokens.weight" if stored == "head" else "lm_head.weight"
    candidates = heads if stored == "head" else tables
    right = _values_of(space, *_rounded(weights[own]), candidates)
    assert right["equal"] and right["weight"] == own
    swapped = _values_of(space, *_rounded(weights[other]), candidates)
    assert not swapped["equal"], swapped


def test_a_tied_head_is_held_to_the_token_table_it_is_saved_as():
    """A projection the checkpoint does not hold apart is tied: transformers saves it as the
    token table, which the head is to round. Two tables of the head's shape leave no one weight
    it rounds, and fail."""
    space = _compare_namespace()
    rng = np.random.default_rng(3)
    table = rng.normal(size=(8, 32)).astype(np.float32)
    heads, _ = space["int8_roles"]({"model.embed_tokens.weight": table}, "lm_head.weight")
    got = _values_of(space, *_rounded(table), heads)
    assert got["equal"] and got["weight"] == "model.embed_tokens.weight"
    two = {"model.embed_tokens.weight": table, "model.other_embed.weight": table * 2}
    heads, _ = space["int8_roles"](two, "lm_head.weight")
    got = _values_of(space, *_rounded(table), heads)
    assert not got["equal"] and "2 checkpoint weights of its shape" in got["detail"]


@pytest.mark.parametrize(
    "row, codes, equal",
    [
        ([127.0, 0.5001], [127, 1], True),
        ([127.0, 0.5001], [127, 0], False),
        ([127.0, 0.4999], [127, 1], False),
        # Exactly representable in float32 and strictly above the half: 1, as the quantizer's
        # np.rint of the float32 quotient gives, and not 0.
        ([127.0, 0.5000004768371582], [127, 1], True),
        ([127.0, 0.5000004768371582], [127, 0], False),
        # An exact half, rounded to even as np.rint does: 0.5 to 0, 1.5 to 2.
        ([127.0, 0.5], [127, 0], True),
        ([127.0, 0.5], [127, 1], False),
        ([127.0, 1.5], [127, 2], True),
        ([127.0, 1.5], [127, 1], False),
        # The narrow range of a symmetric 8-bit tensor: -127 at the row's negative bound.
        ([-127.0, 3.0], [-127, 3], True),
        ([-127.0, 3.0], [-128, 3], False),
    ],
)
def test_each_int8_code_is_the_quantizers_own_float32_rounding(row, codes, equal):
    check = _compare_namespace()["per_channel_check"]
    weight = np.asarray([row], dtype=np.float32)
    got = check(np.asarray([codes], dtype=np.int8), np.asarray([1.0], np.float32), weight)
    assert got["equal"] is equal, got


@pytest.mark.parametrize("code, equal", [(34, True), (33, False)])
def test_an_int8_code_is_the_float32_quotients_not_the_exact_ones(code, equal):
    """w / scale in float32 rounds to 34 where the exact quotient rounds to 33: the quantizer
    divides in float32, so 34 is its integer and 33 is not."""
    check = _compare_namespace()["per_channel_check"]
    bound, value = np.float32(5.0563788414001465), np.float32(1.3337692022323608)
    scale = bound / np.float32(127.0)
    assert np.rint(np.divide(value, scale, dtype=np.float32)) == 34
    assert np.rint(np.float64(value) / np.float64(scale)) == 33
    weight = np.asarray([[bound, value]], dtype=np.float32)
    got = check(np.asarray([[127, code]], np.int8), np.asarray([scale], np.float32), weight)
    assert got["equal"] is equal, got


def test_a_scale_off_the_quantizers_by_one_float32_step_fails():
    check = _compare_namespace()["per_channel_check"]
    weight = np.asarray([[127.0, 3.0]], dtype=np.float32)
    scale = np.nextafter(np.float32(1.0), np.float32(2.0))
    got = check(np.asarray([[127, 3]], dtype=np.int8), np.asarray([scale], np.float32), weight)
    assert got["equal"] is False and got["values_off"] == 0, got


def test_the_int8_check_reads_a_weight_in_blocks_of_rows_to_the_same_verdict(tmp_path, monkeypatch):
    """A weight is read from its safetensors file in blocks of rows (`Rows`): the verdict is the
    whole weight's, a wrong integer in the first block and one in the last both counted."""
    import types

    fake = types.ModuleType("safetensors")
    exec(FAKE_SAFE_OPEN, fake.__dict__)  # noqa: S102
    monkeypatch.setitem(sys.modules, "safetensors", fake)
    space = _compare_namespace()
    weight = np.random.default_rng(4).normal(size=(10, 64)).astype(np.float32)
    with open(tmp_path / "m.safetensors", "wb") as handle:
        np.savez(handle, **{"model.embed_tokens.weight": weight})
    shapes = space["tensor_shapes"](tmp_path / "m.safetensors")
    assert shapes == {"model.embed_tokens.weight": (10, 64)}
    rows = space["Rows"](tmp_path / "m.safetensors", "model.embed_tokens.weight", (10, 64))
    codes, scales = _rounded(weight)
    whole = space["per_channel_check"](codes, scales, weight)
    assert space["per_channel_check_rows"](codes, scales, rows, step=3) == whole
    assert whole["equal"]
    codes = codes.copy()
    for row in (1, 9):
        codes[row, 5] += 1 if codes[row, 5] < 127 else -1
    got = space["per_channel_check_rows"](codes, scales, rows, step=3)
    assert not got["equal"] and got["values_off"] == 2
    # A NaN scale in one block fails the weight, and the reported maximum keeps it though a later
    # block's scales are exact.
    codes, scales = _rounded(weight)
    scales = scales.copy()
    scales[4] = np.nan
    got = space["per_channel_check_rows"](codes, scales, rows, step=3)
    assert not got["equal"] and np.isnan(got["scale_max_rel"]), got


@pytest.mark.parametrize(
    "name, rows, expected",
    [
        ("model/Linear_lm_head;decode/w", 262144, True),
        # A weight named by the module but not of the vocabulary's rows (a fused copy, another
        # graph's) is not the projection; nor is one of its rows named otherwise.
        ("model/Linear_lm_head;decode/w", 640, False),
        ("model/Linear_o_proj;decode/w", 262144, False),
    ],
)
def test_the_compare_script_finds_the_head_by_its_module_and_its_rows(name, rows, expected):
    is_head = _compare_namespace()["is_head"]
    head = {"name": "lm_head", "module": "lm_head", "rows": 262144}
    assert is_head(head, name, (rows, 640)) is expected
    assert is_head(None, name, (rows, 640)) is False
