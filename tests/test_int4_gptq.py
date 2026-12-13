"""int4 by GPTQ: the arithmetic (`gptq_core`), the calibration source and the convert path.

`gptq_core` runs for real with the host interpreter's numpy. The GPTQ and comparison scripts
need torch and ai-edge-quantizer, which the test environment does not have, so their part of
`StageEnv.run` is faked here (`GptqFake`), on top of `test_export`'s fake exporter.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from test_export import FakeToolchain, RecipeRun, request_for, toolchain  # noqa: F401

from litetune import envs, gptq_core, int4_gptq
from litetune.checks import Outcome
from litetune.export import ExportRequest, run_export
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


def test_pictures_and_audio_are_not_for_gptq():
    assert int4_gptq.skip_reason(images=False, audio=False) is None
    assert "pictures" in (int4_gptq.skip_reason(images=True, audio=False) or "")
    assert "audio" in (int4_gptq.skip_reason(images=False, audio=True) or "")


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
        self.partial_checkpoint = False

    def __call__(self, args, timeout: int = 3600, **kwargs) -> subprocess.CompletedProcess:
        if args[0] == "python" and Path(args[1]).name == "litetune_gptq.py":
            spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
            self.gptq_runs.append(spec | {"timeout": timeout})
            if self.partial_checkpoint:
                Path(spec["out"]).mkdir(parents=True)
                (Path(spec["out"]) / "model.safetensors").write_bytes(b"half")
            if self.gptq_raises is not None:
                raise self.gptq_raises
            if self.gptq_returncode:
                code = self.gptq_returncode
                return subprocess.CompletedProcess(args, code, "", "Traceback\nBoom")
            if self.write_checkpoint and self.gptq_report.get("method") == "gptq":
                Path(spec["out"]).mkdir(parents=True)
                (Path(spec["out"]) / "config.json").write_text("{}", encoding="utf-8")
            Path(args[3]).write_text(json.dumps(self.gptq_report), encoding="utf-8")
            return subprocess.CompletedProcess(args, 0, "", "")
        if args[0] == "python" and Path(args[1]).name == "litetune_int4_compare.py":
            self.compares.append(json.loads(Path(args[2]).read_text(encoding="utf-8")))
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
    assert export.toolchain_recipe == "readback_dynamic_wi4b32_afp32.json"
    assert export.int4 is not None and export.int4["method"] == "gptq"
    assert export.int4["bundle_check"]["passed"] is True
    assert "by GPTQ on 256 calibration rows" in export.check.detail
    assert gptq_fake.gptq_runs[0]["data"] == str(split)
    assert export.as_dict()["int4"]["calibration"]["origin"] == int4_gptq.FROM_FLAG


def test_gptq_runs_once_for_two_int4_recipes_and_its_checkpoint_is_removed(
    gptq_fake,
    request_for,  # noqa: F811
    split,
):
    result = run_export(
        gptq_request(request_for, split, ("int4", "dynamic_wi4b32_emb8_afp32", "dynamic_wi8_afp32"))
    )
    assert all(e.ok for e in result.exports)
    assert len(gptq_fake.gptq_runs) == 1
    assert len(gptq_fake.compares) == 2
    assert result.exports[2].int4 is None and "int4" not in result.exports[2].as_dict()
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


def test_a_refused_readback_is_exported_again_rounded_and_said(gptq_fake, request_for, split):  # noqa: F811
    gptq_fake.toolchain.runs = {
        str(readback_recipe("int4")): RecipeRun(returncode=1, stderr="RuntimeError: recover")
    }
    result = run_export(gptq_request(request_for, split))
    (export,) = result.exports
    assert export.ok
    assert len(gptq_fake.toolchain.exports) == 2
    assert export.int4 is not None and export.int4["method"] == int4_gptq.ROUND_TO_NEAREST
    assert "exited 1" in export.int4["reason"]
    assert export.int4["gptq_attempt"]["method"] == "gptq"
    assert "rounded to nearest" in export.check.detail
    assert any("rounded to nearest" in line for line in result.limitations)


def test_without_calibration_rows_int4_is_rounded_and_says_why(gptq_fake, request_for):  # noqa: F811
    result = run_export(request_for(("int4",), gptq=True))
    (export,) = result.exports
    assert export.ok and not gptq_fake.gptq_runs
    assert export.int4 is not None and export.int4["method"] == int4_gptq.ROUND_TO_NEAREST
    assert "no calibration rows" in export.int4["reason"]
    assert "GPTQ skipped" in export.check.detail
    (call,) = gptq_fake.toolchain.exports
    assert "--quantization_recipe=" + str(readback_recipe("int4")) not in call.argv


def test_a_failed_gptq_step_rounds_and_records_its_exit(gptq_fake, request_for, split):  # noqa: F811
    gptq_fake.gptq_returncode = 3
    result = run_export(gptq_request(request_for, split))
    (export,) = result.exports
    assert export.ok
    assert export.int4 is not None and "exited 3: Boom" in export.int4["reason"]


def test_a_gptq_step_out_of_time_rounds_and_says_so(gptq_fake, request_for, split):  # noqa: F811
    gptq_fake.gptq_raises = subprocess.TimeoutExpired(["python"], 5)
    result = run_export(gptq_request(request_for, split))
    (export,) = result.exports
    assert export.ok
    assert export.int4 is not None
    assert export.int4["reason"] == ("the GPTQ step did not finish within --timeout-s (1800 s)")
    # --timeout-s bounds the step, as it bounds each export.
    assert gptq_fake.gptq_runs[0]["timeout"] == 1800


@pytest.mark.parametrize("written", ["{not json", "[1, 2]"])
def test_an_unreadable_gptq_report_rounds_and_leaves_no_checkpoint(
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
    (export,) = result.exports
    assert export.ok and export.int4 is not None
    assert export.int4["method"] == int4_gptq.ROUND_TO_NEAREST
    assert (
        "could not be read" in export.int4["reason"] or "not a JSON object" in export.int4["reason"]
    )
    assert not Path(gptq_fake.gptq_runs[0]["out"]).exists()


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
    (export,) = result.exports
    assert export.int4 is not None and "wrote no checkpoint" in export.int4["reason"]


def test_the_comparison_is_given_the_keys_gptq_saved(gptq_fake, request_for, split):  # noqa: F811
    run_export(gptq_request(request_for, split))
    assert gptq_fake.compares[0]["on_grid"] == ["model.language_model.layers.0.q_proj.weight"]


def test_a_comparison_out_of_time_fails_the_bundle_and_cleans_up(gptq_fake, request_for, split):  # noqa: F811
    gptq_fake.compare_raises = subprocess.TimeoutExpired(["python"], 5)
    result = run_export(gptq_request(request_for, split))
    (export,) = result.exports
    assert export.check.outcome is Outcome.FAILED
    assert "could not be compared within 1800 s" in export.check.detail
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
    assert result.exports[0].int4 is not None
    assert result.exports[0].int4["method"] == int4_gptq.ROUND_TO_NEAREST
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
    run_export(request_for(("int4",), gptq=True, calibration_data=split))
    run_export(
        request_for(("int4",), gptq=True, calibration_data=split, externalize_embedder=False)
    )
    assert [r["untie_head"] for r in gptq_fake.gptq_runs] == [True, False]


@pytest.mark.parametrize(
    ("recipes", "externalize", "untie"),
    [
        (("dynamic_wi4b32_afp32",), False, False),
        (("int4",), False, False),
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


def test_rounded_weights_export_the_recipe_itself_whatever_the_head(gptq_fake, request_for, split):  # noqa: F811
    gptq_fake.gptq_report = {
        "method": "round_to_nearest",
        "reason": "few rows",
        "head": SHARED_HEAD,
    }
    request = request_for(
        ("dynamic_wi4b32_afp32",), gptq=True, calibration_data=split, externalize_embedder=False
    )
    run_export(request)
    (call,) = gptq_fake.toolchain.exports
    assert "--quantization_recipe=dynamic_wi4b32_afp32" in call.argv
    assert not gptq_fake.compares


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
    assert convert(tmp_path, "--recipe", "int4") == 0
    assert not gptq_fake.gptq_runs
    assert "GPTQ skipped: no calibration rows" in capsys.readouterr().err


def test_convert_int4_is_int4_everywhere_with_the_embedder_as_its_own_section(
    gptq_fake, tmp_path, split
):
    """`int4` names the block-32 preset, the embedding table at int4 too, and keeps the
    embedder a section of its own: GPTQ unties the head and the readback rounds the table."""
    convert(tmp_path, "--recipe", "int4", "--calibration-data", str(split))
    (call,) = gptq_fake.toolchain.exports
    assert "--externalize_embedder" in call.argv
    assert f"--quantization_recipe={readback_recipe('dynamic_wi4b32_afp32')}" in call.argv
    assert gptq_fake.gptq_runs[0]["untie_head"] is True


def test_calibration_data_without_an_int4_recipe_is_refused(gptq_fake, tmp_path, split, capsys):
    assert convert(tmp_path, "--recipe", "int8", "--calibration-data", str(split)) == 4
    assert "--calibration-data is read with --npu, or by the int4" in capsys.readouterr().err
    assert gptq_fake.toolchain.calls == [] and not gptq_fake.gptq_runs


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
) -> dict:
    """`COMPARE_SCRIPT` on a fake bundle of `shipped` (name, ints, scales[, type]); the names in
    `embedding` are also read by an embedding lookup, those in `lookup_only` by nothing else."""
    fake = tmp_path / "fake"
    (fake / "ai_edge_quantizer" / "utils").mkdir(parents=True)
    (fake / "safetensors").mkdir()
    (fake / "ai_edge_quantizer" / "__init__.py").write_text("")
    (fake / "ai_edge_quantizer" / "utils" / "__init__.py").write_text("")
    (fake / "ai_edge_quantizer" / "utils" / "litertlm_utils.py").write_text(FAKE_LITERTLM)
    (fake / "ai_edge_quantizer" / "utils" / "tfl_flatbuffer_utils.py").write_text(
        "TFL_OP_CODE_TO_NAME = {9: 'FULLY_CONNECTED', 7: 'EMBEDDING_LOOKUP'}\n"
    )
    (fake / "safetensors" / "__init__.py").write_text("")
    (fake / "safetensors" / "numpy.py").write_text(
        "import numpy as np\n\n\ndef load_file(path):\n    return dict(np.load(path))\n"
    )
    ckpt = tmp_path / "checkpoint"
    ckpt.mkdir()
    with open(ckpt / "model.safetensors", "wb") as handle:
        savez: Any = np.savez  # numpy's stubs type **kwds as its keyword options
        savez(handle, **checkpoint)
    weights = [
        {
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
        for name, q, s, *kind in shipped
    ]
    bundle = tmp_path / "model.litertlm"
    bundle.write_text(
        json.dumps(
            {
                "sections": [
                    {"type": "tf_lite_embedder", "weights": []},
                    {"type": "tf_lite_prefill_decode", "weights": weights},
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
