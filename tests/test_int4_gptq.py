"""int4 by GPTQ: the arithmetic (`gptq_core`), the calibration source and the convert path.

`gptq_core` runs for real with the host interpreter's numpy. The GPTQ and comparison scripts
need torch and ai-edge-quantizer, which the test environment does not have, so their part of
`StageEnv.run` is faked here (`GptqFake`), on top of `test_export`'s fake exporter.
"""

from __future__ import annotations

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


def test_match_exact_pairs_equal_weights_and_names_the_rest():
    a = np.arange(64, dtype=np.float32).reshape(2, 32)
    b = a + 1
    checkpoint = {"x.weight": a, "y.weight": b, "z.weight": a * 3}
    report = gptq_core.match_exact(
        [("t0", b.copy()), ("t1", a.copy()), ("t2", a.copy()), ("t3", a + 0.5)], checkpoint
    )
    assert report["shipped"] == 4 and report["equal"] == 3
    assert [p["weight"] for p in report["pairs"]] == ["y.weight", "x.weight", "x.weight"]
    assert report["unmatched"][0]["tensor"] == "t3"
    assert report["unmatched"][0]["max_abs_diff"] == 0.5
    assert report["absent"] == ["z.weight"]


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
    verdict = int4_gptq.judge({"shipped": 3, "equal": 3, "unmatched": [], "pairs": [1, 2, 3]})
    assert verdict.passed and "pairs" not in verdict.observed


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
            "on_grid": ["a.weight"],
            "seconds": 1.0,
            "peak_rss_bytes": 1,
        }
        self.write_checkpoint = True
        self.compare_report: dict = {"shipped": 3, "equal": 3, "unmatched": [], "pairs": []}

    def __call__(self, args, timeout: int = 3600, **kwargs) -> subprocess.CompletedProcess:
        if args[0] == "python" and Path(args[1]).name == "litetune_gptq.py":
            spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
            self.gptq_runs.append(spec | {"timeout": timeout})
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
        gptq_request(request_for, split, ("int4", "dynamic_wi4b32_afp32", "dynamic_wi8_afp32"))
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
    assert export.int4["reason"] == f"the GPTQ step did not finish in {int4_gptq.GPTQ_TIMEOUT_S} s"
    # Its own limit, not the export's 1,800 s.
    assert gptq_fake.gptq_runs[0]["timeout"] == int4_gptq.GPTQ_TIMEOUT_S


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
            tensors.append(NS(type=17, shape=w["shape"], buffer=len(buffers) - 2,
                              name=w["name"].encode(), quantization=q))
            tensors.append(NS(type=1, shape=[w["shape"][0], w["shape"][1] // 32],
                              buffer=len(buffers) - 1, name=b"s", quantization=None))
            ops.append(NS(opcodeIndex=0, inputs=[-1, len(tensors) - 2]))
            ops.append(NS(opcodeIndex=0, inputs=[-1, len(tensors) - 2]))  # a second signature
        graph = NS(operators=ops, tensors=tensors)
        return NS(subgraphs=[graph], buffers=buffers, operatorCodes=[NS(builtinCode=9)])
"""


def pack_int4(q: np.ndarray) -> list[int]:
    flat = q.reshape(-1).astype(np.int16) & 0x0F
    if len(flat) % 2:
        flat = np.append(flat, 0)
    return (flat[0::2] | (flat[1::2] << 4)).astype(np.uint8).tolist()


def run_compare(
    tmp_path: Path, shipped, checkpoint: dict[str, np.ndarray], on_grid: Sequence[str] = ()
) -> dict:
    fake = tmp_path / "fake"
    (fake / "ai_edge_quantizer" / "utils").mkdir(parents=True)
    (fake / "safetensors").mkdir()
    (fake / "ai_edge_quantizer" / "__init__.py").write_text("")
    (fake / "ai_edge_quantizer" / "utils" / "__init__.py").write_text("")
    (fake / "ai_edge_quantizer" / "utils" / "litertlm_utils.py").write_text(FAKE_LITERTLM)
    (fake / "ai_edge_quantizer" / "utils" / "tfl_flatbuffer_utils.py").write_text(
        "TFL_OP_CODE_TO_NAME = {9: 'FULLY_CONNECTED'}\n"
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
            "scales": s.astype(np.float16).tobytes().hex(),
        }
        for name, q, s in shipped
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
        json.dumps({"bundle": str(bundle), "checkpoint": str(ckpt), "on_grid": list(on_grid)})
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


def test_the_comparison_finds_weights_by_value_whatever_they_are_named(tmp_path):
    q0, s0, w0 = grid_weight(0)
    q1, s1, w1 = grid_weight(1)
    report = run_compare(
        tmp_path,
        [("exporter/layer0/Linear_in_proj_qkv;", q0, s0), ("exporter/lm_head;", q1, s1)],
        # transformers saved them under names GPTQ never saw, beside a float table
        {
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": w0,
            "lm_head.weight": w1,
            "model.language_model.embed_tokens.weight": w1 + 1,
        },
        # the module names the GPTQ step recorded
        on_grid=["model.layers.0.linear_attn.in_proj_qkv.weight", "lm_head.weight"],
    )
    assert int4_gptq.judge(report).passed, report
    assert report["shipped"] == 2 and report["equal"] == 2


def test_the_comparison_fails_one_integer_off(tmp_path):
    q0, s0, w0 = grid_weight(0)
    shipped = q0.copy()
    shipped[3, 5] = shipped[3, 5] + (1 if shipped[3, 5] < 7 else -1)
    report = run_compare(tmp_path, [("t", shipped, s0)], {"w.weight": w0})
    verdict = int4_gptq.judge(report)
    assert not verdict.passed
    assert report["unmatched"][0]["closest"] == "w.weight"
    assert report["unmatched"][0]["max_abs_diff"] == pytest.approx(float(s0[3, 0]))
