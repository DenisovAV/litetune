"""`convert onnx` of a VLA policy at fp16 and int4 (`vla_convert`): what the export script is told,
how its account of the weights becomes checks and the folder's report, and the script's own graph
rewrites. The rewrites run for real on small ONNX graphs where onnx and onnxruntime are installed
(the `vla` environment's versions); the packing arithmetic needs numpy alone.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
import test_vla_convert as base
from test_vla_convert import (
    FakeRun,
    _checks,
    _detail,
    _published,
    _request,
    _tune_output,
)
from test_vla_int4_gptq import _record_split, _split

from litetune import int4_gptq
from litetune.checks import Outcome
from litetune.vla_convert import (
    HALF_MIN_ELEMENTS,
    INT4_BLOCK,
    INT4_CHECK,
    REPORT_NAME,
    SCRIPT_NAME,
    audit_verdict,
    export_script,
    int4_verdict,
    run_vla_onnx_export,
    summarise,
)

# The base module's fixtures, by name.
run = base.run
provisions = base.provisions
_home_elsewhere = base._home_elsewhere

WRITTEN_OK = {"weights": 3, "equal": 3, "differ": []}


def _int4_record(**over: Any) -> dict[str, Any]:
    return {
        "method": "gptq",
        "episodes": 4,
        "frames": 40,
        "rows": {"min": 400, "max": 8000},
        "layers": ["a", "b", "c"],
        "weights_without_layer": [],
        "weights_gptq": 3,
        "weights_rounded": [],
        "weighted_error": {"gptq": 1.0, "round_to_nearest": 4.0},
        "halved": {"tensors": 2, "float32_bytes": 8192, "min_elements": 1024, "kept_float32": []},
        "seconds": 12.0,
        "file_check": dict(WRITTEN_OK),
        **over,
    }


FP16_AUDIT = {
    "initializers_by_dtype": {"FLOAT": 40, "FLOAT16": 300, "INT64": 30},
    "quant_ops": 0,
    "quant_ops_by_type": {},
    "unquantized_matmul_gemm": 1765,
    "nodes": 13400,
    "quantizable_weights": 297,
    "float_weights": [],
}
INT4_AUDIT = {
    "initializers_by_dtype": {"FLOAT": 340, "FLOAT16": 20, "UINT8": 297},
    "quant_ops": 1379,
    "quant_ops_by_type": {"MatMulNBits": 1379},
    "unquantized_matmul_gemm": 386,
    "nodes": 11000,
    "quantizable_weights": 297,
    "float_weights": [],
    "matmul_nbits": 1379,
    "matmul_nbits_by_bits": {"4": 1379},
    "matmul_nbits_by_block": {"32": 1379},
    "weights_by_bits": {"4": 297},
}


def _answering(
    run: FakeRun, int4: dict[str, Any] | None = None, audits: dict[str, Any] | None = None
) -> None:
    """The stand-in's answer with fp16's and int4's own audit and records."""

    def on_run(spec: dict[str, Any]) -> None:
        answer = run._answer(spec)
        for recipe, audit in (("fp16", FP16_AUDIT), ("int4", INT4_AUDIT)):
            if recipe in answer["recipes"] and "dtype_audit" in answer["recipes"][recipe]:
                over = (audits or {}).get(recipe, {})
                answer["recipes"][recipe]["dtype_audit"] = {**audit, **over}
        if "fp16" in answer["recipes"]:
            answer["recipes"]["fp16"]["halved"] = {"tensors": 300, "kept_float32": []}
        if "int4" in answer["recipes"] and int4 is not None:
            answer["recipes"]["int4"]["int4_weights"] = int4
        run.answer = answer

    run.on_run = on_run


def _report(tmp_path: Path, recipe: str) -> dict[str, Any]:
    return json.loads((tmp_path / "out" / recipe / REPORT_NAME).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# The request and what the script is told
# ---------------------------------------------------------------------------


def test_all_four_precisions_are_taken_with_no_flag(tmp_path):
    request = _request("m", tmp_path, recipes=("fp32", "fp16", "int8", "int4"))
    assert request.recipes == ("fp32", "fp16", "int8", "int4")


def test_int4_calibrates_on_the_split_tune_recorded(run, tmp_path):
    model = _tune_output(tmp_path)
    _record_split(model, _split(tmp_path))
    _answering(run, _int4_record())
    result = run_vla_onnx_export(_request(model, tmp_path, recipes=("int4",)))
    cal = run.spec["calibration"]
    assert cal["episodes"] == [0, 1, 3, 5] and cal["frames"] == 256 and cal["block"] == INT4_BLOCK
    assert run.spec["block"] == INT4_BLOCK and run.spec["half_min_elements"] == HALF_MIN_ELEMENTS
    assert result.calibration is not None and result.calibration.origin == int4_gptq.FROM_TUNE
    assert result.outcome is Outcome.PASSED, _checks(result)
    # The split is recorded by name and digest, its path left out of the folder's report.
    report = _report(tmp_path, "int4")
    assert report["calibration"]["split"]["name"] == "split.json"
    assert str(tmp_path) not in json.dumps(report)


def test_without_int4_there_is_no_calibration(run, tmp_path):
    model = _tune_output(tmp_path)
    _record_split(model, _split(tmp_path))
    _answering(run)
    result = run_vla_onnx_export(_request(model, tmp_path, recipes=("fp16",)))
    assert run.spec["calibration"] is None and result.calibration is None


def test_a_tune_output_that_records_no_split_converts_no_int4_and_says_what_to_do(run, tmp_path):
    from litetune import vla_litert

    _answering(run, _int4_record())
    result = run_vla_onnx_export(_request(_tune_output(tmp_path), tmp_path, recipes=("int4",)))
    assert run.calls == [] and _published(tmp_path) == []
    detail = _detail(result, vla_litert.CALIBRATION_CHECK)
    assert _checks(result)[vla_litert.CALIBRATION_CHECK] == "could_not_check"
    assert "records no split" in detail and "run litetune prepare" in detail
    # convert onnx has no --calibration-data to name.
    assert "--calibration-data" not in detail


# ---------------------------------------------------------------------------
# Checks and reports
# ---------------------------------------------------------------------------


def test_fp16_and_int4_are_published_with_what_they_hold(run, tmp_path):
    model = _tune_output(tmp_path)
    _record_split(model, _split(tmp_path))
    _answering(run, _int4_record())
    result = run_vla_onnx_export(
        _request(model, tmp_path, recipes=("fp32", "fp16", "int8", "int4"))
    )
    assert result.outcome is Outcome.PASSED, _checks(result)
    assert _published(tmp_path) == ["fp16", "fp32", "int4", "int8"]
    fp16, int4 = _report(tmp_path, "fp16"), _report(tmp_path, "int4")
    assert fp16["exporter"]["float16"]["activations"] == "float32"
    assert fp16["exporter"]["float16"]["halved"] == {"tensors": 300, "kept_float32": []}
    assert fp16["exporter"]["matmul_nbits"] is None and fp16["int4_weights"] is None
    nbits = int4["exporter"]["matmul_nbits"]
    assert nbits["bits"] == 4 and nbits["block_size"] == INT4_BLOCK and nbits["symmetric"]
    assert int4["int4_weights"]["method"] == "gptq"
    assert int4["int4_weights"]["calibration"]["origin"] == int4_gptq.FROM_TUNE
    assert int4["exporter"]["float16"]["halved"]["tensors"] == 2
    held = next(c for c in int4["checks"] if c["name"] == INT4_CHECK.format(recipe="int4"))
    assert held["outcome"] == "passed" and "caveat" not in held
    assert "by GPTQ on 40 frames of 4 training episodes" in held["detail"]
    assert _report(tmp_path, "int8")["int4_weights"] is None
    assert any("int4: " in line for line in summarise(result))


def _calibrated(tmp_path: Path) -> Path:
    model = _tune_output(tmp_path)
    _record_split(model, _split(tmp_path))
    return model


def test_int4_the_script_rounded_to_nearest_is_could_not_check_and_not_published(run, tmp_path):
    _answering(run, _int4_record(method="round_to_nearest", reason="too few frames"))
    result = run_vla_onnx_export(_request(_calibrated(tmp_path), tmp_path, recipes=("int4",)))
    name = INT4_CHECK.format(recipe="int4")
    assert _checks(result)[name] == "could_not_check"
    assert "too few frames" in _detail(result, name)
    assert _published(tmp_path) == []


def test_int4_without_the_scripts_account_is_could_not_check(run, tmp_path):
    _answering(run, None)
    result = run_vla_onnx_export(_request(_calibrated(tmp_path), tmp_path, recipes=("int4",)))
    assert _checks(result)["vla onnx int4 weights int4"] == "could_not_check"
    assert _published(tmp_path) == []


@pytest.mark.parametrize(
    ("file_check", "outcome", "said"),
    [
        ({"weights": 3, "equal": 2, "differ": ["w1"]}, "failed", "holds 2 of the 3"),
        ({"weights": 3, "equal": 2, "differ": []}, "failed", "holds 2 of the 3"),
        ({"weights": 0, "equal": 0, "differ": []}, "failed", "holds 0 of the 0"),
        ({"weights": 3}, "could_not_check", "does not say what it compared"),
        (None, "could_not_check", "did not compare"),
    ],
)
def test_an_int4_file_that_does_not_hold_the_written_weights_is_not_published(
    run, tmp_path, file_check, outcome, said
):
    _answering(run, _int4_record(file_check=file_check))
    result = run_vla_onnx_export(_request(_calibrated(tmp_path), tmp_path, recipes=("int4",)))
    name = INT4_CHECK.format(recipe="int4")
    assert _checks(result)[name] == outcome
    assert said in _detail(result, name)
    assert _published(tmp_path) == []


@pytest.mark.parametrize(
    ("recipe", "over", "said"),
    [
        ("fp16", {"float_weights": ["w"]}, "requested fp16, and 1 of the fp32 graph's 297"),
        ("fp16", {"initializers_by_dtype": {"FLOAT": 600}}, "requested fp16, wrote 0 FLOAT16"),
        (
            "fp16",
            {"quant_ops": 4, "quant_ops_by_type": {"MatMulInteger": 4}},
            "4 quantization operator(s)",
        ),
        ("int4", {"float_weights": ["w1", "w2"]}, "2 of the fp32 graph's 297 MatMul/Gemm"),
        (
            "int4",
            {"quant_ops": 10, "quant_ops_by_type": {"MatMulNBits": 6, "MatMulInteger": 4}},
            "where int4 is MatMulNBits alone",
        ),
        ("int4", {"quant_ops": 0, "quant_ops_by_type": {}}, "requested int4, wrote 0 MatMulNBits"),
    ],
)
def test_a_file_whose_weights_contradict_the_recipe_fails(run, tmp_path, recipe, over, said):
    _answering(run, _int4_record(), {recipe: over})
    result = run_vla_onnx_export(_request(_calibrated(tmp_path), tmp_path, recipes=(recipe,)))
    name = f"vla onnx dtype audit {recipe}"
    assert _checks(result)[name] == "failed"
    assert said in _detail(result, name)
    assert _published(tmp_path) == []


@pytest.mark.parametrize("recipe", ["fp16", "int4"])
def test_an_audit_that_does_not_say_which_weights_it_held_is_could_not_check(recipe):
    audit = dict(FP16_AUDIT if recipe == "fp16" else INT4_AUDIT)
    del audit["float_weights"]
    assert audit_verdict(recipe, audit).outcome is Outcome.UNCHECKED


def test_a_weight_no_frame_reached_makes_int4_could_not_check():
    check = int4_verdict(
        "int4", _int4_record(weights_rounded=["x"], weights_without_layer=["v", "w"])
    )
    assert check.outcome is Outcome.UNCHECKED
    assert "no calibration frame reached the layer(s) of 1 weight(s) (x)" in check.detail


def test_weights_no_single_layer_equals_make_int4_could_not_check():
    # Rounded to nearest, they passed with a caveat.
    check = int4_verdict("int4", _int4_record(weights_without_layer=["v", "w"]))
    assert check.outcome is Outcome.UNCHECKED
    assert "2 weight(s) of the graphs no single torch layer equals (v, w)" in check.detail
    good = int4_verdict("int4", _int4_record())
    assert good.outcome is Outcome.PASSED and good.caveat is None


def test_a_partly_rounded_int4_is_not_published_and_its_summary_says_why(run, tmp_path):
    _answering(run, _int4_record(weights_rounded=["x"]))
    result = run_vla_onnx_export(_request(_calibrated(tmp_path), tmp_path, recipes=("int4",)))
    assert _published(tmp_path) == []
    assert _checks(result)[INT4_CHECK.format(recipe="int4")] == "could_not_check"
    assert any("vla onnx int4 weights int4" in line for line in summarise(result))


@pytest.mark.parametrize(
    "over",
    [
        {"weights_rounded": None},
        {"frames": None},
        {"episodes": "4"},
        {"weights_without_layer": "w"},
    ],
)
def test_a_gptq_account_missing_what_it_ran_on_is_could_not_check(over):
    assert int4_verdict("int4", _int4_record(**over)).outcome is Outcome.UNCHECKED


# ---------------------------------------------------------------------------
# The script's arithmetic and rewrites
# ---------------------------------------------------------------------------


def _script(tmp_path: Path) -> dict[str, Any]:
    """The export script's namespace, with gptq_core importable from beside it."""
    folder = tmp_path / "script"
    folder.mkdir()
    (folder / SCRIPT_NAME).write_text(export_script(), encoding="utf-8")
    (folder / int4_gptq.CORE_FILE.name).write_bytes(int4_gptq.CORE_FILE.read_bytes())
    namespace: dict[str, Any] = {
        "__name__": "vla_onnx_export",
        "__file__": str(folder / SCRIPT_NAME),
    }
    exec(compile(export_script(), str(folder / SCRIPT_NAME), "exec"), namespace)
    return namespace


@pytest.fixture
def core(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    namespace = _script(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path / "script"))
    monkeypatch.delitem(sys.modules, "gptq_core", raising=False)
    return namespace, namespace["gptq_core"]()


def test_int4_is_packed_low_nibble_first_with_zero_point_eight(core):
    import numpy as np

    s, _ = core
    q = np.array([[-8, 7, 0, 1] + [0] * 28, [3, -1] + [0] * 30], dtype=np.int8)
    scales = np.array([[0.5], [0.25]], dtype=np.float32)
    packed, flat = s["pack_int4"](np, q, scales, 32)
    assert packed.shape == (2, 1, 16) and packed.dtype == np.uint8
    # -8 -> 0 in the low nibble, 7 -> 15 in the high: 0xF0; 0 -> 8, 1 -> 9: 0x98.
    assert packed[0, 0, 0] == 0xF0 and packed[0, 0, 1] == 0x98
    assert packed[1, 0, 0] == (3 + 8) | ((-1 + 8) << 4)
    assert flat.tolist() == [0.5, 0.25]
    assert (s["unpack_int4"](np, packed, 2, 32) == q).all()


@pytest.mark.parametrize("width", [64, 720, 32])
def test_a_width_32_does_not_divide_is_padded_to_whole_blocks(core, width):
    import numpy as np

    s, gptq_core = core
    rng = np.random.default_rng(0)
    w = rng.standard_normal((5, width)).astype(np.float32)
    x = rng.standard_normal((200, width))
    h = 2.0 / len(x) * (x.T @ x)
    for hessian, method in ((h, "gptq"), (None, "round_to_nearest")):
        q, scales, how = s["on_grid"](np, gptq_core, w, hessian)
        blocks = -(-width // 32)
        assert how == method and q.shape == (5, blocks * 32) and scales.shape == (5, blocks)
        assert (q[:, width:] == 0).all()
        assert q.min() >= -8 and q.max() <= 7
        back = gptq_core.dequantize(q, scales)[:, :width]
        assert np.abs(back - w).max() < np.abs(w).max() / 2


def test_gptq_lowers_the_weighted_error_of_a_padded_weight(core):
    import numpy as np

    s, gptq_core = core
    rng = np.random.default_rng(1)
    w = rng.standard_normal((16, 720)).astype(np.float32)
    # Correlated inputs: where GPTQ has something to spread the error over.
    x = rng.standard_normal((800, 40)) @ rng.standard_normal((40, 720))
    h = 2.0 / len(x) * (x.T @ x)

    def error(method_h):
        q, scales, _ = s["on_grid"](np, gptq_core, w, method_h)
        return gptq_core.weighted_error(w, gptq_core.dequantize(q, scales)[:, :720], h)

    assert error(h) < 0.8 * error(None)


# The rewrites on real graphs, where onnx and onnxruntime are installed.


def _graph(np: Any, tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    """A small fp32 graph with each kind of weight site the SmolVLA export has: a weight read
    through a Transpose by two MatMuls (two flow-matching steps), one the exporter transposed
    itself, a Gemm with transB and a bias, and a MatMul of two activations; plus an embedding
    table read by a Gather and one initializer float16 cannot hold."""
    onnx = pytest.importorskip("onnx")
    TensorProto, helper, numpy_helper = onnx.TensorProto, onnx.helper, onnx.numpy_helper

    rng = np.random.default_rng(0)
    w_nk = rng.standard_normal((48, 72)).astype(np.float32)  # torch layout, K = 72
    w_kn = rng.standard_normal((48, 40)).astype(np.float32)  # pre-transposed, K = 48
    g_nk = rng.standard_normal((40, 40)).astype(np.float32)
    g_bias = rng.standard_normal(40).astype(np.float32)
    table = rng.standard_normal((64, 72)).astype(np.float32)
    big = np.full((1, 1, 2048), 7e4, dtype=np.float32)
    weights = {
        "m.a.weight": w_nk,
        "val_9": w_kn,
        "m.g.weight": g_nk,
        "m.g.bias": g_bias,
        "table": table,
        "big": big,
    }
    nodes = [
        helper.make_node("Gather", ["table", "ids"], ["x"], axis=0),
        helper.make_node("Transpose", ["m.a.weight"], ["wt1"], perm=[1, 0]),
        helper.make_node("MatMul", ["x", "wt1"], ["y1"]),
        helper.make_node("Transpose", ["m.a.weight"], ["wt2"], perm=[1, 0]),
        helper.make_node("MatMul", ["x", "wt2"], ["y2"]),
        helper.make_node("Add", ["y1", "y2"], ["y"]),
        helper.make_node("MatMul", ["y", "val_9"], ["z"]),
        helper.make_node("Reshape", ["z", "flat"], ["z2"]),
        helper.make_node("Gemm", ["z2", "m.g.weight", "m.g.bias"], ["u"], transB=1),
        helper.make_node("MatMul", ["u", "uT"], ["sq"]),
        helper.make_node("Transpose", ["u"], ["uT"], perm=[1, 0]),
        helper.make_node("ReduceMax", ["big"], ["bigmax"], keepdims=0),
        helper.make_node("Add", ["sq", "bigmax"], ["out"]),
    ]
    # Topological order: the activation Transpose before its MatMul.
    nodes[9], nodes[10] = nodes[10], nodes[9]
    inits = [numpy_helper.from_array(v, k) for k, v in weights.items()]
    inits.append(numpy_helper.from_array(np.array([-1, 40], dtype=np.int64), "flat"))
    graph = helper.make_graph(
        nodes,
        "g",
        [helper.make_tensor_value_info("ids", TensorProto.INT64, [1, 3])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, None)],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    folder = tmp_path / "fp32"
    folder.mkdir()
    path = folder / "model.onnx"
    onnx.save_model(
        model, str(path), save_as_external_data=True, location="model.onnx.data", size_threshold=0
    )
    return path, weights


def _run(path: Path, ids: Any) -> Any:
    ort = pytest.importorskip("onnxruntime")

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return session.run(["out"], {"ids": ids})[0]


@pytest.fixture
def onnx_core(core):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    return core


def test_fp16_stores_weights_in_float16_and_computes_in_float32(onnx_core, tmp_path):
    import numpy as np

    onnx = pytest.importorskip("onnx")

    s, _ = onnx_core
    src, weights = _graph(np, tmp_path)
    dst = tmp_path / "fp16" / "model.onnx"
    dst.parent.mkdir()
    record = s["half"](np, src, dst, 1024)
    # At least 1024 values: the table (4608) and the three weights (3456, 1920, 1600), not the
    # bias (40); "big" (2048) holds 7e4, beyond float16, and stays float32.
    assert record["kept_float32"] == ["big"]
    assert record["tensors"] == 4
    assert (dst.parent / "model.onnx.data").is_file()
    held = s["float_weights"](src, dst, "fp16")
    assert held == {"quantizable_weights": 3, "float_weights": []}
    model = onnx.load(str(dst), load_external_data=False)
    assert {i.name for i in model.graph.input} == {"ids"}
    ids = np.array([[1, 5, 63]], dtype=np.int64)
    # The fp16 graph is the fp32 graph with its weights rounded to float16.
    rounded = tmp_path / "rounded"
    rounded.mkdir()
    m = onnx.load(str(src))
    for t in m.graph.initializer:
        if t.name in ("m.a.weight", "val_9", "m.g.weight", "table"):
            v = onnx.numpy_helper.to_array(t).astype(np.float16).astype(np.float32)
            t.CopyFrom(onnx.numpy_helper.from_array(v, t.name))
    onnx.save_model(m, str(rounded / "model.onnx"))
    assert np.allclose(_run(dst, ids), _run(rounded / "model.onnx", ids), rtol=1e-5, atol=1e-3)
    audit = s["audit"](dst)
    assert audit["quant_ops"] == 0 and audit["initializers_by_dtype"]["FLOAT16"] == 4


def test_int4_writes_every_weight_site_as_matmulnbits_holding_the_grid(onnx_core, tmp_path):
    import numpy as np

    onnx = pytest.importorskip("onnx")

    s, gptq_core = onnx_core
    src, weights = _graph(np, tmp_path)
    model = onnx.load(str(src))
    layouts = {w: layout for _, w, layout, _ in s["weight_sites"](model)}
    assert layouts == {"m.a.weight": "nk", "val_9": "kn", "m.g.weight": "nk"}
    grid = {}
    for name, layout in layouts.items():
        w = weights[name] if layout == "nk" else weights[name].T
        q, scales, _ = s["on_grid"](np, gptq_core, np.ascontiguousarray(w), None)
        grid[name] = (q, scales, w.shape[1])
    written = s["int4_graph"](np, model, grid, 32)
    record = s["half_initializers"](np, model, 1024, {f"{w}_int4_scales" for w in written})
    dst = tmp_path / "int4" / "model.onnx"
    dst.parent.mkdir()
    s["save_external"](onnx, model, dst)

    out = onnx.load(str(dst), load_external_data=False)
    ops = [n.op_type for n in out.graph.node]
    assert ops.count("MatMulNBits") == 4 and ops.count("MatMul") == 1
    # The weight Transposes are gone; the activation one stays.
    assert ops.count("Transpose") == 1
    names = {t.name for t in out.graph.initializer}
    assert not names & {"m.a.weight", "val_9", "m.g.weight"}
    # One packed copy of the weight two MatMuls read.
    assert sum(1 for n in names if n.startswith("m.a.weight_int4")) == 2
    assert record["kept_float32"] == ["big"] and "table_fp16" in names
    assert s["float_weights"](src, dst, "int4") == {"quantizable_weights": 3, "float_weights": []}
    assert s["int4_held"](np, dst, written) == {"weights": 3, "equal": 3, "differ": []}

    # ONNX Runtime computes with exactly the grid's weights: the fp32 graph with each weight
    # replaced by its dequantized grid (and the table rounded to float16) gives the same output.
    m = onnx.load(str(src))
    for t in m.graph.initializer:
        if t.name in grid:
            q, scales, k = grid[t.name]
            back = gptq_core.dequantize(q, scales)[:, :k]
            back = back if layouts[t.name] == "nk" else back.T
            t.CopyFrom(onnx.numpy_helper.from_array(np.ascontiguousarray(back), t.name))
        elif t.name == "table":
            v = onnx.numpy_helper.to_array(t).astype(np.float16).astype(np.float32)
            t.CopyFrom(onnx.numpy_helper.from_array(v, t.name))
    expected = tmp_path / "expected"
    expected.mkdir()
    onnx.save_model(m, str(expected / "model.onnx"))
    ids = np.array([[0, 7, 31]], dtype=np.int64)
    assert np.allclose(_run(dst, ids), _run(expected / "model.onnx", ids), rtol=1e-4, atol=1e-2)
    audit = s["audit"](dst)
    assert audit["quant_ops_by_type"] == {"MatMulNBits": 4}


def test_a_changed_packed_weight_is_named_by_the_file_check(onnx_core, tmp_path):
    import numpy as np

    onnx = pytest.importorskip("onnx")

    s, gptq_core = onnx_core
    src, weights = _graph(np, tmp_path)
    model = onnx.load(str(src))
    grid = {}
    for _, name, layout, _ in s["weight_sites"](model):
        w = weights[name] if layout == "nk" else weights[name].T
        q, scales, _ = s["on_grid"](np, gptq_core, np.ascontiguousarray(w), None)
        grid[name] = (q, scales, w.shape[1])
    written = s["int4_graph"](np, model, grid, 32)
    for t in model.graph.initializer:
        if t.name == "val_9_int4_scales":
            v = onnx.numpy_helper.to_array(t) * 2
            t.CopyFrom(onnx.numpy_helper.from_array(v, t.name))
    dst = tmp_path / "int4" / "model.onnx"
    dst.parent.mkdir()
    s["save_external"](onnx, model, dst)
    assert s["int4_held"](np, dst, written) == {"weights": 3, "equal": 2, "differ": ["val_9"]}


def test_the_graph_weights_are_matched_to_their_torch_layers_by_value(onnx_core, tmp_path):
    import numpy as np

    onnx = pytest.importorskip("onnx")

    torch = pytest.importorskip("torch")
    s, _ = onnx_core
    src, weights = _graph(np, tmp_path)

    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = torch.nn.Linear(72, 48, bias=False)
            self.b = torch.nn.Linear(48, 40, bias=False)
            self.g = torch.nn.Linear(40, 40)
            self.twin = torch.nn.Linear(40, 40, bias=False)
            with torch.no_grad():
                self.a.weight.copy_(torch.from_numpy(weights["m.a.weight"]))
                # The exporter's val_9 is (K, N): the layer holds its transpose.
                self.b.weight.copy_(torch.from_numpy(weights["val_9"].T.copy()))
                self.g.weight.copy_(torch.from_numpy(weights["m.g.weight"]))
                self.twin.weight.copy_(torch.from_numpy(weights["m.g.weight"]))

    policy = type("Policy", (), {"model": Model()})()
    model = onnx.load(str(src))
    layouts = {w: layout for _, w, layout, _ in s["weight_sites"](model)}
    found = s["layer_of"](np, torch, policy, model, layouts)
    assert {w: n for w, (n, _) in found.items()} == {
        "m.a.weight": "a",
        "val_9": "b",
        # Two layers hold the graph's weight: which one's inputs it sees is not known.
        "m.g.weight": None,
    }
    assert found["val_9"][1].shape == (40, 48)


def test_the_int4_audit_finds_a_matmul_still_fed_a_constant_its_sites_do_not_know(
    onnx_core, tmp_path
):
    import numpy as np

    onnx = pytest.importorskip("onnx")
    s, gptq_core = onnx_core
    src, weights = _graph(np, tmp_path)
    model = onnx.load(str(src))
    grid = {}
    for _, name, layout, _ in s["weight_sites"](model):
        w = weights[name] if layout == "nk" else weights[name].T
        q, scales, _ = s["on_grid"](np, gptq_core, np.ascontiguousarray(w), None)
        grid[name] = (q, scales, w.shape[1])
    s["int4_graph"](np, model, grid, 32)
    # A weight read through a Cast and a Reshape: no site, and still a float weight.
    helper, numpy_helper = onnx.helper, onnx.numpy_helper
    model.graph.initializer.append(
        numpy_helper.from_array(np.ones((40, 3), dtype=np.float16), "hidden")
    )
    model.graph.initializer.append(numpy_helper.from_array(np.array([40, 3]), "shape2"))
    out = model.graph.output[0].name
    nodes = list(model.graph.node)
    last = nodes[-1]
    last.output[0] = "pre"
    nodes += [
        helper.make_node("Cast", ["hidden"], ["hidden32"], to=onnx.TensorProto.FLOAT),
        helper.make_node("Reshape", ["hidden32", "shape2"], ["hiddenr"]),
        helper.make_node("Reshape", ["pre", "flat2"], ["pre2"]),
        helper.make_node("MatMul", ["u", "hiddenr"], ["extra"]),
        helper.make_node("Identity", ["pre"], [out]),
    ]
    model.graph.initializer.append(numpy_helper.from_array(np.array([-1, 3]), "flat2"))
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    dst = tmp_path / "int4" / "model.onnx"
    dst.parent.mkdir()
    s["save_external"](onnx, model, dst)
    assert s["float_weights"](src, dst, "int4")["float_weights"] == ["hidden"]


# A GPTQ step that cannot run, or starts and raises, is GPTQ unfinished and says why, as
# convert litertlm's int4_by_gptq is (docs/formats.md, "int4 by GPTQ for a VLA policy"); the host
# publishes nothing for it.


class _Layer:
    """A torch linear layer as far as the script looks."""


FAKE_TORCH = type("torch", (), {"nn": type("nn", (), {"Linear": _Layer})})


def _one_layer(s: dict[str, Any], np: Any) -> tuple[Any, Any]:
    from types import SimpleNamespace

    w = np.random.default_rng(0).standard_normal((8, 64)).astype(np.float32)
    s["weight_sites"] = lambda model: [(None, "m.a.weight", "nk", None)]
    s["layer_of"] = lambda np_, torch, policy, model, layouts: {"m.a.weight": ("a", w)}
    policy = SimpleNamespace(model=SimpleNamespace(named_modules=lambda: [("a", _Layer())]))
    return w, policy


DATASET_PROBLEM = (
    "LeRobot loads the dataset from /data/custom-cal, and its info_sha256 (meta/info.json) is "
    + "4b1e" * 16
    + " where the split has "
    + "03ae" * 16
)


def test_a_calibration_step_that_raises_is_gptq_unfinished_with_its_reason(core):
    import numpy as np

    s, gptq_core = core
    w, policy = _one_layer(s, np)

    def broken(torch, policy, cal):
        raise ValueError(DATASET_PROBLEM)

    s["calibration_batches"] = broken
    spec = {"calibration": {"min_frames": 1, "seed": 0, "batch": 1}}
    grid, record = s["int4_weights"](spec, FAKE_TORCH, np, policy, None)
    assert record["method"] == "gptq_unfinished"
    assert record["reason"].startswith(f"the GPTQ step failed: ValueError: {DATASET_PROBLEM}")
    # The frame that raised it, which the script's stderr would not keep on exit 0.
    assert "in broken" in record["reason"]
    q, scales, k = grid["m.a.weight"]
    rq, rs, _ = s["on_grid"](np, gptq_core, w, None)
    assert k == 64 and (q == rq).all() and (scales == rs).all()


def test_gptq_that_raises_part_way_is_gptq_unfinished_with_its_reason(core):
    import numpy as np

    s, gptq_core = core
    w, policy = _one_layer(s, np)
    s["calibration_batches"] = lambda torch, policy, cal: ([0], 1, list(range(10)), [])

    def fake_seq(torch, np_, core_, policy_, targets, batches, seed, quantise_group, **kw):
        kw["progress"]["frames"] = 10
        kw["progress"]["counts"] = {"a": 10}
        quantise_group(["a"], np.eye(64))
        return 10, {"a": 10}, "sequential"

    s["sequential_gptq"] = fake_seq
    rounding = s["on_grid"]

    def on_grid(np_, core_, w_, h, hinv=None):
        if h is not None:
            raise np.linalg.LinAlgError("Matrix is not positive definite")
        return rounding(np_, core_, w_, h, hinv=hinv)

    s["on_grid"] = on_grid
    spec = {"calibration": {"min_frames": 1, "seed": 0, "batch": 1}}
    grid, record = s["int4_weights"](spec, FAKE_TORCH, np, policy, None)
    assert record["method"] == "gptq_unfinished"
    assert record["reason"].startswith(
        "the GPTQ step failed: LinAlgError: Matrix is not positive definite\n…"
    )
    assert "in on_grid" in record["reason"]
    # The calibration describes an attempt whose weights were not used.
    assert "frames" not in record and "episodes" not in record and "rows" not in record
    assert record["failed_attempt"] == {
        "episodes": 1,
        "tasks": 1,
        "frames": 10,
        "rows": {"min": 10, "max": 10},
    }
    assert set(grid) == {"m.a.weight"}


def test_a_long_reason_keeps_the_error_and_the_frame_that_raised_it():
    from litetune.vla_convert import _phase_check

    reason = f"ValueError: {DATASET_PROBLEM}\n" + "  File x.py, line 1\n" * 200 + "  raise X"
    check = _phase_check("vla onnx build int4", {"phase": "quantize", "reason": reason}, "int4")
    assert f"ValueError: {DATASET_PROBLEM}" in check.detail
    assert check.detail.endswith("raise X")


def test_a_rounded_int4_whose_reason_names_a_local_path_is_not_published(run, tmp_path):
    model = _calibrated(tmp_path)
    reason = f"the GPTQ step failed: ValueError: LeRobot loads the dataset from {model}"
    _answering(run, _int4_record(method="round_to_nearest", reason=reason))
    result = run_vla_onnx_export(_request(model, tmp_path, recipes=("int4",)))
    assert _checks(result)[INT4_CHECK.format(recipe="int4")] == "could_not_check"
    assert _published(tmp_path) == []


# ---------------------------------------------------------------------------
# Every linear weight 4 bits (ONNX)
# ---------------------------------------------------------------------------


def test_onnx_int4_spec_and_report_keep_no_layer_at_8_bits(run, tmp_path):
    model = _tune_output(tmp_path)
    _record_split(model, _split(tmp_path))
    _answering(run, _int4_record(weights_gptq=2))
    result = run_vla_onnx_export(_request(model, tmp_path, recipes=("int4",)))
    assert result.outcome is Outcome.PASSED, _checks(result)
    assert not any("protected" in k for k in run.spec)
    report = _report(tmp_path, "int4")
    nbits = report["exporter"]["matmul_nbits"]
    assert nbits["bits"] == 4 and not any("protected" in k for k in nbits)
    held = next(c for c in report["checks"] if c["name"] == INT4_CHECK.format(recipe="int4"))
    assert "caveat" not in held and "8 bits" not in held["detail"]
    assert not any("int8" in x for x in report["limitations"])


@pytest.mark.parametrize(
    ("over", "outcome", "said"),
    [
        ({"matmul_nbits_by_bits": {"8": 1379}}, Outcome.FAILED, "4-bit"),
        ({"matmul_nbits_by_bits": {"4": 1336, "8": 43}}, Outcome.FAILED, "4-bit nodes only"),
        ({"matmul_nbits_by_bits": {"4": 1370, "2": 9}}, Outcome.FAILED, "by bits"),
        ({"matmul_nbits_by_block": {"64": 1379}}, Outcome.FAILED, "block"),
        ({"matmul_nbits_by_bits": {"4": 100}}, Outcome.FAILED, "by bits"),
        ({"matmul_nbits_by_bits": None}, Outcome.UNCHECKED, "bit-widths"),
        ({"matmul_nbits_by_block": None}, Outcome.UNCHECKED, "block sizes"),
    ],
)
def test_int4_audit_verdict_checks_matmulnbits_bit_widths_and_block_sizes(over, outcome, said):
    audit = {**INT4_AUDIT, **over}
    check = audit_verdict("int4", audit)
    assert check.outcome is outcome, check.detail
    assert said in check.detail


def test_int4_weights_puts_every_layer_at_4_bits_with_and_without_calibration(core):
    from types import SimpleNamespace

    import numpy as np

    s, gptq_core = core
    rng = np.random.default_rng(3)
    w_in = rng.standard_normal((16, 32)).astype(np.float32)
    w_main = rng.standard_normal((16, 64)).astype(np.float32)
    s["weight_sites"] = lambda model: [
        (None, "m.action_in_proj.weight", "nk", None),
        (None, "m.main.weight", "nk", None),
    ]
    s["layer_of"] = lambda np_, torch, policy, model, layouts: {
        "m.action_in_proj.weight": ("action_in_proj", w_in),
        "m.main.weight": ("main", w_main),
    }
    policy = SimpleNamespace(
        model=SimpleNamespace(
            named_modules=lambda: [("action_in_proj", _Layer()), ("main", _Layer())]
        )
    )
    # Without calibration: both rounded to nearest on the 4-bit grid.
    spec = {"block": 32, "calibration": None}
    grid, record = s["int4_weights"](spec, FAKE_TORCH, np, policy, None)
    assert record["method"] == "round_to_nearest"
    assert not any("protected" in k for k in record)
    for name, w in (("m.action_in_proj.weight", w_in), ("m.main.weight", w_main)):
        q, scales, k = grid[name]
        rq, rs, _ = s["on_grid"](np, gptq_core, w, None)
        assert k == w.shape[1] and (q == rq).all() and (scales == rs).all()
        assert q.min() >= -8 and q.max() <= 7

    # With calibration: GPTQ receives every layer, action_in_proj included.
    seen_targets: list[list[str]] = []
    s["calibration_batches"] = lambda torch, policy_, cal: ([0], 1, list(range(10)), [])

    def fake_seq(torch, np_, core_, policy_, targets, batches, seed, quantise_group, **kw):
        seen_targets.append(sorted(targets))
        quantise_group(["action_in_proj"], np.eye(32))
        quantise_group(["main"], np.eye(64))
        return 10, {"action_in_proj": 10, "main": 10}, "sequential"

    s["sequential_gptq"] = fake_seq
    spec_cal = {"block": 32, "calibration": {"min_frames": 1, "seed": 0, "batch": 1}}
    grid2, record2 = s["int4_weights"](spec_cal, FAKE_TORCH, np, policy, None)
    assert seen_targets == [["action_in_proj", "main"]]
    assert record2["method"] == "gptq" and record2["weights_gptq"] == 2
    assert record2["weights_rounded"] == []
    q_g, s_g, _ = s["on_grid"](np, gptq_core, w_in, np.eye(32))
    assert (grid2["m.action_in_proj.weight"][0] == q_g).all()
    assert (grid2["m.action_in_proj.weight"][1] == s_g).all()


def test_int4_graph_emits_4bit_matmulnbits_only_and_audits_them(onnx_core, tmp_path):
    import numpy as np

    onnx = pytest.importorskip("onnx")

    s, gptq_core = onnx_core
    src, weights = _graph(np, tmp_path)
    model = onnx.load(str(src))
    layouts = {w: layout for _, w, layout, _ in s["weight_sites"](model)}
    grid = {}
    for name, layout in layouts.items():
        w = np.ascontiguousarray(weights[name] if layout == "nk" else weights[name].T)
        q, scales, _ = s["on_grid"](np, gptq_core, w, None)
        grid[name] = (q, scales, w.shape[1])
    written = s["int4_graph"](np, model, grid, 32)
    assert {info["bits"] for info in written.values()} == {4}
    skip = {f"{w}_int{info['bits']}_scales" for w, info in written.items()}
    s["half_initializers"](np, model, 1024, skip)
    dst = tmp_path / "int4_all" / "model.onnx"
    dst.parent.mkdir()
    s["save_external"](onnx, model, dst)

    out = onnx.load(str(dst), load_external_data=False)
    names = {t.name for t in out.graph.initializer}
    assert "val_9_int4" in names and "val_9_int4_scales" in names
    assert not any(n.endswith("_int8") for n in names)
    assert "m.a.weight_int4" in names and "m.g.weight_int4" in names
    assert s["float_weights"](src, dst, "int4") == {"quantizable_weights": 3, "float_weights": []}
    assert s["int4_held"](np, dst, written) == {"weights": 3, "equal": 3, "differ": []}
    summary = s["nbits_summary"](dst)
    assert summary == {
        "matmul_nbits": 4,
        "matmul_nbits_by_bits": {"4": 4},
        "matmul_nbits_by_block": {"32": 4},
        "weights_by_bits": {"4": 3},
    }
    full_audit = {**s["audit"](dst), **s["float_weights"](src, dst, "int4"), **summary}
    assert audit_verdict("int4", full_audit).outcome is Outcome.PASSED

    # Exact parity against the dequantized 4-bit reference in ONNX Runtime.
    m = onnx.load(str(src))
    for t in m.graph.initializer:
        if t.name in grid:
            q, scales, k = grid[t.name]
            back = (q.astype(np.float32) * np.repeat(scales, 32, axis=1))[:, :k]
            back = back if layouts[t.name] == "nk" else back.T
            t.CopyFrom(onnx.numpy_helper.from_array(np.ascontiguousarray(back), t.name))
        elif t.name == "table":
            v = onnx.numpy_helper.to_array(t).astype(np.float16).astype(np.float32)
            t.CopyFrom(onnx.numpy_helper.from_array(v, t.name))
    ref = tmp_path / "ref_all" / "model.onnx"
    ref.parent.mkdir()
    onnx.save_model(m, str(ref))
    ids = np.array([[0, 7, 31]], dtype=np.int64)
    assert np.allclose(_run(dst, ids), _run(ref, ids), rtol=1e-4, atol=1e-2)

    # Tampering with val_9_int4_scales or changing its node bits attribute must be caught.
    tampered = onnx.load(str(dst))
    for t in tampered.graph.initializer:
        if t.name == "val_9_int4_scales":
            v = onnx.numpy_helper.to_array(t) * 2
            t.CopyFrom(onnx.numpy_helper.from_array(v, t.name))
    bad = tmp_path / "bad_scales" / "model.onnx"
    bad.parent.mkdir()
    s["save_external"](onnx, tampered, bad)
    assert s["int4_held"](np, bad, written) == {"weights": 3, "equal": 2, "differ": ["val_9"]}

    wrong_bits = onnx.load(str(dst))
    for node in wrong_bits.graph.node:
        if node.op_type == "MatMulNBits" and node.input[1] == "val_9_int4":
            for attr in node.attribute:
                if attr.name == "bits":
                    attr.i = 8
    bad_bits = tmp_path / "bad_bits" / "model.onnx"
    bad_bits.parent.mkdir()
    s["save_external"](onnx, wrong_bits, bad_bits)
    assert s["int4_held"](np, bad_bits, written) == {"weights": 3, "equal": 2, "differ": ["val_9"]}


def test_the_untuned_int4_holds_the_token_table_int8_by_rows_and_every_weight_at_4_bits(
    onnx_core, tmp_path
):
    import numpy as np

    onnx = pytest.importorskip("onnx")

    s, gptq_core = onnx_core
    src, weights = _graph(np, tmp_path)
    layouts = {w: layout for _, w, layout, _ in s["weight_sites"](onnx.load(str(src)))}
    grid = {}
    for name, layout in layouts.items():
        w = np.ascontiguousarray(weights[name] if layout == "nk" else weights[name].T)
        q, scales, _ = s["on_grid"](np, gptq_core, w, None)
        grid[name] = (q, scales, w.shape[1])
    s["int4_weights"] = lambda spec, torch, np_, policy, model: (
        grid,
        {"method": "round_to_nearest", "reason": "no split"},
    )
    s["TABLE_VALUES"] = 64 * 72
    dst = tmp_path / "int4_untuned" / "model.onnx"
    dst.parent.mkdir()
    record = s["int4"]({"block": 32, "half_min_elements": 1024}, None, np, None, src, dst)
    assert record["tables_int8"] == ["table_int8_rows", "table_row_scales"]
    assert {info["bits"] for info in record["written"].values()} == {4}
    out = onnx.load(str(dst))
    dtypes = {t.name: t.data_type for t in out.graph.initializer}
    assert dtypes["table_int8_rows"] == onnx.TensorProto.INT8
    assert dtypes["table_row_scales"] == onnx.TensorProto.FLOAT
    assert "table" not in dtypes
    assert s["nbits_summary"](dst)["matmul_nbits_by_bits"] == {"4": 4}


def test_onnx_int4_weights_runs_sequential_gptq_on_padded_widths_and_restores_model(core):
    torch = pytest.importorskip("torch")
    import numpy as np

    s, gptq_core = core

    class MiniNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.action_in_proj = torch.nn.Linear(32, 72, bias=False)
            self.l1 = torch.nn.Linear(72, 48, bias=False)  # 72 % 32 != 0 (padded in MatMulNBits)
            self.l2 = torch.nn.Linear(48, 40, bias=False)

        def forward(self, x: Any) -> Any:
            return self.l2(torch.relu(self.l1(self.action_in_proj(x))))

    class Policy:
        config = type("C", (), {"chunk_size": 2, "max_action_dim": 4})()

        def __init__(self, model: Any) -> None:
            self.model = model

        def reset(self) -> None:
            pass

        def predict_action_chunk(self, batch: Any, noise: Any) -> Any:
            return self.model(batch["x"])

    torch.manual_seed(5)
    m = MiniNet().eval()
    orig_l1 = m.l1.weight.detach().clone()
    orig_l2 = m.l2.weight.detach().clone()
    orig_prot = m.action_in_proj.weight.detach().clone()
    policy = Policy(m)
    w_prot = orig_prot.numpy().copy()
    w1 = orig_l1.numpy().copy()
    w2 = orig_l2.numpy().copy()
    s["weight_sites"] = lambda model: [
        (None, "m.action_in_proj.weight", "nk", None),
        (None, "m.l1.weight", "nk", None),
        (None, "m.l2.weight", "nk", None),
    ]
    s["layer_of"] = lambda np_, torch_, policy_, model, layouts: {
        "m.action_in_proj.weight": ("action_in_proj", w_prot),
        "m.l1.weight": ("l1", w1),
        "m.l2.weight": ("l2", w2),
    }
    batches = [{"x": torch.randn(4, 32)} for _ in range(4)]
    s["calibration_batches"] = lambda torch_, policy_, cal: ([0], 1, list(range(4)), iter(batches))
    # Capture float-pass Hessian for l2 to verify sequential differs.
    float_h, _, _ = s["input_hessians"](
        torch, np, policy, {"l1": m.l1, "l2": m.l2}, iter(batches), 0
    )
    spec = {"block": 32, "calibration": {"min_frames": 2, "seed": 0, "batch": 1}}
    grid, record = s["int4_weights"](spec, torch, np, policy, None)
    assert record["method"] == "gptq"
    assert "sequential" in record["hessians"]
    assert record["weights_gptq"] == 3 and record["weights_rounded"] == []
    # Policy weights must be restored after ONNX int4_weights returns.
    assert torch.equal(m.l1.weight, orig_l1)
    assert torch.equal(m.l2.weight, orig_l2)
    assert torch.equal(m.action_in_proj.weight, orig_prot)
    # l2's grid must match sequential quantization against l1's quantized output, not float l1.
    q0, s0, k0 = grid["m.action_in_proj.weight"]
    w0_q = torch.from_numpy(gptq_core.dequantize(q0, s0)[:, :k0].copy())
    q1, s1, k1 = grid["m.l1.weight"]
    w1_q = torch.from_numpy(gptq_core.dequantize(q1, s1)[:, :k1].copy())
    linear = torch.nn.functional.linear
    with torch.no_grad():
        xq = torch.cat([torch.relu(linear(linear(b["x"], w0_q), w1_q)) for b in batches]).double()
    h2_seq = (2.0 / len(xq)) * (xq.T @ xq).numpy()
    q2_seq, s2_seq, _ = s["on_grid"](np, gptq_core, w2, h2_seq)
    q2_float, _, _ = s["on_grid"](np, gptq_core, w2, float_h["l2"])
    assert (grid["m.l2.weight"][0] == q2_seq).all()
    assert (grid["m.l2.weight"][1] == s2_seq).all()
    assert not (grid["m.l2.weight"][0] == q2_float).all()

    # Mid-way GPTQ error restores weights and is GPTQ unfinished (the host publishes nothing);
    # the grid the script still writes is every weight rounded to nearest at 4 bits.
    orig_on_grid = s["on_grid"]
    calls = 0

    def failing_on_grid(np_, core_, w_, h, hinv=None):
        nonlocal calls
        if h is not None:
            calls += 1
            if calls == 2:
                raise np.linalg.LinAlgError("not positive definite")
        return (
            orig_on_grid(np_, core_, w_, h, hinv=hinv)
            if hinv is not None
            else orig_on_grid(np_, core_, w_, h)
        )

    s["on_grid"] = failing_on_grid
    grid_fb, rec_fb = s["int4_weights"](spec, torch, np, policy, None)
    assert rec_fb["method"] == "gptq_unfinished"
    assert "LinAlgError" in rec_fb["reason"]
    assert torch.equal(m.l1.weight, orig_l1) and torch.equal(m.l2.weight, orig_l2)
    rq0, rs0, _ = orig_on_grid(np, gptq_core, w_prot, None)
    assert (grid_fb["m.action_in_proj.weight"][0] == rq0).all()
    assert (grid_fb["m.action_in_proj.weight"][1] == rs0).all()
    rq1, rs1, _ = orig_on_grid(np, gptq_core, w1, None)
    assert (grid_fb["m.l1.weight"][0] == rq1).all() and (grid_fb["m.l1.weight"][1] == rs1).all()


def test_an_untuned_smolvla_with_a_training_dataset_calibrates_its_onnx_int4_on_prepares_split(
    run, tmp_path, monkeypatch
):
    from test_vla_convert import _policy_dir
    from test_vla_graphs_gptq import _prepare, _train_config

    from litetune import vla_litert

    model = _policy_dir(tmp_path / "policy")
    _train_config(model, {"repo_id": "lerobot/libero"})
    monkeypatch.setenv("HF_LEROBOT_HOME", str(tmp_path / "nowhere"))
    calls = _prepare(monkeypatch, tmp_path)
    _answering(run, _int4_record())
    result = run_vla_onnx_export(_request(model, tmp_path, recipes=("int4",)))
    assert [c.data for c in calls] == ["lerobot/libero"]
    assert result.calibration is not None
    assert result.calibration.origin == vla_litert.FROM_TRAINING
    assert run.spec["calibration"]["episodes"] == [0, 1, 3, 5]


@pytest.mark.parametrize(("made", "outcome"), [("none", "could_not_check"), ("failed", "failed")])
def test_an_untuned_smolvla_whose_training_dataset_prepare_cannot_split_converts_no_onnx_int4(
    run, tmp_path, monkeypatch, made, outcome
):
    from test_vla_convert import _policy_dir
    from test_vla_graphs_gptq import _prepare, _train_config

    from litetune import vla_litert

    model = _policy_dir(tmp_path / "policy")
    _train_config(model, {"repo_id": "lerobot/libero"})
    monkeypatch.setenv("HF_LEROBOT_HOME", str(tmp_path / "nowhere"))
    _prepare(monkeypatch, tmp_path, made)
    _answering(run, _int4_record())
    result = run_vla_onnx_export(_request(model, tmp_path, recipes=("fp16", "int4")))
    assert result.outcome.value == outcome
    assert _checks(result)[vla_litert.CALIBRATION_CHECK] == outcome
    detail = _detail(result, vla_litert.CALIBRATION_CHECK)
    assert "prepare could not split lerobot/libero" in detail
    assert "--calibration-data" not in detail
    # Only int4 is dropped: fp16 of the same run is converted and published.
    assert len(run.calls) == 1 and "int4" not in run.spec["recipes"]
    assert _published(tmp_path) == ["fp16"]


def test_a_gptq_step_that_did_not_finish_publishes_no_onnx_int4(run, tmp_path):
    model = _tune_output(tmp_path)
    _record_split(model, _split(tmp_path))
    _answering(
        run,
        _int4_record(method="gptq_unfinished", reason="the GPTQ step failed: boom"),
    )
    result = run_vla_onnx_export(_request(model, tmp_path, recipes=("int4",)))
    name = "vla onnx int4 weights int4"
    assert result.outcome is Outcome.UNCHECKED
    assert _checks(result)[name] == "could_not_check"
    assert "GPTQ did not finish: the GPTQ step failed: boom" in _detail(result, name)
    assert _published(tmp_path) == []


def test_an_int4_the_script_did_not_build_is_its_gptq_reason_and_the_others_publish(run, tmp_path):
    # A rejected tuned file is GPTQ unfinished, with no file for it.
    why = "the tuned file was not kept: its actions are not finite"

    def on_run(spec: dict[str, Any]) -> None:
        answer = run._answer(spec)
        answer["recipes"]["int4"] = {
            "ok": False,
            "phase": "gptq",
            "reason": why,
            "int4_weights": {"method": "gptq_unfinished", "reason": why, "tuning": None},
        }
        run.answer = answer

    run.on_run = on_run
    result = run_vla_onnx_export(
        _request(_calibrated(tmp_path), tmp_path, recipes=("fp32", "int4"))
    )
    checks = _checks(result)
    assert checks[INT4_CHECK.format(recipe="int4")] == "could_not_check"
    assert f"GPTQ did not finish: {why}" in _detail(result, INT4_CHECK.format(recipe="int4"))
    assert "vla onnx build int4" not in checks
    assert _published(tmp_path) == ["fp32"]
