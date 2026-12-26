"""An 8-bit table too large for a graph (protobuf holds no message of 2 GiB) is written beside it
as external data (`onnx_mobius.QUANTIZE_SOURCE`, `IN_GRAPH_LIMIT`): onnxruntime reads the same
lookup from it as from the table held in the graph. Needs onnx and onnxruntime, which the export
environment has."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from litetune import onnx_mobius

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")


def _script(limit: int) -> dict:
    ns: dict = {"__name__": "onnx_quantize"}
    exec(compile(onnx_mobius.QUANTIZE_SOURCE, "onnx_quantize.py", "exec"), ns)
    ns["IN_GRAPH_LIMIT"] = limit
    return ns


def _graph(folder: Path) -> Path:
    from onnx import TensorProto, helper, numpy_helper

    folder.mkdir(parents=True)
    table = np.random.default_rng(0).standard_normal((300, 64)).astype(np.float32)
    graph = helper.make_graph(
        [helper.make_node("Gather", ["table", "ids"], ["out"], axis=0)],
        "embedding",
        [helper.make_tensor_value_info("ids", TensorProto.INT64, [None])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [None, 64])],
        [numpy_helper.from_array(table, "table")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    path = folder / "model.onnx"
    onnx.save_model(
        model, str(path), save_as_external_data=True, location="model.onnx.data", size_threshold=0
    )
    return path


def _lookup(path: Path) -> np.ndarray:
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return session.run(None, {"ids": np.array([0, 7, 299], np.int64)})[0]


def test_a_table_too_large_for_the_graph_is_written_beside_it_and_reads_the_same(tmp_path):
    held = _graph(tmp_path / "held")
    beside = _graph(tmp_path / "beside")
    assert _script(1 << 30)["quantize_embedding"]({"block": 32, "accuracy_level": 4}, held) == 1
    assert _script(0)["quantize_embedding"]({"block": 32, "accuracy_level": 4}, beside) == 1
    assert not (held.parent / "model.onnx.tables.data").exists()
    codes = next(
        i
        for i in onnx.load(str(beside), load_external_data=False).graph.initializer
        if i.name.endswith("_Q8G32")
    )
    assert {e.key: e.value for e in codes.external_data}["location"] == "model.onnx.tables.data"
    assert np.array_equal(_lookup(held), _lookup(beside))


def test_a_second_attempt_does_not_append_to_the_tables_an_earlier_one_left(tmp_path):
    path = _graph(tmp_path / "again")
    (path.parent / "model.onnx.tables.data").write_bytes(b"left by an earlier attempt")
    _script(0)["quantize_embedding"]({"block": 32, "accuracy_level": 4}, path)
    assert (path.parent / "model.onnx.tables.data").stat().st_size == 300 * 64


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_the_table_is_read_once_and_its_scales_keep_its_float_type(tmp_path, monkeypatch, dtype):
    # A Gemma 4 per-layer table is gigabytes: a second copy of it only to read its type is not
    # made.
    from onnx import TensorProto, helper, numpy_helper

    folder = tmp_path / "f"
    folder.mkdir()
    table = np.random.default_rng(0).standard_normal((300, 64)).astype(dtype)
    kind = helper.np_dtype_to_tensor_dtype(np.dtype(dtype))
    graph = helper.make_graph(
        [helper.make_node("Gather", ["table", "ids"], ["out"], axis=0)],
        "embedding",
        [helper.make_tensor_value_info("ids", TensorProto.INT64, [None])],
        [helper.make_tensor_value_info("out", kind, [None, 64])],
        [numpy_helper.from_array(table, "table")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    path = folder / "model.onnx"
    onnx.save_model(model, str(path))
    reads: list[str] = []
    original = numpy_helper.to_array

    def counted(tensor, *args, **kwargs):
        reads.append(tensor.name)
        return original(tensor, *args, **kwargs)

    monkeypatch.setattr(numpy_helper, "to_array", counted)
    assert _script(1 << 30)["quantize_embedding"]({"block": 32, "accuracy_level": 4}, path) == 1
    assert reads.count("table") == 1
    scale = next(i for i in onnx.load(str(path)).graph.initializer if i.name == "table_scale")
    assert scale.data_type == kind
