"""The Whisper `.litertlm` container (`stt_litert.CONTAINER_SOURCE`) packed and read back with the
litert-lm-builder the export environment pins, the way the export script and verify's candidate
script do, and judged by `_container_check`."""

from __future__ import annotations

import json
import os
from typing import Any

import pytest

from litetune import stt_litert

pytest.importorskip("litert_lm_builder")

STOP = 50257


@pytest.fixture
def source() -> dict[str, Any]:
    namespace: dict[str, Any] = {"os": os}
    exec(compile(stt_litert.CONTAINER_SOURCE, "container_source", "exec"), namespace)  # noqa: S102
    return namespace


@pytest.fixture
def inputs(tmp_path):
    # The builder copies the graph's bytes as they are; any bytes stand in for a Whisper graph.
    graph = tmp_path / "model.tflite"
    graph.write_bytes(b"TFL3" + bytes(range(256)) * 64)
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_text(json.dumps({"model": {"type": "BPE", "vocab": {"a": 0}}}) * 50)
    return graph, tokenizer


def _packed(source, inputs, tmp_path):
    graph, tokenizer = inputs
    dest = tmp_path / "out" / stt_litert.FILE_NAME
    source["pack_container"](str(graph), str(tokenizer), STOP, str(dest), str(tmp_path / "work"))
    return dest


def test_a_packed_container_reads_back_as_the_app_takes_it(source, inputs, tmp_path):
    graph, tokenizer = inputs
    dest = _packed(source, inputs, tmp_path)
    found = source["read_container"](str(dest), str(graph), str(tokenizer))
    assert [s["type"] for s in found["sections"]] == [
        "Speech2TextMetadataProto",
        "HF_Tokenizer_Zlib",
        "TFLiteModel",
    ]
    assert found["metadata"] == {"asr_model_type": "whisper", "decode_stop_token_id": STOP}
    assert found["graph_same"] is True and found["tokenizer_same"] is True
    assert found["tokenizer_size_matches"] is True
    assert found["bytes"] == dest.stat().st_size
    found["stop_token_id"] = STOP
    check = stt_litert._container_check("int4", found)
    assert check.outcome.value == "passed", check.detail


def test_the_graph_copied_out_of_the_container_is_the_packed_file(source, inputs, tmp_path):
    graph, _ = inputs
    dest = _packed(source, inputs, tmp_path)
    out = source["graph_of"](str(dest), str(tmp_path / "graph.tflite"))
    assert open(out, "rb").read() == graph.read_bytes()


def test_a_graph_that_is_not_the_one_packed_reads_back_as_different(source, inputs, tmp_path):
    graph, tokenizer = inputs
    dest = _packed(source, inputs, tmp_path)
    other = tmp_path / "other.tflite"
    other.write_bytes(graph.read_bytes()[:-1] + b"\x00")
    found = source["read_container"](str(dest), str(other), str(tokenizer))
    assert found["graph_same"] is False
