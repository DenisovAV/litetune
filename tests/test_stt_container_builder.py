"""The Whisper `.litertlm` container (`stt_litert.CONTAINER_SOURCE`) packed and read back with the
litert-lm-builder the export environment pins, the way the export script and verify's candidate
script do, and judged by `_container_check`; and the bare `model.tflite` `convert tflite` writes,
read back by `read_graph` and judged by `_graph_check`. CI runs it in
`int4-tuning-on-small-models`, which installs that builder; the bare file's tests need flatbuffers
alone."""

from __future__ import annotations

import json
import os
import zlib
from pathlib import Path
from typing import Any

import pytest

from litetune import stt_litert

flatbuffers = pytest.importorskip("flatbuffers")

STOP = 50257


def tflite(metadata: list[str]) -> bytes:
    """A `.tflite` flatbuffer holding only `Model.version` and `Model.metadata` entries named
    `metadata` (field 6; an entry's name is its field 0), the part of a graph the read-back
    looks at; the builder copies the graph's bytes as they are."""
    b = flatbuffers.Builder(256)
    entries = []
    for name in metadata:
        text = b.CreateString(name)
        b.StartObject(2)
        b.PrependUOffsetTRelativeSlot(0, text, 0)
        b.PrependUint32Slot(1, 0, 0)
        entries.append(b.EndObject())
    b.StartVector(4, len(entries), 4)
    for entry in reversed(entries):
        b.PrependUOffsetTRelative(entry)
    vector = b.EndVector()
    b.StartObject(7)
    b.PrependUint32Slot(0, 3, 0)
    b.PrependUOffsetTRelativeSlot(6, vector, 0)
    b.Finish(b.EndObject(), file_identifier=b"TFL3")
    return bytes(b.Output())


@pytest.fixture
def source() -> dict[str, Any]:
    namespace: dict[str, Any] = {"os": os}
    exec(compile(stt_litert.CONTAINER_SOURCE, "container_source", "exec"), namespace)  # noqa: S102
    return namespace


@pytest.fixture
def inputs(tmp_path):
    graph = tmp_path / "model.tflite"
    graph.write_bytes(tflite(["min_runtime_version"]))
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_text(
        json.dumps(
            {
                "added_tokens": [{"id": STOP, "content": "<|endoftext|>", "special": True}],
                "model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": []},
            }
        )
    )
    return graph, tokenizer


def _packed(source, graph, tokenizer, tmp_path):
    pytest.importorskip("litert_lm_builder")
    dest = tmp_path / "out" / stt_litert.FILE_NAME
    source["pack_container"](str(graph), str(tokenizer), STOP, str(dest), str(tmp_path / "work"))
    return dest


def _judged(source, dest, graph, tokenizer):
    found = source["read_container"](str(dest), str(graph), str(tokenizer))
    found["stop_token_id"] = source["stop_token_of"](str(tokenizer))
    return found, stt_litert._container_check("int4", found)


def test_a_packed_container_reads_back_as_the_app_takes_it(source, inputs, tmp_path):
    graph, tokenizer = inputs
    dest = _packed(source, graph, tokenizer, tmp_path)
    found, check = _judged(source, dest, graph, tokenizer)
    assert [s["type"] for s in found["sections"]] == [
        "Speech2TextMetadataProto",
        "HF_Tokenizer_Zlib",
        "TFLiteModel",
    ]
    assert found["magic"] == "LITERTLM" and found["major_version"] == 1
    assert found["sections_in_file"] is True
    assert found["graph_metadata"] == ["min_runtime_version"]
    assert found["metadata"] == {"asr_model_type": "whisper", "decode_stop_token_id": STOP}
    assert found["graph_same"] is True and found["tokenizer_same"] is True
    assert found["tokenizer_size_matches"] is True and found["stop_token_id"] == STOP
    assert found["bytes"] == dest.stat().st_size
    assert check.outcome.value == "passed", check.detail


def test_the_graph_written_out_is_the_one_the_digest_names(source, inputs, tmp_path):
    graph, tokenizer = inputs
    dest = _packed(source, graph, tokenizer, tmp_path)
    out = tmp_path / "graph.tflite"
    found = source["read_container"](str(dest), None, str(tokenizer), str(out))
    assert out.read_bytes() == graph.read_bytes()
    import hashlib

    assert found["graph_sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()


def test_a_graph_that_is_not_the_one_packed_reads_back_as_different(source, inputs, tmp_path):
    graph, tokenizer = inputs
    dest = _packed(source, graph, tokenizer, tmp_path)
    other = tmp_path / "other.tflite"
    other.write_bytes(tflite(["min_runtime_version", "x"]))
    assert source["read_container"](str(dest), str(other), str(tokenizer))["graph_same"] is False


def test_a_graph_compiled_for_an_npu_is_refused(source, inputs, tmp_path):
    _, tokenizer = inputs
    stamped = tmp_path / "npu.tflite"
    stamped.write_bytes(tflite(["min_runtime_version", "LiteRtStamp"]))
    dest = _packed(source, stamped, tokenizer, tmp_path)
    _, check = _judged(source, dest, stamped, tokenizer)
    assert check.outcome.value == "failed"
    assert "compiled for an NPU" in check.detail


@pytest.mark.parametrize(
    ("edit", "wanted"),
    [
        (lambda d: b"LITERTLX" + d[8:], "where the app reads LITERTLM version 1"),
        (lambda d: d[:8] + (2).to_bytes(4, "little") + d[12:], "'LITERTLM' version 2"),
        (lambda d: d[:-1], "ends past the end of the file"),
    ],
)
def test_a_damaged_file_is_refused(source, inputs, tmp_path, edit, wanted):
    graph, tokenizer = inputs
    dest = _packed(source, graph, tokenizer, tmp_path)
    dest.write_bytes(edit(dest.read_bytes()))
    _, check = _judged(source, dest, graph, tokenizer)
    assert check.outcome.value == "failed"
    assert wanted in check.detail


# --- the bare model.tflite ------------------------------------------------------------------------


def test_a_bare_graph_reads_back_as_the_file_the_export_wrote(source, inputs, tmp_path):
    import hashlib
    import shutil

    graph, _ = inputs
    bare = tmp_path / "out" / "model.tflite"
    bare.parent.mkdir()
    shutil.copyfile(graph, bare)
    found = source["read_graph"](str(bare), str(graph))
    assert found == {
        "bytes": graph.stat().st_size,
        "graph_sha256": hashlib.sha256(graph.read_bytes()).hexdigest(),
        "graph_metadata": ["min_runtime_version"],
        "graph_same": True,
    }
    check = stt_litert._graph_check("int4", found)
    assert check.outcome.value == "passed", check.detail


def test_a_bare_graph_read_without_the_exports_file_is_not_shown_the_same(source, inputs):
    graph, _ = inputs
    found = source["read_graph"](str(graph))
    assert "graph_same" not in found
    assert stt_litert._graph_check("int4", found).outcome.value == "failed"


def test_a_bare_graph_that_is_not_the_exports_reads_back_as_different(source, inputs, tmp_path):
    graph, _ = inputs
    other = tmp_path / "other.tflite"
    other.write_bytes(tflite(["min_runtime_version", "x"]))
    found = source["read_graph"](str(other), str(graph))
    assert found["graph_same"] is False
    assert found["graph_metadata"] == ["min_runtime_version", "x"]
    check = stt_litert._graph_check("int4", found)
    assert "model.tflite is not the file the export wrote" in check.detail


def test_a_bare_graph_compiled_for_an_npu_is_refused(source, tmp_path):
    stamped = tmp_path / "npu.tflite"
    stamped.write_bytes(tflite(["min_runtime_version", "LiteRtStamp"]))
    check = stt_litert._graph_check("int4", source["read_graph"](str(stamped), str(stamped)))
    assert check.outcome.value == "failed"
    assert "compiled for an NPU" in check.detail


def test_the_bare_file_is_the_graph_section_of_the_container_of_the_same_graph(
    source, inputs, tmp_path
):
    # convert tflite copies the export's graph; convert litertlm packs that same file. The bytes
    # verify runs from a container are the bare file's, and both are named by one digest.
    graph, tokenizer = inputs
    dest = _packed(source, graph, tokenizer, tmp_path)
    section = tmp_path / "section.tflite"
    packed = source["read_container"](str(dest), str(graph), str(tokenizer), str(section))
    bare = source["read_graph"](str(graph))
    assert section.read_bytes() == graph.read_bytes()
    assert packed["graph_sha256"] == bare["graph_sha256"]
    assert packed["graph_metadata"] == bare["graph_metadata"]


def _tokenizer_begin(source: dict[str, Any], dest: Path) -> int:
    data = dest.read_bytes()
    return next(
        x["begin"] for x in source["container_sections"](data) if x["type"] == "HF_Tokenizer_Zlib"
    )


def test_a_tokenizer_section_that_declares_another_size_is_not_inflated(
    source, inputs, tmp_path, monkeypatch
):
    graph, tokenizer = inputs
    dest = _packed(source, graph, tokenizer, tmp_path)
    begin = _tokenizer_begin(source, dest)
    data = bytearray(dest.read_bytes())
    data[begin : begin + 8] = (1 << 40).to_bytes(8, "little")
    dest.write_bytes(bytes(data))
    inflated: list[Any] = []
    real = zlib.decompressobj
    monkeypatch.setattr(zlib, "decompressobj", lambda *a: inflated.append(1) or real(*a))
    monkeypatch.setattr(zlib, "decompress", lambda *a: inflated.append(1) or b"")
    found = source["read_container"](str(dest), str(graph), str(tokenizer))
    bare = source["read_container"](str(dest), str(graph))
    assert found["tokenizer_size_matches"] is False and found["tokenizer_same"] is False
    assert bare["tokenizer_size_matches"] is False
    assert inflated == []  # a terabyte declared: nothing inflated at all


def test_a_tokenizer_json_over_the_bound_is_not_read_and_not_matched(
    source, inputs, tmp_path, monkeypatch
):
    graph, _ = inputs
    big = tmp_path / "big.json"
    big.write_bytes(b" " * 4096)
    dest = _packed(source, graph, big, tmp_path)
    # The bound made smaller than this tokenizer: the file and its section agree, and are still
    # not inflated or read past it.
    monkeypatch.setitem(source, "MAX_TOKENIZER_BYTES", 1024)
    inflated: list[Any] = []
    real = zlib.decompressobj
    monkeypatch.setattr(zlib, "decompressobj", lambda *a: inflated.append(1) or real(*a))
    found = source["read_container"](str(dest), str(graph), str(big))
    assert found["tokenizer_same"] is False and found["tokenizer_size_matches"] is False
    assert found["tokenizer_json_bytes"] == 4096
    assert inflated == []


def test_a_tokenizer_stream_longer_than_it_declares_is_inflated_no_further(
    source, inputs, tmp_path, monkeypatch
):
    graph, _ = inputs
    big = tmp_path / "big.json"
    big.write_bytes(b" " * (8 << 20))  # 8 MB that compress to a few kB
    dest = _packed(source, graph, big, tmp_path)
    begin = _tokenizer_begin(source, dest)
    data = bytearray(dest.read_bytes())
    data[begin : begin + 8] = (100).to_bytes(8, "little")
    dest.write_bytes(bytes(data))
    small = tmp_path / "small.json"
    small.write_bytes(b" " * 100)
    out: list[int] = []
    real = zlib.decompressobj

    class Counted:
        def __init__(self) -> None:
            self.z = real()

        def __getattr__(self, name: str) -> Any:
            return getattr(self.z, name)

        def decompress(self, data: bytes, max_length: int = 0) -> bytes:
            got = self.z.decompress(data, max_length)
            out.append(len(got))
            return got

    monkeypatch.setattr(zlib, "decompressobj", Counted)
    monkeypatch.setattr(zlib, "decompress", lambda *a: out.append(-1) or b"")
    found = source["read_container"](str(dest), str(graph), str(small))
    assert found["tokenizer_size_matches"] is False and found["tokenizer_same"] is False
    assert out == [101]  # 100 bytes declared: one past them inflated, not 8 MB
