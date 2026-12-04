"""The adapter file's bytes, read without `lora.py`, and `read_adapter`'s refusals.

`test_lora.py` reads every written file back through `lora.read_adapter`, which
shares the schema's field indices with the writer: a wrong index in both would
round-trip and still be wrong for the runtime. Here the flatbuffer is walked
with `struct` from its root, through each table's vtable, with the field
indices of TFLite's `schema.fbs` spelled out below, and the tensor bytes are
compared with PEFT's weights. The refusals patch one field of a real file,
found by the same walk.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
from test_lora import MHA1, build_adapter, peft_key

from litetune import lora
from litetune.lora import LoraError, read_adapter

# tensorflow/compiler/mlir/lite/schema/schema.fbs, field order within each table.
MODEL = {"version": 0, "subgraphs": 2, "description": 3, "buffers": 4, "metadata": 6}
SUBGRAPH = {"tensors": 0, "name": 4}
TENSOR = {"shape": 0, "type": 1, "buffer": 2, "name": 3}
BUFFER = {"data": 0, "offset": 1, "size": 2}
METADATA = {"name": 0, "buffer": 1}
FLOAT32 = 0  # TensorType.FLOAT32
BLOCK = 64 * 1024


class Table:
    """A flatbuffer table at `pos`: its vtable is `pos - soffset`, field i at vtable slot 4 + 2i."""

    def __init__(self, buf: bytes, pos: int) -> None:
        self.buf, self.pos = buf, pos
        self.vtable = pos - struct.unpack_from("<i", buf, pos)[0]
        self.vtable_bytes = struct.unpack_from("<H", buf, self.vtable)[0]

    def at(self, index: int) -> int | None:
        """The absolute position of field `index`, or None when the table omits it."""
        slot = 4 + 2 * index
        if slot >= self.vtable_bytes:
            return None
        rel = struct.unpack_from("<H", self.buf, self.vtable + slot)[0]
        return self.pos + rel if rel else None

    def _deref(self, at: int) -> int:
        return at + struct.unpack_from("<I", self.buf, at)[0]

    def scalar(self, index: int, fmt: str) -> int:
        at = self.at(index)
        assert at is not None, f"field {index} is absent"
        return struct.unpack_from("<" + fmt, self.buf, at)[0]

    def vector(self, index: int) -> tuple[int, int]:
        at = self.at(index)
        assert at is not None, f"field {index} is absent"
        start = self._deref(at)
        return start + 4, struct.unpack_from("<I", self.buf, start)[0]

    def tables(self, index: int) -> list[Table]:
        start, count = self.vector(index)
        return [Table(self.buf, self._deref(start + 4 * k)) for k in range(count)]

    def table(self, index: int) -> Table:
        at = self.at(index)
        assert at is not None
        return Table(self.buf, self._deref(at))

    def raw(self, index: int) -> bytes:
        start, count = self.vector(index)
        return self.buf[start : start + count]

    def text(self, index: int) -> str:
        return self.raw(index).decode("utf-8")

    def ints(self, index: int) -> list[int]:
        start, count = self.vector(index)
        return list(struct.unpack_from(f"<{count}i", self.buf, start))


def root(buf: bytes) -> Table:
    return Table(buf, struct.unpack_from("<I", buf, 0)[0])


@pytest.fixture
def written(tmp_path):
    output, report, base, weights, peft = build_adapter(tmp_path)
    return output, report, base, weights, peft


def test_the_file_is_the_flatbuffer_the_runtime_reads(written):
    output, report, base, weights, peft = written
    data = output.read_bytes()

    assert data[4:8] == b"TFL3"
    model = root(data)
    assert model.scalar(MODEL["version"], "I") == 3
    assert model.text(MODEL["description"]) == "lora_params"
    (subgraph,) = model.tables(MODEL["subgraphs"])
    assert subgraph.text(SUBGRAPH["name"]) == "lora_params"
    buffers = model.tables(MODEL["buffers"])
    tensors = subgraph.tables(SUBGRAPH["tensors"])
    expected = lora.slot_shapes(MHA1, 4)
    # Buffer 0 is the empty one, 1..n the tensors in order, n + 1 litetune's metadata.
    assert len(tensors) == len(expected) and len(buffers) == len(expected) + 2
    assert buffers[0].at(BUFFER["offset"]) is None and buffers[0].at(BUFFER["data"]) is None

    end = BLOCK
    for i, (tensor, (name, shape)) in enumerate(zip(tensors, expected.items(), strict=True)):
        assert tensor.text(TENSOR["name"]) == name
        assert tuple(tensor.ints(TENSOR["shape"])) == shape
        assert tensor.at(TENSOR["type"]) is not None, "the type is written, not defaulted"
        assert tensor.scalar(TENSOR["type"], "b") == FLOAT32
        assert tensor.scalar(TENSOR["buffer"], "I") == i + 1
        buffer = buffers[i + 1]
        offset, size = buffer.scalar(BUFFER["offset"], "Q"), buffer.scalar(BUFFER["size"], "Q")
        # The tensors follow the flatbuffer from the first 64 KiB boundary, back to back.
        assert offset == end
        assert size == 4 * shape[0] * shape[1]
        end = offset + size
    assert len(data) == -(-end // BLOCK) * BLOCK
    assert not any(data[end:])

    entries = {
        entry.text(METADATA["name"]): entry.scalar(METADATA["buffer"], "I")
        for entry in model.tables(MODEL["metadata"])
    }
    # `lora_rank` holds the rank itself; `litetune.adapter` names the buffer of its JSON.
    assert entries == {"lora_rank": 4, "litetune.adapter": len(buffers) - 1}
    meta = json.loads(buffers[-1].raw(BUFFER["data"]))
    assert meta == read_adapter(output).metadata

    def placed(name: str) -> np.ndarray:
        index = list(expected).index(name)
        buffer = buffers[index + 1]
        offset, size = buffer.scalar(BUFFER["offset"], "Q"), buffer.scalar(BUFFER["size"], "Q")
        return np.frombuffer(data[offset : offset + size], dtype="<f4").reshape(expected[name])

    # The bytes at those offsets are PEFT's weights: a_prime = scale * A.T, b_prime = B.T,
    # zero-padded from the trained rank 2 to the slots' 4.
    lora_a = weights[peft_key(0, "q", "A")]
    a_prime = placed(lora.slot_name("q", "a", 0))
    np.testing.assert_allclose(a_prime[:, :2], peft.scale * lora_a.T, rtol=1e-6)
    assert not a_prime[:, 2:].any()
    lora_b = weights[peft_key(1, "o", "B")]
    b_prime = placed(lora.slot_name("o", "b", 1))
    np.testing.assert_array_equal(b_prime[:2, :], lora_b.T)
    assert not b_prime[2:, :].any()


# ---------------------------------------------------------------------------
# read_adapter's refusals, one patched field at a time
# ---------------------------------------------------------------------------


def patched(output: Path, at: int, fmt: str, value: int | bytes) -> Path:
    data = bytearray(output.read_bytes())
    struct.pack_into("<" + fmt, data, at, value)
    out = output.with_name("patched.lora")
    out.write_bytes(bytes(data))
    return out


def first_tensor_and_buffer(output: Path) -> tuple[Table, Table]:
    model = root(output.read_bytes())
    (subgraph,) = model.tables(MODEL["subgraphs"])
    tensor = subgraph.tables(SUBGRAPH["tensors"])[0]
    return tensor, model.tables(MODEL["buffers"])[1]


def test_a_buffer_whose_size_is_not_its_shape_s_is_refused(written):
    output = written[0]
    _, buffer = first_tensor_and_buffer(output)
    at = buffer.at(BUFFER["size"])
    assert at is not None

    with pytest.raises(LoraError, match="holds 36 bytes, its shape"):
        read_adapter(patched(output, at, "Q", 36))


def test_a_buffer_past_the_end_of_the_file_is_refused(written):
    output = written[0]
    _, buffer = first_tensor_and_buffer(output)
    at = buffer.at(BUFFER["offset"])
    assert at is not None

    with pytest.raises(LoraError, match="runs past the end of the file"):
        read_adapter(patched(output, at, "Q", output.stat().st_size - 8))


def test_a_tensor_that_is_not_float32_is_refused(written):
    output = written[0]
    tensor, _ = first_tensor_and_buffer(output)
    at = tensor.at(TENSOR["type"])
    assert at is not None

    with pytest.raises(LoraError, match="is not float32"):
        read_adapter(patched(output, at, "b", 1))  # FLOAT16


@pytest.mark.parametrize("index", [0, 999])
def test_a_tensor_naming_a_buffer_out_of_range_is_refused(written, index):
    output = written[0]
    tensor, _ = first_tensor_and_buffer(output)
    at = tensor.at(TENSOR["buffer"])
    assert at is not None

    with pytest.raises(LoraError, match=f"names buffer {index}, out of range"):
        read_adapter(patched(output, at, "I", index))


def test_a_file_without_the_identifier_is_refused(written):
    output = written[0]

    with pytest.raises(LoraError, match="no TFL3 identifier"):
        read_adapter(patched(output, 4, "4s", b"XXXX"))
