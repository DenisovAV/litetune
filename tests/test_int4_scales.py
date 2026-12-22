"""`int4_scales`: an int4 block stored with a scale of 0 is given its weight's least positive one,
in the bundle, where every code of the block is 0.

`gptq_core.zero_scale_blocks` runs for real with the host's numpy. `int4_scales.SCRIPT` runs for
real on a file of bytes, through fake `ai_edge_litert` and `litert_quantizer` modules that say
where each tensor's scales and codes are in it; the flatbuffer reading itself was run on a
Qwen3.5-0.8B bundle (`int4_scales`' docstring).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from litetune import gptq_core, int4_scales

# ---------------------------------------------------------------------------
# gptq_core.zero_scale_blocks
# ---------------------------------------------------------------------------


def test_a_zero_scale_whose_codes_are_all_zero_is_given_the_least_positive_scale():
    scales = np.array([[0, 0.5], [0.25, 0]], np.float16)
    codes = np.zeros((2, 32), np.uint8)
    zero, silent, fill = gptq_core.zero_scale_blocks(scales, codes, 32)
    assert zero.tolist() == [[True, False], [False, True]]
    assert silent.tolist() == zero.tolist()
    assert fill == np.float16(0.25)


@pytest.mark.parametrize("nibble", [0x01, 0x10, 0x80, 0x08])
def test_one_code_that_is_not_zero_in_either_nibble_keeps_a_block_from_being_given_a_scale(nibble):
    scales = np.array([[0, 0]], np.float16)
    codes = np.zeros((1, 32), np.uint8)
    codes[0, 16 + 15] = nibble  # the second block's last byte
    zero, silent, _ = gptq_core.zero_scale_blocks(scales, codes, 32)
    assert zero.tolist() == [[True, True]]
    assert silent.tolist() == [[True, False]]


def test_a_weight_with_no_positive_scale_lends_float16_s_least_normal_value():
    scales = np.zeros((1, 2), np.float16)
    _, _, fill = gptq_core.zero_scale_blocks(scales, np.zeros((1, 32), np.uint8), 32)
    assert fill == gptq_core.LEAST_NORMAL_FP16 == np.float16(2.0**-14)


def test_negative_zero_is_a_zero_scale():
    scales = np.array([[-0.0, 1.0]], np.float16)
    zero, silent, fill = gptq_core.zero_scale_blocks(scales, np.zeros((1, 32), np.uint8), 32)
    assert zero.tolist() == silent.tolist() == [[True, False]] and fill == np.float16(1.0)


# ---------------------------------------------------------------------------
# int4_scales.SCRIPT, on a file of bytes the fake schema describes
# ---------------------------------------------------------------------------

FAKE_SCHEMA = r"""
import json
import os

DESC = json.loads(open(os.environ["FAKE_BUNDLE_DESC"], encoding="utf-8").read())


class TensorType:
    FLOAT32 = 0
    FLOAT16 = 1
    INT8 = 9
    INT4 = 17


class QuantizationDetails:
    NONE = 0
    BlockwiseQuantization = 2


class _Tab:
    def __init__(self, buffer):
        self.buffer = buffer

    def Offset(self, slot):
        assert slot == 4
        return 1 if "inline" in self.buffer else 0

    def Vector(self, at):
        return self.buffer["inline"][0]

    def VectorLen(self, at):
        return self.buffer["inline"][1]


class _Buffer:
    def __init__(self, buffer):
        self._tab = _Tab(buffer)
        self.buffer = buffer

    def Offset(self):
        return self.buffer.get("external", [0, 0])[0]

    def Size(self):
        return self.buffer.get("external", [0, 0])[1]


class _Details:
    def __init__(self, pos):
        self.Bytes = None
        self.Pos = pos


class _DetailsTab:
    def __init__(self, tensor):
        self.tensor = tensor

    def Offset(self, slot):
        assert slot == 6  # zero_points
        return 0 if self.tensor.get("zero_points", -1) is None else 6


class BlockwiseQuantization:
    # As the quantizer writes them (a Qwen3.5-0.8B bundle's 370 int4 weights, every one):
    # zero_points written as -1, no block shape, quantized dimension 0.
    def Init(self, data, pos):
        self.tensor = pos
        self._tab = _DetailsTab(pos)

    def Scales(self):
        return self.tensor["scales"]

    def BlockSize(self):
        return self.tensor["block"]

    def ZeroPoints(self):
        # A field left out of the flatbuffer reads 0, the default (`None` here).
        zero_points = self.tensor.get("zero_points", -1)
        return 0 if zero_points is None else zero_points

    def BlockShapeIsNone(self):
        return self.tensor.get("block_shape") is None

    def BlockShapeAsNumpy(self):
        return list(self.tensor.get("block_shape") or [])


class _Quantization:
    def __init__(self, tensor):
        self.tensor = tensor

    def DetailsType(self):
        return self.tensor.get("details", QuantizationDetails.BlockwiseQuantization)

    def Details(self):
        return _Details(self.tensor)

    def QuantizedDimension(self):
        return self.tensor.get("quantized_dimension", 0)


class _Tensor:
    def __init__(self, tensor):
        self.tensor = tensor

    def Type(self):
        return self.tensor["type"]

    def Quantization(self):
        return _Quantization(self.tensor) if "scales" in self.tensor else None

    def Name(self):
        name = self.tensor.get("name")
        return None if name is None else name.encode()

    def ShapeLength(self):
        return len(self.tensor.get("shape", []))

    def ShapeAsNumpy(self):
        return list(self.tensor.get("shape", []))

    def Buffer(self):
        return self.tensor["buffer"]


class _Graph:
    def __init__(self, tensors):
        self.tensors = tensors

    def TensorsLength(self):
        return len(self.tensors)

    def Tensors(self, i):
        return _Tensor(self.tensors[i])


class _Model:
    def __init__(self, section):
        self.section = section

    def Buffers(self, i):
        return _Buffer(self.section["buffers"][i])

    def SubgraphsLength(self):
        return 1

    def Subgraphs(self, g):
        return _Graph(self.section["tensors"])


class Model:
    @staticmethod
    def GetRootAs(data, begin):
        return _Model(DESC["sections"][str(begin)])
"""

FAKE_LITERTLM = r"""
import json
import os
from types import SimpleNamespace

DESC = json.loads(open(os.environ["FAKE_BUNDLE_DESC"], encoding="utf-8").read())


class LiteRTLMFile:
    def __init__(self, path):
        self.sections = [SimpleNamespace(beginOffset=b, endOffset=e) for b, e in DESC["spans"]]
"""


class Bundle:
    """A file of bytes and the description the fake schema reads it by."""

    def __init__(self, size: int = 8192):
        self.data = bytearray(size)
        self.spans: list[list[int]] = []
        self.sections: dict[str, dict] = {}

    def section(self, begin: int, end: int, tflite: bool = True) -> dict:
        self.spans.append([begin, end])
        if tflite:
            self.data[begin + 4 : begin + 8] = b"TFL3"
        sec: dict[str, list] = {"buffers": [{}], "tensors": []}
        self.sections[str(begin)] = sec
        return sec

    def weight(
        self,
        sec,
        begin,
        at,
        name,
        scales,
        codes,
        *,
        block=32,
        external=False,
        scales_type=1,
        share=None,
        scale_shape=None,
        **quantization,
    ):
        """Scales and codes written at `at` (absolute); a tensor of each, the int4 one reading
        the scales tensor. `share`: reuse that weight's buffers (two signatures, one buffer)."""
        if share is None:
            s_bytes = np.asarray(scales, np.float16 if scales_type == 1 else np.float32).tobytes()
            c_bytes = np.asarray(codes, np.uint8).tobytes()
            self.data[at : at + len(s_bytes)] = s_bytes
            self.data[at + len(s_bytes) : at + len(s_bytes) + len(c_bytes)] = c_bytes

            def buf(pos, n):
                return {"external": [pos - begin, n]} if external else {"inline": [pos, n]}

            sec["buffers"].append(buf(at, len(s_bytes)))
            sec["buffers"].append(buf(at + len(s_bytes), len(c_bytes)))
            s_buf, c_buf = len(sec["buffers"]) - 2, len(sec["buffers"]) - 1
        else:
            s_buf, c_buf = share
        sec["tensors"].append(
            {
                "name": None if name is None else name + "/scales",
                "type": scales_type,
                "buffer": s_buf,
                "shape": list(np.asarray(scales).shape) if scale_shape is None else scale_shape,
            }
        )
        rows, half = np.asarray(codes).shape
        sec["tensors"].append(
            {
                "name": name,
                "type": 17,
                "buffer": c_buf,
                "shape": [rows, half * 2],
                "scales": len(sec["tensors"]) - 1,
                "block": block,
                **quantization,
            }
        )
        return s_buf, c_buf

    def run(self, tmp_path: Path) -> tuple[dict, bytes]:
        fake = tmp_path / "fake"
        (fake / "ai_edge_litert").mkdir(parents=True)
        (fake / "litert_quantizer" / "utils").mkdir(parents=True)
        (fake / "ai_edge_litert" / "__init__.py").write_text("")
        (fake / "ai_edge_litert" / "schema_py_generated.py").write_text(FAKE_SCHEMA)
        (fake / "litert_quantizer" / "__init__.py").write_text("")
        (fake / "litert_quantizer" / "utils" / "__init__.py").write_text("")
        (fake / "litert_quantizer" / "utils" / "litertlm_utils.py").write_text(FAKE_LITERTLM)
        desc = tmp_path / "desc.json"
        desc.write_text(json.dumps({"spans": self.spans, "sections": self.sections}))
        bundle = tmp_path / "model.litertlm"
        bundle.write_bytes(bytes(self.data))
        work = tmp_path / "work"
        work.mkdir()
        (work / "gptq_core.py").write_bytes(int4_scales.CORE_FILE.read_bytes())
        script = work / int4_scales.SCRIPT_NAME
        script.write_text(int4_scales.SCRIPT, encoding="utf-8")
        spec = work / "spec.json"
        spec.write_text(json.dumps({"bundle": str(bundle)}))
        result = work / "result.json"
        env = dict(os.environ, PYTHONPATH=str(fake), FAKE_BUNDLE_DESC=str(desc))
        proc = subprocess.run(
            [sys.executable, str(script), str(spec), str(result)],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
        )
        assert proc.returncode == 0, proc.stderr
        return json.loads(result.read_text(encoding="utf-8")), bundle.read_bytes()


def silent_codes(rows=2, blocks=2):
    return np.zeros((rows, blocks * 16), np.uint8)


def test_the_script_gives_each_silent_zero_scale_the_weight_s_least_positive_scale(tmp_path):
    b = Bundle()
    sec = b.section(1024, 4096)
    scales = np.array([[0, 0.5], [0.125, 0]], np.float16)
    codes = silent_codes()
    codes[0, 16:] = 0x77  # the second block of row 0 has codes, and a scale
    b.weight(sec, 1024, 1500, "layer0/in_proj_qkv", scales, codes)
    before = bytes(b.data)
    report, after = b.run(tmp_path)

    assert report["written"] is True and report["unmendable"] == [] and report["unread"] == []
    (entry,) = report["tensors"]
    assert entry == {
        "section": 0,
        "tensor": "layer0/in_proj_qkv",
        "shape": [2, 64],
        "rows": 2,
        "blocks": 2,
        "set_to": 0.125,
    }
    got = np.frombuffer(after, np.float16, 4, 1500).reshape(2, 2)
    assert got.tolist() == [[0.125, 0.5], [0.125, 0.125]]
    # Nothing but those two scales changed: every other byte is as it was.
    rest = np.frombuffer(before, np.uint8).copy()
    rest[1500:1508] = np.frombuffer(after, np.uint8)[1500:1508]
    assert bytes(rest) == after
    assert np.frombuffer(before, np.float16, 4, 1500).tolist() == [0, 0.5, 0.125, 0]


def test_a_zero_scale_over_a_code_that_is_not_zero_writes_nothing_anywhere(tmp_path):
    b = Bundle()
    sec = b.section(1024, 4096)
    b.weight(sec, 1024, 1500, "mendable", np.array([[0, 1]], np.float16), silent_codes(1))
    loud = silent_codes(1)
    loud[0, 3] = 0x10
    b.weight(sec, 1024, 2000, "loud", np.array([[0, 1]], np.float16), loud)
    before = bytes(b.data)
    report, after = b.run(tmp_path)

    assert report["written"] is False
    assert [u["tensor"] for u in report["unmendable"]] == ["loud"]
    assert report["unmendable"][0]["blocks"] == 1
    assert after == before
    assert not int4_scales.judge(report).passed


def test_buffers_after_the_flatbuffer_are_found_from_the_section_s_start(tmp_path):
    b = Bundle()
    b.section(0, 512, tflite=False)  # a tokenizer, say: not read
    sec = b.section(1024, 8192)
    b.weight(
        sec, 1024, 6000, "external", np.array([[0, 2]], np.float16), silent_codes(1), external=True
    )
    report, after = b.run(tmp_path)
    assert [t["section"] for t in report["tensors"]] == [1]
    assert np.frombuffer(after, np.float16, 2, 6000).tolist() == [2.0, 2.0]


def test_a_buffer_two_signatures_read_is_counted_once(tmp_path):
    b = Bundle()
    sec = b.section(1024, 4096)
    shared = b.weight(sec, 1024, 1500, "prefill/w", np.array([[0, 1]], np.float16), silent_codes(1))
    b.weight(
        sec, 1024, 0, "decode/w", np.array([[0, 1]], np.float16), silent_codes(1), share=shared
    )
    report, _ = b.run(tmp_path)
    assert [t["tensor"] for t in report["tensors"]] == ["prefill/w"]


def test_float32_scales_are_left_alone_and_an_odd_layout_is_named_unread(tmp_path):
    b = Bundle()
    sec = b.section(1024, 4096)
    b.weight(sec, 1024, 1500, "f32", np.array([[0, 1]], np.float32), silent_codes(1), scales_type=0)
    b.weight(sec, 1024, 2000, "odd", np.array([[0, 1]], np.float16), silent_codes(1), block=24)
    b.weight(sec, 1024, 2500, "w", np.array([[1, 1]], np.float16), silent_codes(1))
    report, after = b.run(tmp_path)
    assert report["tensors"] == [] and report["written"] is False
    assert [(u["tensor"], u["why"]) for u in report["unread"]] == [
        ("odd", "shape [1, 64] in blocks of 24")
    ]
    verdict = int4_scales.judge(report)
    assert verdict.passed and verdict.blocks == 0 and "not read" in verdict.detail


def test_a_bundle_whose_every_block_weight_is_unread_fails(tmp_path):
    """Weights only in a layout the reader does not decode: no scale was checked, so the
    check does not pass on them."""
    b = Bundle()
    sec = b.section(1024, 4096)
    b.weight(sec, 1024, 2000, "odd", np.array([[0, 1]], np.float16), silent_codes(1), block=24)
    report, _ = b.run(tmp_path)
    assert report["read"] == 0 and report["unread"]
    verdict = int4_scales.judge(report)
    assert not verdict.passed and "no block-32 int4 weight was found" in verdict.detail


def test_a_bundle_with_no_zero_scale_is_left_as_it_was(tmp_path):
    b = Bundle()
    sec = b.section(1024, 4096)
    b.weight(sec, 1024, 1500, "w", np.array([[1, 1]], np.float16), silent_codes(1))
    before = bytes(b.data)
    report, after = b.run(tmp_path)
    assert report == {
        "tensors": [],
        "unmendable": [],
        "unread": [],
        "broken": [],
        "read": 1,
        "written": False,
    }
    assert after == before


def test_only_the_zero_blocks_are_given_a_scale_wherever_they_sit(tmp_path):
    """Three blocks a row, zeros off the diagonal: a mask read transposed or by column
    would give the wrong blocks a scale."""
    b = Bundle()
    sec = b.section(1024, 4096)
    scales = np.array([[0.5, 0.25, 0], [0, 1, 2]], np.float16)
    codes = np.full((2, 48), 0x11, np.uint8)
    codes[0, 32:48] = 0  # row 0's third block
    codes[1, 0:16] = 0  # row 1's first block
    b.weight(sec, 1024, 1500, "w", scales, codes)
    before = bytes(b.data)
    report, after = b.run(tmp_path)
    assert report["tensors"][0]["blocks"] == 2
    got = np.frombuffer(after, np.float16, 6, 1500).reshape(2, 3)
    assert got.tolist() == [[0.5, 0.25, 0.25], [0.25, 1, 2]]
    assert after[1512:] == before[1512:] and after[:1500] == before[:1500]


def test_a_mended_bundle_is_left_as_it_is_the_second_time(tmp_path):
    b = Bundle()
    sec = b.section(1024, 4096)
    b.weight(sec, 1024, 1500, "w", np.array([[0, 1]], np.float16), silent_codes(1))
    (tmp_path / "1").mkdir()
    (tmp_path / "2").mkdir()
    _, once = b.run(tmp_path / "1")
    b.data = bytearray(once)
    report, twice = b.run(tmp_path / "2")
    assert report["tensors"] == [] and report["written"] is False and twice == once


@pytest.mark.parametrize(
    ("quantization", "block", "why"),
    [
        ({"zero_points": 3}, 32, "zero points"),
        ({"zero_points": None}, 32, "zero points"),
        ({"block_shape": [1, 32]}, 32, "block shape [1, 32], quantized dimension 0"),
        ({"quantized_dimension": 1}, 32, "block shape None, quantized dimension 1"),
        ({}, 64, "shape [1, 128] in blocks of 64"),
    ],
)
def test_a_weight_not_laid_out_as_the_quantizer_writes_it_is_not_touched(
    tmp_path, quantization, block, why
):
    b = Bundle()
    sec = b.section(1024, 4096)
    b.weight(
        sec,
        1024,
        1500,
        "w",
        np.array([[0, 1]], np.float16),
        silent_codes(1, 4),
        block=block,
        **quantization,
    )
    before = bytes(b.data)
    report, after = b.run(tmp_path)
    assert [(u["tensor"], u["why"]) for u in report["unread"]] == [("w", why)]
    assert report["tensors"] == [] and after == before


def test_scales_of_another_shape_are_not_read(tmp_path):
    b = Bundle()
    sec = b.section(1024, 4096)
    b.weight(sec, 1024, 1500, "w", np.array([[0], [1]], np.float16), silent_codes(1))
    report, _ = b.run(tmp_path)
    assert report["unread"][0]["why"].startswith("scales of shape [2, 1]")


def test_an_empty_inline_vector_reads_the_buffer_after_the_flatbuffer(tmp_path):
    b = Bundle()
    sec = b.section(1024, 8192)
    s_buf, c_buf = b.weight(
        sec, 1024, 6000, "w", np.array([[0, 2]], np.float16), silent_codes(1), external=True
    )
    for i in (s_buf, c_buf):
        sec["buffers"][i]["inline"] = [0, 0]
    report, after = b.run(tmp_path)
    assert report["unread"] == [] and report["tensors"][0]["blocks"] == 1
    assert np.frombuffer(after, np.float16, 2, 6000).tolist() == [2.0, 2.0]


def test_scales_without_a_shape_are_not_read(tmp_path):
    b = Bundle()
    sec = b.section(1024, 4096)
    b.weight(sec, 1024, 1500, "w", np.array([[0, 1]], np.float16), silent_codes(1), scale_shape=[])
    report, after = b.run(tmp_path)
    assert report["unread"][0]["why"].startswith("scales of shape []") and report["read"] == 0


@pytest.mark.parametrize("symmetric_first", [True, False])
def test_scales_two_weights_read_differently_are_not_touched(tmp_path, symmetric_first):
    """One scale buffer, one reading as the quantizer writes it and one with zero points:
    in either order the buffer is left alone."""
    b = Bundle()
    sec = b.section(1024, 4096)
    first, second = ({}, {"zero_points": 5}) if symmetric_first else ({"zero_points": 5}, {})
    shared = b.weight(
        sec, 1024, 1500, "a", np.array([[0, 1]], np.float16), silent_codes(1), **first
    )
    b.weight(
        sec, 1024, 0, "b", np.array([[0, 1]], np.float16), silent_codes(1), share=shared, **second
    )
    before = bytes(b.data)
    report, after = b.run(tmp_path)
    assert [u["why"] for u in report["unread"]] == ["zero points"]
    assert report["tensors"] == [] and report["read"] == 0 and after == before


def test_scales_shared_by_weights_of_other_codes_are_not_touched(tmp_path):
    b = Bundle()
    sec = b.section(1024, 4096)
    s_buf, _ = b.weight(sec, 1024, 1500, "a", np.array([[0, 1]], np.float16), silent_codes(1))
    loud = silent_codes(1)
    loud[0, 0] = 0x01
    _, c_buf = b.weight(sec, 1024, 2000, "b", np.array([[0, 1]], np.float16), loud)
    sec["tensors"][-2]["buffer"] = s_buf  # b's scales tensor reads a's scales
    before = bytes(b.data)
    report, after = b.run(tmp_path)
    assert [u["why"] for u in report["unread"]] == ["scales shared by weights read differently"]
    assert after == before


@pytest.mark.parametrize(
    ("spoil", "why"),
    [
        (lambda sec: sec["buffers"].__setitem__(4, {}), "no data"),
        (lambda sec: sec["buffers"][4].__setitem__("inline", [2004, 15]), "4 scale bytes and 15"),
        (lambda sec: sec["buffers"][4].__setitem__("inline", [4090, 32]), "data past the end"),
    ],
)
def test_a_weight_whose_bytes_cannot_be_read_fails_and_nothing_is_written(tmp_path, spoil, why):
    b = Bundle()
    sec = b.section(1024, 4096)
    b.weight(sec, 1024, 1500, "mendable", np.array([[0, 1]], np.float16), silent_codes(1))
    b.weight(sec, 1024, 2000, "spoiled", np.array([[1, 1]], np.float16), silent_codes(1))
    spoil(sec)  # buffer 4 is spoiled's codes; mendable alone would be given a scale
    before = bytes(b.data)
    report, after = b.run(tmp_path)
    assert [x["tensor"] for x in report["broken"]] == ["spoiled"]
    assert report["broken"][0]["why"].startswith(why)
    assert report["written"] is False and after == before
    verdict = int4_scales.judge(report)
    assert not verdict.passed and "could not be read" in verdict.detail


def test_unmendable_rows_and_blocks_count_the_same_blocks(tmp_path):
    b = Bundle()
    sec = b.section(1024, 4096)
    codes = silent_codes(2)
    codes[1, 0] = 0x01  # row 1's first block has a code
    b.weight(sec, 1024, 1500, "w", np.array([[0, 1], [0, 1]], np.float16), codes)
    report, _ = b.run(tmp_path)
    (entry,) = report["unmendable"]
    assert entry["rows"] == 1 and entry["blocks"] == 1


def test_a_weight_without_a_name_is_named_by_where_it_is(tmp_path):
    b = Bundle()
    sec = b.section(1024, 4096)
    b.weight(sec, 1024, 1500, None, np.array([[0, 1]], np.float16), silent_codes(1))
    report, _ = b.run(tmp_path)
    assert report["tensors"][0]["tensor"] == "section 0 subgraph 0 tensor 1"


# ---------------------------------------------------------------------------
# int4_scales.judge
# ---------------------------------------------------------------------------


def test_the_verdict_names_what_was_given_a_scale():
    verdict = int4_scales.judge(
        {
            "tensors": [{"tensor": "w", "blocks": 448, "set_to": 0.00116}],
            "unmendable": [],
            "unread": [],
            "written": True,
        }
    )
    assert verdict.passed and verdict.blocks == 448
    assert "448 int4 blocks in 1 weights" in verdict.detail and "0.00116 for w" in verdict.detail


def test_scales_found_and_not_written_fail():
    verdict = int4_scales.judge(
        {
            "tensors": [{"tensor": "w", "blocks": 1, "set_to": 1.0}],
            "unmendable": [],
            "unread": [],
            "written": False,
        }
    )
    assert not verdict.passed and "not written" in verdict.detail


def test_nothing_to_give_passes_and_says_so():
    verdict = int4_scales.judge(
        {"tensors": [], "unmendable": [], "unread": [], "read": 370, "written": False}
    )
    assert verdict.passed and verdict.blocks == 0
    assert verdict.detail == "no int4 block of the 370 weights read is stored with a scale of 0"


def test_a_bundle_in_which_no_weight_was_found_fails():
    """`mend` runs on block-32 int4 bundles only, which hold such weights: a report that
    found none checked nothing, and says so rather than passing."""
    verdict = int4_scales.judge(
        {"tensors": [], "unmendable": [], "unread": [], "read": 0, "written": False}
    )
    assert not verdict.passed and verdict.blocks == 0
    assert "no block-32 int4 weight was found" in verdict.detail
