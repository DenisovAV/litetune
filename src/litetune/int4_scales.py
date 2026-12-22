"""Block-32 int4 blocks stored with a scale of 0: given a positive one, where every code is 0.

litert-quantizer floors a block's scale at 1e-9 and stores it as float16
(`gptq_core.MIN_SCALE`, `gptq_core.stored_scale`), so a block whose largest |w| is
below about 2e-7 (7 times half float16's least subnormal) is stored with a scale of
exactly 0. LiteRT-LM 0.20.0's CPU (XNNPACK) refuses to prepare such a weight:
`unsupported scale value (0.000000) in channel 12704 for INT4 tensor 249 in XNNPACK
delegate`, and the engine is not made. Qwen/Qwen3.5-0.8B @ 2fc0636 has 14 rows of
layer 0's `linear_attn.in_proj_qkv` whose every value is 1.2e-37, 448 blocks; its
`dynamic_wi4b32_afp32` bundle did not open on LiteRT-LM 0.20.0 and opened on 0.21.0,
and with those 448 scales set to the tensor's least positive one it opened on 0.20.0
and gave the answer the original gave on 0.21.0 to the one prompt tried (measured
2026-12-22). That is the measurement: other checkpoints, the GPU and other runtimes
were not run on a mended bundle.

A block whose codes are all 0 is 0 at any scale on a symmetric grid, so after export `convert` gives
each such block the least positive scale of its own tensor (float16's least normal
where a tensor has none) in the file itself, two bytes in place, and nothing else
changes: the bundle computes the same weights. Only a weight read as the quantizer
writes it is mended: float16 scales of shape (rows, cols / 32), no zero points, rows of
blocks along the input; any other is listed as not read. A block stored with a scale of 0 and
a code that is not 0 is not given one, and the recipe fails: its bundle would not
open, and a scale chosen for it would make values the quantizer never wrote.

The script reads every TFLite section of the bundle, the decoder's and the encoders',
through the flatbuffer schema in place (`mmap`), as `vla_groot.vanishing_weights`
reads a float file.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from litetune import envs
from litetune.int4_gptq import CORE_FILE

SCRIPT_NAME = "litetune_int4_scales.py"
TIMEOUT_S = 300


@dataclass(frozen=True)
class Mended:
    """What the bundle's zero int4 block scales were, and whether each was given one."""

    passed: bool
    detail: str
    # The blocks given a scale, over every tensor.
    blocks: int = 0
    observed: dict[str, Any] = field(default_factory=dict)


def judge(report: dict[str, Any]) -> Mended:
    """The verdict on `SCRIPT`'s report."""
    tensors = report.get("tensors") or []
    unmendable = report.get("unmendable") or []
    unread = report.get("unread") or []
    read = int(report.get("read") or 0)
    summary = {"tensors": tensors, "unmendable": unmendable, "unread": unread, "read": read}
    if unmendable:
        first = unmendable[0]
        return Mended(
            False,
            f"{sum(int(u.get('blocks') or 0) for u in unmendable)} int4 blocks in "
            f"{len(unmendable)} weights are stored with a scale of 0 and a code that is not 0 "
            f"(first: {first.get('tensor')}), which LiteRT-LM 0.20.0's CPU refuses to prepare and "
            "no scale gives back as the quantizer wrote them",
            0,
            summary,
        )
    if report.get("written") is not True and tensors:
        return Mended(False, "the zero int4 block scales were found and not written", 0, summary)
    blocks = sum(int(t.get("blocks") or 0) for t in tensors)
    unread_said = (
        f"; {len(unread)} int4 weights in blocks were not read (first: "
        f"{unread[0].get('tensor')}: {unread[0].get('why')})"
        if unread
        else ""
    )
    if not blocks:
        return Mended(
            True,
            f"no int4 block of the {read} weights read is stored with a scale of 0" + unread_said,
            0,
            summary,
        )
    first = tensors[0]
    return Mended(
        True,
        f"{blocks} int4 blocks in {len(tensors)} weights were stored with a scale of 0 and "
        f"every code 0, which LiteRT-LM 0.20.0's CPU refuses to prepare; each was given its "
        f"weight's least positive scale, or float16's least normal where it has none "
        f"({first.get('set_to')} for {first.get('tensor')}), so it is still 0" + unread_said,
        blocks,
        summary,
    )


def mend(env: envs.StageEnv, artifact: Path, *, timeout: int = TIMEOUT_S, environ=None) -> Mended:
    """Run `SCRIPT` on `artifact` in the export environment, beside it."""
    work: Path | None = None
    try:
        try:
            work = Path(tempfile.mkdtemp(prefix=f".{artifact.stem}-scales-", dir=artifact.parent))
            shutil.copyfile(CORE_FILE, work / CORE_FILE.name)
            script = work / SCRIPT_NAME
            script.write_text(SCRIPT, encoding="utf-8")
            spec = work / "spec.json"
            result = work / "result.json"
            spec.write_text(
                json.dumps({"bundle": str(Path(artifact).absolute())}), encoding="utf-8"
            )
        except OSError as exc:
            return Mended(False, f"the int4 block scales could not be checked: {exc}")
        try:
            proc = env.run(
                ["python", str(script), str(spec), str(result)], timeout=timeout, env=environ
            )
        except subprocess.TimeoutExpired:
            return Mended(False, f"the int4 block scales could not be checked within {timeout} s")
        except OSError as exc:
            return Mended(False, f"the int4 block scales could not be checked: {exc}")
        if proc.returncode != 0 or not result.is_file():
            tail = (proc.stderr or "").strip().splitlines()
            return Mended(
                False,
                f"the int4 block scales could not be read (exit {proc.returncode}): "
                f"{tail[-1] if tail else 'no stderr'}",
            )
        try:
            report = json.loads(result.read_text(encoding="utf-8"))
            if not isinstance(report, dict):
                raise ValueError("not a JSON object")
        except (OSError, ValueError) as exc:
            return Mended(False, f"the int4 block scales' report could not be read: {exc}")
        return judge(report)
    finally:
        if work is not None:
            shutil.rmtree(work, ignore_errors=True)


SCRIPT = r'''
"""argv: spec.json result.json. Give every int4 block stored with a scale of 0 and every code 0
its weight's least positive scale, in the bundle, in place; see litetune/int4_scales.py."""
import json
import mmap
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import gptq_core as core  # noqa: E402

# The block the `*_wi4b32_*` recipes write; another is not decoded here.
BLOCK = 32


def located(model, begin, index):
    """Where buffer `index`'s bytes are in the file, and how many: inside the flatbuffer, or
    after it at an offset from the section's start."""
    buffer = model.Buffers(index)
    at = buffer._tab.Offset(4)  # field 0, `data`
    if at and buffer._tab.VectorLen(at) > 0:
        return buffer._tab.Vector(at), buffer._tab.VectorLen(at)
    if buffer.Offset() > 1:
        return begin + buffer.Offset(), buffer.Size()
    return None, 0


def main(spec_path, result_path):
    from ai_edge_litert import schema_py_generated as schema
    from litert_quantizer.utils import litertlm_utils

    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    path = spec["bundle"]
    sections = [
        (i, int(s.beginOffset), int(s.endOffset))
        for i, s in enumerate(litertlm_utils.LiteRTLMFile(path).sections)
    ]
    tensors, unmendable, unread, edits = [], [], [], []
    read = 0
    with open(path, "r+b") as handle, mmap.mmap(handle.fileno(), 0) as data:
        for section, begin, end in sections:
            if bytes(data[begin + 4:begin + 8]) != b"TFL3":
                continue
            model = schema.Model.GetRootAs(data, begin)
            seen = set()
            for g in range(model.SubgraphsLength()):
                graph = model.Subgraphs(g)
                for t in range(graph.TensorsLength()):
                    tensor = graph.Tensors(t)
                    q = tensor.Quantization()
                    if (
                        tensor.Type() != schema.TensorType.INT4
                        or q is None
                        or q.DetailsType() != schema.QuantizationDetails.BlockwiseQuantization
                    ):
                        continue
                    details = schema.BlockwiseQuantization()
                    details.Init(q.Details().Bytes, q.Details().Pos)
                    scales_tensor = graph.Tensors(details.Scales())
                    key = (tensor.Buffer(), scales_tensor.Buffer())
                    if key in seen:
                        continue
                    seen.add(key)
                    raw_name = tensor.Name()
                    name = (raw_name.decode("utf-8", "replace") if raw_name
                            else f"section {section} subgraph {g} tensor {t}")
                    if scales_tensor.Type() == schema.TensorType.FLOAT32:
                        continue  # the floor, 1e-9, is a float32 above 0
                    shape = [int(x) for x in tensor.ShapeAsNumpy()] if tensor.ShapeLength() else []
                    block = int(details.BlockSize())
                    s_at, s_len = located(model, begin, scales_tensor.Buffer())
                    w_at, w_len = located(model, begin, tensor.Buffer())
                    why = None
                    # Present only where the field is written and names a tensor: the
                    # quantizer writes -1 for none (`int4_gptq.block_read`).
                    zero_points = details._tab.Offset(6) != 0 and details.ZeroPoints() >= 0
                    scale_shape = ([int(x) for x in scales_tensor.ShapeAsNumpy()]
                                   if scales_tensor.ShapeLength() else [])
                    if scales_tensor.Type() != schema.TensorType.FLOAT16:
                        why = f"scales of TensorType {scales_tensor.Type()}"
                    elif zero_points:
                        # A zero point moves a block of zero codes off 0: no scale is safe.
                        why = "zero points"
                    elif not details.BlockShapeIsNone() or q.QuantizedDimension() != 0:
                        # Rows of blocks along the input, as the quantizer writes them and
                        # `int4_gptq` reads them; any other layout is not decoded here.
                        shaped = (None if details.BlockShapeIsNone()
                                  else list(details.BlockShapeAsNumpy()))
                        why = (f"block shape {shaped}, "
                               f"quantized dimension {q.QuantizedDimension()}")
                    elif len(shape) != 2 or block != BLOCK or shape[1] % block:
                        why = f"shape {shape} in blocks of {block}"
                    elif scale_shape and scale_shape != [shape[0], shape[1] // block]:
                        why = (f"scales of shape {scale_shape} for shape {shape} "
                               f"in blocks of {block}")
                    elif s_at is None or w_at is None:
                        why = "no data"
                    elif (s_len, w_len) != (shape[0] * (shape[1] // block) * 2,
                                           shape[0] * shape[1] // 2):
                        why = f"{s_len} scale bytes and {w_len} code bytes for shape {shape}"
                    elif max(s_at + s_len, w_at + w_len) > end:
                        why = "data past the end of its section"
                    if why is not None:
                        unread.append({"section": section, "tensor": name, "why": why})
                        continue
                    scales = np.ndarray((shape[0], shape[1] // block), np.float16, data, s_at)
                    codes = np.ndarray((shape[0], shape[1] // 2), np.uint8, data, w_at)
                    read += 1
                    zero, mendable, fill = core.zero_scale_blocks(scales, codes, block)
                    codes = None
                    if not zero.any():
                        scales = None
                        continue
                    entry = {"section": section, "tensor": name, "shape": shape,
                             "rows": int(zero.any(axis=1).sum())}
                    if (zero & ~mendable).any():
                        unmendable.append(entry | {"blocks": int((zero & ~mendable).sum())})
                        scales = None
                        continue
                    tensors.append(entry | {"blocks": int(mendable.sum()), "set_to": float(fill)})
                    edits.append((scales, mendable, fill))
                    scales = codes = None  # no view of the map outlives it
        written = False
        if edits and not unmendable:
            for scales, mendable, fill in edits:
                scales[mendable] = fill
            data.flush()
            written = True
        edits.clear()
    Path(result_path).write_text(
        json.dumps({"tensors": tensors, "unmendable": unmendable, "unread": unread,
                    "read": read, "written": written}),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
'''
