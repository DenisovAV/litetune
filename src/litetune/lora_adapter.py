"""Write a PEFT adapter as the LoRA file LiteRT-LM attaches per session.

The layout is `lora`'s; this module only writes it. `ADAPTER_SCRIPT` runs in a
stage environment with numpy and flatbuffers (`envs.EXPORT` has both) -- the
parent has neither -- and is written without litert-torch or TensorFlow:
litert-torch's own serializer imports `tensorflow.lite.python.schema_py_generated`
and sizes k and v slots for one KV group, and its colab writer does not pad the
file's end. The script writes the flatbuffer with the TFLite schema's field
indices directly, then reads its own file back, tensor by tensor, and compares
every byte with what it meant to write before it reports success.

In the script, for each layer and projection, from PEFT's `lora_A` `(r, in)`
and `lora_B` `(out, r)`, in float32:

    a_prime = scale * A.T, zero-padded to (in, R)
    b_prime = B.T,         zero-padded to (R, out)

so `x @ a_prime @ b_prime == scale * B(A(x))` exactly, whatever r <= R.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from litetune import envs, lora
from litetune.events import EventStream

logger = logging.getLogger(__name__)

ADAPTER_TIMEOUT_S = 900
STDERR_TAIL_CHARS = 2000

ADAPTER_SCRIPT = r'''
"""Write a LiteRT-LM LoRA file from a PEFT adapter. Spec: argv[1]; result JSON: argv[2]."""
import hashlib
import json
import os
import struct
import sys

import flatbuffers
import numpy as np

ALIGN = 65536
# TFLite schema field indices.
MODEL_VERSION, MODEL_SUBGRAPHS, MODEL_DESCRIPTION, MODEL_BUFFERS, MODEL_METADATA = 0, 2, 3, 4, 6
SUBGRAPH_TENSORS, SUBGRAPH_NAME = 0, 4
TENSOR_SHAPE, TENSOR_TYPE, TENSOR_BUFFER, TENSOR_NAME = 0, 1, 2, 3
BUFFER_DATA, BUFFER_OFFSET, BUFFER_SIZE = 0, 1, 2
METADATA_NAME, METADATA_BUFFER = 0, 1
DTYPES = {"F32": np.float32, "F16": np.float16, "BF16": "bf16"}


def align_up(n):
    return -(-n // ALIGN) * ALIGN


def read_safetensors(path):
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(n))
        base = 8 + n
        out = {}
        for key, info in header.items():
            if key == "__metadata__":
                continue
            start, end = info["data_offsets"]
            fh.seek(base + start)
            raw = fh.read(end - start)
            kind = DTYPES.get(info["dtype"])
            if kind is None:
                raise SystemExit(f"{key}: dtype {info['dtype']} is not one LoRA is saved in")
            if kind == "bf16":
                arr = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
            else:
                arr = np.frombuffer(raw, dtype=np.dtype(kind).newbyteorder("<")).astype(np.float32)
            out[key] = arr.reshape(info["shape"])
    return out


def build(entries, rank, meta_bytes, data_offset):
    """The flatbuffer, with every tensor's bytes placed from data_offset on."""
    b = flatbuffers.Builder(1 << 16)

    def strings(values):
        return [b.CreateString(v) for v in values]

    def table_vector(offsets):
        b.StartVector(4, len(offsets), 4)
        for off in reversed(offsets):
            b.PrependUOffsetTRelative(off)
        return b.EndVector()

    # Buffers: 0 empty, 1..n the tensors, n+1 the litetune metadata (inline).
    meta_data = b.CreateByteVector(meta_bytes)
    buffers = []
    b.StartObject(3)
    buffers.append(b.EndObject())
    offset = data_offset
    placed = []
    for name, arr in entries:
        b.StartObject(3)
        b.PrependUint64Slot(BUFFER_OFFSET, offset, 0)
        b.PrependUint64Slot(BUFFER_SIZE, arr.nbytes, 0)
        buffers.append(b.EndObject())
        placed.append((name, offset, arr))
        offset += arr.nbytes
    b.StartObject(3)
    b.PrependUOffsetTRelativeSlot(BUFFER_DATA, meta_data, 0)
    buffers.append(b.EndObject())
    meta_index = len(buffers) - 1
    buffers_vec = table_vector(buffers)

    names = strings([name for name, _ in entries])
    tensors = []
    for i, (name, arr) in enumerate(entries):
        b.StartVector(4, arr.ndim, 4)
        for d in reversed(arr.shape):
            b.PrependInt32(int(d))
        shape = b.EndVector()
        b.StartObject(4)
        b.PrependUOffsetTRelativeSlot(TENSOR_SHAPE, shape, 0)
        b.PrependInt8Slot(TENSOR_TYPE, 0, -1)  # FLOAT32, written even though it is the default
        b.PrependUint32Slot(TENSOR_BUFFER, i + 1, 0)
        b.PrependUOffsetTRelativeSlot(TENSOR_NAME, names[i], 0)
        tensors.append(b.EndObject())
    tensors_vec = table_vector(tensors)
    subgraph_name = b.CreateString("lora_params")
    b.StartObject(5)
    b.PrependUOffsetTRelativeSlot(SUBGRAPH_TENSORS, tensors_vec, 0)
    b.PrependUOffsetTRelativeSlot(SUBGRAPH_NAME, subgraph_name, 0)
    subgraph = b.EndObject()
    subgraphs_vec = table_vector([subgraph])

    rank_name, meta_name = b.CreateString("lora_rank"), b.CreateString("litetune.adapter")
    metadata = []
    # `lora_rank` keeps the rank in `buffer`, as FlatBufferLoraData::GetLoRARank reads it.
    for name_off, value in ((rank_name, rank), (meta_name, meta_index)):
        b.StartObject(2)
        b.PrependUOffsetTRelativeSlot(METADATA_NAME, name_off, 0)
        b.PrependUint32Slot(METADATA_BUFFER, value, 0xFFFFFFFF)
        metadata.append(b.EndObject())
    metadata_vec = table_vector(metadata)
    description = b.CreateString("lora_params")
    b.StartObject(8)
    b.PrependUint32Slot(MODEL_VERSION, 3, 0)
    b.PrependUOffsetTRelativeSlot(MODEL_SUBGRAPHS, subgraphs_vec, 0)
    b.PrependUOffsetTRelativeSlot(MODEL_DESCRIPTION, description, 0)
    b.PrependUOffsetTRelativeSlot(MODEL_BUFFERS, buffers_vec, 0)
    b.PrependUOffsetTRelativeSlot(MODEL_METADATA, metadata_vec, 0)
    model = b.EndObject()
    b.Finish(model, file_identifier=b"TFL3")
    return bytes(b.Output()), placed


def from_lora(spec):
    """The tensors of an adapter file already written, byte for byte, in its own order."""
    entries = []
    with open(spec["from_lora"], "rb") as fh:
        for t in spec["tensors"]:
            fh.seek(t["offset"])
            raw = fh.read(t["size"])
            entries.append((t["name"], np.frombuffer(raw, dtype="<f4").reshape(t["shape"])))
    return entries


def main(spec_path, result_path):
    spec = json.load(open(spec_path, encoding="utf-8"))
    rank = spec["rank_slots"]
    if spec.get("from_lora"):
        # `bundle`: the same tensors under new metadata.
        entries = from_lora(spec)
    else:
        entries = from_peft(spec, rank)
    write(spec, entries, rank, result_path)


def from_peft(spec, rank):
    scale = spec["scale"]
    weights = read_safetensors(spec["safetensors"])
    entries = []
    for slot in spec["slots"]:
        name, key, half, shape = slot["name"], slot["key"], slot["half"], tuple(slot["shape"])
        if key is None:
            # A slot the adapter did not train (an attention-only adapter on a
            # base with MLP slots): zeros, written rather than left to the
            # runtime's zero-fill, so every slot of the file is accounted for.
            entries.append((name, np.zeros(shape, dtype="<f4")))
            continue
        w = weights[key]
        if half == "a":  # lora_A (r, in) -> (in, R)
            r, fan_in = w.shape
            out = np.zeros((fan_in, rank), dtype=np.float32)
            out[:, :r] = (w.T * np.float32(scale)).astype(np.float32)
        else:  # lora_B (out, r) -> (R, out)
            fan_out, r = w.shape
            out = np.zeros((rank, fan_out), dtype=np.float32)
            out[:r, :] = w.T.astype(np.float32)
        if out.shape != shape:
            raise SystemExit(f"{name}: built {list(out.shape)}, the base's slot is {list(shape)}")
        entries.append((name, np.ascontiguousarray(out, dtype="<f4")))

    return entries


def write(spec, entries, rank, result_path):
    meta = spec["metadata"].encode("utf-8")
    data_offset = ALIGN
    header, placed = build(entries, rank, meta, data_offset)
    if len(header) > data_offset:
        data_offset = align_up(len(header))
        header, placed = build(entries, rank, meta, data_offset)
    end = placed[-1][1] + placed[-1][2].nbytes if placed else data_offset
    total = align_up(end)

    tmp = spec["output"] + ".partial"
    with open(tmp, "wb") as fh:
        fh.write(header)
        fh.write(b"\0" * (data_offset - len(header)))
        for _, _, arr in placed:
            fh.write(arr.tobytes())
        fh.write(b"\0" * (total - end))

    # Read back what was written, by the offsets the flatbuffer itself holds.
    tensors_digest = hashlib.sha256()
    with open(tmp, "rb") as fh:
        for name, offset, arr in placed:
            fh.seek(offset)
            if fh.read(arr.nbytes) != arr.tobytes():
                raise SystemExit(f"{name}: the bytes read back at {offset} are not those written")
            tensors_digest.update(name.encode() + b"\0" + json.dumps(list(arr.shape)).encode())
            tensors_digest.update(arr.tobytes())
    os.replace(tmp, spec["output"])
    file_digest = hashlib.sha256(open(spec["output"], "rb").read()).hexdigest()
    json.dump(
        {
            "written": True,
            "tensors": len(placed),
            "header_bytes": len(header),
            "data_offset": data_offset,
            "bytes": total,
            "sha256": file_digest,
            "tensors_sha256": tensors_digest.hexdigest(),
        },
        open(result_path, "w", encoding="utf-8"),
    )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
'''


@dataclass(frozen=True)
class AdapterWrite:
    """What writing an adapter file did. `reason` is set exactly when nothing was written.

    `unchecked` says the script ran but its report could not be read, so nothing is known
    about the file: a harness failure ("could not check"), not a failed check.
    """

    path: Path
    written: bool
    reason: str | None
    report: dict[str, Any]
    unchecked: bool = False


# The fields `lora_export` reads from the script's report, with their types.
REPORT_FIELDS: dict[str, type] = {"sha256": str, "tensors_sha256": str, "bytes": int}


def report_problem(report: object) -> str | None:
    """Why the script's report cannot be used, or None. Checked before anything is published."""
    if not isinstance(report, dict):
        return f"it is a JSON {type(report).__name__}, not an object"
    for field, kind in REPORT_FIELDS.items():
        value = report.get(field)
        if value is None:
            return f"it has no {field!r}"
        # bool is an int to isinstance, and a byte count of True is not one.
        if isinstance(value, bool) or not isinstance(value, kind):
            return f"its {field!r} is a {type(value).__name__}, not a {kind.__name__}"
    for field in ("sha256", "tensors_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", report[field]):
            return f"its {field!r} is not a SHA-256 hex digest"
    if report["bytes"] < 0:
        return "its 'bytes' is negative"
    return None


def adapter_spec(
    *,
    safetensors: Path,
    keys: dict[tuple[str, str, int], str],
    base: dict[str, Any],
    adapter: lora.PeftAdapter,
    metadata: dict[str, Any],
    output: Path,
) -> dict[str, Any]:
    """The script's spec: every slot of the base, the key filling it, and the bytes around them."""
    geometry = lora.AttentionGeometry.from_dict(base["geometry"])
    rank = int(base["rank"])
    slots = []
    for name, shape in lora.slot_shapes(geometry, rank, lora.has_mlp_slots(base)).items():
        projection, half, layer = lora.slot_target(name)
        if projection not in adapter.targets:
            key = None
        else:
            key = keys[(projection, half, layer)]
        slots.append(
            {
                "name": name,
                "key": key,
                "half": half,
                "shape": list(shape),
            }
        )
    text = json.dumps(metadata, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if len(text.encode("utf-8")) > lora.ADAPTER_METADATA_MAX:
        raise lora.LoraError(
            f"the adapter's metadata is {len(text.encode('utf-8'))} bytes, over "
            f"{lora.ADAPTER_METADATA_MAX}"
        )
    return {
        "safetensors": str(safetensors),
        "rank_slots": rank,
        "scale": adapter.scale,
        "slots": slots,
        "metadata": text,
        "output": str(output),
    }


def _file_problem(report: dict[str, Any], output: Path) -> str | None:
    """Why the report does not describe the file the script wrote, or None: its size, sha256
    and tensors' digest are each read from the file itself, since the first two name it
    (`lora_export`'s `<sha8>`) and the last is recorded as what it holds."""
    try:
        size = output.stat().st_size
        digest = hashlib.sha256(output.read_bytes()).hexdigest()
        tensors = lora.tensors_sha256(output, lora.read_adapter(output))
    except OSError as exc:
        return f"the file it describes could not be read ({type(exc).__name__})"
    except lora.LoraError as exc:
        return f"the file it describes is not an adapter litetune can read ({exc})"
    if report["bytes"] != size:
        return f"it says {report['bytes']} bytes, and the file holds {size}"
    if report["sha256"] != digest:
        return "its 'sha256' is not the file's"
    if report["tensors_sha256"] != tensors:
        return "its 'tensors_sha256' is not the file's tensors'"
    return None


def write_adapter(
    spec: dict[str, Any],
    env: envs.StageEnv = envs.EXPORT,
    auto_provision: bool = True,
    events: EventStream | None = None,
    timeout: int = ADAPTER_TIMEOUT_S,
) -> AdapterWrite:
    """Run `ADAPTER_SCRIPT` in `env`. The host read-back is `lora_export.convert_adapter`'s."""
    output = Path(spec["output"])
    if auto_provision:
        try:
            env.provision(events=events)
        except Exception as exc:  # noqa: BLE001 - reported as the reason
            logger.debug("could not provision environment %r", env.name, exc_info=exc)
            return AdapterWrite(
                output,
                False,
                f"the {env.name} environment could not be provisioned: {envs.one_line(exc)}",
                {},
            )
    with tempfile.TemporaryDirectory(prefix=".lora-adapter-", dir=output.parent) as tmp:
        work = Path(tmp)
        script = work / "adapter.py"
        script.write_text(ADAPTER_SCRIPT, encoding="utf-8")
        spec_path, result = work / "spec.json", work / "result.json"
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        try:
            proc = env.run(["python", str(script), str(spec_path), str(result)], timeout=timeout)
        except subprocess.TimeoutExpired:
            return AdapterWrite(output, False, f"no result after {timeout} s (timeout)", {})
        except OSError as exc:
            return AdapterWrite(
                output, False, f"the adapter script could not be started: {exc}", {}
            )
        if proc.returncode != 0 or not result.is_file():
            tail = envs.masked_tail(proc.stderr, STDERR_TAIL_CHARS)
            last = tail.splitlines()[-1] if tail else "no stderr"
            return AdapterWrite(
                output, False, f"the adapter script exited {proc.returncode}: {last}", {}
            )
        try:
            report = json.loads(result.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            logger.debug("adapter report unreadable", exc_info=True)
            return AdapterWrite(
                output,
                False,
                f"the adapter script's report {result.name} could not be read "
                f"({type(exc).__name__})",
                {},
                unchecked=True,
            )
        problem = report_problem(report) or _file_problem(report, output)
        if problem is not None:
            return AdapterWrite(
                output,
                False,
                f"the adapter script's report {result.name} cannot be used: {problem}",
                {},
                unchecked=True,
            )
    return AdapterWrite(output, True, None, report)
