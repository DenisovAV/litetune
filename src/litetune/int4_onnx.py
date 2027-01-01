"""`convert onnx --recipe int4-tuned`: the tuned int4 written into the builder's int4 graph.

The builder (`onnx_convert`) builds `int4-tuned` exactly as it builds `int4` -- k_quant, blocks
of 32 with a zero point each, the output projection and the token table at 8 bits -- and this
step then writes over the decoder layers' 4-bit MatMulNBits nodes, and over the norms and
biases, the values `int4_tune` tuned (`TUNED_ONNX_NAME`): GPTQ's codes and zero points
(`int4_gptq.ONNX_GRID`), the tuned scales. Everything else in the folder is the builder's, so
the two folders differ in the decoder layers' 4-bit weights, norms and biases: `int4`'s are the
builder's k_quant rounding, `int4-tuned`'s GPTQ's integers at tuned scales.

Which node holds which weight is read from the values, not assumed from names the builder may
change: a node's 4-bit weight is compared with each layer weight of the same decoder layer, and
with each run of two or three of them side by side (the builder packs q, k and v into one node,
and gate and up), and is the one it is nearest to by a margin. A norm or bias in the graph is
found by the float model's own value, the same up to a constant (the builder writes Gemma's
norms as 1 + w; a bias as it is). Each tuned tensor is written once; one not found, or found
twice, and a decoder layer's 4-bit node with no tuned weight, stop the step. The file written is
then loaded again, and every node and initializer written must hold the tuned values exactly.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from litetune import envs, int4_gptq

logger = logging.getLogger(__name__)

WRITE_CHECK: Final = "int4-tuned: tuned weights written into {variant}"
SCRIPT_NAME: Final = "litetune_int4_onnx.py"
REPORT_NAME: Final = "write.json"
# A node's weight is taken for a run of layer weights when it is nearer to it than to any
# other by this factor (relative Frobenius distance). Two int4 roundings of one weight differ by
# about a tenth of it; two different weights, by more than their own size.
MARGIN: Final = 2.0
# The largest distance, relative to the weight, at which a node is taken for a layer at all.
NEAREST: Final = 0.5


@dataclass
class Written:
    """What the step did to one folder: `passed` only when every tuned tensor was written once
    and read back exactly. `ran`: whether the step gave an answer at all; False where it could
    not be started, ran out of time or ended without a report, and so said nothing either way
    about the folder."""

    passed: bool
    detail: str
    report: dict[str, Any] = field(default_factory=dict)
    ran: bool = True


def writer_script() -> str:
    """The script, with the margins it decides by."""
    return f"NEAREST = {NEAREST!r}\nMARGIN = {MARGIN!r}\n" + HEAD_DIGEST_SOURCE + WRITER_SOURCE


HEAD8_SCRIPT_NAME: Final = "litetune_int4_onnx_head8.py"
HEAD8_VALUES: Final = "head8.npy"
# The one place the head's digest is computed, in the build environment that quantizes it
# (`HEAD8_SOURCE`) and in the writer that finds it in a built folder: its codes, its scales as
# float32 and its zero points (or none), each with its shape. Two heads that dequantize alike
# but are stored otherwise -- other scales, other zero points -- do not share it.
HEAD_DIGEST_SOURCE: Final = r"""
def head_digest(np, codes, scale, zero):
    import hashlib
    parts = {"codes": [codes, "uint8"], "scale": [scale, "float32"]}
    if zero is not None:
        parts["zero"] = [zero, "uint8"]
    h = hashlib.sha256()
    for name in sorted(parts):
        value, dtype = parts[name]
        # One row per output column, whatever shape the writer of the graph gave it.
        rows = np.asarray(codes).shape[0]
        value = np.ascontiguousarray(np.asarray(value).astype(dtype).reshape(rows, -1))
        h.update(("%s %s %s;" % (name, dtype, list(value.shape))).encode())
        h.update(value.tobytes())
    return h.hexdigest()
"""


# A token table the exporter stores apart from the output projection as 8-bit
# GatherBlockQuantized, symmetric, in blocks of 32 (`onnx_mobius.gather_8bit`): the student
# reads it rounded so (`int4_tune`'s `blocks_8bit_rows`).
TABLE_8BIT_BLOCKS: Final = "8 bits in blocks of 32, symmetric"


def head8(
    env: envs.StageEnv,
    model: str,
    work: Path,
    *,
    symmetric: bool,
    table_reads_head: bool,
    auto_model: str | None,
    timeout: int | None,
    table: str | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """The exporter's 8-bit output projection, computed where the exporter computes it: in
    `env`, the ONNX build environment, by onnxruntime's MatMulNBitsQuantizer called as that
    exporter calls it (k_quant at 8 bits in blocks of 32 with zero points: the builder's
    `onnx_convert`'s `k_quant_last`, mobius' `onnx_mobius.quantize_decoder`), on the
    checkpoint's float projection (`get_output_embeddings`). Returns what `int4_tune.run_tune`
    hands the student -- the dequantised values (`values`, a .npy), the digest of what is stored
    (`head_digest`), whether the token table reads the same 8 bits, and `table`, how the folder
    stores a table it does not (`TABLE_8BIT_BLOCKS`), where one was given -- or None and why."""
    result = work / "head8.json"
    try:
        work.mkdir(parents=True, exist_ok=True)
        script = work / HEAD8_SCRIPT_NAME
        script.write_text(HEAD_DIGEST_SOURCE + HEAD8_SOURCE, encoding="utf-8")
        spec = work / "head8_spec.json"
        spec.write_text(
            json.dumps(
                {
                    "model": model,
                    "auto_model": auto_model,
                    "symmetric": symmetric,
                    "values": str(work / HEAD8_VALUES),
                }
            ),
            encoding="utf-8",
        )
        result.unlink(missing_ok=True)
    except OSError as exc:
        return None, f"the 8-bit output projection could not be set up: {exc}"
    try:
        proc = env.run(["python", str(script), str(spec), str(result)], timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, f"the 8-bit output projection was not computed within {timeout} s"
    except OSError as exc:
        return None, f"the 8-bit output projection could not be computed: {exc}"
    try:
        said = json.loads(result.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        tail = int4_gptq._last_line(proc.stderr or "")
        return None, f"the 8-bit output projection step exited {proc.returncode}: {tail}"
    if not isinstance(said, dict) or not isinstance(said.get("digest"), str):
        return None, "the 8-bit output projection step gave no digest"
    # What the quantizer stored, not what it was asked: `symmetric` is passed as each exporter
    # passes it, and k_quant does not read it (its config takes no `is_symmetric`, and its path
    # hands `rtn_quantize` the ratios and the algorithm alone: onnxruntime 1.32.0
    # quantization/matmul_nbits_quantizer.py:107-138, 1614-1628), so both exporters'
    # projections hold zero points.
    stored = "8 bits in blocks of 32 " + (
        "with zero points (k_quant)" if said.get("zero_points") else "without zero points"
    )
    return {
        "values": str(work / HEAD8_VALUES),
        "digest": said["digest"],
        "shape": said.get("shape"),
        "stored": stored,
        "table_reads_head": table_reads_head,
        # Only where given: a build whose table reads the projection keys its rerun as before.
        **({"table": table} if table is not None else {}),
    }, stored


HEAD8_SOURCE: Final = r"""
import json
import sys

import numpy as np


def main(spec_path, result_path):
    import transformers
    from onnx import TensorProto, helper, numpy_helper
    from onnxruntime.quantization.matmul_nbits_quantizer import (
        KQuantWeightOnlyQuantConfig, MatMulNBitsQuantizer)

    spec = json.loads(open(spec_path, encoding="utf-8").read())
    loader = getattr(transformers, spec.get("auto_model") or "AutoModelForCausalLM")
    model = loader.from_pretrained(spec["model"], dtype="float32")
    w = model.get_output_embeddings().weight.detach().float().cpu().numpy()
    model = None
    rows, cols = w.shape
    name = "/lm_head/MatMul"
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "head.weight"], ["y"], name=name)], "head",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, cols])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, rows])],
        [numpy_helper.from_array(np.ascontiguousarray(w.T), "head.weight")])
    quant = MatMulNBitsQuantizer(
        model=helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)]),
        bits=4, block_size=32, is_symmetric=bool(spec["symmetric"]), accuracy_level=4,
        algo_config=KQuantWeightOnlyQuantConfig(customized_weight_config={name: {"bits": 8}}))
    quant.process()
    nodes = [n for n in quant.model.model.graph.node if n.op_type == "MatMulNBits"]
    if len(nodes) != 1:
        raise SystemExit("the quantizer wrote %d MatMulNBits, not one" % len(nodes))
    bits = {a.name: helper.get_attribute_value(a) for a in nodes[0].attribute}.get("bits")
    if bits != 8:
        raise SystemExit("the quantizer wrote the output projection at %s bits, not 8" % bits)
    got = {i.name: numpy_helper.to_array(i) for i in quant.model.model.graph.initializer}
    codes, scale = got[nodes[0].input[1]], got[nodes[0].input[2]]
    zero = got[nodes[0].input[3]] if len(nodes[0].input) > 3 and nodes[0].input[3] else None
    # MatMulNBits without zero points reads 2**(bits - 1) as each block's.
    zp = (np.full(scale.shape, 128.0, np.float32) if zero is None
          else zero.astype(np.float32)).reshape(rows, -1)
    values = (codes.astype(np.float32).reshape(rows, zp.shape[1], -1) - zp[..., None])
    values = (values * scale.astype(np.float32).reshape(rows, -1)[..., None]).reshape(rows, -1)
    np.save(spec["values"], np.ascontiguousarray(values[:, :cols]))
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump({"digest": head_digest(np, codes, scale, zero), "shape": [rows, cols],
                   "zero_points": zero is not None}, f)


if __name__ == "__main__":
    main(*sys.argv[1:3])
"""


def write_tuned(
    env: envs.StageEnv,
    folder: Path,
    tuned: Path,
    work: Path,
    timeout: int | None,
    head_digest: str | None = None,
    table_reads_head: bool = False,
) -> Written:
    """Write the tuned values in `tuned` into `folder`'s model.onnx (and its data file).

    `head_digest`: the 8-bit output projection the tuning read (`head8`): the folder's one 8-bit
    MatMulNBits must store the same codes, scales and zero points, or nothing is written; with
    `table_reads_head`, its token table must read those same tensors too."""
    result = work / REPORT_NAME
    try:
        work.mkdir(parents=True, exist_ok=True)
        script = work / SCRIPT_NAME
        script.write_text(writer_script(), encoding="utf-8")
        result.unlink(missing_ok=True)
    except OSError as exc:
        return Written(False, f"the step could not be set up: {exc}", ran=False)
    argv = ["python", str(script), str(folder), str(tuned), str(work / "out"), str(result)]
    if head_digest:
        argv += [head_digest, "tied" if table_reads_head else ""]
    try:
        proc = env.run(argv, timeout=timeout)
    except subprocess.TimeoutExpired:
        return Written(False, f"no result within {timeout} s", ran=False)
    except OSError as exc:
        return Written(False, f"the step could not be started: {exc}", ran=False)
    try:
        said = json.loads(result.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        tail = int4_gptq._last_line(proc.stderr or "")
        return Written(
            False, f"the step exited {proc.returncode} without a report: {tail}", ran=False
        )
    if not isinstance(said, dict):
        return Written(False, "the step's report is not a JSON object", ran=False)
    if said.get("passed") is not True:
        return Written(False, str(said.get("reason") or "the step gave no reason"), said)
    shutil.rmtree(work / "out", ignore_errors=True)
    return Written(
        True,
        f"{said['nodes_written']} of the graph's {said['nodes_4bit']} 4-bit MatMulNBits nodes "
        f"hold the tuned codes, scales and zero points of {said['weights']} weights, read back "
        f"from the file exactly, as do the {said['norms']} norms and {said['biases']} biases "
        "written",
        said,
    )


WRITER_SOURCE: Final = r"""
import itertools
import json
import os
import re
import sys
from pathlib import Path

import numpy as np


def finish(path, **fields):
    Path(path).write_text(json.dumps(fields, indent=1), encoding="utf-8")
    sys.exit(0)


def attrs(onnx, node):
    return {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}


def unpack(raw, rows, count):
    "Two 4-bit values a byte, low nibble first: (rows, count)."
    raw = raw.reshape(rows, -1)
    both = np.stack([raw & 0xF, raw >> 4], -1).reshape(rows, -1)
    return both[:, :count]


def pack(values, rows, nbytes):
    "`unpack`'s inverse, each row padded to `nbytes` bytes."
    padded = np.zeros((rows, nbytes * 2), dtype=np.uint8)
    padded[:, : values.shape[1]] = values
    return (padded[:, 0::2] | (padded[:, 1::2] << 4)).astype(np.uint8)


# How far, relative to itself, a graph's value may be from the float model's and still be its:
# bfloat16's rounding (8 bits), in which a checkpoint of that dtype may have had Gemma's 1 added
# before the builder wrote it as float32; float16 (11 bits) is within it too.
RELATIVE = 2.0**-8


def near(v, want):
    "Element by element, `v` is `want` to the rounding the builder applies."
    return bool(np.all(np.abs(v - want) <= RELATIVE * np.maximum(1.0, np.abs(v))))


def layer_of(name):
    found = re.search(r"layers[./](\d+)[./]", name)
    return int(found.group(1)) if found else None


def main(folder, tuned_path, out_dir, result_path, head_digest_given="", tied=""):
    import onnx
    from onnx import numpy_helper
    from safetensors.numpy import load_file

    folder, out_dir = Path(folder), Path(out_dir)
    tuned = load_file(tuned_path)
    weights, norms, biases = {}, {}, {}
    for key, value in tuned.items():
        kind, _, name = key.partition(":")
        if kind == "weight":
            module, part = name.rsplit(".", 1)
            weights.setdefault(module, {})[part] = value
        elif kind in ("norm", "norm_before"):
            norms.setdefault(name, {})[kind] = value
        elif kind in ("bias", "bias_before"):
            biases.setdefault(name, {})[kind] = value
    order = list(weights)
    # Each weight as float32, made for one decoder layer at a time: all of them at once would
    # hold four bytes a parameter beside the graph.
    deq_layer = {"layer": object(), "values": {}}

    def deq(name):
        layer = layer_of(name)
        if deq_layer["layer"] != layer:
            deq_layer["layer"], deq_layer["values"] = layer, {}
        values = deq_layer["values"]
        if name not in values:
            w = weights[name]
            q, s, z = w["codes"], w["scales"], w["zeros"]
            rows, cols = q.shape
            block = cols // s.shape[1]
            values[name] = ((q.reshape(rows, -1, block).astype(np.float32) - z[..., None])
                            * s[..., None]).reshape(rows, cols)
        return values[name]

    by_layer = {}
    for name in order:
        by_layer.setdefault(layer_of(name), []).append(name)

    model_path = folder / "model.onnx"
    # The data files the graph names (loading the data clears what names them).
    data_names = sorted({e.value for i in onnx.load(str(model_path),
                                                     load_external_data=False).graph.initializer
                         for e in i.external_data if e.key == "location"})
    graph_model = onnx.load(str(model_path), load_external_data=True)
    graph = graph_model.graph
    inits = {i.name: i for i in graph.initializer}
    nodes = [n for n in graph.node if n.op_type == "MatMulNBits"]
    if head_digest_given:
        # The output projection the tuning's student read (`head8`): the graph's one 8-bit
        # MatMulNBits, found by its bits and not its name, which exporters write differently.
        heads = [n for n in nodes if attrs(onnx, n).get("bits") == 8]
        if len(heads) != 1:
            finish(result_path, passed=False,
                   reason=f"{len(heads)} 8-bit MatMulNBits in the graph, where the tuning read "
                          "one output projection")
        head = heads[0]
        stored = [numpy_helper.to_array(inits[n]) if n and n in inits else None
                  for n in (list(head.input) + ["", "", ""])[1:4]]
        if stored[0] is None or stored[1] is None:
            finish(result_path, passed=False,
                   reason=f"{head.name}'s codes or scales are not initializers of the graph")
        if head_digest(np, stored[0], stored[1], stored[2]) != head_digest_given:
            finish(result_path, passed=False,
                   reason=f"{head.name} stores other codes, scales or zero points than the "
                          "tuning read")
        if tied:
            # A token table the builder reads from the projection's 8 bits (GatherBlockQuantized
            # on a Reshape of its codes, with its scales and zero points): the student read the
            # table as those same 8 bits.
            made = {o: n for n in graph.node for o in n.output}

            def source(name):
                while name in made and made[name].op_type == "Reshape":
                    name = made[name].input[0]
                return name

            reads = [n for n in graph.node if n.op_type == "GatherBlockQuantized"
                     and source(n.input[0]) == head.input[1]
                     and list(n.input[2:4]) == list(head.input[2:4])]
            if not reads:
                finish(result_path, passed=False,
                       reason="no token table reads the output projection's codes, scales and "
                              "zero points, where the tuning read it so")
    four = [n for n in nodes if attrs(onnx, n).get("bits") == 4]
    decoder = {layer_of(n) for n in order} - {None}
    placed, written = {}, []
    for node in four:
        a = attrs(onnx, node)
        n_out, k_in, block = a["N"], a["K"], a["block_size"]
        if len(node.input) < 4 or not node.input[3]:
            finish(result_path, passed=False,
                   reason=f"{node.name} has no zero points; the tuned grid has one per block")
        b = numpy_helper.to_array(inits[node.input[1]])
        s = numpy_helper.to_array(inits[node.input[2]]).astype(np.float32).reshape(n_out, -1)
        zraw = numpy_helper.to_array(inits[node.input[3]])
        blocks = s.shape[1]
        q = unpack(b, n_out, blocks * block)[:, :k_in].astype(np.float32)
        z = unpack(zraw, n_out, blocks).astype(np.float32)
        node_w = (q.reshape(n_out, blocks, block) - z[..., None]) * s[..., None]
        node_w = node_w.reshape(n_out, -1)
        candidates = []
        members = by_layer.get(layer_of(node.name), [])
        for size in (1, 2, 3):
            for run in itertools.permutations(members, size):
                if any(weights[m]["codes"].shape[1] != k_in for m in run):
                    continue
                if sum(weights[m]["codes"].shape[0] for m in run) != n_out:
                    continue
                if any(weights[m]["scales"].shape[1] * block != k_in for m in run):
                    continue
                w = np.concatenate([deq(m) for m in run])
                d = float(np.linalg.norm(node_w - w) / max(np.linalg.norm(w), 1e-12))
                candidates.append((d, run))
        if not candidates:
            if layer_of(node.name) in decoder:
                # A decoder layer's 4-bit node the tuning had no weight for: it would compute
                # the builder's rounding where the tuned model computed its own weight.
                finish(result_path, passed=False,
                       reason=f"{node.name} is a 4-bit node of a decoder layer and no tuned "
                              "weight or run of them has its shape")
            continue  # a node outside the decoder layers
        candidates.sort(key=lambda c: c[0])
        best = candidates[0]
        if best[0] > NEAREST or (len(candidates) > 1 and candidates[1][0] < MARGIN * best[0]):
            finish(result_path, passed=False,
                   reason=f"{node.name} is not one tuned weight or run of them by a margin "
                          f"(nearest {best[1]} at {best[0]:.3f}"
                          + (f", next {candidates[1][1]} at {candidates[1][0]:.3f})"
                             if len(candidates) > 1 else ")"))
        run = best[1]
        for m in run:
            if m in placed:
                finish(result_path, passed=False,
                       reason=f"{m} was found in {placed[m]} and in {node.name}")
            placed[m] = node.name
        codes = np.concatenate([weights[m]["codes"] for m in run])
        scales = np.concatenate([weights[m]["scales"] for m in run]).astype(np.float32)
        zeros = np.concatenate([weights[m]["zeros"] for m in run])
        new_b = pack(codes, n_out, b.reshape(n_out, -1).shape[1]).reshape(b.shape)
        new_z = pack(zeros, n_out, zraw.size // n_out).reshape(zraw.shape)
        old_s = numpy_helper.to_array(inits[node.input[2]])
        # In the graph's own dtype: float32 for the CPU's, float16 where the builder computes in
        # it (the tuning took the scales as float32; a float16 graph rounds them).
        new_s = scales.astype(old_s.dtype).reshape(old_s.shape)
        for i, value in ((1, new_b), (2, new_s), (3, new_z)):
            inits[node.input[i]].CopyFrom(numpy_helper.from_array(value, node.input[i]))
        written.append((node.name, run))
    deq_layer["values"] = {}
    missing = [m for m in order if m not in placed]
    if missing:
        finish(result_path, passed=False,
               reason=f"{len(missing)} tuned weights are in no 4-bit node (first: {missing[0]})")

    # Norms and biases: a 1-D float initializer holding the float model's value plus a
    # constant, in the same decoder layer (or outside every layer, for one outside them).
    # float32 or float16 (the builder's for a graph that computes in float16).
    flat = [i for i in graph.initializer if len(i.dims) == 1 and i.data_type in (1, 10)]
    dtypes = {i.name: numpy_helper.to_array(i).dtype for i in flat}
    values = {i.name: numpy_helper.to_array(i).astype(np.float64) for i in flat}

    written_1d = {}

    def same_place(name, key):
        "In the same decoder layer; or, for a tensor outside them, outside them too."
        layer = layer_of(name)
        return layer_of(key) == layer if layer is not None else layer_of(key) not in decoder

    def find(name, before, offsets):
        hits = []
        for key, v in values.items():
            if v.shape != before.shape or not same_place(name, key):
                continue
            c = round(float(np.median(v - before)))
            if c in offsets and near(v, before + c):
                hits.append((key, c))
        return hits

    def suffix_score(name, key):
        a = re.split(r"[./]", name)
        b = re.split(r"[./]", key)
        return sum(1 for t in a[-3:] if t in b)

    taken = {}
    counts = {"norm": 0, "bias": 0}
    # Biases of a packed node first: the run's biases side by side, in one initializer.
    for node_name, run in written:
        if len(run) < 2 or not any(m in biases for m in run):
            continue
        if not all(m in biases for m in run):
            finish(result_path, passed=False,
                   reason=f"{node_name} packs {list(run)}, only some of which have a bias")
        before = np.concatenate([biases[m]["bias_before"] for m in run]).astype(np.float64)
        layer = layer_of(node_name)
        hits = [k for k, v in values.items() if v.shape == before.shape
                and layer_of(k) == layer and near(v, before)]
        if len(hits) != 1:
            finish(result_path, passed=False,
                   reason=f"the biases of {list(run)} are in {len(hits)} initializers, not one")
        new = np.concatenate([biases[m]["bias"] for m in run]).astype(dtypes[hits[0]])
        inits[hits[0]].CopyFrom(numpy_helper.from_array(new, hits[0]))
        taken[hits[0]] = "+".join(run)
        written_1d[hits[0]] = new
        for m in run:
            biases[m]["written"] = hits[0]
        counts["bias"] += len(run)
    # A norm may be stored as 1 + w (Gemma's); a bias is stored as it is.
    for kind, table, offsets in (("norm", norms, (0, 1)), ("bias", biases, (0,))):
        for name, t in table.items():
            if "written" in t:
                continue
            hits = find(name, t[kind + "_before"].astype(np.float64), offsets)
            if not hits:
                continue  # reported below, with every other tensor left
            hits.sort(key=lambda h: -suffix_score(name, h[0]))
            if len(hits) > 1 and suffix_score(name, hits[0][0]) == suffix_score(name, hits[1][0]):
                finish(result_path, passed=False,
                       reason=f"{name} matches {hits[0][0]} and {hits[1][0]} alike")
            key, c = hits[0]
            if key in taken:
                finish(result_path, passed=False, reason=f"{key} matches {taken[key]} and {name}")
            taken[key] = name
            new = (t[kind].astype(np.float64) + c).astype(dtypes[key])
            inits[key].CopyFrom(numpy_helper.from_array(new, key))
            written_1d[key] = new
            t["written"] = key
            counts[kind] += 1
    left = [n for t in (norms, biases) for n, v in t.items() if "written" not in v]
    if left:
        finish(result_path, passed=False,
               reason=f"{len(left)} tuned norms or biases are in no initializer (first: {left[0]})")

    # The graph and its data written anew beside the folder, then moved into it: onnx appends to
    # a data file it finds.
    location = data_names[0] if data_names else "model.onnx.data"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.iterdir():
        old.unlink()
    onnx.save_model(graph_model, str(out_dir / "model.onnx"), save_as_external_data=True,
                    all_tensors_to_one_file=True, location=location, size_threshold=1024)
    for name in ("model.onnx", location):
        # The builder's own modes kept: onnx writes its data file readable by its owner alone.
        target = folder / name
        os.chmod(out_dir / name, target.stat().st_mode & 0o777 if target.exists() else 0o644)
        os.replace(out_dir / name, target)
    for name in data_names[1:]:
        (folder / name).unlink(missing_ok=True)  # its tensors are in `location` now

    # Read back from the file written: every placed weight's codes, scales and zero points, and
    # every norm and bias.
    # Only what the read-back needs is kept of the old graph: a node holds its graph, and the
    # graph every weight, which would then be in memory twice.
    four_read = [(n.name, attrs(onnx, n), tuple(n.input)) for n in four]
    nodes_8bit = sum(1 for n in nodes if attrs(onnx, n).get("bits") == 8)
    graph_model = graph = four = nodes = flat = None
    saved = onnx.load(str(model_path), load_external_data=True)
    inits = {i.name: i for i in saved.graph.initializer}
    for key, want in written_1d.items():
        if not np.array_equal(numpy_helper.to_array(inits[key]), want):
            finish(result_path, passed=False, reason=f"{key} does not read back as written")
    for node_name, a, inputs in four_read:
        run = dict(written).get(node_name)
        if run is None:
            continue
        n_out, block = a["N"], a["block_size"]
        stored = numpy_helper.to_array(inits[inputs[2]])
        s = stored.reshape(n_out, -1)
        q = unpack(numpy_helper.to_array(inits[inputs[1]]), n_out, s.shape[1] * block)
        z = unpack(numpy_helper.to_array(inits[inputs[3]]), n_out, s.shape[1])
        want = [np.concatenate([weights[m][p] for m in run]) for p in ("codes", "scales", "zeros")]
        want[1] = want[1].astype(stored.dtype)
        if not (np.array_equal(q[:, : a["K"]], want[0]) and np.array_equal(s, want[1])
                and np.array_equal(z, want[2])):
            finish(result_path, passed=False, reason=f"{node_name} does not read back as written")
    finish(result_path, passed=True, nodes_4bit=len(four_read), nodes_written=len(written),
           nodes_8bit=nodes_8bit,
           weights=len(placed), norms=counts["norm"], biases=counts["bias"],
           packed=[[n, list(r)] for n, r in written if len(r) > 1][:4])


if __name__ == "__main__":
    main(*sys.argv[1:7])
"""
