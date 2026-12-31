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
    return f"NEAREST = {NEAREST!r}\nMARGIN = {MARGIN!r}\n" + WRITER_SOURCE


def write_tuned(
    env: envs.StageEnv,
    folder: Path,
    tuned: Path,
    work: Path,
    timeout: int | None,
    head_sha256: str | None = None,
) -> Written:
    """Write the tuned values in `tuned` into `folder`'s model.onnx (and its data file).

    `head_sha256`: the codes of the 8-bit output projection the tuning read
    (`int4_tune.builder_head8`); the folder's must be the same, or nothing is written."""
    result = work / REPORT_NAME
    try:
        work.mkdir(parents=True, exist_ok=True)
        script = work / SCRIPT_NAME
        script.write_text(writer_script(), encoding="utf-8")
        result.unlink(missing_ok=True)
    except OSError as exc:
        return Written(False, f"the step could not be set up: {exc}", ran=False)
    argv = ["python", str(script), str(folder), str(tuned), str(work / "out"), str(result)]
    if head_sha256:
        argv.append(head_sha256)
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


def main(folder, tuned_path, out_dir, result_path, head_sha256=""):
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
    if head_sha256:
        # The output projection the tuning's student read (`int4_tune.builder_head8`): the built
        # folder's must be the same codes, or the tuning was toward another model than this one.
        import hashlib
        heads = [n for n in nodes if attrs(onnx, n).get("bits") == 8
                 and n.name.startswith("/lm_head/")]
        if len(heads) != 1:
            finish(result_path, passed=False,
                   reason=f"{len(heads)} 8-bit output projections in the graph, where the tuning "
                          "read one")
        codes = np.ascontiguousarray(numpy_helper.to_array(inits[heads[0].input[1]]))
        if hashlib.sha256(codes.tobytes()).hexdigest() != head_sha256:
            finish(result_path, passed=False,
                   reason=f"{heads[0].name}'s 8-bit codes are not the ones the tuning read")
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
    main(*sys.argv[1:6])
"""
