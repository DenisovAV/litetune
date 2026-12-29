"""What `convert onnx` changes in onnxruntime-genai's Whisper build, after the builder.

**One table.** The builder's decoder holds the token table twice: the embedding `Gather` reads
`decoder.embed_tokens.weight` and the output projection (`lm_head`) its own copy, at float32,
float16 or, for int8 and int4, an 8-bit one beside a float16 table. Whisper's checkpoint ties the
two (`proj_out` is `embed_tokens`), so `share_table` makes the lookup read the projection's
weight and removes the table: a float projection `MatMul` is read by a `Gather` on its second
axis and a `Transpose`; a quantized one (`MatMulNBits`) by a `GatherBlockQuantized` on the same
bytes, scales and zero points, at the same bits and block. Before it does, the table and the
projection are required to be one matrix: equal, or within what the projection's quantization
moves it.

**Tuned int4.** `write_int4` writes the int4 weights `stt_litert`'s tuning made
(`TUNE_SOURCE`'s `tuned_grids`) over the builder's `MatMulNBits` nodes of the decoder's layers,
over the cross-attention keys and values (in `encoder.onnx`, which computes them once per clip)
and over the output projection: QAT's integers at the tuned scales, block 32, symmetric (the
`MatMulNBits` default zero point, 8), and the tuned biases. The grids are of weights with the
LayerNorms folded in (`fold` in `TUNE_SOURCE`), so the LayerNorms whose scale and shift were moved
into them are set to 1 and 0 in the graph; a fold onto a projection the graph has no bias for is
dropped only for an attention key, whose bias moves every score of a query by the same amount and
so changes no softmax. Which node holds which weight is read from its name and checked by its
values against the checkpoint's own weight.

**The encoder's attention at int8.** The builder's encoder computes self-attention with the packed
`Attention` op (com.microsoft), whose query, key and value weights are one initializer the
builder writes at the folder's float type and does not quantize, whatever `-p` says
(onnxruntime-genai 0.20.0, `builders/base.py:5301-5306`; its `main` writes it the same way on
2026-12-28, and no issue or pull request about it was found). `int8_attention` stores each at
int8, symmetric blocks of 32 along its input axis, behind a `DequantizeLinear`; the LiteRT file
holds these weights at int8 too.

**Float16 storage on the CPU.** For int8 and int4 on the CPU the builder computes in float32,
and writes every float it does not quantize at float32 (`quantization/quant_config.py:367-376`):
the convolutions, the position tables, the attention weights, biases and norms.
`half_floats` stores those at float16 behind a `Cast` to float32, so the graph still computes in
float32; the quantized ops' own inputs (`MatMulNBits`' and `GatherBlockQuantized`'s scales,
`DequantizeLinear`'s) are left as they are, since those ops take them at the float type they
compute in.

`GRAPH_SOURCE` runs inside `envs.ONNX_EXPORT` (onnx, numpy), in `stt_onnx`'s script.
"""

from __future__ import annotations

from typing import Final

# A quantized projection is taken for the table when the two differ by no more than this,
# relative to the table (Frobenius). whisper-tiny's builder int8 projection is 0.006 from its
# table; two independent matrices of one scale are about 1.4 (the
# square root of 2) from it.
TIED_TOLERANCE: Final = 0.2
# A builder node is taken for the checkpoint weight its name says when its values are within
# this of it, by the same measure.
NODE_TOLERANCE: Final = 0.2
# An int8 attention weight is kept when it is within this of the float one, by the same measure:
# symmetric int8 blocks of 32 move a weight by well under 1% of it.
ATTENTION_TOLERANCE: Final = 0.02
# Float initializers smaller than this many values are not worth a Cast node of their own.
HALF_MINIMUM: Final = 1024

GRAPH_SOURCE: Final = r'''
TABLE = "decoder.embed_tokens.weight"
TIED_TOLERANCE = @TIED_TOLERANCE@
NODE_TOLERANCE = @NODE_TOLERANCE@
ATTENTION_TOLERANCE = @ATTENTION_TOLERANCE@
HALF_MINIMUM = @HALF_MINIMUM@


def graph_inits(graph):
    return {t.name: t for t in graph.initializer}


def drop_init(graph, name):
    for i, t in enumerate(graph.initializer):
        if t.name == name:
            del graph.initializer[i]
            return


def used(graph, name):
    return sum(list(n.input).count(name) for n in graph.node)


def attr(node, name, default=None):
    import onnx
    for a in node.attribute:
        if a.name == name:
            return onnx.helper.get_attribute_value(a)
    return default


def set_attr(node, name, value):
    import onnx
    for i, a in enumerate(node.attribute):
        if a.name == name:
            del node.attribute[i]
            break
    node.attribute.append(onnx.helper.make_attribute(name, value))


def unpack(np, b, bits, rows, cols):
    """A MatMulNBits weight's codes, (rows, cols), from its bytes (rows, blocks, blob)."""
    flat = np.asarray(b, np.uint8).reshape(rows, -1)
    if bits == 8:
        return flat[:, :cols].astype(np.int32)
    codes = np.empty((rows, flat.shape[1] * 2), np.int32)
    codes[:, 0::2] = flat & 0x0F
    codes[:, 1::2] = flat >> 4
    return codes[:, :cols]


def zero_points(np, zp, bits, rows, blocks):
    """Per block zero points, (rows, blocks): the stored ones, or the default 2^(bits-1)."""
    if zp is None:
        return np.full((rows, blocks), 2 ** (bits - 1), np.int32)
    flat = np.asarray(zp, np.uint8).reshape(rows, -1)
    if bits == 8:
        return flat[:, :blocks].astype(np.int32)
    out = np.empty((rows, flat.shape[1] * 2), np.int32)
    out[:, 0::2] = flat & 0x0F
    out[:, 1::2] = flat >> 4
    return out[:, :blocks]


def dequantized(np, node, inits):
    """The float (N, K) weight a MatMulNBits node computes with."""
    from onnx import numpy_helper
    bits, block = attr(node, "bits"), attr(node, "block_size")
    k, n = attr(node, "K"), attr(node, "N")
    blocks = -(-k // block)
    b = numpy_helper.to_array(inits[node.input[1]])
    s = numpy_helper.to_array(inits[node.input[2]]).astype(np.float32).reshape(n, blocks)
    has_zp = len(node.input) > 3 and node.input[3]
    zp = numpy_helper.to_array(inits[node.input[3]]) if has_zp else None
    codes = unpack(np, b, bits, n, blocks * block)
    z = zero_points(np, zp, bits, n, blocks)
    w = (codes - np.repeat(z, block, axis=1)) * np.repeat(s, block, axis=1)
    return w[:, :k]


def relative(np, a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def producer_of(graph, output):
    for node in graph.node:
        if output in node.output:
            return node
    return None


def head_of(graph):
    """The node whose output becomes `logits`, through a Cast if there is one."""
    node = producer_of(graph, "logits")
    while node is not None and node.op_type == "Cast":
        node = producer_of(graph, node.input[0])
    return node


def share_table(np, model, written=None):
    """The embedding lookup made to read the output projection's weight, and the table removed
    (module docstring). `written`, the checkpoint's float weight of the one tensor the table and
    the projection are, when the projection holds litetune's trained int4 grid of it (its node
    matched to that weight by `write_int4` before it was written): the builder's table is then
    held to `TIED_TOLERANCE` from that weight, and the trained projection's distance from the
    table is recorded, not held to it. Returns a report; raises ValueError where the graph is not
    the one this expects."""
    import onnx
    from onnx import helper, numpy_helper
    g = model.graph
    inits = graph_inits(g)
    gathers = [n for n in g.node if n.op_type == "Gather" and n.input[0] == TABLE]
    if len(gathers) != 1 or TABLE not in inits:
        raise ValueError("%d embedding lookups of %s, where the decoder has one"
                         % (len(gathers), TABLE))
    gather = gathers[0]
    if used(g, TABLE) != 1:
        raise ValueError("%s is read by more than the embedding lookup" % TABLE)
    table = numpy_helper.to_array(inits[TABLE])
    head = head_of(g)
    if head is None:
        raise ValueError("no node gives the decoder's logits")
    vocab, width = table.shape
    report = {"table_bytes": int(table.nbytes), "head": head.name, "head_op": head.op_type}
    ids, out = gather.input[1], gather.output[0]
    out_type = inits[TABLE].data_type
    if head.op_type == "MatMul":
        weight = numpy_helper.to_array(inits[head.input[1]])
        if weight.shape != (width, vocab) or not np.array_equal(weight.T, table):
            raise ValueError("the output projection's weight %s is not the embedding table"
                             % head.input[1])
        new = [helper.make_node("Gather", [head.input[1], ids], [out + "/by_vocab"], axis=1,
                                name=gather.name + "/shared"),
               helper.make_node("Transpose", [out + "/by_vocab"], [out], perm=[1, 2, 0],
                                name=gather.name + "/shared_transpose")]
        report["kind"] = "float"
    elif head.op_type == "MatMulNBits":
        bits, block = attr(head, "bits"), attr(head, "block_size")
        if attr(head, "N") != vocab or attr(head, "K") != width:
            raise ValueError("the output projection is %sx%s, the table %sx%s"
                             % (attr(head, "N"), attr(head, "K"), vocab, width))
        moved = relative(np, dequantized(np, head, inits), table)
        if written is not None:
            off = relative(np, table, written)
            if off > TIED_TOLERANCE:
                raise ValueError("the embedding table differs from the checkpoint's by %.3g, "
                                 "over %g" % (off, TIED_TOLERANCE))
        elif moved > TIED_TOLERANCE:
            raise ValueError("the output projection differs from the embedding table by %.3g, "
                             "over %g" % (moved, TIED_TOLERANCE))
        blocks = -(-width // block)
        scale_type = inits[head.input[2]].data_type
        shape3 = out + "/scales_shape"
        g.initializer.append(numpy_helper.from_array(
            np.array([vocab, blocks, 1], np.int64), shape3))
        nodes = [helper.make_node("Reshape", [head.input[2], shape3], [out + "/scales"],
                                  name=gather.name + "/scales")]
        inputs = [head.input[1], ids, out + "/scales"]
        if len(head.input) > 3 and head.input[3]:
            zp = numpy_helper.to_array(inits[head.input[3]])
            z = zero_points(np, zp, bits, vocab, blocks).astype(np.uint8)
            name = out + "/zero_points"
            # One per block, along the block's own axis of length 1: at 4 bits, one byte per
            # block with the zero point in its low nibble.
            g.initializer.append(numpy_helper.from_array(z.reshape(vocab, blocks, 1), name))
            inputs.append(name)
        flat = out + "/gathered"
        nodes.append(helper.make_node(
            "GatherBlockQuantized", inputs, [flat], domain="com.microsoft", bits=bits,
            block_size=block, gather_axis=0, quantize_axis=2, name=gather.name + "/shared"))
        width_shape = out + "/width_shape"
        g.initializer.append(numpy_helper.from_array(
            np.array([0, 0, width], np.int64), width_shape))
        reshaped = out if scale_type == out_type else out + "/reshaped"
        nodes.append(helper.make_node("Reshape", [flat, width_shape], [reshaped],
                                      name=gather.name + "/shared_reshape"))
        if reshaped != out:
            nodes.append(helper.make_node("Cast", [reshaped], [out], to=out_type,
                                          name=gather.name + "/shared_cast"))
        new = nodes
        report.update(kind="quantized", bits=bits, block_size=block, moved=moved)
    else:
        raise ValueError("the output projection is a %s, which share_table does not read"
                         % head.op_type)
    at = list(g.node).index(gather)
    g.node.remove(gather)
    for i, node in enumerate(new):
        g.node.insert(at + i, node)
    drop_init(g, TABLE)
    if not any(d.domain == "com.microsoft" for d in model.opset_import):
        model.opset_import.append(onnx.helper.make_opsetid("com.microsoft", 1))
    return report


# The checkpoint's names (`all_linears` in TUNE_SOURCE) for the builder's, and the file each is in.
def onnx_name(name):
    """(file, the builder's prefix) for one of `tuned_grids`' weights."""
    import re
    if name == "proj_out":
        return "decoder", "lm_head"
    m = re.fullmatch(r"decoder\.layers\.(\d+)\.(\w+)\.(\w+)", name) or re.fullmatch(
        r"decoder\.layers\.(\d+)\.(fc[12])()", name)
    if not m:
        raise ValueError("no builder name for %s" % name)
    layer, part, proj = m.groups()
    if part in ("fc1", "fc2"):
        return "decoder", "model.layers.%s.mlp.%s" % (layer, part)
    proj = {"out_proj": "o_proj"}.get(proj, proj)
    if part == "self_attn":
        return "decoder", "model.layers.%s.attn.%s" % (layer, proj)
    if part == "encoder_attn" and proj in ("k_proj", "v_proj"):
        return "encoder", "model.layers.%s.attn.cross.%s" % (layer, proj)
    if part == "encoder_attn":
        return "decoder", "model.layers.%s.cross_attn.%s" % (layer, proj)
    raise ValueError("no builder name for %s" % name)


# The LayerNorms `fold_norms` moved into the weights after them, by the builder's name.
FOLDED_NORMS = ("self_attn_layernorm", "cross_attn_layernorm", "post_attention_layernorm")


def pack4(np, q):
    """int4 codes in [-8, 7], (rows, cols), as MatMulNBits stores them with the default zero point
    8: (rows, cols / 32, 16) bytes, the even element in the low nibble."""
    u = (np.asarray(q, np.int32) + 8).astype(np.uint8)
    rows, cols = u.shape
    packed = (u[:, 0::2] | (u[:, 1::2] << 4)).astype(np.uint8)
    return packed.reshape(rows, cols // 32, 16)


def write_int4(np, models, grids, biases, floats, layers):
    """`grids` ({name: (codes, scales)}) and `biases` ({name: values}) written over the builder's
    nodes in `models` ({"encoder": ModelProto, "decoder": ModelProto}); `floats` the checkpoint's
    unfolded weights, to check each node is the one its name says. Returns a report."""
    from onnx import numpy_helper
    report = {"written": [], "biases": [], "norms": [], "dropped_biases": []}
    for name, (q, s) in sorted(grids.items()):
        where, prefix = onnx_name(name)
        g = models[where].graph
        inits = graph_inits(g)
        nodes = [n for n in g.node if n.op_type == "MatMulNBits"
                 and n.input[1].startswith(prefix + ".MatMul.weight")]
        if len(nodes) != 1:
            raise ValueError("%d MatMulNBits nodes for %s (%s) in %s"
                             % (len(nodes), name, prefix, where))
        node = nodes[0]
        n_out, k = q.shape
        if (attr(node, "N"), attr(node, "K")) != (n_out, k):
            raise ValueError("%s is %sx%s in the graph, %sx%s in the grid"
                             % (prefix, attr(node, "N"), attr(node, "K"), n_out, k))
        off = relative(np, dequantized(np, node, inits), floats[name])
        if off > NODE_TOLERANCE:
            raise ValueError("the node for %s differs from its weight by %.3g, over %g"
                             % (name, off, NODE_TOLERANCE))
        old = list(node.input[1:])
        scale_type = numpy_helper.to_array(inits[node.input[2]]).dtype
        bname, sname = prefix + ".MatMul.weight_Q4G32", prefix + ".MatMul.weight_scale"
        for o in old:
            if o and used(g, o) == 1:
                drop_init(g, o)
        g.initializer.append(numpy_helper.from_array(pack4(np, q), bname))
        g.initializer.append(numpy_helper.from_array(
            np.asarray(s, np.float32).astype(scale_type).reshape(n_out, k // 32), sname))
        del node.input[1:]
        node.input.extend([bname, sname])
        set_attr(node, "bits", 4)
        set_attr(node, "block_size", 32)
        report["written"].append(name)
    for name, value in sorted(biases.items()):
        where, prefix = onnx_name(name)
        g = models[where].graph
        inits = graph_inits(g)
        key = prefix + ".Add.bias"
        if key not in inits:
            if name.endswith("k_proj"):
                report["dropped_biases"].append(name)
                continue
            raise ValueError("no bias %s in %s for %s" % (key, where, name))
        dtype = numpy_helper.to_array(inits[key]).dtype
        inits[key].CopyFrom(numpy_helper.from_array(
            np.asarray(value, np.float32).astype(dtype), key))
        report["biases"].append(name)
    g = models["decoder"].graph
    inits = graph_inits(g)
    for layer in range(layers):
        for norm in FOLDED_NORMS:
            for part, fill in (("weight", 1.0), ("bias", 0.0)):
                key = "model.layers.%d.%s.%s" % (layer, norm, part)
                if key not in inits:
                    raise ValueError("no %s in the decoder" % key)
                t = numpy_helper.to_array(inits[key])
                inits[key].CopyFrom(numpy_helper.from_array(np.full_like(t, fill), key))
            report["norms"].append("model.layers.%d.%s" % (layer, norm))
    return report


def read_back(np, models, grids):
    """Every written node's weight, read again from the saved graphs, against its grid: the
    largest difference over all of them."""
    worst = 0.0
    for name, (q, s) in grids.items():
        where, prefix = onnx_name(name)
        g = models[where].graph
        inits = graph_inits(g)
        node = next(n for n in g.node if n.op_type == "MatMulNBits"
                    and n.input[1] == prefix + ".MatMul.weight_Q4G32")
        # In float64, as `dequantized` computes: a code times a float16 or float32 scale is
        # exact there, so a grid written as it is reads back with no difference at all.
        want = np.asarray(q, np.float64) * np.repeat(
            np.asarray(s, np.float32).astype(np.float16 if inits[node.input[2]].data_type == 10
                                             else np.float32).astype(np.float64), 32, axis=1)
        off = float(np.abs(dequantized(np, node, inits) - want).max())
        if not np.isfinite(off):
            raise ValueError("%s reads back a value that is not finite" % name)
        worst = max(worst, off)
    return worst


def default_opset(model, version):
    """The default domain's opset raised to at least `version`."""
    for o in model.opset_import:
        if o.domain in ("", "ai.onnx"):
            o.version = max(o.version, version)
            return
    import onnx
    model.opset_import.append(onnx.helper.make_opsetid("", version))


def int8_attention(np, model):
    """Each packed `Attention`'s float weight stored at int8, symmetric blocks of 32 along its
    input axis, behind a `DequantizeLinear` that gives it back at its float type. A weight a
    `DequantizeLinear` of int8 already gives is counted as it is. Returns a report."""
    import onnx
    from onnx import helper, numpy_helper
    g = model.graph
    inits = graph_inits(g)
    report = {"attention": 0, "int8": 0, "written": [], "max_moved": 0.0}
    made = []
    for node in g.node:
        if node.op_type != "Attention" or node.domain != "com.microsoft":
            continue
        report["attention"] += 1
        name = node.input[1]
        if name not in inits:
            maker = producer_of(g, name)
            q = inits.get(maker.input[0]) if maker is not None else None
            if maker is not None and maker.op_type == "DequantizeLinear" and q is not None and (
                    q.data_type == onnx.TensorProto.INT8):
                report["int8"] += 1
                continue
            raise ValueError("the attention weight %s is neither an initializer nor int8" % name)
        w = numpy_helper.to_array(inits[name])
        if w.ndim != 2 or w.shape[0] % 32:
            raise ValueError("the attention weight %s is %s, not [K, 3N] with K in blocks of 32"
                             % (name, list(w.shape)))
        k, cols = w.shape
        blocks = w.astype(np.float32).reshape(k // 32, 32, cols)
        scale = np.abs(blocks).max(axis=1) / 127.0
        scale[scale == 0] = 1.0
        scale = scale.astype(w.dtype)
        q = np.clip(np.round(blocks / scale.astype(np.float32)[:, None, :]), -127, 127)
        q = q.astype(np.int8).reshape(k, cols)
        back = (q.reshape(k // 32, 32, cols).astype(np.float32)
                * scale.astype(np.float32)[:, None, :]).reshape(k, cols)
        moved = relative(np, back, w)
        if moved > ATTENTION_TOLERANCE:
            raise ValueError("the int8 attention weight %s is %.3g from the float one, over %g"
                             % (name, moved, ATTENTION_TOLERANCE))
        drop_init(g, name)
        g.initializer.append(numpy_helper.from_array(q, name + "/int8"))
        g.initializer.append(numpy_helper.from_array(scale, name + "/scale"))
        made.append(helper.make_node("DequantizeLinear", [name + "/int8", name + "/scale"], [name],
                                     axis=0, block_size=32, name=name + "/dequantize"))
        report["int8"] += 1
        report["written"].append(name)
        report["max_moved"] = max(report["max_moved"], moved)
    for i, node in enumerate(made):
        g.node.insert(i, node)
    if made:
        # DequantizeLinear's block_size is opset 21's.
        default_opset(model, 21)
    return report


def quantized_inputs(graph):
    """The initializers quantized ops read at their own float type: kept at it."""
    keep = set()
    for node in graph.node:
        if node.op_type in ("MatMulNBits", "GatherBlockQuantized", "DequantizeLinear"):
            keep.update(node.input[1:] if node.op_type != "DequantizeLinear" else node.input)
            if node.op_type == "GatherBlockQuantized":
                keep.add(node.input[0])
    return keep


def half_floats(np, model):
    """Every float32 initializer of at least HALF_MINIMUM values that no quantized op reads,
    stored at float16 behind a Cast back to float32. Returns a report."""
    import onnx
    from onnx import helper, numpy_helper
    g = model.graph
    keep = quantized_inputs(g)
    report = {"tensors": 0, "bytes_before": 0, "bytes_after": 0}
    made = []
    for t in list(g.initializer):
        if t.data_type != onnx.TensorProto.FLOAT or t.name in keep:
            continue
        a = numpy_helper.to_array(t)
        if a.size < HALF_MINIMUM:
            continue
        g.initializer.remove(t)
        g.initializer.append(numpy_helper.from_array(a.astype(np.float16), t.name + "/float16"))
        made.append(helper.make_node("Cast", [t.name + "/float16"], [t.name],
                                     to=onnx.TensorProto.FLOAT, name=t.name + "/to_float32"))
        report["tensors"] += 1
        report["bytes_before"] += int(a.nbytes)
        report["bytes_after"] += int(a.size * 2)
    for i, node in enumerate(made):
        g.node.insert(i, node)
    return report


def float32_left(model):
    """The float32 initializers of at least HALF_MINIMUM values no quantized op reads."""
    import onnx
    keep = quantized_inputs(model.graph)
    return sorted(t.name for t in model.graph.initializer
                  if t.data_type == onnx.TensorProto.FLOAT and t.name not in keep
                  and int(np_size(t)) >= HALF_MINIMUM)


def np_size(t):
    n = 1
    for d in t.dims:
        n *= d
    return n


def load(onnx, path):
    return onnx.load(path)


def save(onnx, model, path):
    """`model` written to `path` with its tensors in `path`.data, replacing both."""
    import os
    data = os.path.basename(path) + ".data"
    for f in (path, os.path.join(os.path.dirname(path), data)):
        if os.path.exists(f):
            os.remove(f)
    onnx.save(model, path, save_as_external_data=True, all_tensors_to_one_file=True,
              location=data, size_threshold=1024)
'''
GRAPH_FILLED: Final = {
    "@TIED_TOLERANCE@": TIED_TOLERANCE,
    "@NODE_TOLERANCE@": NODE_TOLERANCE,
    "@ATTENTION_TOLERANCE@": ATTENTION_TOLERANCE,
    "@HALF_MINIMUM@": HALF_MINIMUM,
}
