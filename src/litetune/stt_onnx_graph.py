"""What `convert onnx` changes in onnxruntime-genai's Whisper build, after the builder.

**One table.** The builder's decoder holds the token table twice: the embedding `Gather` reads
`decoder.embed_tokens.weight` and the output projection (`lm_head`) its own copy, at float32,
float16 or, for int8 and int4, an 8-bit or 4-bit one beside a float16 table. Whisper's checkpoint
ties the two (`proj_out` is `embed_tokens`), so `share_table` makes the lookup read the
projection's weight and removes the table: a float projection `MatMul` is read by a `Gather` on
its second axis and a `Transpose`; a quantized one (`MatMulNBits`) by a `GatherBlockQuantized` on
the same bytes, scales and zero points, at the same bits and block, the padding past the row's
width sliced off where one block is wider than the row. Before it does, the table and the
projection are required to be one matrix: equal, or within what the projection's quantization
moves it.

**What the builder leaves at float.** The builder's encoder computes self-attention with the
packed `Attention` op (com.microsoft), whose query, key and value weights are one initializer,
[K, 3N], the three `torch.cat` along the output axis and transposed (onnxruntime-genai 0.20.0,
`builders/base.py:3417`, `5301-5306`), written at the folder's float type and not quantized,
whatever `-p` says: the builder quantizes `MatMul` ops only (`quantization/quant_config.py:201`).
The two convolutions are float initializers too (`builders/whisper.py:83`, `97`). Every
`MatMul` of an int4 build is a 4-bit `MatMulNBits` (`builders/base.py:467`, `1957-1961`) but the
output projection, which `k_quant_last` puts at 8 bits (`quantization/quant_config.py:352`,
`builders/base.py:1808-1809`); `stt_onnx` builds int4 at `k_quant`, so it is 4-bit too until
`write_head` or `nearest_head` rewrites it.

**The int4 folder.** Every linear weight of the encoder and the decoder is int4 in blocks of 32:
the `MatMulNBits` ones at 4 bits, the packed attention weight as an INT4 `DequantizeLinear` along
its input axis (`write_int4`, `nearest_int4`). The output projection, which is the embedding
table, is 8 bits with one block per row (`head_block`: `MatMulNBits` takes a power of two of at
least 16, and `GatherBlockQuantized` the same, onnxruntime 1.32's schemas), one scale per row, and
the lookup reads those bytes (`share_table`): one int8 tensor. The convolutions, the position
tables, the norms and the biases stay float. `int4_inventory` reads what a saved graph holds.

**Tuned int4.** `write_int4` writes the weights `stt_litert`'s tuning made (`TUNE_SOURCE`'s
`tuned_grids`) over the builder's own int4 build: its `MatMulNBits` nodes of the encoder's and
the decoder's layers and of the cross-attention keys and values (in `encoder.onnx`, which
computes them once per clip) at QAT's integers and the tuned scales, block 32, symmetric (the
`MatMulNBits` default zero point, 8); the output projection at its per-row int8 grid
(`write_head`, the default zero point 128); the encoder's query, key and value grids as one
packed INT4 weight; and the tuned biases. The grids are of weights with the LayerNorms folded in
(`fold` in `TUNE_SOURCE`), so the LayerNorms whose scale and shift were moved into them are set to
1 and 0 in the graph; a fold onto a projection the graph has no bias for is dropped only for an
attention key, whose bias moves every score of a query by the same amount and so changes no
softmax. The encoder's packed bias has a key slot, which the builder fills with zeros
(`builders/whisper.py:127`, `builders/base.py:5335-5341`); the fold's key bias is written there.
Which node holds which weight is read from its name and checked by its values against the
checkpoint's own weight.

**Rounded to nearest.** Without tuned grids, `nearest_int4` stores the packed attention weights
on the same int4 grid, each block's scale its largest value over 7, and `nearest_head` the output
projection as the embedding table rounded to nearest on the per-row int8 grid, each row's scale
its largest value over 127; the other `MatMulNBits` nodes keep the builder's own 4-bit rounding.

**The encoder's attention at int8.** `int8_attention` stores an int8 folder's packed attention
weight at int8, symmetric blocks of 32 along its input axis, behind a `DequantizeLinear`.

**Float16 storage on the CPU.** For int8 and int4 on the CPU the builder computes in float32,
and writes every float it does not quantize at float32 (`quantization/quant_config.py:367-376`):
the position tables, biases, norms and convolutions.
`half_floats` stores those at float16 behind a `Cast` to float32, so the graph still computes in
float32; the quantized ops' own inputs (`MatMulNBits`' and `GatherBlockQuantized`'s scales,
`DequantizeLinear`'s codes and scales) are left as they are, since those ops take them at the
float type they compute in.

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
        # A row of `blocks` blocks of `block` values, the last one padded past the width when
        # one block is wider than the row (an output projection with one scale per row).
        full = blocks * block
        width_shape = out + "/width_shape"
        g.initializer.append(numpy_helper.from_array(
            np.array([0, 0, full], np.int64), width_shape))
        reshaped = out if scale_type == out_type else out + "/reshaped"
        rows = reshaped if full == width else out + "/padded"
        nodes.append(helper.make_node("Reshape", [flat, width_shape], [rows],
                                      name=gather.name + "/shared_reshape"))
        if full != width:
            bounds = [out + "/slice_" + part for part in ("starts", "ends", "axes")]
            for name, value in zip(bounds, (0, width, 2)):
                g.initializer.append(numpy_helper.from_array(np.array([value], np.int64), name))
            nodes.append(helper.make_node("Slice", [rows, *bounds], [reshaped],
                                          name=gather.name + "/shared_slice"))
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


# The parts of the encoder's packed attention weight.
QKV = ("q_proj", "k_proj", "v_proj")


# The checkpoint's names (`int4_modules` in TUNE_SOURCE) for the builder's, and the file each is
# in. An encoder layer's q, k and v are one packed weight, `model.layers.N.attn.qkv_proj`.
def onnx_name(name):
    """(file, the builder's prefix) for one of `tuned_grids`' weights."""
    import re
    if name == "proj_out":
        return "decoder", "lm_head"
    m = re.fullmatch(r"(encoder|decoder)\.layers\.(\d+)\.(\w+)\.(\w+)", name) or re.fullmatch(
        r"(encoder|decoder)\.layers\.(\d+)\.(fc[12])()", name)
    if not m:
        raise ValueError("no builder name for %s" % name)
    where, layer, part, proj = m.groups()
    if part in ("fc1", "fc2"):
        return where, "model.layers.%s.mlp.%s" % (layer, part)
    if where == "encoder" and part == "self_attn" and proj in QKV:
        return "encoder", "model.layers.%s.attn.qkv_proj" % layer
    if where == "encoder" and part == "self_attn" and proj == "out_proj":
        return "encoder", "model.layers.%s.attn.o_proj" % layer
    if where == "encoder":
        raise ValueError("no builder name for %s" % name)
    proj = {"out_proj": "o_proj"}.get(proj, proj)
    if part == "self_attn":
        return "decoder", "model.layers.%s.attn.%s" % (layer, proj)
    if part == "encoder_attn" and proj in ("k_proj", "v_proj"):
        return "encoder", "model.layers.%s.attn.cross.%s" % (layer, proj)
    if part == "encoder_attn":
        return "decoder", "model.layers.%s.cross_attn.%s" % (layer, proj)
    raise ValueError("no builder name for %s" % name)


# The LayerNorms `fold_norms` moved into the weights after them, by the builder's name: each
# decoder layer's three, and each encoder layer's two (`self_attn_layer_norm` into q, k and v,
# `final_layer_norm` into fc1). The encoder's last LayerNorm is not folded.
FOLDED_NORMS = ("self_attn_layernorm", "cross_attn_layernorm", "post_attention_layernorm")
ENCODER_FOLDED_NORMS = ("input_layernorm", "post_attention_layernorm")


def in_int4(np, q, name):
    """`q` as integers, refused unless every one is in int4's -8..7."""
    q = np.asarray(q)
    if q.size and (q.min() < -8 or q.max() > 7):
        raise ValueError("%s has integers outside int4's -8..7" % name)
    return q.astype(np.int32)


def pack4(np, q):
    """int4 codes in [-8, 7], (rows, cols), as MatMulNBits stores them with the default zero point
    8: (rows, cols / 32, 16) bytes, the even element in the low nibble."""
    u = (in_int4(np, q, "a MatMulNBits weight") + 8).astype(np.uint8)
    rows, cols = u.shape
    packed = (u[:, 0::2] | (u[:, 1::2] << 4)).astype(np.uint8)
    return packed.reshape(rows, cols // 32, 16)


def int4_tensor(np, q, name):
    """int4 codes in [-8, 7] as an INT4 initializer: two to a byte, the first in the low nibble,
    each as its 4-bit two's complement."""
    from onnx import TensorProto
    q = in_int4(np, q, name)
    flat = (q.reshape(-1) & 0x0F).astype(np.uint8)
    flat = np.concatenate([flat, np.zeros(flat.size % 2, np.uint8)])
    t = TensorProto()
    t.name = name
    t.data_type = TensorProto.INT4
    t.dims.extend(q.shape)
    t.raw_data = (flat[0::2] | (flat[1::2] << 4)).astype(np.uint8).tobytes()
    return t


def int4_made(graph, inits, name):
    """Whether `name` is the output of a DequantizeLinear of an INT4 initializer."""
    import onnx
    maker = producer_of(graph, name)
    return (maker is not None and maker.op_type == "DequantizeLinear"
            and maker.input[0] in inits
            and inits[maker.input[0]].data_type == onnx.TensorProto.INT4)


def dequantize_int4(np, graph, name, q, scale, block):
    """The float initializer `name` replaced by int4 codes `q` and `scale` (at the float type the
    weight was) behind a DequantizeLinear that gives it back under its own name: along axis 0, in
    blocks of `block` there, or one scale per index of it when `block` is None."""
    from onnx import helper, numpy_helper
    drop_init(graph, name)
    graph.initializer.append(int4_tensor(np, q, name + "/int4"))
    graph.initializer.append(numpy_helper.from_array(scale, name + "/scale"))
    blocks = {"block_size": block} if block else {}
    graph.node.insert(0, helper.make_node("DequantizeLinear", [name + "/int4", name + "/scale"],
                                          [name], axis=0, name=name + "/dequantize", **blocks))


def dequantized_int4(np, graph, inits, name):
    """The float64 values a DequantizeLinear of INT4 gives `name` as, and its scale's type."""
    from onnx import numpy_helper
    if not int4_made(graph, inits, name):
        raise ValueError("%s is not given by a DequantizeLinear of int4" % name)
    maker = producer_of(graph, name)
    if len(maker.input) > 2 and maker.input[2]:
        raise ValueError("%s has a zero point, where int4 here is symmetric" % name)
    if attr(maker, "axis", 1) != 0:
        raise ValueError("%s is dequantized along axis %s, not 0" % (name, attr(maker, "axis", 1)))
    codes = numpy_helper.to_array(inits[maker.input[0]]).astype(np.float64)
    stored = numpy_helper.to_array(inits[maker.input[1]])
    scale = stored.astype(np.float64)
    block = attr(maker, "block_size", 0)
    if block:
        scale = np.repeat(scale, block, axis=0)
    else:
        scale = scale.reshape((-1,) + (1,) * (codes.ndim - 1))
    return codes * scale, stored.dtype


def weight_of(np, graph, inits, op, name, what):
    """The float initializer `name`, which one `op` node reads as its weight."""
    from onnx import numpy_helper
    readers = [n for n in graph.node if n.op_type == op and len(n.input) > 1 and n.input[1] == name]
    if len(readers) != 1:
        raise ValueError("%d %s nodes read %s" % (len(readers), op, name))
    if name not in inits:
        raise ValueError("the %s weight %s is not a float initializer" % (what, name))
    return numpy_helper.to_array(inits[name])


def held(np, name, off):
    if off > NODE_TOLERANCE:
        raise ValueError("the node for %s differs from its weight by %.3g, over %g"
                         % (name, off, NODE_TOLERANCE))


def write_matmul(np, model, name, prefix, q, s, w):
    """One grid over the builder's MatMulNBits node of `prefix`, at 4 bits in blocks of 32."""
    from onnx import numpy_helper
    g = model.graph
    inits = graph_inits(g)
    nodes = [n for n in g.node if n.op_type == "MatMulNBits"
             and n.input[1].startswith(prefix + ".MatMul.weight")]
    if len(nodes) != 1:
        raise ValueError("%d MatMulNBits nodes for %s (%s)" % (len(nodes), name, prefix))
    node = nodes[0]
    n_out, k = q.shape
    if (attr(node, "N"), attr(node, "K")) != (n_out, k):
        raise ValueError("%s is %sx%s in the graph, %sx%s in the grid"
                         % (prefix, attr(node, "N"), attr(node, "K"), n_out, k))
    held(np, name, relative(np, dequantized(np, node, inits), w))
    packed = pack4(np, q)
    old = list(node.input[1:])
    scale_type = numpy_helper.to_array(inits[node.input[2]]).dtype
    bname, sname = prefix + ".MatMul.weight_Q4G32", prefix + ".MatMul.weight_scale"
    for o in old:
        if o and used(g, o) == 1:
            drop_init(g, o)
    g.initializer.append(numpy_helper.from_array(packed, bname))
    g.initializer.append(numpy_helper.from_array(
        np.asarray(s, np.float32).astype(scale_type).reshape(n_out, k // 32), sname))
    del node.input[1:]
    node.input.extend([bname, sname])
    set_attr(node, "bits", 4)
    set_attr(node, "block_size", 32)


def write_qkv(np, model, prefix, names, grids, floats):
    """An encoder layer's query, key and value grids as its packed attention weight [K, 3N]: the
    three side by side, each transposed, as the builder packs the float ones; INT4 in blocks of 32
    along K behind a DequantizeLinear, the scales at the weight's float type."""
    g = model.graph
    inits = graph_inits(g)
    weight = prefix + ".weight"
    w = weight_of(np, g, inits, "Attention", weight, "attention")
    k, n = w.shape[0], w.shape[-1] // 3
    for name, (c, x) in zip(names, grids):
        if w.shape != (k, 3 * n) or np.shape(c) != (n, k) or np.shape(x) != (n, k // 32):
            raise ValueError("%s is %s in the graph, %s's grid %s with scales %s"
                             % (weight, list(w.shape), name, list(np.shape(c)),
                                list(np.shape(x))))
    q = np.concatenate([np.asarray(c).T for c, _ in grids], axis=1)
    s = np.concatenate([np.asarray(x, np.float32).T for _, x in grids], axis=1)
    for i, name in enumerate(names):
        held(np, name, relative(np, w[:, i * n:(i + 1) * n].T, floats[i]))
    dequantize_int4(np, g, weight, q, s.astype(w.dtype), 32)


def head_block(k):
    """The output projection's MatMulNBits block: the smallest power of two of at least 16 (the
    op's least, `MatMulNBits` schema in onnxruntime 1.32) and at least `k`, one block per row."""
    block = 16
    while block < k:
        block *= 2
    return block


def in_int8(np, q, name):
    """`q` as integers, refused unless every one is in -127..127, the int8 head's range."""
    q = np.asarray(q)
    if q.size and (q.min() < -127 or q.max() > 127):
        raise ValueError("%s has integers outside int8's -127..127" % name)
    return q.astype(np.int32)


def write_head(np, model, name, prefix, q, s, w):
    """The output projection's per-row int8 grid over the builder's MatMulNBits node of
    `prefix`: 8 bits, one block per row (`head_block`, the codes past the row's width 0), one
    scale per row at the weight's scale type, the default zero point 128."""
    from onnx import numpy_helper
    g = model.graph
    inits = graph_inits(g)
    nodes = [n for n in g.node if n.op_type == "MatMulNBits"
             and n.input[1].startswith(prefix + ".MatMul.weight")]
    if len(nodes) != 1:
        raise ValueError("%d MatMulNBits nodes for %s (%s)" % (len(nodes), name, prefix))
    node = nodes[0]
    n_out, k = np.shape(q)
    s = np.asarray(s, np.float32).reshape(-1)
    if (attr(node, "N"), attr(node, "K")) != (n_out, k) or s.shape != (n_out,):
        raise ValueError("%s is %sx%s in the graph, %sx%s with %d scales in the grid"
                         % (prefix, attr(node, "N"), attr(node, "K"), n_out, k, s.size))
    held(np, name, relative(np, dequantized(np, node, inits), w))
    block = head_block(k)
    codes = np.full((n_out, block), 128, np.uint8)
    codes[:, :k] = (in_int8(np, q, "the output projection") + 128).astype(np.uint8)
    scale_type = numpy_helper.to_array(inits[node.input[2]]).dtype
    bname, sname = prefix + ".MatMul.weight_Q8_rows", prefix + ".MatMul.weight_scale"
    for o in list(node.input[1:]):
        if o and used(g, o) == 1:
            drop_init(g, o)
    g.initializer.append(numpy_helper.from_array(codes.reshape(n_out, 1, block), bname))
    g.initializer.append(numpy_helper.from_array(s.astype(scale_type).reshape(n_out, 1), sname))
    del node.input[1:]
    node.input.extend([bname, sname])
    set_attr(node, "bits", 8)
    set_attr(node, "block_size", block)


def int8_rows(np, w, scale_type):
    """`w` (rows, cols) rounded to nearest on int8 with one symmetric scale per row, its largest
    value over 127 at `scale_type` (1 for a row of zeros), codes -127..127: (codes, scales)."""
    f = np.asarray(w, np.float32)
    scale = (np.abs(f).max(axis=1) / np.float32(127)).astype(scale_type)
    scale[scale == 0] = 1
    q = np.clip(np.rint(f / scale.astype(np.float32)[:, None]), -127, 127).astype(np.int32)
    return q, scale


def nearest_head(np, model):
    """The decoder's output projection replaced by its embedding table rounded to nearest on the
    per-row int8 grid (`int8_rows`, `write_head`): the table is the checkpoint's tied weight,
    which the builder's own projection is a 4-bit rounding of. Returns a report."""
    from onnx import numpy_helper
    g = model.graph
    inits = graph_inits(g)
    head = head_of(g)
    if head is None or head.op_type != "MatMulNBits" or TABLE not in inits:
        raise ValueError("the decoder has no MatMulNBits output projection and %s to round"
                         % TABLE)
    table = numpy_helper.to_array(inits[TABLE])
    scale_type = numpy_helper.to_array(inits[head.input[2]]).dtype
    q, scale = int8_rows(np, table, scale_type)
    prefix = head.input[1].split(".MatMul.weight")[0]
    write_head(np, model, "proj_out", prefix, q, scale, table)
    back = q * scale.astype(np.float32)[:, None]
    return {"rows": int(q.shape[0]), "block_size": head_block(q.shape[1]),
            "moved": relative(np, back, table)}


def write_bias(np, models, name, value, report):
    from onnx import numpy_helper
    where, prefix = onnx_name(name)
    g = models[where].graph
    inits = graph_inits(g)
    packed = prefix.endswith(".attn.qkv_proj")
    key = prefix + (".bias" if packed else ".Add.bias")
    if key not in inits:
        if name.endswith("k_proj") and not packed:
            report["dropped_biases"].append(name)
            return
        raise ValueError("no bias %s in %s for %s" % (key, where, name))
    old = numpy_helper.to_array(inits[key])
    value = np.asarray(value, np.float32).reshape(-1)
    if packed:
        # The packed bias is q's, k's and v's side by side (`builders/base.py:3499-3501`, `5341`).
        n = value.size
        if old.shape != (3 * n,):
            raise ValueError("the packed bias %s is %s, where %s takes %d of 3 x %d"
                             % (key, list(old.shape), name, n, n))
        i = QKV.index(name.rsplit(".", 1)[1])
        new = old.copy()
        new[i * n:(i + 1) * n] = value.astype(old.dtype)
    elif old.shape != value.shape:
        raise ValueError("the bias %s is %s, %s's %s" % (key, list(old.shape), name,
                                                         list(value.shape)))
    else:
        new = value.astype(old.dtype)
    inits[key].CopyFrom(numpy_helper.from_array(new, key))
    report["biases"].append(name)


def reset_norms(np, model, where, layers, norms, report):
    from onnx import numpy_helper
    inits = graph_inits(model.graph)
    for layer in range(layers):
        for norm in norms:
            for part, fill in (("weight", 1.0), ("bias", 0.0)):
                key = "model.layers.%d.%s.%s" % (layer, norm, part)
                if key not in inits:
                    raise ValueError("no %s in the %s" % (key, where))
                t = numpy_helper.to_array(inits[key])
                inits[key].CopyFrom(numpy_helper.from_array(np.full_like(t, fill), key))
            report["norms"].append("%s:model.layers.%d.%s" % (where, layer, norm))


def write_int4(np, models, grids, biases, floats, layers, encoder_layers=0):
    """`grids` ({name: (codes, scales)}) and `biases` ({name: values}) written over the builder's
    nodes in `models` ({"encoder": ModelProto, "decoder": ModelProto}); `floats` the checkpoint's
    unfolded weights, to check each node is the one its name says; `layers` and `encoder_layers`
    the decoder's and the encoder's layer counts, whose folded LayerNorms are set to identity.
    Returns a report."""
    report = {"written": [], "biases": [], "norms": [], "dropped_biases": []}
    packed = {}
    for name, (q, s) in sorted(grids.items()):
        where, prefix = onnx_name(name)
        if prefix.endswith(".attn.qkv_proj"):
            packed.setdefault(prefix, {})[name.rsplit(".", 1)[1]] = name
            continue
        if name == "proj_out":
            write_head(np, models[where], name, prefix, q, s, floats[name])
        else:
            write_matmul(np, models[where], name, prefix, q, s, floats[name])
        report["written"].append(name)
    for prefix, parts in sorted(packed.items()):
        if sorted(parts) != sorted(QKV):
            raise ValueError("grids for %s of %s, where its packed weight takes %s"
                             % (", ".join(sorted(parts)), prefix, ", ".join(QKV)))
        names = [parts[p] for p in QKV]
        write_qkv(np, models["encoder"], prefix, names, [grids[n] for n in names],
                  [floats[n] for n in names])
        report["written"] += names
    if any(n.startswith("encoder.layers.") for n in grids) and encoder_layers < 1:
        raise ValueError("encoder layers' grids with no encoder layer count to reset the "
                         "LayerNorms folded into them by")
    if packed:
        # DequantizeLinear's INT4 and block_size are opset 21's.
        default_opset(models["encoder"], 21)
    for name, value in sorted(biases.items()):
        write_bias(np, models, name, value, report)
    reset_norms(np, models["decoder"], "decoder", layers, FOLDED_NORMS, report)
    if encoder_layers:
        reset_norms(np, models["encoder"], "encoder", encoder_layers, ENCODER_FOLDED_NORMS,
                    report)
    return report


def head_storage_error(np, models, grids):
    """How far the output projection the saved graph holds is from the trained grid itself: its
    codes times the float32 row scales the tuning made. 0 where the graph keeps float32 scales;
    a graph whose scales are float16 stores each one rounded (`write_head`), which `read_back`,
    comparing with what was written, does not see. None where there is no head grid."""
    if "proj_out" not in grids:
        return None
    q, s = grids["proj_out"]
    where, prefix = onnx_name("proj_out")
    g = models[where].graph
    inits = graph_inits(g)
    node = next((n for n in g.node if n.op_type == "MatMulNBits"
                 and n.input[1] == prefix + ".MatMul.weight_Q8_rows"), None)
    if node is None:
        raise ValueError("proj_out is not the 8-bit MatMulNBits it was written as")
    got = dequantized(np, node, inits)
    want = np.asarray(q, np.float64) * np.asarray(s, np.float32).astype(np.float64).reshape(-1, 1)
    return float(np.abs(got - want).max())


def read_back(np, models, grids):
    """Every written weight, read again from the saved graphs, against its grid as written
    (its scales at the graph's own scale type): the largest difference over all of them."""
    from onnx import numpy_helper
    worst = 0.0
    for name, (q, s) in grids.items():
        where, prefix = onnx_name(name)
        g = models[where].graph
        inits = graph_inits(g)
        # In float64, as `dequantized` computes: a code times a float16 or float32 scale is
        # exact there, so a grid written as it is reads back with no difference at all.
        codes, scales = np.asarray(q, np.float64), np.asarray(s, np.float32)
        if name == "proj_out":
            node = next((n for n in g.node if n.op_type == "MatMulNBits"
                         and n.input[1] == prefix + ".MatMul.weight_Q8_rows"), None)
            if node is None or attr(node, "bits") != 8:
                raise ValueError("%s is not the 8-bit MatMulNBits it was written as" % name)
            got = dequantized(np, node, inits)
            stored = numpy_helper.to_array(inits[node.input[2]]).dtype
            want = codes * scales.astype(stored).astype(np.float64).reshape(-1, 1)
        elif prefix.endswith(".attn.qkv_proj"):
            packed, scale_type = dequantized_int4(np, g, inits, prefix + ".weight")
            n = packed.shape[1] // 3
            i = QKV.index(name.rsplit(".", 1)[1])
            got = packed[:, i * n:(i + 1) * n].T
            want = codes * np.repeat(scales.astype(scale_type).astype(np.float64), 32, axis=1)
        else:
            node = next(n for n in g.node if n.op_type == "MatMulNBits"
                        and n.input[1] == prefix + ".MatMul.weight_Q4G32")
            got = dequantized(np, node, inits)
            want = codes * np.repeat(scales.astype(
                np.float16 if inits[node.input[2]].data_type == 10 else np.float32).astype(
                np.float64), 32, axis=1)
        if got.shape != want.shape:
            raise ValueError("%s reads back as %s, its grid is %s"
                             % (name, list(got.shape), list(want.shape)))
        off = float(np.abs(got - want).max())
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


def nearest_int4(np, model):
    """Each packed `Attention`'s float weight rounded to nearest on int4, behind a
    DequantizeLinear (`dequantize_int4`): in symmetric blocks of 32 along its input axis, each
    scale its block's largest value over 7 at the weight's float type. A weight a DequantizeLinear
    of int4 already gives is left as it is. Returns a report."""
    from onnx import numpy_helper
    g = model.graph
    inits = graph_inits(g)
    report = {"attention": [], "max_moved": 0.0}
    found = [node.input[1] for node in g.node
             if node.op_type == "Attention" and node.domain == "com.microsoft"]
    for name in found:
        if name not in inits:
            if int4_made(g, inits, name):
                continue
            raise ValueError("the attention weight %s is neither an initializer nor int4" % name)
        w = numpy_helper.to_array(inits[name])
        f = w.astype(np.float32)
        if w.ndim != 2 or w.shape[0] % 32:
            raise ValueError("the attention weight %s is %s, not [K, 3N] with K in blocks "
                             "of 32" % (name, list(w.shape)))
        # (K / 32, 32, 3N): a scale per block of 32 along K, for each column.
        parts = f.reshape(w.shape[0] // 32, 32, w.shape[1])
        amax, shape = np.abs(parts).max(axis=1), (w.shape[0] // 32, 1, -1)
        scale = (amax / np.float32(7)).astype(w.dtype)
        scale[scale == 0] = 1
        # Each scale is its largest value over 7, but a float16 scale small enough to be
        # subnormal rounds by up to half its step, which can put a code past 7.
        q = np.clip(np.rint(parts / scale.astype(np.float32).reshape(shape)), -8, 7)
        back = (q * scale.astype(np.float32).reshape(shape)).reshape(w.shape)
        dequantize_int4(np, g, name, q.reshape(w.shape).astype(np.int8), scale, 32)
        report["attention"].append(name)
        report["max_moved"] = max(report["max_moved"], relative(np, back, f))
    if report["attention"]:
        # DequantizeLinear's INT4 and block_size are opset 21's.
        default_opset(model, 21)
    return report


def float_weight(graph, inits, name):
    """Whether `name` is a float initializer, or one `half_floats` casts to float32."""
    if name in inits:
        return True
    maker = producer_of(graph, name)
    return maker is not None and maker.op_type == "Cast" and maker.input[0] in inits


def int4_inventory(model):
    """What a graph holds its weights as: its `MatMulNBits` nodes but the output projection and
    how many are 4-bit in blocks of 32; the output projection's (the node giving `logits`) bits
    and blocks per row; its packed `Attention` nodes and how many read their weight from a
    DequantizeLinear of int4; its `Conv` nodes and how many read a float weight (an initializer
    or `half_floats`' Cast of one); its token lookups (`GatherBlockQuantized`), each with its
    bits and whether it reads the output projection's own bytes and scales; whether the float
    token table is still in it; the `MatMul` and `Gemm` nodes whose weight is a float tensor of
    the graph's own; and every DequantizeLinear but those giving an attention weight."""
    g = model.graph
    inits = graph_inits(g)
    report = dict.fromkeys(("matmul", "matmul_int4", "attention", "attention_int4", "conv",
                            "conv_float", "float_matmul"), 0)
    # The float token table, still in the graph (`half_floats` stores it as TABLE/float16).
    report["float_table"] = int(TABLE in inits or TABLE + "/float16" in inits)
    report.update(head=None, lookups=[], other_dequantize=[])
    head = head_of(g)
    if head is not None and head.op_type == "MatMulNBits":
        k, block = attr(head, "K"), attr(head, "block_size")
        report["head"] = {"bits": attr(head, "bits"), "block_size": block,
                          "blocks": -(-k // block), "K": k}
    attention_weights = set()
    for node in g.node:
        if node.op_type == "MatMulNBits" and node is not head:
            report["matmul"] += 1
            report["matmul_int4"] += int(attr(node, "bits") == 4 and attr(node, "block_size") == 32)
        elif node.op_type == "Attention" and node.domain == "com.microsoft":
            report["attention"] += 1
            report["attention_int4"] += int(int4_made(g, inits, node.input[1]))
            attention_weights.add(node.input[1])
        elif node.op_type == "Conv":
            report["conv"] += 1
            report["conv_float"] += int(float_weight(g, inits, node.input[1]))
        elif node.op_type in ("MatMul", "Gemm") and float_weight(g, inits, node.input[1]):
            report["float_matmul"] += 1
        elif node.op_type == "GatherBlockQuantized":
            scales = producer_of(g, node.input[2])
            reads = (head is not None and node.input[0] == head.input[1] and scales is not None
                     and scales.input[0] == head.input[2])
            report["lookups"].append({"bits": attr(node, "bits"), "reads_head": bool(reads)})
    for node in g.node:
        if node.op_type == "DequantizeLinear" and node.output[0] not in attention_weights:
            report["other_dequantize"].append(node.output[0])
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
