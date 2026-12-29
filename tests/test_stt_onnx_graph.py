"""`stt_onnx_graph`: the rewrites of onnxruntime-genai's Whisper build, on small graphs of the
builder's shape, run with onnxruntime where it is installed."""

from __future__ import annotations

from typing import Any

import pytest

from litetune import stt_onnx_graph
from litetune.stt_litert import _filled

VOCAB, WIDTH = 64, 96
TABLE = "decoder.embed_tokens.weight"
FOLDED = ("self_attn_layernorm", "cross_attn_layernorm", "post_attention_layernorm")


@pytest.fixture
def g() -> dict[str, Any]:
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    scope: dict[str, Any] = {}
    exec(_filled(stt_onnx_graph.GRAPH_SOURCE, stt_onnx_graph.GRAPH_FILLED), scope)
    return scope


def _quantized(np: Any, w: Any, bits: int, zp: bool) -> tuple[Any, Any, Any]:
    """`w` (N, K) on MatMulNBits' grid, blocks of 32: (bytes (N, K/32, blob), scales (N, K/32),
    zero points (N, K/32) or None for the symmetric default)."""
    n, k = w.shape
    blocks = w.reshape(n, k // 32, 32)
    top = 2**bits - 1
    if zp:
        lo, hi = blocks.min(-1), blocks.max(-1)
        scale = (hi - lo) / top
        z = np.clip(np.round(-lo / scale), 0, top).astype(np.int32)
    else:
        scale = np.abs(blocks).max(-1) / (2 ** (bits - 1) - 1)
        z = np.full(scale.shape, 2 ** (bits - 1), np.int32)
    codes = np.clip(np.round(blocks / scale[..., None]) + z[..., None], 0, top).astype(np.uint8)
    if bits == 4:
        codes = (codes[..., 0::2] | (codes[..., 1::2] << 4)).astype(np.uint8)
    return codes, scale.astype(np.float32), (z.astype(np.uint8) if zp else None)


def _decoder(
    np: Any, table: Any, head: str, bits: int = 8, zp: bool = True, half: bool = False
) -> Any:
    """ids -> Gather(table) -> `embedded` -> the output projection -> `logits`; the projection a
    float MatMul of table^T (`head="float"`) or a MatMulNBits of the table's quantization.
    `half`: the table stored float16 and its rows cast to float32 for the projection."""
    from onnx import TensorProto, helper, numpy_helper

    inits = [numpy_helper.from_array(table.astype(np.float16) if half else table, TABLE)]
    nodes = [helper.make_node("Gather", [TABLE, "ids"], ["embedded"], axis=0, name="lookup")]
    rows = "embedded"
    if half:
        rows = "embedded_f32"
        nodes.append(helper.make_node("Cast", ["embedded"], [rows], to=TensorProto.FLOAT))
    if head == "float":
        inits.append(numpy_helper.from_array(np.ascontiguousarray(table.T), "lm_head.weight"))
        nodes.append(helper.make_node("MatMul", ["embedded", "lm_head.weight"], ["logits"]))
    else:
        b, s, z = _quantized(np, table, bits, zp)
        names = ["lm_head.MatMul.weight_Q", "lm_head.MatMul.weight_scale"]
        inits += [numpy_helper.from_array(b, names[0]), numpy_helper.from_array(s, names[1])]
        if z is not None:
            if bits == 4:
                z = (z[:, 0::2] | (z[:, 1::2] << 4)).astype(np.uint8)
            names.append("lm_head.MatMul.weight_zp")
            inits.append(numpy_helper.from_array(z, names[2]))
        nodes.append(
            helper.make_node(
                "MatMulNBits",
                [rows, *names],
                ["logits"],
                domain="com.microsoft",
                K=WIDTH,
                N=VOCAB,
                bits=bits,
                block_size=32,
                name="lm_head.MatMul",
            )
        )
    graph = helper.make_graph(
        nodes,
        "decoder",
        [helper.make_tensor_value_info("ids", TensorProto.INT64, [1, 3])],
        [
            helper.make_tensor_value_info("logits", TensorProto.FLOAT, None),
            helper.make_tensor_value_info(
                "embedded", TensorProto.FLOAT16 if half else TensorProto.FLOAT, None
            ),
        ],
        inits,
    )
    return helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
    )


def _run(model: Any, ids: Any) -> tuple[Any, Any]:
    ort = pytest.importorskip("onnxruntime")

    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    logits, embedded = session.run(["logits", "embedded"], {"ids": ids})
    return logits, embedded


def _table(np: Any) -> Any:
    return np.random.default_rng(0).standard_normal((VOCAB, WIDTH)).astype(np.float32)


IDS = [[3, 17, 63]]


def test_a_float_projection_becomes_the_lookups_table_and_the_table_goes(g):
    import numpy as np

    table = _table(np)
    model = _decoder(np, table, "float")
    before = _run(model, np.array(IDS))
    report = g["share_table"](np, model)
    after = _run(model, np.array(IDS))

    assert report["kind"] == "float"
    assert report["table_bytes"] == table.nbytes
    assert TABLE not in {t.name for t in model.graph.initializer}
    np.testing.assert_array_equal(after[1], before[1])
    np.testing.assert_array_equal(after[0], before[0])


def test_a_float_projection_that_is_not_the_table_is_refused(g):
    import numpy as np

    table = _table(np)
    model = _decoder(np, table, "float")
    other = table.copy()
    other[5, 7] += 1.0
    from onnx import numpy_helper

    inits = {t.name: t for t in model.graph.initializer}
    inits[TABLE].CopyFrom(numpy_helper.from_array(other, TABLE))
    with pytest.raises(ValueError, match="not the embedding table"):
        g["share_table"](np, model)


@pytest.mark.parametrize(
    ("bits", "zp", "half"),
    [(8, True, False), (8, False, False), (4, True, False), (4, False, False), (8, True, True)],
)
def test_a_quantized_projection_is_looked_up_on_its_own_blocks(g, bits, zp, half):
    """`half`: a float16 table beside the projection's float32 scales; the lookup's rows keep
    the table's type."""
    import numpy as np

    table = _table(np)
    model = _decoder(np, table, "nbits", bits=bits, zp=zp, half=half)
    head = next(n for n in model.graph.node if n.op_type == "MatMulNBits")
    inits = {t.name: t for t in model.graph.initializer}
    rows = g["dequantized"](np, head, inits)
    before = _run(model, np.array(IDS))
    report = g["share_table"](np, model)
    after = _run(model, np.array(IDS))

    assert report["kind"] == "quantized"
    assert (report["bits"], report["block_size"]) == (bits, 32)
    stored = table.astype(np.float16) if half else table
    assert report["moved"] == pytest.approx(g["relative"](np, rows, stored))
    assert TABLE not in {t.name for t in model.graph.initializer}
    assert [n.op_type for n in model.graph.node].count("GatherBlockQuantized") == 1
    # The lookup now gives the projection's own rows, and the projection is untouched.
    assert after[1].dtype == (np.float16 if half else np.float32)
    tol = 2e-3 if half else 1e-6
    np.testing.assert_allclose(after[1][0], rows[IDS[0]], rtol=tol, atol=tol)
    np.testing.assert_allclose(after[0], after[1] @ rows.T, rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(before[0], before[1] @ rows.T, rtol=1e-4, atol=1e-3)


def test_a_quantized_projection_far_from_the_table_is_refused(g):
    import numpy as np

    table = _table(np)
    model = _decoder(np, table, "nbits")
    from onnx import numpy_helper

    inits = {t.name: t for t in model.graph.initializer}
    inits[TABLE].CopyFrom(numpy_helper.from_array(_table(np)[::-1].copy(), TABLE))
    with pytest.raises(ValueError, match="differs from the embedding table"):
        g["share_table"](np, model)


def test_a_trained_projection_is_looked_up_however_far_it_moved(g):
    import numpy as np

    table = _table(np)
    model = _decoder(np, table, "nbits")
    from onnx import numpy_helper

    inits = {t.name: t for t in model.graph.initializer}
    inits[TABLE].CopyFrom(numpy_helper.from_array(_table(np)[::-1].copy(), TABLE))
    # The builder's table is the checkpoint's weight; the trained projection is far from both.
    report = g["share_table"](np, model, written=_table(np)[::-1].copy())
    assert report["moved"] > g["TIED_TOLERANCE"]
    assert [n.op_type for n in model.graph.node].count("GatherBlockQuantized") == 1


def test_a_trained_projection_beside_a_table_that_is_not_the_checkpoints_is_refused(g):
    import numpy as np

    table = _table(np)
    model = _decoder(np, table, "nbits")
    with pytest.raises(ValueError, match="embedding table differs from the checkpoint"):
        g["share_table"](np, model, written=table[::-1].copy())


def test_a_second_reader_of_the_table_is_refused(g):
    import numpy as np
    from onnx import helper

    model = _decoder(np, _table(np), "float")
    model.graph.node.append(helper.make_node("Identity", [TABLE], ["again"], name="again"))
    with pytest.raises(ValueError, match="more than the embedding lookup"):
        g["share_table"](np, model)


@pytest.mark.parametrize(
    ("name", "where"),
    [
        ("proj_out", ("decoder", "lm_head")),
        ("decoder.layers.3.fc1", ("decoder", "model.layers.3.mlp.fc1")),
        ("decoder.layers.0.fc2", ("decoder", "model.layers.0.mlp.fc2")),
        ("decoder.layers.1.self_attn.q_proj", ("decoder", "model.layers.1.attn.q_proj")),
        ("decoder.layers.1.self_attn.out_proj", ("decoder", "model.layers.1.attn.o_proj")),
        ("decoder.layers.2.encoder_attn.q_proj", ("decoder", "model.layers.2.cross_attn.q_proj")),
        (
            "decoder.layers.2.encoder_attn.out_proj",
            ("decoder", "model.layers.2.cross_attn.o_proj"),
        ),
        ("decoder.layers.2.encoder_attn.k_proj", ("encoder", "model.layers.2.attn.cross.k_proj")),
        ("decoder.layers.2.encoder_attn.v_proj", ("encoder", "model.layers.2.attn.cross.v_proj")),
    ],
)
def test_each_tuned_weight_has_the_builders_name(g, name, where):
    assert g["onnx_name"](name) == where


@pytest.mark.parametrize("name", ["encoder.layers.0.fc1", "decoder.layers.0.self_attn", "lm"])
def test_a_weight_the_builder_does_not_name_is_refused(g, name):
    with pytest.raises(ValueError, match="no builder name"):
        g["onnx_name"](name)


def _layer(np: Any, rng: Any) -> tuple[Any, dict[str, Any]]:
    """A decoder of one layer whose q (with a bias) and k (without) projections are the builder's
    8-bit MatMulNBits; and the folded LayerNorms' parameters."""
    from onnx import TensorProto, helper, numpy_helper

    weights = {p: rng.standard_normal((64, WIDTH)).astype(np.float32) for p in ("q", "k")}
    inits = []
    nodes = []
    for p, w in weights.items():
        prefix = f"model.layers.0.attn.{p}_proj"
        b, s, z = _quantized(np, w, 8, True)
        names = [prefix + ".MatMul.weight_Q8", prefix + ".MatMul.weight_scale"]
        names.append(prefix + ".MatMul.weight_zp")
        inits += [
            numpy_helper.from_array(b, names[0]),
            numpy_helper.from_array(s, names[1]),
            numpy_helper.from_array(z, names[2]),
        ]
        out = f"{p}_out"
        nodes.append(
            helper.make_node(
                "MatMulNBits",
                ["x", *names],
                [out if p == "k" else "q_mm"],
                domain="com.microsoft",
                K=WIDTH,
                N=64,
                bits=8,
                block_size=32,
                name=prefix + ".MatMul",
            )
        )
        if p == "q":
            inits.append(numpy_helper.from_array(np.zeros(64, np.float32), prefix + ".Add.bias"))
            nodes.append(helper.make_node("Add", ["q_mm", prefix + ".Add.bias"], ["q_out"]))
    for norm in FOLDED:
        for part, value in (("weight", 2.0), ("bias", 0.5)):
            inits.append(
                numpy_helper.from_array(
                    np.full(WIDTH, value, np.float32), f"model.layers.0.{norm}.{part}"
                )
            )
    graph = helper.make_graph(
        nodes,
        "decoder",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, WIDTH])],
        [
            helper.make_tensor_value_info("q_out", TensorProto.FLOAT, None),
            helper.make_tensor_value_info("k_out", TensorProto.FLOAT, None),
        ],
        inits,
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
    )
    return model, weights


def _grid(np: Any, rng: Any, w: Any) -> tuple[Any, Any]:
    """int4 codes in [-8, 7] and a scale per block of 32, near `w`."""
    s = np.abs(w.reshape(w.shape[0], -1, 32)).max(-1) / 7
    q = np.clip(np.round(w / np.repeat(s, 32, axis=1)), -8, 7).astype(np.int32)
    return q, s.astype(np.float32)


def test_the_tuned_int4_weights_and_biases_are_what_the_graph_computes(g):
    import numpy as np

    ort = pytest.importorskip("onnxruntime")

    rng = np.random.default_rng(1)
    model, weights = _layer(np, rng)
    grids = {f"decoder.layers.0.self_attn.{p}_proj": _grid(np, rng, w) for p, w in weights.items()}
    bias = rng.standard_normal(64).astype(np.float32)
    biases = {"decoder.layers.0.self_attn.q_proj": bias, "decoder.layers.0.self_attn.k_proj": bias}
    floats = {f"decoder.layers.0.self_attn.{p}_proj": w for p, w in weights.items()}
    report = g["write_int4"](np, {"decoder": model}, grids, biases, floats, 1)

    x = rng.standard_normal((1, WIDTH)).astype(np.float32)
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    q_out, k_out = session.run(["q_out", "k_out"], {"x": x})
    for out, p, b in ((q_out, "q", bias), (k_out, "k", 0.0)):
        q, s = grids[f"decoder.layers.0.self_attn.{p}_proj"]
        want = x @ (q * np.repeat(s, 32, axis=1)).T + b
        np.testing.assert_allclose(out, want, rtol=1e-4, atol=1e-4)
    assert sorted(report["written"]) == sorted(grids)
    assert report["biases"] == ["decoder.layers.0.self_attn.q_proj"]
    assert report["dropped_biases"] == ["decoder.layers.0.self_attn.k_proj"]
    assert g["read_back"](np, {"decoder": model}, grids) == 0.0
    # A scale that is not a number is refused, not dropped by the maximum.
    q, s = grids["decoder.layers.0.self_attn.q_proj"]
    nan = s.copy()
    nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="not finite"):
        g["read_back"](
            np, {"decoder": model}, {**grids, "decoder.layers.0.self_attn.q_proj": (q, nan)}
        )
    # A grid the graph does not hold reads back by as much as it differs.
    name = "decoder.layers.0.self_attn.q_proj"
    q, s = grids[name]
    moved = {**grids, name: (q, s * 1.5)}
    assert g["read_back"](np, {"decoder": model}, moved) == pytest.approx(
        float(np.abs(q * np.repeat(s * 0.5, 32, axis=1)).max()), rel=1e-5
    )
    from onnx import numpy_helper

    inits = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    for norm in FOLDED:
        assert (inits[f"model.layers.0.{norm}.weight"] == 1).all()
        assert (inits[f"model.layers.0.{norm}.bias"] == 0).all()
    assert not any(name.endswith("weight_zp") or name.endswith("_Q8") for name in inits)


def test_a_node_whose_values_are_not_its_weights_is_refused(g):
    import numpy as np

    rng = np.random.default_rng(2)
    model, weights = _layer(np, rng)
    name = "decoder.layers.0.self_attn.q_proj"
    grids = {name: _grid(np, rng, weights["q"])}
    with pytest.raises(ValueError, match="differs from its weight"):
        g["write_int4"](np, {"decoder": model}, grids, {}, {name: weights["k"]}, 1)


def test_a_missing_bias_other_than_an_attention_keys_is_refused(g):
    import numpy as np

    rng = np.random.default_rng(3)
    model, _ = _layer(np, rng)
    with pytest.raises(ValueError, match="no bias"):
        g["write_int4"](np, {"decoder": model}, {}, {"decoder.layers.0.fc1": np.zeros(64)}, {}, 1)


def test_a_layer_without_its_folded_norms_is_refused(g):
    import numpy as np

    rng = np.random.default_rng(4)
    model, _ = _layer(np, rng)
    with pytest.raises(ValueError, match="no model.layers.1"):
        g["write_int4"](np, {"decoder": model}, {}, {}, {}, 2)


def test_int4_codes_pack_as_matmulnbits_reads_them(g):
    import numpy as np

    q = np.arange(-8, 8, dtype=np.int32).repeat(4).reshape(2, 32)
    packed = g["pack4"](np, q)
    assert packed.shape == (2, 1, 16)
    assert (g["unpack"](np, packed, 4, 2, 32) - 8 == q).all()
    # -8 and -7 side by side: the first in the low nibble.
    assert g["pack4"](np, np.array([[-8, -7] * 16]))[0, 0, 0] == 0x10


# --- the encoder's attention at int8, and float16 storage ----------------------------------------

HEADS, SEQ = 4, 6


def _encoder(np: Any, k: int = WIDTH, dtype: Any = None) -> tuple[Any, Any]:  # noqa: D401
    """x -> Attention(com.microsoft, packed weight [K, 3K], bias) -> `out`, the builder's encoder
    attention; and the float weight."""
    from onnx import TensorProto, helper, numpy_helper

    w = np.random.default_rng(5).standard_normal((k, 3 * k)).astype(dtype or np.float32) * 0.1
    b = np.zeros(3 * k, dtype or np.float32)
    elem = TensorProto.FLOAT16 if dtype == np.float16 else TensorProto.FLOAT
    graph = helper.make_graph(
        [
            helper.make_node(
                "Attention",
                ["x", "model.layers.0.attn.qkv_proj.weight", "model.layers.0.attn.qkv_proj.bias"],
                ["out"],
                domain="com.microsoft",
                num_heads=HEADS,
                name="attn",
            )
        ],
        "encoder",
        [helper.make_tensor_value_info("x", elem, [1, SEQ, k])],
        [helper.make_tensor_value_info("out", elem, None)],
        [
            numpy_helper.from_array(w, "model.layers.0.attn.qkv_proj.weight"),
            numpy_helper.from_array(b, "model.layers.0.attn.qkv_proj.bias"),
        ],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)],
    )
    return model, w


def _out(model: Any, x: Any) -> Any:
    ort = pytest.importorskip("onnxruntime")

    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    return session.run(["out"], {"x": x})[0]


def test_the_encoders_attention_weight_is_stored_int8_and_computes_as_its_blocks(g):
    import numpy as np
    from onnx import numpy_helper

    model, w = _encoder(np)
    x = np.random.default_rng(6).standard_normal((1, SEQ, WIDTH)).astype(np.float32)
    before = _out(model, x)
    report = g["int8_attention"](np, model)
    after = _out(model, x)

    name = "model.layers.0.attn.qkv_proj.weight"
    assert (report["attention"], report["int8"], report["written"]) == (1, 1, [name])
    inits = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    assert name not in inits
    q, s = inits[name + "/int8"], inits[name + "/scale"]
    assert q.dtype == np.int8 and q.shape == w.shape and s.shape == (WIDTH // 32, 3 * WIDTH)
    blocks = w.reshape(-1, 32, 3 * WIDTH)
    np.testing.assert_allclose(s, np.abs(blocks).max(axis=1) / 127, rtol=1e-6)
    np.testing.assert_array_equal(q, np.round(blocks / s[:, None, :]).reshape(w.shape))
    assert q.max() == 127 and q.min() == -127
    back = (q.reshape(-1, 32, 3 * WIDTH) * s[:, None, :]).reshape(w.shape)
    assert report["max_moved"] == pytest.approx(g["relative"](np, back, w))
    assert report["max_moved"] < 0.01
    dq = next(n for n in model.graph.node if n.op_type == "DequantizeLinear")
    assert g["attr"](dq, "block_size") == 32 and g["attr"](dq, "axis") == 0
    assert max(o.version for o in model.opset_import if o.domain in ("", "ai.onnx")) >= 21
    assert g["relative"](np, after, before) < 0.02
    # Again: the weight is counted as int8 and nothing is written twice.
    again = g["int8_attention"](np, model)
    assert (again["attention"], again["int8"], again["written"]) == (1, 1, [])
    np.testing.assert_array_equal(_out(model, x), after)


def test_a_float16_attention_weight_keeps_float16_scales(g):
    import numpy as np
    from onnx import numpy_helper

    model, _ = _encoder(np, dtype=np.float16)
    g["int8_attention"](np, model)
    inits = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    assert inits["model.layers.0.attn.qkv_proj.weight/scale"].dtype == np.float16


def test_an_attention_weight_off_the_blocks_of_32_is_refused(g):
    import numpy as np

    model, _ = _encoder(np, k=40)
    with pytest.raises(ValueError, match="not \\[K, 3N\\] with K in blocks of 32"):
        g["int8_attention"](np, model)


def test_an_attention_weight_some_other_node_makes_is_refused(g):
    import numpy as np
    from onnx import helper

    model, _ = _encoder(np)
    name = "model.layers.0.attn.qkv_proj.weight"
    for t in list(model.graph.initializer):
        if t.name == name:
            t.name = "raw"
    model.graph.node.insert(0, helper.make_node("Identity", ["raw"], [name]))
    with pytest.raises(ValueError, match="neither an initializer nor int8"):
        g["int8_attention"](np, model)


def test_an_attention_weight_int8_cannot_hold_is_refused(g):
    import numpy as np

    moved = g["int8_attention"](np, _encoder(np)[0])["max_moved"]
    g["ATTENTION_TOLERANCE"] = moved * 1.01
    assert g["int8_attention"](np, _encoder(np)[0])["int8"] == 1
    g["ATTENTION_TOLERANCE"] = moved * 0.99
    with pytest.raises(ValueError, match="from the float one, over"):
        g["int8_attention"](np, _encoder(np)[0])


def test_an_attention_weight_a_dequantize_of_other_than_int8_makes_is_refused(g):
    import numpy as np
    from onnx import helper, numpy_helper

    model, _ = _encoder(np)
    name = "model.layers.0.attn.qkv_proj.weight"
    for t in list(model.graph.initializer):
        if t.name == name:
            model.graph.initializer.remove(t)
    codes = np.zeros((WIDTH, 3 * WIDTH), np.uint8)
    model.graph.initializer.extend(
        [numpy_helper.from_array(codes, "codes"), numpy_helper.from_array(np.float32(1), "s")]
    )
    model.graph.node.insert(0, helper.make_node("DequantizeLinear", ["codes", "s"], [name]))
    with pytest.raises(ValueError, match="neither an initializer nor int8"):
        g["int8_attention"](np, model)


ROWS = 16  # positions of 16 x 96 values: over HALF_MINIMUM


def _mixed(np: Any) -> Any:
    """x -> Add(a large float table) -> MatMulNBits (float32 scales) -> Add(a small bias)."""
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(7)
    big = rng.standard_normal((ROWS, WIDTH)).astype(np.float32)
    small = rng.standard_normal(64).astype(np.float32)
    b, s, z = _quantized(np, rng.standard_normal((64, WIDTH)).astype(np.float32), 8, True)
    names = ["fc.MatMul.weight_Q8", "fc.MatMul.weight_scale", "fc.MatMul.weight_zp"]
    graph = helper.make_graph(
        [
            helper.make_node("Add", ["x", "positions"], ["h"]),
            helper.make_node(
                "MatMulNBits",
                ["h", *names],
                ["y"],
                domain="com.microsoft",
                K=WIDTH,
                N=64,
                bits=8,
                block_size=32,
            ),
            helper.make_node("Add", ["y", "fc.bias"], ["out"]),
        ],
        "mixed",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, ROWS, WIDTH])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, None)],
        [
            numpy_helper.from_array(big, "positions"),
            numpy_helper.from_array(small, "fc.bias"),
            numpy_helper.from_array(b, names[0]),
            numpy_helper.from_array(s, names[1]),
            numpy_helper.from_array(z, names[2]),
        ],
    )
    return helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
    )


def test_floats_no_quantized_op_reads_are_stored_float16_and_computed_float32(g):
    import numpy as np
    import onnx
    from onnx import numpy_helper

    model = _mixed(np)
    x = np.random.default_rng(8).standard_normal((1, ROWS, WIDTH)).astype(np.float32)
    before = _out(model, x)
    assert g["float32_left"](model) == ["positions"]
    report = g["half_floats"](np, model)
    after = _out(model, x)

    assert report == {
        "tensors": 1,
        "bytes_before": ROWS * WIDTH * 4,
        "bytes_after": ROWS * WIDTH * 2,
    }
    inits = {t.name: t for t in model.graph.initializer}
    assert inits["positions/float16"].data_type == onnx.TensorProto.FLOAT16
    assert "positions" not in inits
    # The quantized op's scales and the bias too small for a Cast of its own stay float32.
    assert inits["fc.MatMul.weight_scale"].data_type == onnx.TensorProto.FLOAT
    assert inits["fc.bias"].data_type == onnx.TensorProto.FLOAT
    cast = next(n for n in model.graph.node if n.op_type == "Cast")
    assert g["attr"](cast, "to") == onnx.TensorProto.FLOAT and list(cast.output) == ["positions"]
    assert g["float32_left"](model) == []
    assert after.dtype == np.float32
    np.testing.assert_allclose(after, before, rtol=2e-2, atol=2e-2)
    half = numpy_helper.to_array(inits["positions/float16"])
    assert half.dtype == np.float16
    # Again: nothing left to store.
    assert g["half_floats"](np, model)["tensors"] == 0


def test_the_inputs_of_quantized_ops_are_kept_at_their_type(g):
    import numpy as np
    from onnx import helper

    model = _mixed(np)
    model_in = g["quantized_inputs"](model.graph)
    assert model_in == {"fc.MatMul.weight_Q8", "fc.MatMul.weight_scale", "fc.MatMul.weight_zp"}
    enc, _ = _encoder(np)
    g["int8_attention"](np, enc)
    name = "model.layers.0.attn.qkv_proj.weight"
    assert {name + "/int8", name + "/scale"} <= g["quantized_inputs"](enc.graph)
    gbq = helper.make_node("GatherBlockQuantized", ["data", "ids", "scales", "zp"], ["rows"])
    graph = helper.make_graph([gbq], "lookup", [], [])
    assert {"data", "scales", "zp"} <= g["quantized_inputs"](graph)


def test_the_scales_of_a_quantized_op_stay_float32_however_large(g):
    import numpy as np
    import onnx

    model, _ = _encoder(np, k=128)  # scales of 4 x 384 values: over HALF_MINIMUM
    g["int8_attention"](np, model)
    assert g["half_floats"](np, model)["tensors"] == 0
    scale = next(t for t in model.graph.initializer if t.name.endswith("/scale"))
    assert scale.data_type == onnx.TensorProto.FLOAT
    assert g["float32_left"](model) == []


@pytest.fixture
def script() -> dict[str, Any]:
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from litetune import stt_onnx

    scope: dict[str, Any] = {"__file__": "stt_onnx_script.py"}
    exec(stt_onnx._ONNX_SCRIPT.split("\nmain()\n")[0], scope)  # noqa: S102
    return scope


@pytest.mark.parametrize(
    ("provider", "precision", "attention", "storage"),
    [
        ("cpu", "fp32", False, False),
        ("cpu", "fp16", False, False),
        ("cpu", "int8", True, True),
        ("cpu", "int4", True, True),
        ("cuda", "int8", True, False),
        ("webgpu", "int4", True, False),
    ],
)
def test_int8_and_int4_folders_get_int8_attention_and_cpu_ones_float16_storage(
    script, tmp_path, provider, precision, attention, storage
):
    import numpy as np
    import onnx

    script["save"](onnx, _encoder(np)[0], str(tmp_path / "encoder.onnx"))
    script["save"](onnx, _decoder(np, _table(np), "float"), str(tmp_path / "decoder.onnx"))
    entry = {"path": str(tmp_path), "provider": provider, "precision": precision}
    record = script["rewrite"](np, entry, {}, str(tmp_path), None, None, None, None)

    assert ("encoder_attention" in record) is attention
    assert ("float16_storage" in record) is storage
    encoder = onnx.load(str(tmp_path / "encoder.onnx"))
    dequantized = [n for n in encoder.graph.node if n.op_type == "DequantizeLinear"]
    assert len(dequantized) == (1 if attention else 0)
    if storage:
        assert record["float16_storage"]["float32_left"] == []
        assert record["float16_storage"]["decoder"]["tensors"] >= 1
