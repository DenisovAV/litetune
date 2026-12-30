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
        ("encoder.layers.3.self_attn.q_proj", ("encoder", "model.layers.3.attn.qkv_proj")),
        ("encoder.layers.3.self_attn.k_proj", ("encoder", "model.layers.3.attn.qkv_proj")),
        ("encoder.layers.3.self_attn.v_proj", ("encoder", "model.layers.3.attn.qkv_proj")),
        ("encoder.layers.3.self_attn.out_proj", ("encoder", "model.layers.3.attn.o_proj")),
        ("encoder.layers.0.fc1", ("encoder", "model.layers.0.mlp.fc1")),
        ("encoder.layers.1.fc2", ("encoder", "model.layers.1.mlp.fc2")),
        ("encoder.conv1", ("encoder", "encoder.conv1")),
        ("encoder.conv2", ("encoder", "encoder.conv2")),
    ],
)
def test_each_tuned_weight_has_the_builders_name(g, name, where):
    assert g["onnx_name"](name) == where


@pytest.mark.parametrize(
    "name",
    [
        "decoder.layers.0.self_attn",
        "lm",
        "encoder.conv3",
        "encoder.layers.0.self_attn",
        "encoder.layers.0.encoder_attn.k_proj",
        "encoder.layers.0.self_attn.x_proj",
        "encoder.layers.0.fc3",
    ],
)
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
    ("provider", "precision", "storage"),
    [
        ("cpu", "fp32", False),
        ("cpu", "fp16", False),
        ("cpu", "int8", True),
        ("cpu", "int4", True),
        ("cuda", "int8", False),
        ("webgpu", "int4", False),
    ],
)
def test_int8_folders_get_int8_attention_int4_ones_int4_and_cpu_ones_float16_storage(
    script, tmp_path, provider, precision, storage
):
    import numpy as np
    import onnx

    script["save"](onnx, _encoder(np)[0], str(tmp_path / "encoder.onnx"))
    script["save"](onnx, _decoder(np, _table(np), "float"), str(tmp_path / "decoder.onnx"))
    entry = {"path": str(tmp_path), "provider": provider, "precision": precision}
    record = script["rewrite"](np, entry, None, None, None, None)

    assert ("encoder_attention" in record) is (precision == "int8")
    assert ("nearest_int4" in record) is (precision == "int4")
    assert ("int4_weights" in record) is (precision == "int4")
    assert ("float16_storage" in record) is storage
    encoder = onnx.load(str(tmp_path / "encoder.onnx"))
    inits = {t.name: t for t in encoder.graph.initializer}
    dequantized = [n for n in encoder.graph.node if n.op_type == "DequantizeLinear"]
    assert len(dequantized) == (1 if precision in ("int8", "int4") else 0)
    if dequantized:
        want = onnx.TensorProto.INT4 if precision == "int4" else onnx.TensorProto.INT8
        assert inits[dequantized[0].input[0]].data_type == want
    if precision == "int4":
        assert record["int4_weights"]["encoder"]["attention_int4"] == 1
        assert record["nearest_int4"]["attention"] == ["model.layers.0.attn.qkv_proj.weight"]
    if storage:
        assert record["float16_storage"]["float32_left"] == []
        assert record["float16_storage"]["decoder"]["tensors"] >= 1


# --- the encoder at int4 --------------------------------------------------------------------------

MEL, FRAMES, D, FF, ENC_HEADS = 8, 16, 64, 128, 2
EPS = 1e-5
SELF = "encoder.layers.0.self_attn."
CROSS_K = "decoder.layers.0.encoder_attn.k_proj"
NORMS = (
    "model.layers.0.input_layernorm",
    "model.layers.0.post_attention_layernorm",
    "model.layers.1.final_norm_layernorm",
)
QKV_W = "model.layers.0.attn.qkv_proj.weight"
QKV_B = "model.layers.0.attn.qkv_proj.bias"


def _checkpoint(np: Any, seed: int = 11) -> dict[str, Any]:
    """A one-layer Whisper encoder's weights by the checkpoint's names, their biases (none for
    the keys, as Whisper's), and the three LayerNorms by the builder's names."""
    rng = np.random.default_rng(seed)

    def r(*shape: int, scale: float = 0.2) -> Any:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    weights = {SELF + p: r(D, D) for p in ("q_proj", "k_proj", "v_proj", "out_proj")}
    weights.update(
        {
            "encoder.layers.0.fc1": r(FF, D),
            "encoder.layers.0.fc2": r(D, FF),
            "encoder.conv1": r(D, MEL, 3),
            "encoder.conv2": r(D, D, 3, scale=0.1),
            CROSS_K: r(D, D),
        }
    )
    biases = {n: r(w.shape[0], scale=0.1) for n, w in weights.items() if not n.endswith("k_proj")}
    norms = {n: (1 + r(D, scale=0.1), r(D, scale=0.1)) for n in NORMS}
    return {"weights": weights, "biases": biases, "norms": norms}


def _nbits(np: Any, w: Any, prefix: str, dtype: Any) -> tuple[list[str], list[Any]]:
    """The builder's 4-bit MatMulNBits inputs for `w` (N, K), as k_quant writes them: blocks of
    32 with zero points, two to a byte."""
    from onnx import numpy_helper

    b, s, z = _quantized(np, w, 4, True)
    z = (z[:, 0::2] | (z[:, 1::2] << 4)).astype(np.uint8)
    names = [prefix + ".MatMul.weight_Q4G32", prefix + ".MatMul.weight_scale"]
    names.append(prefix + ".MatMul.weight_zp")
    return names, [
        numpy_helper.from_array(b, names[0]),
        numpy_helper.from_array(s.astype(dtype), names[1]),
        numpy_helper.from_array(z, names[2]),
    ]


def _whisper_encoder(np: Any, ck: dict[str, Any], dtype: Any = None) -> Any:
    """The builder's int4 Whisper encoder of one layer, in its names: two convolutions, the
    packed `Attention` with a float [D, 3D] weight and a bias with a zero key slot, 4-bit
    MatMulNBits for the output projection, fc1, fc2 and the cross-attention key, and the
    LayerNorms. ReLU stands in for GELU."""
    from onnx import TensorProto, helper, numpy_helper

    dtype = dtype or np.float32
    elem = TensorProto.FLOAT16 if dtype == np.float16 else TensorProto.FLOAT
    w, b = ck["weights"], ck["biases"]

    def f(a: Any, name: str) -> Any:
        return numpy_helper.from_array(np.asarray(a).astype(dtype), name)

    qkv = np.concatenate([w[SELF + "q_proj"], w[SELF + "k_proj"], w[SELF + "v_proj"]]).T
    inits = [
        f(w["encoder.conv1"], "encoder.conv1.weight"),
        f(b["encoder.conv1"], "encoder.conv1.bias"),
        f(w["encoder.conv2"], "encoder.conv2.weight"),
        f(b["encoder.conv2"], "encoder.conv2.bias"),
        f(qkv, QKV_W),
        f(np.concatenate([b[SELF + "q_proj"], np.zeros(D), b[SELF + "v_proj"]]), QKV_B),
    ]
    for name, (gamma, beta) in ck["norms"].items():
        inits += [f(gamma, name + ".weight"), f(beta, name + ".bias")]
    nodes = [
        helper.make_node(
            "Conv",
            ["audio_features", "encoder.conv1.weight", "encoder.conv1.bias"],
            ["c1"],
            kernel_shape=[3],
            pads=[1, 1],
            strides=[1],
        ),
        helper.make_node("Relu", ["c1"], ["r1"]),
        helper.make_node(
            "Conv",
            ["r1", "encoder.conv2.weight", "encoder.conv2.bias"],
            ["c2"],
            kernel_shape=[3],
            pads=[1, 1],
            strides=[2],
        ),
        helper.make_node("Relu", ["c2"], ["r2"]),
        helper.make_node("Transpose", ["r2"], ["h0"], perm=[0, 2, 1]),
    ]

    def norm(x: str, name: str, out: str) -> None:
        nodes.append(
            helper.make_node(
                "LayerNormalization",
                [x, name + ".weight", name + ".bias"],
                [out],
                axis=-1,
                epsilon=EPS,
            )
        )

    def matmul(x: str, name: str, prefix: str, out: str, bias: bool = True) -> None:
        n, k = w[name].shape
        names, more = _nbits(np, w[name], prefix, dtype)
        inits.extend(more)
        mm = out + "_mm" if bias else out
        nodes.append(
            helper.make_node(
                "MatMulNBits",
                [x, *names],
                [mm],
                domain="com.microsoft",
                K=k,
                N=n,
                bits=4,
                block_size=32,
                name=prefix + "/MatMul_Q4",
            )
        )
        if bias:
            inits.append(f(b[name], prefix + ".Add.bias"))
            nodes.append(helper.make_node("Add", [mm, prefix + ".Add.bias"], [out]))

    norm("h0", NORMS[0], "n1")
    nodes.append(
        helper.make_node(
            "Attention",
            ["n1", QKV_W, QKV_B],
            ["att"],
            domain="com.microsoft",
            num_heads=ENC_HEADS,
            name="/model/layers.0/attn/Attention",
        )
    )
    matmul("att", SELF + "out_proj", "model.layers.0.attn.o_proj", "o")
    nodes.append(helper.make_node("Add", ["h0", "o"], ["h1"]))
    norm("h1", NORMS[1], "n2")
    matmul("n2", "encoder.layers.0.fc1", "model.layers.0.mlp.fc1", "f1")
    nodes.append(helper.make_node("Relu", ["f1"], ["f1r"]))
    matmul("f1r", "encoder.layers.0.fc2", "model.layers.0.mlp.fc2", "f2")
    nodes.append(helper.make_node("Add", ["h1", "f2"], ["h2"]))
    norm("h2", NORMS[2], "hidden_states")
    matmul("hidden_states", CROSS_K, "model.layers.0.attn.cross.k_proj", "cross_k", bias=False)
    graph = helper.make_graph(
        nodes,
        "encoder",
        [helper.make_tensor_value_info("audio_features", elem, [1, MEL, FRAMES])],
        [
            helper.make_tensor_value_info("hidden_states", elem, None),
            helper.make_tensor_value_info("cross_k", elem, None),
        ],
        inits,
    )
    return helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)],
    )


def _conv_grid(np: Any, w: Any) -> tuple[Any, Any]:
    s = (np.abs(w.reshape(w.shape[0], -1)).max(-1) / 7).astype(np.float32)
    return np.clip(np.rint(w / s[:, None, None]), -8, 7).astype(np.int32), s


def _tuned(np: Any, ck: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """What `tuned_grids` gives for `ck`: the first two LayerNorms folded into q, k, v and fc1
    (every q, k and v given a bias), each weight on its int4 grid, and tuned biases."""
    w = {n: v.copy() for n, v in ck["weights"].items()}
    b = {n: v.copy() for n, v in ck["biases"].items()}
    for norm, targets in (
        (NORMS[0], [SELF + p for p in ("q_proj", "k_proj", "v_proj")]),
        (NORMS[1], ["encoder.layers.0.fc1"]),
    ):
        gamma, beta = ck["norms"][norm]
        for name in targets:
            b[name] = b.get(name, np.zeros(D, np.float32)) + w[name] @ beta
            w[name] = w[name] * gamma[None, :]
    grids = {n: _conv_grid(np, v) if v.ndim == 3 else _grid(np, None, v) for n, v in w.items()}
    return grids, {n: (v + 0.01).astype(np.float32) for n, v in b.items()}


def _values(np: Any, grids: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for n, (q, s) in grids.items():
        q = np.asarray(q, np.float32)
        out[n] = q * s[:, None, None] if q.ndim == 3 else q * np.repeat(s, 32, axis=1)
    return out


def _reference(
    np: Any, audio: Any, w: dict[str, Any], b: dict[str, Any], norms: dict[str, Any]
) -> tuple[Any, Any]:
    """`_whisper_encoder`'s outputs in numpy, with the weights `w`, biases `b` and norms."""

    def conv(x: Any, k: Any, bias: Any, stride: int) -> Any:
        xp = np.pad(x, ((0, 0), (1, 1)))
        steps = (xp.shape[1] - 3) // stride + 1
        windows = np.stack([xp[:, j : j + stride * (steps - 1) + 1 : stride] for j in range(3)], -1)
        return np.einsum("ock,ctk->ot", k, windows) + bias[:, None]

    def ln(x: Any, name: str) -> Any:
        gamma, beta = norms[name]
        m = x.mean(-1, keepdims=True)
        v = ((x - m) ** 2).mean(-1, keepdims=True)
        return (x - m) / np.sqrt(v + EPS) * gamma + beta

    def lin(x: Any, name: str) -> Any:
        return x @ w[name].T + b.get(name, 0.0)

    x = np.maximum(conv(audio[0], w["encoder.conv1"], b["encoder.conv1"], 1), 0)
    h0 = np.maximum(conv(x, w["encoder.conv2"], b["encoder.conv2"], 2), 0).T
    n1 = ln(h0, NORMS[0])
    q, k, v = (lin(n1, SELF + p) for p in ("q_proj", "k_proj", "v_proj"))
    dh = D // ENC_HEADS
    heads = []
    for h in range(ENC_HEADS):
        part = slice(h * dh, (h + 1) * dh)
        score = q[:, part] @ k[:, part].T / np.sqrt(dh)
        p = np.exp(score - score.max(-1, keepdims=True))
        heads.append((p / p.sum(-1, keepdims=True)) @ v[:, part])
    h1 = h0 + lin(np.concatenate(heads, -1), SELF + "out_proj")
    f1 = np.maximum(lin(ln(h1, NORMS[1]), "encoder.layers.0.fc1"), 0)
    hidden = ln(h1 + lin(f1, "encoder.layers.0.fc2"), NORMS[2])
    return hidden[None], (hidden @ w[CROSS_K].T)[None]


def _audio(np: Any) -> Any:
    return np.random.default_rng(12).standard_normal((1, MEL, FRAMES)).astype(np.float32)


def _session_out(model: Any, audio: Any) -> tuple[Any, Any]:
    ort = pytest.importorskip("onnxruntime")

    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    hidden, cross = session.run(["hidden_states", "cross_k"], {"audio_features": audio})
    return hidden, cross


def _no_decoder() -> Any:
    from onnx import helper

    return helper.make_model(helper.make_graph([], "decoder", [], []))


def _write(np: Any, g: Any, enc: Any, grids: Any, biases: Any, ck: Any, **kw: Any) -> Any:
    models = {"encoder": enc, "decoder": _no_decoder()}
    return g["write_int4"](np, models, grids, biases, ck["weights"], 0, kw.get("layers", 1))


def test_a_tuned_encoder_is_int4_throughout_and_computes_its_grids(g):
    import numpy as np
    import onnx
    from onnx import numpy_helper

    ck = _checkpoint(np)
    enc = _whisper_encoder(np, ck)
    grids, biases = _tuned(np, ck)
    report = _write(np, g, enc, grids, biases, ck)

    # The graph computes the grids, the tuned biases and the norms the fold left; the last
    # LayerNorm is the checkpoint's own.
    norms = {n: (np.ones(D), np.zeros(D)) for n in NORMS[:2]}
    norms[NORMS[2]] = ck["norms"][NORMS[2]]
    audio = _audio(np)
    want = _reference(np, audio, _values(np, grids), biases, norms)
    got = _session_out(enc, audio)
    for a, b in zip(got, want, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-4)

    assert sorted(report["written"]) == sorted(grids)
    # The encoder's key bias goes into the packed bias's key slot, not dropped.
    assert sorted(report["biases"]) == sorted(biases)
    assert report["dropped_biases"] == []
    assert report["norms"] == [f"encoder:{n}" for n in NORMS[:2]]
    inits = {t.name: t for t in enc.graph.initializer}
    values = {n: numpy_helper.to_array(t) for n, t in inits.items()}
    for name in NORMS[:2]:
        assert (values[name + ".weight"] == 1).all() and (values[name + ".bias"] == 0).all()
    np.testing.assert_array_equal(values[NORMS[2] + ".weight"], ck["norms"][NORMS[2]][0])
    np.testing.assert_array_equal(
        values[QKV_B], np.concatenate([biases[SELF + p] for p in ("q_proj", "k_proj", "v_proj")])
    )
    for weight in (QKV_W, "encoder.conv1.weight", "encoder.conv2.weight"):
        assert weight not in inits
        assert inits[weight + "/int4"].data_type == onnx.TensorProto.INT4
        assert inits[weight + "/scale"].data_type == onnx.TensorProto.FLOAT
    dq = {n.output[0]: n for n in enc.graph.node if n.op_type == "DequantizeLinear"}
    assert (g["attr"](dq[QKV_W], "block_size"), g["attr"](dq[QKV_W], "axis")) == (32, 0)
    assert g["attr"](dq["encoder.conv1.weight"], "block_size") is None
    assert g["attr"](dq["encoder.conv1.weight"], "axis") == 0
    assert max(o.version for o in enc.opset_import if o.domain in ("", "ai.onnx")) >= 21
    assert g["read_back"](np, {"encoder": enc}, grids) == 0.0
    assert g["int4_inventory"](enc) == {
        "matmul": 4,
        "matmul_int4": 4,
        "attention": 1,
        "attention_int4": 1,
        "conv": 2,
        "conv_int4": 2,
        "float_matmul": 0,
    }
    assert not any(n.endswith("weight_zp") for n in inits)


@pytest.mark.parametrize("name", [SELF + "q_proj", SELF + "v_proj", "encoder.conv2"])
def test_a_grid_the_encoder_does_not_hold_reads_back_by_as_much_as_it_differs(g, name):
    import numpy as np

    ck = _checkpoint(np)
    enc = _whisper_encoder(np, ck)
    grids, biases = _tuned(np, ck)
    _write(np, g, enc, grids, biases, ck)
    q, s = grids[name]
    moved = {**grids, name: (q, s * 1.5)}
    values = np.asarray(q, np.float64) * (
        s[:, None, None] if q.ndim == 3 else np.repeat(s, 32, axis=1)
    )
    assert g["read_back"](np, {"encoder": enc}, moved) == pytest.approx(
        float(np.abs(values * 0.5).max()), rel=1e-5
    )
    # The grid of another part of the packed weight, or another convolution, is not this one.
    other = {SELF + "q_proj": SELF + "k_proj", SELF + "v_proj": SELF + "k_proj"}.get(
        name, "encoder.conv1"
    )
    if grids[other][0].shape == q.shape:
        assert g["read_back"](np, {"encoder": enc}, {name: grids[other]}) > 0


def test_a_float16_encoder_keeps_float16_scales_and_reads_back_exactly(g):
    import numpy as np
    from onnx import numpy_helper

    ck = _checkpoint(np)
    enc = _whisper_encoder(np, ck, dtype=np.float16)
    grids, biases = _tuned(np, ck)
    _write(np, g, enc, grids, biases, ck)
    inits = {t.name: numpy_helper.to_array(t) for t in enc.graph.initializer}
    for weight in (QKV_W, "encoder.conv1.weight", "encoder.conv2.weight"):
        assert inits[weight + "/scale"].dtype == np.float16
    assert inits[QKV_B].dtype == np.float16
    assert g["read_back"](np, {"encoder": enc}, grids) == 0.0


def _refused(np: Any, g: Any, said: str, change: Any, **kw: Any) -> None:
    ck = _checkpoint(np)
    enc = _whisper_encoder(np, ck)
    grids, biases = _tuned(np, ck)
    change(np, enc, ck, grids, biases)
    with pytest.raises(ValueError, match=said):
        _write(np, g, enc, grids, biases, ck, **kw)


def _drop(names: tuple[str, ...]) -> Any:
    def change(np: Any, enc: Any, ck: Any, grids: Any, biases: Any) -> None:
        for n in names:
            del grids[n]

    return change


def _swap(a: str, b: str) -> Any:
    def change(np: Any, enc: Any, ck: Any, grids: Any, biases: Any) -> None:
        w = ck["weights"]
        w[a], w[b] = w[b], w[a]

    return change


def _negate(name: str) -> Any:
    def change(np: Any, enc: Any, ck: Any, grids: Any, biases: Any) -> None:
        ck["weights"][name] = -ck["weights"][name]

    return change


def _scales(name: str) -> Any:
    def change(np: Any, enc: Any, ck: Any, grids: Any, biases: Any) -> None:
        q, s = grids[name]
        grids[name] = (q, s[:, :1])

    return change


def _conv_scales(name: str) -> Any:
    def change(np: Any, enc: Any, ck: Any, grids: Any, biases: Any) -> None:
        q, s = grids[name]
        grids[name] = (q, s[:32])

    return change


def _resize(name: str, axis: int) -> Any:
    def change(np: Any, enc: Any, ck: Any, grids: Any, biases: Any) -> None:
        q, s = grids[name]
        grids[name] = (np.delete(q, 0, axis=axis), np.delete(s, 0, axis=0) if axis == 0 else s)

    return change


def _rename(old: str, new: str) -> Any:
    """`old` an initializer no longer: an Identity makes it from `new`."""

    def change(np: Any, enc: Any, ck: Any, grids: Any, biases: Any) -> None:
        from onnx import helper

        for t in enc.graph.initializer:
            if t.name == old:
                t.name = new
        enc.graph.node.insert(0, helper.make_node("Identity", [new], [old]))

    return change


def _second_reader(op: str, weight: str) -> Any:
    def change(np: Any, enc: Any, ck: Any, grids: Any, biases: Any) -> None:
        from onnx import helper

        node = next(n for n in enc.graph.node if n.op_type == op)
        again = helper.NodeProto()
        again.CopyFrom(node)
        again.output[0] = "again"
        enc.graph.node.append(again)

    return change


def _codes(name: str, value: int) -> Any:
    def change(np: Any, enc: Any, ck: Any, grids: Any, biases: Any) -> None:
        q, s = grids[name]
        q = np.array(q)
        q.reshape(-1)[0] = value
        grids[name] = (q, s)

    return change


def _bias(name: str, size: int) -> Any:
    def change(np: Any, enc: Any, ck: Any, grids: Any, biases: Any) -> None:
        biases[name] = np.zeros(size, np.float32)

    return change


def _no_init(name: str) -> Any:
    def change(np: Any, enc: Any, ck: Any, grids: Any, biases: Any) -> None:
        for t in list(enc.graph.initializer):
            if t.name == name:
                enc.graph.initializer.remove(t)

    return change


@pytest.mark.parametrize(
    ("said", "change"),
    [
        (
            "grids for k_proj, q_proj of model.layers.0.attn.qkv_proj, where its packed weight "
            "takes q_proj, k_proj, v_proj",
            _drop((SELF + "v_proj",)),
        ),
        (
            "the node for encoder.layers.0.self_attn.k_proj differs",
            _swap(SELF + "k_proj", SELF + "v_proj"),
        ),
        ("the node for encoder.conv2 differs from its weight", _negate("encoder.conv2")),
        ("the node for encoder.layers.0.fc2 differs", _negate("encoder.layers.0.fc2")),
        ("the node for encoder.layers.0.self_attn.q_proj differs", _negate(SELF + "q_proj")),
        (
            "qkv_proj.weight is \\[64, 192\\] in the graph, encoder.layers.0.self_attn.q_proj's "
            "grid \\[64, 63\\] with scales \\[64, 2\\]",
            _resize(SELF + "q_proj", 1),
        ),
        (
            "encoder.layers.0.self_attn.v_proj's grid \\[63, 64\\] with scales \\[63, 2\\]",
            _resize(SELF + "v_proj", 0),
        ),
        (
            "encoder.layers.0.self_attn.k_proj's grid \\[64, 64\\] with scales \\[64, 1\\]",
            _scales(SELF + "k_proj"),
        ),
        (
            "encoder.conv1.weight is \\[64, 8, 3\\] in the graph, \\[63, 8, 3\\] with 63 scales",
            _resize("encoder.conv1", 0),
        ),
        (
            "encoder.conv1.weight is \\[64, 8, 3\\] in the graph, \\[64, 7, 3\\] with 64 scales",
            _resize("encoder.conv1", 1),
        ),
        (
            "encoder.conv1.weight is \\[64, 8, 3\\] in the graph, \\[64, 8, 3\\] with 32 scales",
            _conv_scales("encoder.conv1"),
        ),
        (
            "the attention weight model.layers.0.attn.qkv_proj.weight is not a float initializer",
            _rename(QKV_W, "raw"),
        ),
        (
            "the convolution weight encoder.conv2.weight is not a float initializer",
            _rename("encoder.conv2.weight", "raw"),
        ),
        (
            "2 Attention nodes read model.layers.0.attn.qkv_proj.weight",
            _second_reader("Attention", QKV_W),
        ),
        ("integers outside int4's -8..7", _codes(SELF + "q_proj", 8)),
        ("integers outside int4's -8..7", _codes("encoder.conv1", -9)),
        ("integers outside int4's -8..7", _codes("encoder.layers.0.fc2", 8)),
        (
            "the packed bias model.layers.0.attn.qkv_proj.bias is \\[192\\], where "
            "encoder.layers.0.self_attn.k_proj takes 32 of 3 x 32",
            _bias(SELF + "k_proj", 32),
        ),
        (
            "the bias encoder.conv1.bias is \\[64\\], encoder.conv1's \\[32\\]",
            _bias("encoder.conv1", 32),
        ),
        (
            "no bias model.layers.0.attn.qkv_proj.bias in encoder for "
            "encoder.layers.0.self_attn.k_proj",
            _no_init(QKV_B),
        ),
        ("no bias encoder.conv2.bias in encoder", _no_init("encoder.conv2.bias")),
        (
            "no model.layers.0.post_attention_layernorm.bias in the encoder",
            _no_init(NORMS[1] + ".bias"),
        ),
    ],
)
def test_an_encoder_grid_that_is_not_its_nodes_is_refused(g, said, change):
    import numpy as np

    _refused(np, g, said, change)


def test_the_folded_norms_of_every_encoder_layer_are_required(g):
    import numpy as np

    _refused(
        np, g, "no model.layers.1.input_layernorm.weight in the encoder", lambda *a: None, layers=2
    )


def test_encoder_grids_without_the_encoders_layer_count_are_refused(g):
    import numpy as np

    _refused(np, g, "no encoder layer count", lambda *a: None, layers=0)


def test_a_node_differing_from_its_weight_by_the_tolerance_is_taken(g):
    import numpy as np

    g["held"](np, "x", g["NODE_TOLERANCE"])
    with pytest.raises(ValueError, match="differs from its weight by"):
        g["held"](np, "x", g["NODE_TOLERANCE"] * 1.0001)


def _dq_of(enc: Any, name: str) -> Any:
    return next(
        n for n in enc.graph.node if n.op_type == "DequantizeLinear" and n.output[0] == name
    )


def test_a_written_weight_read_back_otherwise_than_written_is_refused(g):
    import numpy as np
    from onnx import numpy_helper

    ck = _checkpoint(np)
    grids, biases = _tuned(np, ck)

    def written() -> Any:
        enc = _whisper_encoder(np, ck)
        _write(np, g, enc, grids, biases, ck)
        return enc

    enc = written()
    dq = _dq_of(enc, QKV_W)
    enc.graph.initializer.append(numpy_helper.from_array(np.zeros(1, np.int8), "zp"))
    dq.input.append("zp")
    with pytest.raises(ValueError, match="has a zero point"):
        g["read_back"](np, {"encoder": enc}, grids)
    enc = written()
    g["set_attr"](_dq_of(enc, "encoder.conv1.weight"), "axis", 1)
    with pytest.raises(ValueError, match="along axis 1, not 0"):
        g["read_back"](np, {"encoder": enc}, grids)
    enc = written()
    _dq_of(enc, "encoder.conv1.weight").output[0] = "elsewhere"
    with pytest.raises(ValueError, match="encoder.conv1.weight is not given by a Dequantize"):
        g["read_back"](np, {"encoder": enc}, grids)
    enc = written()
    q, s = grids["encoder.conv1"]
    with pytest.raises(
        ValueError, match="reads back as \\[64, 8, 3\\], its grid is \\[64, 8, 2\\]"
    ):
        g["read_back"](np, {"encoder": enc}, {"encoder.conv1": (q[:, :, :2], s)})


def test_a_dequantize_of_int8_is_not_int4(g):
    import numpy as np

    model, _ = _encoder(np)
    g["int8_attention"](np, model)
    inits = g["graph_inits"](model.graph)
    assert not g["int4_made"](model.graph, inits, "model.layers.0.attn.qkv_proj.weight")
    assert not g["int4_made"](model.graph, inits, "x")
    with pytest.raises(ValueError, match="not given by a DequantizeLinear of int4"):
        g["dequantized_int4"](np, model.graph, inits, "model.layers.0.attn.qkv_proj.weight")


def test_int4_codes_are_stored_two_to_a_byte_as_onnx_reads_them(g):
    import numpy as np
    from onnx import numpy_helper

    for q in (np.array([[-8, 7], [0, -1]]), np.arange(-8, 7).reshape(3, 5)):
        t = g["int4_tensor"](np, q, "x")
        np.testing.assert_array_equal(numpy_helper.to_array(t).astype(np.int32), q)
        assert len(t.raw_data) == -(-q.size // 2)
    # -8 then 7: the first in the low nibble, each its 4-bit two's complement.
    assert g["int4_tensor"](np, np.array([-8, 7]), "x").raw_data == bytes([0x78])
    assert g["int4_tensor"](np, np.array([], np.int32), "x").raw_data == b""
    with pytest.raises(ValueError, match="x has integers outside"):
        g["int4_tensor"](np, np.array([7, 8]), "x")


# --- int4 without tuned grids: rounded to nearest -------------------------------------------------


def _nearest_values(np: Any, ck: dict[str, Any], enc: Any, g: Any) -> dict[str, Any]:
    """The weights the builder's encoder computes after `nearest_int4`, worked out here: its
    MatMulNBits' own, and the attention weights and convolutions on int4, the scale each block's
    or channel's largest value over 7."""
    inits = g["graph_inits"](enc.graph)
    out = {}
    for node in enc.graph.node:
        if node.op_type == "MatMulNBits":
            name = {
                "model.layers.0.attn.o_proj": SELF + "out_proj",
                "model.layers.0.mlp.fc1": "encoder.layers.0.fc1",
                "model.layers.0.mlp.fc2": "encoder.layers.0.fc2",
                "model.layers.0.attn.cross.k_proj": CROSS_K,
            }[node.input[1].split(".MatMul.")[0]]
            out[name] = g["dequantized"](np, node, inits).astype(np.float32)
    w = ck["weights"]
    for p in ("q_proj", "k_proj", "v_proj"):
        x = w[SELF + p].T  # (K, N): blocks of 32 down each column
        s = np.abs(x.reshape(-1, 32, x.shape[1])).max(1) / np.float32(7)
        q = np.clip(np.rint(x.reshape(-1, 32, x.shape[1]) / s[:, None, :]), -8, 7)
        out[SELF + p] = (q * s[:, None, :]).reshape(x.shape).T
    for c in ("encoder.conv1", "encoder.conv2"):
        out[c] = _values(np, {c: _conv_grid(np, w[c])})[c]
    return out


def test_an_untuned_encoder_is_rounded_to_nearest_on_int4(g):
    import numpy as np
    import onnx

    ck = _checkpoint(np)
    enc = _whisper_encoder(np, ck)
    want_w = _nearest_values(np, ck, enc, g)
    report = g["nearest_int4"](np, enc)

    assert report["attention"] == [QKV_W]
    assert sorted(report["conv"]) == ["encoder.conv1.weight", "encoder.conv2.weight"]
    biases = {**ck["biases"], SELF + "k_proj": np.zeros(D, np.float32)}
    audio = _audio(np)
    want = _reference(np, audio, want_w, biases, ck["norms"])
    for a, b in zip(_session_out(enc, audio), want, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-4)
    inits = {t.name: t for t in enc.graph.initializer}
    for weight in (QKV_W, "encoder.conv1.weight", "encoder.conv2.weight"):
        assert weight not in inits
        assert inits[weight + "/int4"].data_type == onnx.TensorProto.INT4
    # The largest a weight moved, by `relative`: the convolutions', channelwise.
    moved = max(
        g["relative"](np, want_w[n], ck["weights"][n]) for n in ("encoder.conv1", "encoder.conv2")
    )
    qkv = np.concatenate([want_w[SELF + p] for p in ("q_proj", "k_proj", "v_proj")]).T
    packed = np.concatenate([ck["weights"][SELF + p] for p in ("q_proj", "k_proj", "v_proj")]).T
    moved = max(moved, g["relative"](np, qkv, packed))
    assert report["max_moved"] == pytest.approx(moved, rel=1e-5)
    assert max(o.version for o in enc.opset_import if o.domain in ("", "ai.onnx")) >= 21
    counts = g["int4_inventory"](enc)
    assert counts["attention_int4"] == counts["attention"] == 1
    assert counts["conv_int4"] == counts["conv"] == 2
    # Again: everything is int4 already, and nothing is written twice.
    again = g["nearest_int4"](np, enc)
    assert again == {"attention": [], "conv": [], "max_moved": 0.0}
    np.testing.assert_array_equal(_session_out(enc, audio)[0], _session_out(enc, audio)[0])


def test_a_block_or_channel_of_zeros_is_rounded_to_zeros(g):
    import numpy as np
    from onnx import numpy_helper

    ck = _checkpoint(np)
    ck["weights"][SELF + "q_proj"][:, :32] = 0
    ck["weights"]["encoder.conv1"][3] = 0
    enc = _whisper_encoder(np, ck)
    g["nearest_int4"](np, enc)
    inits = {t.name: numpy_helper.to_array(t) for t in enc.graph.initializer}
    assert (inits[QKV_W + "/scale"][0, :D] == 1).all()
    assert inits["encoder.conv1.weight/scale"][3] == 1
    assert (inits[QKV_W + "/int4"].astype(np.int32)[:32, :D] == 0).all()
    assert np.isfinite(inits[QKV_W + "/scale"]).all()


def test_a_float16_block_whose_scale_is_subnormal_is_clipped_to_int4(g):
    import numpy as np
    from onnx import numpy_helper

    model, w = _encoder(np, dtype=np.float16)
    w = w.copy()
    # A block whose largest value over 7, 8.9e-8, is a float16 subnormal: it is stored as
    # 5.96e-8, one step, and -6.2e-7 over it is -10.4.
    w[:32, 0] = np.float16(1e-7)
    w[0, 0] = np.float16(-6.2e-7)
    name = "model.layers.0.attn.qkv_proj.weight"
    inits = {t.name: t for t in model.graph.initializer}
    inits[name].CopyFrom(numpy_helper.from_array(w, name))
    g["nearest_int4"](np, model)
    stored = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    assert stored[name + "/scale"][0, 0] == np.float16(6e-8)
    codes = stored[name + "/int4"].astype(np.int32)
    assert codes[0, 0] == -8 and codes[1:32, 0].max() == 2


def test_a_float16_untuned_encoder_keeps_float16_scales(g):
    import numpy as np
    from onnx import numpy_helper

    enc = _whisper_encoder(np, _checkpoint(np), dtype=np.float16)
    g["nearest_int4"](np, enc)
    inits = {t.name: numpy_helper.to_array(t) for t in enc.graph.initializer}
    assert inits[QKV_W + "/scale"].dtype == np.float16
    assert inits["encoder.conv2.weight/scale"].dtype == np.float16
    back, _ = g["dequantized_int4"](np, enc.graph, g["graph_inits"](enc.graph), QKV_W)
    assert back.shape == (D, 3 * D)


@pytest.mark.parametrize(
    ("change", "said"),
    [
        (
            lambda np, enc: _rename(QKV_W, "raw")(np, enc, None, None, None),
            "the attention weight model.layers.0.attn.qkv_proj.weight is neither an initializer "
            "nor int4",
        ),
        (
            lambda np, enc: _rename("encoder.conv1.weight", "raw")(np, enc, None, None, None),
            "the conv weight encoder.conv1.weight is neither an initializer nor int4",
        ),
    ],
)
def test_an_untuned_weight_some_other_node_makes_is_refused(g, change, said):
    import numpy as np

    enc = _whisper_encoder(np, _checkpoint(np))
    change(np, enc)
    with pytest.raises(ValueError, match=said):
        g["nearest_int4"](np, enc)


def test_an_untuned_weight_off_its_shape_is_refused(g):
    import numpy as np

    for k in (40, 48):
        model, _ = _encoder(np, k=k)
        with pytest.raises(ValueError, match="not \\[K, 3N\\] with K in blocks of 32"):
            g["nearest_int4"](np, model)
    from onnx import helper, numpy_helper

    flat = helper.make_graph(
        [helper.make_node("Conv", ["x", "w"], ["y"])],
        "conv",
        [],
        [],
        [numpy_helper.from_array(np.ones((4, 4), np.float32), "w")],
    )
    with pytest.raises(
        ValueError, match="the convolution weight w is \\[4, 4\\], not \\[O, C, K\\]"
    ):
        g["nearest_int4"](np, helper.make_model(flat))


def test_a_graph_with_nothing_to_round_keeps_its_opset(g):
    import numpy as np
    from onnx import helper

    graph = helper.make_graph([helper.make_node("Relu", ["x"], ["y"])], "relu", [], [])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    assert g["nearest_int4"](np, model) == {"attention": [], "conv": [], "max_moved": 0.0}
    assert [(o.domain, o.version) for o in model.opset_import] == [("", 17)]


@pytest.mark.parametrize("names", [("encoder.conv1",), (SELF + "out_proj",)])
def test_an_encoder_given_only_some_grids_gets_the_opset_its_dequantizes_need(g, names):
    import numpy as np

    ck = _checkpoint(np)
    enc = _whisper_encoder(np, ck)
    grids, _ = _tuned(np, ck)
    _write(np, g, enc, {n: grids[n] for n in names}, {}, ck)
    version = max(o.version for o in enc.opset_import if o.domain in ("", "ai.onnx"))
    # A DequantizeLinear of int4 is opset 21's; a MatMulNBits written alone needs none.
    assert version == (21 if names[0] in g["CONVS"] else 17)


def test_the_int4_weights_stay_out_of_float16_storage(g):
    import numpy as np
    import onnx

    model, _ = _encoder(np, k=128)  # scales of 4 x 384 values: over HALF_MINIMUM
    g["nearest_int4"](np, model)
    name = "model.layers.0.attn.qkv_proj.weight"
    assert {name + "/int4", name + "/scale"} <= g["quantized_inputs"](model.graph)
    assert g["half_floats"](np, model)["tensors"] == 0
    inits = {t.name: t for t in model.graph.initializer}
    assert inits[name + "/scale"].data_type == onnx.TensorProto.FLOAT
    assert g["float32_left"](model) == []


# --- what a graph holds its weights as ------------------------------------------------------------


def test_the_inventory_counts_what_is_not_int4(g):
    import numpy as np
    from onnx import helper, numpy_helper

    ck = _checkpoint(np)
    enc = _whisper_encoder(np, ck)
    # The builder's encoder: its MatMulNBits 4-bit, its attention and convolutions float.
    assert g["int4_inventory"](enc) == {
        "matmul": 4,
        "matmul_int4": 4,
        "attention": 1,
        "attention_int4": 0,
        "conv": 2,
        "conv_int4": 0,
        "float_matmul": 0,
    }
    # An 8-bit MatMulNBits, an int8 attention weight, and float MatMul weights read from an
    # initializer, through a Cast or not, are counted as what they are.
    assert g["int4_inventory"](_mixed(np))["matmul_int4"] == 0
    model, _ = _encoder(np)
    g["int8_attention"](np, model)
    assert g["int4_inventory"](model)["attention_int4"] == 0
    graph = helper.make_graph(
        [
            helper.make_node("Cast", ["w16"], ["w"], to=1),
            helper.make_node("MatMul", ["x", "w"], ["y"]),
            helper.make_node("Gemm", ["x", "v"], ["z"]),
            helper.make_node("MatMul", ["x", "x"], ["xx"]),
            helper.make_node("Relu", ["x"], ["u"]),
            helper.make_node("MatMul", ["x", "u"], ["xu"]),
            # A weight some other node than a Cast makes is the graph's computing, not a float
            # tensor of its own.
            helper.make_node("Identity", ["v"], ["vi"]),
            helper.make_node("MatMul", ["x", "vi"], ["xv"]),
        ],
        "floats",
        [],
        [],
        [
            numpy_helper.from_array(np.ones((2, 2), np.float16), "w16"),
            numpy_helper.from_array(np.ones((2, 2), np.float32), "v"),
        ],
    )
    assert g["int4_inventory"](helper.make_model(graph))["float_matmul"] == 2


# --- a whole int4 folder, through the script ---------------------------------------------------


def test_a_tuned_cpu_int4_folder_is_int4_throughout_and_runs_as_its_grids(script, tmp_path):
    """The script's `rewrite` on the builder's int4 encoder and decoder, saved with their data
    beside them, then loaded from the folder in onnxruntime."""
    import numpy as np
    import onnx

    ort = pytest.importorskip("onnxruntime")
    ck = _checkpoint(np)
    grids, biases = _tuned(np, ck)
    table = _table(np)
    grids["proj_out"] = _grid(np, None, table)
    floats = {**ck["weights"], "proj_out": table}
    script["save"](onnx, _whisper_encoder(np, ck), str(tmp_path / "encoder.onnx"))
    script["save"](onnx, _decoder(np, table, "nbits", bits=4), str(tmp_path / "decoder.onnx"))
    entry = {"path": str(tmp_path), "provider": "cpu", "precision": "int4"}
    record = script["rewrite"](np, entry, grids, biases, floats, {"encoder": 1, "decoder": 0})

    assert record["int4"]["read_back_max_abs"] == 0.0
    assert sorted(record["int4"]["written"]) == sorted(grids)
    assert record["int4_weights"]["encoder"]["attention_int4"] == 1
    assert record["int4_weights"]["encoder"]["conv_int4"] == 2
    assert record["int4_weights"]["decoder"]["matmul_int4"] == 1
    assert record["float16_storage"]["float32_left"] == []
    assert "encoder_attention" not in record and "nearest_int4" not in record
    session = ort.InferenceSession(
        str(tmp_path / "encoder.onnx"), providers=["CPUExecutionProvider"]
    )
    audio = _audio(np)
    got = session.run(["hidden_states", "cross_k"], {"audio_features": audio})
    norms = {n: (np.ones(D), np.zeros(D)) for n in NORMS[:2]}
    norms[NORMS[2]] = ck["norms"][NORMS[2]]
    want = _reference(np, audio, _values(np, grids), biases, norms)
    # The last LayerNorm's scale and shift are stored at float16 (`half_floats`) only when they
    # are large enough; at this width they are not, so the graph computes the grids exactly.
    for a, b in zip(got, want, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-4)


def test_an_int8_folder_handed_the_tuned_grids_stays_int8(script, tmp_path):
    import numpy as np
    import onnx

    ck = _checkpoint(np)
    grids, biases = _tuned(np, ck)
    table = _table(np)
    script["save"](onnx, _whisper_encoder(np, ck), str(tmp_path / "encoder.onnx"))
    script["save"](onnx, _decoder(np, table, "nbits", bits=8), str(tmp_path / "decoder.onnx"))
    entry = {"path": str(tmp_path), "provider": "cuda", "precision": "int8"}
    record = script["rewrite"](
        np, entry, grids, biases, ck["weights"], {"encoder": 1, "decoder": 0}
    )
    assert "int4" not in record and "int4_weights" not in record and "nearest_int4" not in record
    assert record["encoder_attention"]["int8"] == 1
    encoder = onnx.load(str(tmp_path / "encoder.onnx"))
    assert _convs_float(encoder)


def _convs_float(model: Any) -> bool:
    """Every convolution's weight still the builder's float initializer."""
    inits = {t.name for t in model.graph.initializer}
    return all(n.input[1] in inits for n in model.graph.node if n.op_type == "Conv")
