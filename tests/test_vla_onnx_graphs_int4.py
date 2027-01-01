"""int4 by GPTQ of the VLA policies `convert onnx` cuts into several graphs (GR00T N1.7, π0.5):
the scripts' `ONNX_INT4_SOURCE` (`vla_groot_onnx`) on small torch stand-ins and hand-made ONNX
graphs. GPTQ on the ONNX grid group by group (`onnx_group`), each graph weight matched to its layer
by value and written as MatMulNBits holding GPTQ's integers (`int4_onnx`), the account over the
graphs, and each policy's stages: every graph calibrated on the outputs of the quantized graphs
before it, the action head at every step of the host's Euler loop. Run where torch, onnx and
onnxruntime are installed (the vla-groot and vla-pi05 environments)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

import litetune
from litetune import vla_groot_onnx, vla_pi05_onnx

torch: Any = pytest.importorskip("torch")
np: Any = pytest.importorskip("numpy")
onnx: Any = pytest.importorskip("onnx")
ort: Any = pytest.importorskip("onnxruntime")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

GROUP = 32


def _namespace(source: str) -> dict[str, Any]:
    # `gptq_core()` imports gptq_core.py from beside the script, as the copy the host makes.
    ns: dict[str, Any] = {
        "__name__": "onnx_int4_test",
        "__file__": str(Path(litetune.__file__).parent / "script.py"),
    }
    exec(compile(source, "<onnx-int4>", "exec"), ns)  # noqa: S102
    return ns


@pytest.fixture(scope="module")
def groot() -> dict[str, Any]:
    return _namespace(vla_groot_onnx.GROOT_ONNX_EXPORT_SCRIPT)


@pytest.fixture(scope="module")
def pi05() -> dict[str, Any]:
    return _namespace(vla_pi05_onnx.PI05_ONNX_EXPORT_SCRIPT)


@pytest.fixture(scope="module")
def core(groot):
    return groot["gptq_core"]()


def _hessian(x: Any) -> Any:
    x = np.asarray(x, np.float64).reshape(-1, x.shape[-1])
    return 2.0 * x.T @ x / x.shape[0]


# ---------------------------------------------------------------------------
# A layer kept as x @ kn + b, and the layers GPTQ may take
# ---------------------------------------------------------------------------


def test_a_matmul_layer_reads_and_writes_its_weight_out_by_in(groot):
    kn = torch.randn(48, 16)
    layer = groot["matmul_layer"](torch, kn.clone(), torch.zeros(16))
    assert groot["kn_linear"](torch, layer) and not groot["kn_linear"](torch, torch.nn.Linear(4, 4))
    assert np.array_equal(groot["weight_of"](torch, layer), kn.t().numpy())
    values = np.arange(16 * 48, dtype=np.float32).reshape(16, 48)
    groot["set_weight"](torch, layer, values)
    assert np.array_equal(layer.kn.detach().numpy(), values.T)
    x = torch.randn(2, 48)
    assert torch.allclose(layer(x), x @ torch.from_numpy(values).t())


def test_the_layers_are_the_policys_and_each_graphs_own_once(groot):
    shared = torch.nn.Linear(32, 32)
    own = groot["matmul_layer"](torch, torch.randn(32, 8), torch.zeros(8))

    class Graph(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.shared, self.own = shared, own

    policy = torch.nn.ModuleDict({"tower": torch.nn.Sequential(shared)})
    linears = groot["graph_linears"](torch, policy, {"a": Graph(), "b": Graph()})
    assert list(linears) == ["tower.0", "a.own"]
    assert linears["tower.0"] is shared and linears["a.own"] is own


# ---------------------------------------------------------------------------
# One group on the ONNX grid
# ---------------------------------------------------------------------------


def test_a_group_is_put_on_the_padded_grid_by_gptq_or_rounded_where_no_frame_reached(groot, core):
    torch.manual_seed(0)
    reached, missed = torch.nn.Linear(48, 16, bias=False), torch.nn.Linear(48, 16, bias=False)
    linears = {"reached": reached, "missed": missed}
    w = {n: groot["weight_of"](torch, m) for n, m in linears.items()}
    x = torch.randn(64, 48) * torch.linspace(0.1, 3.0, 48)
    h = _hessian(x.numpy())
    report = groot["fresh_report"]()
    grid: dict[str, Any] = {}
    quantise = groot["onnx_group"](torch, np, core, linears, report, grid)
    quantise(["reached"], h)
    quantise(["missed"], None)
    assert report["layers_gptq"] == 1 and report["layers_rounded"] == ["missed"]
    err = report["weighted_error"]
    assert 0 < err["gptq"] < err["round_to_nearest"]
    for name, solved in (("reached", True), ("missed", False)):
        packed, scales, k, by_gptq = grid[name]
        # K = 48 padded with zero columns to two blocks of 32: MatMulNBits' (N, blocks, 16).
        assert packed.shape == (16, 2, GROUP // 2) and scales.shape == (16 * 2,)
        assert k == 48 and by_gptq is solved
        q = groot["unpack_int4"](np, packed, 16, 64)
        values = core.dequantize(q, scales.reshape(16, 2))
        # The layer now holds the grid's values; the padding is zero.
        assert np.array_equal(groot["weight_of"](torch, linears[name]), values[:, :48])
        assert not values[:, 48:].any()
    rq, rs, _ = groot["on_grid"](np, core, w["missed"], None)
    assert np.array_equal(groot["unpack_int4"](np, grid["missed"][0], 16, 64), rq)
    gq, _, how = groot["on_grid"](np, core, w["reached"], h)
    assert how == "gptq"
    assert np.array_equal(groot["unpack_int4"](np, grid["reached"][0], 16, 64), gq)


# ---------------------------------------------------------------------------
# One graph written with GPTQ's integers
# ---------------------------------------------------------------------------


class _Pair(torch.nn.Module):
    """A layer the exporter reads through a Transpose (nk) and one it reads as x @ kn."""

    def __init__(self, groot: dict[str, Any]) -> None:
        super().__init__()
        self.lin = torch.nn.Linear(48, 64, bias=False)
        self.proj = groot["matmul_layer"](torch, torch.randn(64, 32) * 0.1, torch.zeros(32))

    def forward(self, x):
        return self.proj(torch.relu(self.lin(x)))


def _pair_graph(path: Path, pair: _Pair, extra: Any, save) -> None:
    """`pair` as an ONNX graph whose weights equal its layers' (one read through a Transpose,
    one as it is), then a MatMul by `extra`, a weight no layer equals; `y` is the pair's
    output."""
    inits = [
        numpy_helper.from_array(pair.lin.weight.detach().numpy().copy(), "lin.weight"),
        numpy_helper.from_array(pair.proj.kn.detach().numpy().copy(), "val_7"),
        numpy_helper.from_array(extra, "extra"),
    ]
    nodes = [
        helper.make_node("Transpose", ["lin.weight"], ["lin_t"], perm=[1, 0]),
        helper.make_node("MatMul", ["x", "lin_t"], ["h"]),
        helper.make_node("Relu", ["h"], ["r"]),
        helper.make_node("MatMul", ["r", "val_7"], ["y"]),
        helper.make_node("MatMul", ["y", "extra"], ["z"]),
    ]
    graph = helper.make_graph(
        nodes,
        "pair",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [5, 48])],
        [
            helper.make_tensor_value_info("y", TensorProto.FLOAT, [5, 32]),
            helper.make_tensor_value_info("z", TensorProto.FLOAT, [5, 32]),
        ],
        inits,
    )
    save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)]), path)


def _gptq_pair(groot, core, pair: _Pair, xs: list[Any]) -> dict[str, Any]:
    """GPTQ over the pair as one stage, as `onnx_int4_by_gptq` runs it: keys of the float weights
    first, then the grid."""
    linears = {"pair.lin": pair.lin, "pair.proj": pair.proj}
    keys = groot["layers_by_key"](
        np, ((n, groot["weight_of"](torch, m)) for n, m in linears.items())
    )
    stage = {
        "name": "pair",
        "modules": [pair],
        "items": lambda: [0, 1, 2],
        "run": lambda i: pair(xs[i]),
    }
    report = groot["fresh_report"]()
    grid: dict[str, Any] = {}
    groot["graphs_gptq"](
        torch,
        np,
        core,
        [stage],
        linears,
        0,
        GROUP,
        report,
        grid,
        groot["onnx_group"](torch, np, core, linears, report, grid),
    )
    assert report["layers_gptq"] == 2
    return {"method": "gptq", "grid": grid, "keys": keys}


def _run(path: Path, x: Any) -> list[Any]:
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"x": x})


def test_each_graph_weight_is_written_with_gptqs_integers_for_the_layer_it_equals(
    tmp_path, groot, core
):
    torch.manual_seed(1)
    pair = _Pair(groot).eval()
    extra = np.random.default_rng(0).standard_normal((32, 32)).astype(np.float32)
    src, dst = tmp_path / "float" / "pair.onnx", tmp_path / "int4" / "pair.onnx"
    src.parent.mkdir()
    dst.parent.mkdir()
    _pair_graph(src, pair, extra, groot["save_with_data"])
    xs = [torch.randn(5, 48) * torch.linspace(0.2, 2.0, 48) for _ in range(3)]
    gptq = _gptq_pair(groot, core, pair, xs)
    compared = []

    def compare(path):
        compared.append(path)
        return {"max_abs": 0.0}

    fold, part = groot["int4_onnx"](np, "pair", src, dst, gptq, GROUP, compare)
    assert fold["transposes_folded"] == 1 and compared and compared[0].name == "pair.folded.onnx"
    assert part["weights"] == 3 and part["weights_rounded"] == []
    assert part["weights_without_layer"] == ["pair:extra"]
    assert part["file_check"] == {"weights": 3, "equal": 3, "differ": []}
    # The folded copy is gone; the graph reads every weight as 4-bit MatMulNBits.
    assert sorted(p.name for p in dst.parent.iterdir()) == ["pair.onnx", "pair.onnx.data"]
    ops = [n.op_type for n in onnx.load(str(dst)).graph.node]
    assert ops.count("MatMulNBits") == 3 and "MatMul" not in ops and "Transpose" not in ops
    x = (np.random.default_rng(2).standard_normal((5, 48)) * 0.5).astype(np.float32)
    y, z = _run(dst, x)
    # The pair's layers hold GPTQ's values now: the graph computes what they compute.
    with torch.no_grad():
        want = pair(torch.from_numpy(x)).numpy()
    assert np.allclose(y, want, atol=1e-4), np.abs(y - want).max()
    # `extra`, no layer's, is rounded to nearest on the same grid.
    q, s, _ = groot["on_grid"](np, core, extra.T, None)
    assert np.allclose(z, want @ core.dequantize(q, s).T, atol=1e-3)


def test_a_layer_gptq_never_reached_is_written_rounded_and_listed(tmp_path, groot, core):
    torch.manual_seed(3)
    pair = _Pair(groot).eval()
    src, dst = tmp_path / "pair.onnx", tmp_path / "out" / "pair.onnx"
    dst.parent.mkdir()
    _pair_graph(src, pair, np.eye(32, dtype=np.float32), groot["save_with_data"])
    gptq = _gptq_pair(groot, core, pair, [torch.randn(5, 48) for _ in range(3)])
    packed, scales, k, _ = gptq["grid"]["pair.proj"]
    gptq["grid"]["pair.proj"] = (packed, scales, k, False)
    _, part = groot["int4_onnx"](np, "pair", src, dst, gptq, GROUP, lambda p: {})
    assert part["weights_rounded"] == ["pair:val_7"]
    assert part["file_check"]["equal"] == 3


def test_a_weight_the_file_does_not_hold_is_named_with_its_graph(tmp_path, groot, monkeypatch):
    torch.manual_seed(3)
    pair = _Pair(groot).eval()
    src, dst = tmp_path / "pair.onnx", tmp_path / "out" / "pair.onnx"
    dst.parent.mkdir()
    _pair_graph(src, pair, np.eye(32, dtype=np.float32), groot["save_with_data"])
    monkeypatch.setitem(
        groot, "int4_held", lambda np_, path, written: {"weights": 3, "equal": 2, "differ": ["w"]}
    )
    _, part = groot["int4_onnx"](
        np, "pair", src, dst, {"method": "round_to_nearest"}, GROUP, lambda p: {}
    )
    assert part["file_check"] == {"weights": 3, "equal": 2, "differ": ["pair:w"]}


def test_without_gptq_every_weight_is_rounded_and_none_listed(tmp_path, groot, core):
    torch.manual_seed(4)
    pair = _Pair(groot).eval()
    src, dst = tmp_path / "pair.onnx", tmp_path / "out" / "pair.onnx"
    dst.parent.mkdir()
    extra = np.eye(32, dtype=np.float32)
    _pair_graph(src, pair, extra, groot["save_with_data"])
    w = pair.lin.weight.detach().numpy().copy()
    _, part = groot["int4_onnx"](
        np,
        "pair",
        src,
        dst,
        {"method": "round_to_nearest", "reason": "no split"},
        GROUP,
        lambda p: {},
    )
    assert part["weights"] == 3 and part["weights_without_layer"] == []
    assert part["weights_rounded"] == [] and part["file_check"]["equal"] == 3
    x = np.ones((5, 48), np.float32)
    q, s, _ = groot["on_grid"](np, core, w, None)
    y = _run(dst, x)[0]
    with torch.no_grad():
        pair.lin.weight.copy_(torch.from_numpy(core.dequantize(q, s)[:, :48]))
        kn = pair.proj.kn.detach().numpy().T
        q2, s2, _ = groot["on_grid"](np, core, kn, None)
        pair.proj.kn.copy_(torch.from_numpy(core.dequantize(q2, s2).T))
        want = pair(torch.from_numpy(x)).numpy()
    assert np.allclose(y, want, atol=1e-4)


def test_the_account_sums_the_graphs_and_leaves_the_grid_out(groot):
    part = {
        "weights": 3,
        "weights_without_layer": ["a:x"],
        "weights_rounded": [],
        "file_check": {"weights": 3, "equal": 3, "differ": []},
    }
    other = {
        "weights": 2,
        "weights_without_layer": [],
        "weights_rounded": ["b:y"],
        "file_check": {"weights": 2, "equal": 1, "differ": ["b:z"]},
    }
    got = groot["int4_account"](
        {"method": "gptq", "frames": 9, "grid": {"l": 1}, "keys": {"k": ["l"]}},
        {"a": part, "b": other},
    )
    assert "grid" not in got and "keys" not in got and got["frames"] == 9
    assert got["weights"] == 5 and got["weights_without_layer"] == ["a:x"]
    assert got["weights_rounded"] == ["b:y"]
    assert got["file_check"] == {"weights": 5, "equal": 4, "differ": ["b:z"]}
    assert got["graphs"]["b"] == {"weights": 2, "weights_without_layer": 0, "weights_rounded": 1}


# ---------------------------------------------------------------------------
# GPTQ once for the recipe
# ---------------------------------------------------------------------------


def _by_gptq(groot, tmp_path, monkeypatch, stages_of, frames=3):
    policy = torch.nn.ModuleDict({"lin": torch.nn.Linear(32, 32, bias=False)})
    records = [{"x": torch.randn(4, 32)} for _ in range(frames)]
    monkeypatch.setitem(
        groot,
        "calibration_frames",
        lambda *a: (
            records,
            {"episodes": 2, "tasks": 1, "frames": frames, "drawn": frames, "left_out": 0},
        ),
    )
    spec = {
        "calibration": {"block": GROUP, "min_frames": 2, "seed": 0},
        "gptq_dir": str(tmp_path / "gptq"),
    }
    got = groot["onnx_int4_by_gptq"](
        spec, torch, np, policy, {}, None, None, lambda rs, store: stages_of(policy, rs, store)
    )
    return got, policy


def test_gptq_for_the_recipe_keys_the_float_weights_and_clears_its_items(
    groot, tmp_path, monkeypatch
):
    def stages_of(policy, records, store):
        store.put(0, np.zeros(3))
        return [
            {
                "name": "lin",
                "modules": [policy],
                "items": lambda: list(range(len(records))),
                "run": lambda i: policy["lin"](records[i]["x"]),
            }
        ]

    float_w = None

    def keep(policy, records, store):
        nonlocal float_w
        float_w = policy["lin"].weight.detach().numpy().copy()
        return stages_of(policy, records, store)

    got, policy = _by_gptq(groot, tmp_path, monkeypatch, keep)
    assert got["method"] == "gptq" and got["frames"] == 3 and got["episodes"] == 2
    assert got["keys"] == {groot["weight_key"](np, float_w): ["lin"]}
    assert set(got["grid"]) == {"lin"} and got["grid"]["lin"][3] is True
    assert not {"repaired_blocks", "repaired_rows", "rows_for_vanishing"} & set(got)
    assert not any((tmp_path / "gptq" / "_items").glob("*"))


def test_a_gptq_step_that_fails_is_gptq_unfinished_saying_why(groot, tmp_path, monkeypatch):
    def stages_of(policy, records, store):
        store.put(0, np.zeros(3))
        raise RuntimeError("stage broke")

    got, _ = _by_gptq(groot, tmp_path, monkeypatch, stages_of)
    assert got["method"] == "gptq_unfinished" and "stage broke" in got["reason"]
    assert not any((tmp_path / "gptq" / "_items").glob("*"))


def test_too_few_frames_round_int4_saying_how_many(groot, tmp_path, monkeypatch):
    got, _ = _by_gptq(groot, tmp_path, monkeypatch, lambda *a: [], frames=1)
    assert got["method"] == "round_to_nearest"
    assert got["reason"].startswith("1 usable frames") and "fewer than 2" in got["reason"]
    # As many as the minimum is enough.
    got, _ = _by_gptq(groot, tmp_path, monkeypatch, lambda *a: [], frames=2)
    assert "no calibration frame" in got["reason"]


def test_no_frame_reaching_a_layer_rounds_int4(groot, tmp_path, monkeypatch):
    got, _ = _by_gptq(groot, tmp_path, monkeypatch, lambda *a: [])
    assert got["method"] == "round_to_nearest" and "no calibration frame" in got["reason"]


def test_the_embed_graph_feeds_the_next_graph_its_rows(groot, tmp_path):
    table = np.arange(40, dtype=np.float32).reshape(10, 4)
    src = tmp_path / "embed.onnx"
    graph = helper.make_graph(
        [helper.make_node("Gather", ["table", "input_ids"], ["rows"])],
        "embed",
        [helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, 3])],
        [helper.make_tensor_value_info("rows", TensorProto.FLOAT, [1, 3, 4])],
        [numpy_helper.from_array(table, "table")],
    )
    groot["save_with_data"](
        helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)]), src
    )
    built = []

    def build(s, d):
        built.append((s, d))
        groot["save_with_data"](onnx.load(str(s)), d)

    embed = groot["quantized_embed"](np, torch, build, src, tmp_path / "q.onnx", 1)
    assert built == [(src, tmp_path / "q.onnx")]
    rows = embed(np.array([[1, 2, 9]], np.int32))
    assert isinstance(rows, torch.Tensor) and rows.dtype == torch.float32
    assert np.array_equal(rows.numpy(), table[[[1, 2, 9]]])


def _reads_its_frame(step, run, seen, store, count: int) -> None:
    """`run` on items of frames 1, 0, 0, 2: the step module reads each item's own frame's kept
    arrays (the first `count` of what follows x and t)."""
    reads: list[Any] = []
    hook = step.register_forward_pre_hook(lambda m, args: reads.append(args))
    try:
        order = [1, 0, 0, 2]
        for frame in order:
            run(next(item for item in seen if item[0] == frame))
    finally:
        hook.remove()
    assert len(reads) == len(order)
    for frame, args in zip(order, reads, strict=True):
        for got, kept in zip(args[2 : 2 + count], store.get(frame, count), strict=True):
            assert np.array_equal(got.numpy(), kept), frame


# ---------------------------------------------------------------------------
# GR00T's stages
# ---------------------------------------------------------------------------

H, W, D = 32, 5, 8  # hidden width, prompt width, action width


class _Vision(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.Linear(16, H, bias=False)])

    def forward(self, pixels):
        h = self.layers[0](pixels)
        return [h, 2 * h, h, h]


class _Llm(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.Linear(H, H, bias=False)])

    def forward(self, emb, pos, *vision):
        return self.layers[0](emb) + vision[0].mean(1, keepdim=True) + pos[0, 0, :, None] * 0.01


class _GrootPrefix(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = torch.nn.Linear(H, H, bias=False)
        self.st = torch.nn.Linear(D, H, bias=False)

    def forward(self, padded, mask, state):
        k = self.lin(padded) * mask[..., None]
        return self.st(state), k, 0.5 * k, mask.float()[:, None, None, :]


class _GrootStep(torch.nn.Module):
    def __init__(self, groot) -> None:
        super().__init__()
        self.e = groot["matmul_layer"](torch, torch.randn(D, H) * 0.3, torch.zeros(H))
        self.d = torch.nn.Linear(H, D, bias=False)

    def forward(self, x, t, a, k, v, m):
        return self.d(
            torch.tanh(self.e(x) + a + k.mean(1, keepdim=True) + t.reshape(1, 1, 1) * 1e-3)
        )


def _groot_records(n: int) -> list[dict[str, Any]]:
    g = torch.Generator().manual_seed(5)
    out = []
    for _ in range(n):
        out.append(
            {
                "pixel_values": torch.randn(1, 6, 16, generator=g),
                "input_ids": torch.randint(1, 10, (1, 3), generator=g),
                "position_ids": torch.arange(3).reshape(1, 1, 3).repeat(4, 1, 1),
                "state": torch.randn(1, 1, D, generator=g),
                "noise": torch.randn(1, 4, D, generator=g),
            }
        )
    return out


def test_groots_graphs_are_each_calibrated_on_the_quantized_graphs_before_it(groot, core, tmp_path):
    torch.manual_seed(6)
    modules = {
        "vision": _Vision(),
        "llm": _Llm(),
        "head_prefix": _GrootPrefix(),
        "head_step": _GrootStep(groot),
    }
    float_step = copy.deepcopy(modules["head_step"])
    policy = torch.nn.ModuleDict({k: v for k, v in modules.items() if k != "head_step"})
    policy["d"] = modules["head_step"].d
    linears = groot["graph_linears"](torch, policy, modules)
    assert "head_step.e" in linears
    records = _groot_records(3)
    lay = {
        "width": W,
        "pad_token_id": 0,
        "num_inference_timesteps": 2,
        "num_timestep_buckets": 1000,
    }
    table = torch.randn(10, H)
    fed = []

    def embed(ids):
        fed.append(ids.copy())
        return table[torch.from_numpy(ids.astype(np.int64))]

    store = groot["ArrayStore"](tmp_path / "items")
    stages = groot["groot_onnx_stages"](torch, np, modules, records, lay, table, embed, store)
    assert [s["name"] for s in stages] == ["vision", "llm", "head_prefix", "head_step"]
    seen = []
    run = stages[3]["run"]
    stages[3]["run"] = lambda item: seen.append(item) or run(item)
    report = groot["fresh_report"]()
    grid: dict[str, Any] = {}
    account = groot["graphs_gptq"](
        torch,
        np,
        core,
        stages,
        linears,
        0,
        GROUP,
        report,
        grid,
        groot["onnx_group"](torch, np, core, linears, report, grid),
    )
    assert {k: a["layers"] for k, a in account.items()} == {
        "vision": 1,
        "llm": 1,
        "head_prefix": 2,
        "head_step": 2,
    }
    assert account["head_step"]["items"] == 3 * 2 and report["layers_rounded"] == []
    # The language model is fed the embed graph's rows of the padded prompt.
    assert fed and fed[0].shape == (1, W) and (fed[0][0, 3:] == 0).all()
    for i, r in enumerate(records):
        ids = groot["padded_ids"](np, r["input_ids"], W, 0).astype(np.int64)
        pos = torch.from_numpy(groot["padded_positions"](np, r["position_ids"], W))
        with torch.no_grad():
            feats = modules["llm"](embed(ids), pos, *modules["vision"](r["pixel_values"]))
            padded = torch.zeros(1, W, H)
            padded[:, :3] = feats[:, :3]
            mask = torch.zeros(1, W, dtype=torch.bool)
            mask[0, :3] = True
            pre = [p.numpy() for p in modules["head_prefix"](padded, mask, r["state"])]
        # head_step's inputs: the quantized head_prefix's outputs of the quantized graphs ...
        for kept, now in zip(store.get(i, 4), pre, strict=True):
            assert np.allclose(kept, now, atol=1e-6)
        # ... at each step of the host's loop, run with head_step before it was quantized.
        steps = []

        def before(x, t, pre=pre):
            with torch.no_grad():
                return float_step(
                    torch.from_numpy(x), torch.from_numpy(t), *map(torch.from_numpy, pre)
                ).numpy()

        groot["integrate"](np, before, r["noise"].numpy(), 2, 1000, steps)
        got = [(x, t) for j, x, t in seen if j == i]
        assert len(got) >= len(steps) and all(
            np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
            for a, b in zip(got[-len(steps) :], steps, strict=True)
        )
    # Each step reads its own frame's head_prefix outputs, whichever frame ran before it.
    _reads_its_frame(modules["head_step"], run, seen, store, 4)


# ---------------------------------------------------------------------------
# π0.5's stages
# ---------------------------------------------------------------------------


class _PiVision(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = torch.nn.Linear(48, H, bias=False)

    def forward(self, image):
        return self.lin(image.reshape(1, 1, 48))


class _PiPrefix(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.k = torch.nn.Linear(H, H, bias=False)
        self.v = torch.nn.Linear(H, H, bias=False)

    def forward(self, embs, pad, pos):
        return self.k(embs) + pos[..., None] * 0.01, self.v(embs)


class _PiStep(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.e = torch.nn.Linear(D, H, bias=False)
        self.d = torch.nn.Linear(H, D, bias=False)

    def forward(self, x, t, keys, values, pad, offset):
        mix = keys.mean(1, keepdim=True) + values.mean(1, keepdim=True)
        return self.d(torch.tanh(self.e(x) + mix + t.reshape(1, 1, 1) * 1e-3 + offset * 1e-3))


def test_pi05s_graphs_are_each_calibrated_on_the_quantized_graphs_before_it(pi05, core, tmp_path):
    torch.manual_seed(7)
    modules = {"vision": _PiVision(), "prefix": _PiPrefix(), "step": _PiStep()}
    float_step = copy.deepcopy(modules["step"])
    linears = pi05["graph_linears"](torch, torch.nn.ModuleDict(modules), modules)
    g = torch.Generator().manual_seed(8)
    records = [
        {
            "images": [torch.randn(1, 3, 4, 4, generator=g), torch.zeros(1, 3, 4, 4)],
            "img_masks": [torch.tensor([True]), torch.tensor([False])],
            "tokens": torch.randint(1, 10, (1, 3), generator=g),
            "masks": torch.tensor([[True, True, False]]),
            "lang": None,
            "noise": torch.randn(1, 4, D, generator=g),
        }
        for _ in range(3)
    ]
    table = torch.randn(10, H)
    lay = {"num_inference_steps": 2, "tokens_per_image": 1, "hidden": H}

    def embed(ids):
        return table[torch.from_numpy(np.asarray(ids, np.int64))]

    store = pi05["ArrayStore"](tmp_path / "items")
    stages = pi05["pi05_onnx_stages"](torch, np, modules, records, lay, embed, store)
    assert [s["name"] for s in stages] == ["vision", "prefix", "step"]
    for r in records:
        assert torch.equal(r["lang"], embed(r["tokens"].numpy()))
    seen = []
    run = stages[2]["run"]
    stages[2]["run"] = lambda item: seen.append(item) or run(item)
    report = pi05["fresh_report"]()
    grid: dict[str, Any] = {}
    account = pi05["graphs_gptq"](
        torch,
        np,
        core,
        stages,
        linears,
        0,
        GROUP,
        report,
        grid,
        pi05["onnx_group"](torch, np, core, linears, report, grid),
    )
    assert {k: a["layers"] for k, a in account.items()} == {"vision": 1, "prefix": 2, "step": 2}
    # One camera present a frame; two Euler steps a frame.
    assert account["vision"]["items"] == 3 and account["step"]["items"] == 3 * 2
    for i, r in enumerate(records):
        images, masks = pi05["camera_feeds"](r)
        with torch.no_grad():
            embs = [
                modules["vision"](torch.from_numpy(img)).numpy() if keep else None
                for img, keep in zip(images, masks, strict=True)
            ]
            e, pad, pos, offset = pi05["prefix_of"](
                np, embs, masks, r["lang"].numpy(), r["masks"].numpy(), 1, H
            )
            keys, values = modules["prefix"](*map(torch.from_numpy, (e, pad, pos)))
        kept = store.get(i, 2)
        assert np.allclose(kept[0], keys.numpy(), atol=1e-6)
        assert np.allclose(kept[1], values.numpy(), atol=1e-6)
        fixed = [keys.numpy(), values.numpy(), pad, offset]
        steps = []

        def before(x, t, fixed=fixed):
            with torch.no_grad():
                return float_step(
                    torch.from_numpy(x), torch.from_numpy(t), *map(torch.from_numpy, fixed)
                ).numpy()

        pi05["integrate"](np, before, r["noise"].numpy(), 2, steps)
        got = [(x, t) for j, x, t in seen if j == i]
        assert len(got) >= len(steps) and all(
            np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
            for a, b in zip(got[-len(steps) :], steps, strict=True)
        )
    _reads_its_frame(modules["step"], run, seen, store, 2)


# ---------------------------------------------------------------------------
# Each policy's GPTQ: its embed graph and its stages
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("policy", ["groot", "pi05"])
def test_gptq_feeds_the_recipes_own_embed_graph_to_the_policys_stages(
    request, tmp_path, monkeypatch, policy
):
    ns = request.getfixturevalue(policy)
    calls: dict[str, Any] = {}
    sentinel = object()

    def quantized_embed(np_, torch_, build, src, dst, threads):
        calls["embed"] = (src, dst, threads)
        build(src, dst)
        return sentinel

    def stages(*args):
        calls["stages"] = args
        return []

    def by_gptq(spec, torch_, np_, pol, modules, record_one, fits, stages_of, guard=None):
        calls["by_gptq"] = (record_one, fits, guard)
        stages_of(["records"], "store")
        return {"method": "gptq"}

    monkeypatch.setitem(ns, "quantized_embed", quantized_embed)
    monkeypatch.setitem(ns, "onnx_int4_by_gptq", by_gptq)
    monkeypatch.setitem(ns, "calibration_record", lambda *a: "record_one")
    spec = {"float_dir": str(tmp_path / "float"), "gptq_dir": str(tmp_path / "g"), "threads": 3}
    if policy == "groot":
        monkeypatch.setitem(ns, "int8_dynamic", lambda *a: calls.setdefault("built", a))
        monkeypatch.setitem(ns, "fits_layout", lambda pol, lay: ("fits", lay))
        monkeypatch.setitem(ns, "groot_onnx_stages", stages)
        got = ns["groot_int4_by_gptq"](spec, torch, np, "policy", "modules", "lay", "table")
        assert calls["built"][1:] == (tmp_path / "g" / "embed.onnx", ["Gather"])
        assert calls["stages"] == (
            torch,
            np,
            "modules",
            ["records"],
            "lay",
            "table",
            sentinel,
            "store",
        )
    else:
        monkeypatch.setitem(ns, "table_int8", lambda *a: calls.setdefault("built", a))
        monkeypatch.setitem(ns, "fits_layout", lambda lay: ("fits", lay))
        monkeypatch.setitem(ns, "pi05_onnx_stages", stages)
        got = ns["pi05_int4_by_gptq"](spec, torch, np, "policy", "modules", "lay")
        assert calls["built"][1:] == (
            tmp_path / "float" / "embed.onnx",
            tmp_path / "g" / "embed.onnx",
        )
        assert calls["stages"] == (torch, np, "modules", ["records"], "lay", sentinel, "store")
    assert got == {"method": "gptq"}
    assert calls["embed"] == (tmp_path / "float" / "embed.onnx", tmp_path / "g" / "embed.onnx", 3)
    # π0.5's frames go through the tokenizer-truncation guard its parity runs use; GR00T has none.
    guard = ns["pi05_calibration_guard"] if policy == "pi05" else None
    assert calls["by_gptq"] == ("record_one", ("fits", "lay"), guard)


@pytest.mark.parametrize("policy", ["groot", "pi05"])
def test_an_embed_graph_that_cannot_be_built_is_gptq_unfinished_saying_why(
    request, tmp_path, monkeypatch, policy
):
    ns = request.getfixturevalue(policy)

    def broken(*a):
        raise OSError("no embed graph")

    monkeypatch.setitem(ns, "quantized_embed", broken)
    monkeypatch.setitem(ns, "onnx_int4_by_gptq", lambda *a: pytest.fail("GPTQ ran"))
    spec = {"float_dir": str(tmp_path), "gptq_dir": str(tmp_path / "g"), "threads": 1}
    args = (
        ("policy", "modules", "lay", "table") if policy == "groot" else ("policy", "modules", "lay")
    )
    got = ns[f"{policy}_int4_by_gptq"](spec, torch, np, *args)
    assert got["method"] == "gptq_unfinished" and "no embed graph" in got["reason"]
