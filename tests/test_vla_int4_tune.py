"""SmolVLA's int4 tuned on a GPU (`vla_int4_tune`): the zero-point grid and its packing,
the tuning itself on a toy policy (where torch is installed), what the script does where it cannot
tune, and what the host says of either."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import test_vla_convert as onnx_base
import test_vla_int4_gptq as litert_base
from test_vla_convert import _detail, _published, _request, _tune_output
from test_vla_int4_gptq import _record_split, _split
from test_vla_onnx_fp16_int4 import _answering, _graph, _int4_record, _report, _run, _script

from litetune import vla_int4_tune, vla_litert
from litetune.checks import Outcome
from litetune.vla_convert import INT4_CHECK, REQUEST_CHECK, audit_verdict, run_vla_onnx_export

run = onnx_base.run
provisions = onnx_base.provisions
_home_elsewhere = onnx_base._home_elsewhere

TUNED = {
    "tuned": True,
    "device": "cuda",
    "steps": 400,
    "fit_frames": 800,
    "fit_episodes": 400,
    "choose_frames": 100,
    "choose_episodes": 80,
    "error_before": 0.041,
    "error_after": 0.0316,
}


@pytest.fixture
def ns(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    namespace = _script(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path / "script"))
    monkeypatch.delitem(sys.modules, "gptq_core", raising=False)
    return namespace


# -- the grid -------------------------------------------------------------------------------------


def _weight(np: Any, rows: int = 24, cols: int = 64) -> tuple[Any, Any]:
    rng = np.random.default_rng(3)
    # Off centre, so a zero point is worth having.
    w = (rng.standard_normal((rows, cols)) + 0.7).astype(np.float32)
    x = rng.standard_normal((400, cols)) @ rng.standard_normal((cols, cols))
    return w, 2.0 / 400 * x.T @ x


def test_the_zero_point_grid_holds_zero_and_is_nearer_than_the_symmetric_one(ns):
    import numpy as np

    core = ns["gptq_core"]()
    w, h = _weight(np)
    codes, scales, zeros = core.gptq_affine(w, h, 16)
    assert codes.shape == w.shape and scales.shape == zeros.shape == (24, 4)
    assert codes.max() <= 15 and zeros.max() <= 15 and (scales > 0).all()
    back = core.dequantize_affine(codes, scales, zeros)
    assert back[1, 17] == (float(codes[1, 17]) - float(zeros[1, 1])) * scales[1, 1]
    q, s = core.gptq(w, h)
    mine = core.weighted_error(w, back, h)
    assert mine < 0.7 * core.weighted_error(w, core.dequantize(q, s), h)
    # GPTQ, not rounding: rounding each group on its own grid is further by the Hessian.
    near = np.empty_like(w)
    for g in range(4):
        part = w[:, g * 16 : g * 16 + 16]
        s1, z1 = core.affine_scale(part)
        near[:, g * 16 : g * 16 + 16] = (
            np.clip(np.rint(part / s1[:, None]) + z1[:, None], 0, 15) - z1[:, None]
        ) * s1[:, None]
    assert mine < 0.8 * core.weighted_error(w, near, h)


@pytest.mark.parametrize("values", ([2.0, 3.0], [-3.0, -2.0], [0.0, 0.0]))
def test_a_group_of_one_sign_keeps_zero_in_its_range(ns, values):
    import numpy as np

    core = ns["gptq_core"]()
    w = np.resize(np.array(values, np.float32), (1, 16))
    s, z = core.affine_scale(w)
    assert 0 <= z[0] <= 15 and z[0] == np.rint(z[0])
    q = np.clip(np.rint(w / s[:, None]) + z[:, None], 0, 15)
    assert np.abs((q - z[:, None]) * s[:, None] - w).max() <= 0.11


@pytest.mark.parametrize("shape", ((4, 40), (4, 48)))
def test_a_weight_the_blocks_or_the_hessian_do_not_fit_is_refused(ns, shape):
    import numpy as np

    core = ns["gptq_core"]()
    with pytest.raises(ValueError, match="whole blocks|Hessian of shape"):
        core.gptq_affine(np.ones(shape, np.float32), np.eye(32), 16)


def test_padding_to_whole_blocks_leaves_the_mean_of_the_diagonal(ns):
    import numpy as np

    h = np.diag([1.0, 3.0, 0.0, 2.0])
    assert ns["padded_square"](np, h, 4) is h
    p = ns["padded_square"](np, h, 6)
    assert p.shape == (6, 6) and (p[:4, :4] == h).all()
    assert p[4, 4] == p[5, 5] == 2.0 and p[4, 5] == 0


def test_each_format_gets_the_grid_it_can_hold(ns):
    import numpy as np

    core = ns["gptq_core"]()
    w, h = _weight(np)
    w72, h72 = _weight(np, cols=72)
    w32, h32 = _weight(np, cols=32)
    weights = {"a": w, "same_input": w + 1, "odd": w72, "one": w32}
    hessians = {"a": h, "same_input": h, "odd": h72, "one": h32}
    onnx = ns["grids"](np, core, weights, hessians, "onnx", 16)
    assert {n: g["q"].shape[1] for n, g in onnx.items()} == {
        "a": 64,
        "same_input": 64,
        "odd": 80,
        "one": 32,
    }
    assert (onnx["same_input"]["q"] == core.gptq_affine(w + 1, h, 16)[0]).all()
    litert = ns["grids"](np, core, weights, hessians, "litert", 32)
    assert (litert["a"]["q"] == core.gptq(w, h)[0]).all() and "z" not in litert["a"]
    # What blocks of 32 cannot hold, and one block: int4, one scale a row, by GPTQ from the
    # layer's own Hessian, on the grid the quantizer's min-max reads back unchanged.
    for name, source, h_ in (("odd", w72, h72), ("one", w32, h32)):
        values = litert[name]["w"]
        q, scale, _ = core.make_recoverable_rows(*core.gptq_rows(source, h_), source)
        assert np.array_equal(values, core.dequantize_rows(q, scale))
        back_q, back_s = core.minmax_rows(values)
        assert np.array_equal(back_q, q) and np.array_equal(back_s, scale)
        assert np.abs(q).max() == 7


@pytest.mark.parametrize(("target", "cols"), (("litert", 72), ("litert", 64), ("onnx", 64)))
def test_layers_whose_hessians_share_a_diagonal_only_each_get_their_own_inverse(ns, target, cols):
    """Two layers with the same diagonal and other correlations: each is GPTQ's from its own
    Hessian, not from the first one's inverse."""
    import numpy as np

    core = ns["gptq_core"]()
    w, h = _weight(np, cols=cols)
    # The same Hessian with every other input's sign flipped: its diagonal, not its correlations.
    sign = np.where(np.arange(cols) % 2, -1.0, 1.0)
    other = h * np.outer(sign, sign)
    assert np.array_equal(np.diag(other), np.diag(h)) and not np.array_equal(other, h)
    weights = {"a": w, "b": w.copy()}
    together = ns["grids"](np, core, weights, {"a": h, "b": other}, target, 16)
    alone = ns["grids"](np, core, {"b": w.copy()}, {"b": other}, target, 16)
    for key in alone["b"]:
        assert np.array_equal(together["b"][key], alone["b"][key]), key


# -- the ONNX file --------------------------------------------------------------------------------


def _tuned_graph(s: dict[str, Any], tmp_path: Path) -> tuple[Any, ...]:
    import numpy as np

    onnx = pytest.importorskip("onnx")
    core = s["gptq_core"]()
    src, weights = _graph(np, tmp_path)
    model = onnx.load(str(src))
    layouts = {w: layout for _, w, layout, _ in s["weight_sites"](model)}
    grid = {}
    for name, layout in layouts.items():
        w = np.ascontiguousarray(weights[name] if layout == "nk" else weights[name].T)
        k = w.shape[1]
        h = s["padded_square"](np, np.eye(k), 16)
        padded = np.zeros((w.shape[0], len(h)), np.float32)
        padded[:, :k] = w
        q, scales, zeros = core.gptq_affine(padded, h, 16)
        grid[name] = (q, scales, k, zeros)
    return onnx, np, core, src, model, layouts, grid


def test_onnx_runtime_computes_with_the_codes_scales_and_zero_points(ns, tmp_path):
    pytest.importorskip("onnxruntime")
    onnx, np, core, src, model, layouts, grid = _tuned_graph(ns, tmp_path)
    # 72 columns are five blocks of 16 (an odd count of zero points a row) and 40 are three.
    assert [grid[n][3].shape[1] for n in ("m.a.weight", "val_9", "m.g.weight")] == [5, 3, 3]
    ns["TABLE_VALUES"] = 64 * 72
    written = ns["int4_graph"](np, model, grid, 32)
    tables = ns["table_rows_int8"](np, model)
    assert tables == ["table_int8_rows", "table_row_scales"]
    dst = tmp_path / "int4" / "model.onnx"
    dst.parent.mkdir()
    ns["save_external"](onnx, model, dst)
    assert ns["float_weights"](src, dst, "int4")["float_weights"] == []
    assert ns["int4_held"](np, dst, written) == {"weights": 3, "equal": 3, "differ": []}
    summary = ns["nbits_summary"](dst)
    assert summary["matmul_nbits_by_bits"] == {"4": 4}
    assert summary["matmul_nbits_by_block"] == {"16": 4}

    m = onnx.load(str(src))
    for t in m.graph.initializer:
        if t.name in grid:
            q, scales, k, zeros = grid[t.name]
            back = core.dequantize_affine(q, scales, zeros)[:, :k]
            back = back if layouts[t.name] == "nk" else back.T
            t.CopyFrom(onnx.numpy_helper.from_array(np.ascontiguousarray(back), t.name))
        elif t.name == "table":
            q, s = ns["rows_int8"](np, onnx.numpy_helper.to_array(t))
            t.CopyFrom(onnx.numpy_helper.from_array(q * s, t.name))
    expected = tmp_path / "expected.onnx"
    onnx.save_model(m, str(expected))
    ids = np.array([[0, 7, 31]], dtype=np.int64)
    assert np.allclose(_run(dst, ids), _run(expected, ids), rtol=1e-4, atol=1e-2)


@pytest.mark.parametrize("change", ("value", "unread"))
def test_a_zero_point_changed_or_not_read_is_named(ns, tmp_path, change):
    onnx, np, _, _, model, _, grid = _tuned_graph(ns, tmp_path)
    written = ns["int4_graph"](np, model, grid, 32)
    if change == "value":
        t = next(i for i in model.graph.initializer if i.name == "val_9_int4_zero_points")
        v = onnx.numpy_helper.to_array(t).copy()
        v[0] ^= 1
        t.CopyFrom(onnx.numpy_helper.from_array(v, t.name))
    else:
        node = next(n for n in model.graph.node if "val_9_int4" in n.input)
        del node.input[3]
    dst = tmp_path / "changed.onnx"
    onnx.save_model(model, str(dst))
    assert ns["int4_held"](np, dst, written)["differ"] == ["val_9"]


def test_a_table_something_else_reads_stays_as_it_is(ns, tmp_path):
    onnx, np, _, _, model, _, _ = _tuned_graph(ns, tmp_path)
    assert ns["table_rows_int8"](np, model) == []  # below TABLE_VALUES
    ns["TABLE_VALUES"] = 64 * 72
    model.graph.node.append(onnx.helper.make_node("Neg", ["table"], ["negated"]))
    assert ns["table_rows_int8"](np, model) == []


# -- where it cannot tune -------------------------------------------------------------------------


def _gpu(kind: str | None, free: float) -> Any:
    return SimpleNamespace(
        cuda=SimpleNamespace(
            empty_cache=lambda: None,
            is_available=lambda: kind == "cuda",
            mem_get_info=lambda: (free, free + 1),
        ),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: kind == "mps")),
        mps=SimpleNamespace(
            empty_cache=lambda: None,
            recommended_max_memory=lambda: free + 1e9,
            driver_allocated_memory=lambda: 1e9,
        ),
    )


@pytest.mark.parametrize(
    ("kind", "free", "expected"),
    [("cuda", 40e9, 4), ("cuda", 23e9, 2), ("cuda", 15e9, 1), ("mps", 30e9, 4), ("mps", 18e9, 2)],
)
def test_the_micro_batch_is_the_one_the_free_memory_holds(ns, kind, free, expected):
    ns["available_memory"] = lambda: 64e9
    assert ns["tuning_device"](_gpu(kind, free), "auto") == (kind, expected)


@pytest.mark.parametrize(
    ("kind", "free", "setting", "said"),
    [
        (None, 0, "auto", "no GPU to tune int4 on"),
        ("cuda", 80e9, "cpu", "LITETUNE_DEVICE is cpu"),
        ("cuda", 8e9, "auto", "takes 14 GB of free GPU memory, and this cuda has 8"),
    ],
)
def test_without_a_gpu_that_holds_it_the_mix_is_made_saying_why(ns, kind, free, setting, said):
    tuned, record = ns["tune_or_reason"](
        _gpu(kind, free), None, None, {"tune": {"device": setting}}, "onnx", 16
    )
    assert tuned is None and record["tuned"] is False and said in record["reason"]


def test_a_macs_gpu_has_no_more_than_the_machine_has_free(ns):
    ns["available_memory"] = lambda: 19e9
    assert ns["tuning_device"](_gpu("mps", 40e9), "auto") == ("mps", 2)
    ns["available_memory"] = lambda: 5e9
    with pytest.raises(ns["NotTuned"], match="this mps has 5"):
        ns["tuning_device"](_gpu("mps", 40e9), "auto")


def test_a_gpu_that_cannot_be_released_does_not_stop_the_conversion(ns):
    def broken(torch: Any) -> None:
        raise RuntimeError("CUDA error: device-side assert triggered")

    ns["release_gpu"] = broken
    tuned, record = ns["tune_or_reason"](
        _gpu(None, 0), None, None, {"tune": {"device": "auto"}}, "onnx", 16
    )
    assert tuned is None and record["reason"] == "no GPU to tune int4 on"
    assert record["gpu_not_released"].startswith("RuntimeError: CUDA error")


def test_a_failures_record_names_files_and_no_folder(ns):
    def load() -> Any:
        raise OSError("[Errno 2] No such file: '/srv/secret-env/lib/model.safetensors'")

    _, record = ns["tune_or_reason"](
        _gpu("cuda", 80e9), None, load, {"tune": {"device": "auto"}}, "onnx", 16
    )
    assert record["reason"].endswith("No such file: 'model.safetensors'")
    assert any(line.startswith("test_vla_int4_tune.py:") for line in record["traceback"])
    kept = ns["not_kept"]({}, "at /srv/secret-env/x.py, 3/4 of https and C:\\Users\\me\\y.py")
    assert kept["reason"] == "at x.py, 3/4 of https and y.py"
    assert not any(c in json.dumps([record, kept]) for c in ("secret-env", "Users"))


def test_tuning_too_slow_for_the_time_limit_is_given_up_early(ns):
    seen: dict[str, Any] = {}
    # At 1e-9 s every machine is too slow; the steps after the tenth are not run.
    tuned, record = _tune(ns, "onnx", seen, max_seconds=1e-9)
    assert tuned is None and "more than the 0 the time limit leaves it" in record["reason"]
    assert "checks" not in record


def test_a_failure_while_tuning_is_a_reason_not_a_stop(ns):
    def load() -> Any:
        raise OSError("no such policy")

    tuned, record = ns["tune_or_reason"](
        _gpu("cuda", 80e9), None, load, {"tune": {"device": "auto"}}, "onnx", 16
    )
    assert tuned is None and record["reason"] == "tuning failed: OSError: no such policy"
    assert record["traceback"][-1].endswith(" load")


def test_the_held_out_episodes_are_a_share_of_every_task_that_can_spare_one(ns):
    task_of = {**dict.fromkeys(range(12), "a"), **dict.fromkeys(range(12, 15), "b"), 15: "c"}
    fit, choose = ns["held_out"](random.Random(0), list(range(16)), task_of)
    assert sorted(fit + choose) == list(range(16)) and not set(fit) & set(choose)
    assert [sum(task_of[e] == t for e in choose) for t in "abc"] == [2, 1, 0]


# -- the tuning, on a toy policy ------------------------------------------------------------------


def _toy(torch: Any) -> Any:
    """A policy with what the tuning reads of SmolVLA's: linear layers with and without a bias, a
    norm, a token table, a layer no frame reaches and one whose output is thrown away."""
    nn = torch.nn
    torch.manual_seed(0)

    class LayerNorm(torch.nn.LayerNorm):
        pass

    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.table = nn.Embedding(50, 64)
            self.a = nn.Linear(64, 72, bias=False)
            self.norm = LayerNorm(72)
            self.b = nn.Linear(72, 64)
            self.c = nn.Linear(32, 64)
            self.out = nn.Linear(64, 8)
            self.unused = nn.Linear(64, 64)
            self.dead = nn.Linear(64, 64)

        def sample_actions(
            self, images: Any, masks: Any, tokens: Any, mask: Any, state: Any, noise: Any
        ) -> Any:
            words = (self.table(tokens) * mask[..., None]).sum(1)
            x = self.a(words + images[0].mean((1, 2, 3))[:, None])
            x = self.b(self.norm(torch.tanh(x)))
            self.dead(x)
            x = torch.tanh(x + self.c(state))[:, None] + torch.nn.functional.pad(noise, (0, 56))
            return self.out(x)

    config = SimpleNamespace(
        tokenizer_max_length=6,
        image_features=["cam"],
        chunk_size=5,
        max_action_dim=8,
        action_feature=SimpleNamespace(shape=(7,)),
    )
    model = Model().float()
    return SimpleNamespace(
        model=model,
        config=config,
        _prepare_batch=lambda batch: batch,
        prepare_images=lambda batch: ([batch["cam"]], [None]),
        prepare_state=lambda batch: batch["observation.state"],
    )


def _toy_dataset(torch: Any, seen: dict[str, Any]) -> Any:
    def dataset_of(episodes: list[int]) -> Any:
        seen["episodes"] = episodes
        rows = [e for e in episodes for _ in range(4)]

        class Data:
            hf_dataset = {"episode_index": rows}

            def __getitem__(self, i: int) -> Any:
                g = torch.Generator().manual_seed(i)
                seen.setdefault("rows", []).append(i)
                n = 3 + i % 3
                return {
                    "cam": torch.rand((3, 4, 4), generator=g),
                    "observation.state": torch.randn((32,), generator=g),
                    "observation.language.tokens": torch.randint(0, 50, (n,), generator=g),
                    "observation.language.attention_mask": torch.ones(n, dtype=torch.bool),
                }

        return Data()

    return lambda *_: (dataset_of, lambda b: b, {e: e % 4 for e in range(40)}, list(range(40)))


def _toy_cal(**tune: Any) -> dict[str, Any]:
    return {
        "seed": 0,
        "block": 32,
        "tune": {
            **vla_int4_tune.tuning_spec(3600),
            "fit_frames": 96,
            "choose_frames": 16,
            "min_episodes": 40,
            "hessian_frames": 32,
            "phases": [[30, 1e-2], [30, 3e-3]],
            "check_every": 10,
            # A toy gains 5% to 10%.
            "min_gain": 0.02,
            **tune,
        },
    }


def _tune(ns: dict[str, Any], target: str, seen: dict[str, Any] | None = None, **tune: Any) -> Any:
    torch = pytest.importorskip("torch")
    import numpy as np

    ns["calibration_dataset"] = _toy_dataset(torch, seen if seen is not None else {})
    ns["tuning_device"] = lambda torch, setting: ("cpu", 4)
    ns["TABLE_VALUES"] = 50 * 64
    return ns["tune_or_reason"](
        torch, np, lambda: _toy(torch), _toy_cal(**tune), target, 16 if target == "onnx" else 32
    )


@pytest.mark.parametrize("target", ("onnx", "litert"))
def test_tuning_brings_the_actions_nearer_and_moves_no_integer(ns, target):
    torch = pytest.importorskip("torch")
    import numpy as np

    made: dict[str, Any] = {}
    grids = ns["grids"]

    def kept(*args: Any) -> Any:
        out = grids(*args)
        made.update({n: {k: v.copy() for k, v in g.items()} for n, g in out.items()})
        return out

    ns["grids"] = kept
    tuned, record = _tune(ns, target)
    assert tuned is not None, record
    assert record["tuned"] and record["steps"] == 60 and record["best_step"] > 0
    assert record["error_after"] < 0.98 * record["error_before"]
    assert record["error_after"] == min(e for _, e in record["checks"])
    assert set(tuned["layers"]) == {"a", "b", "c", "out", "dead"}  # not `unused`
    for name, one in tuned["layers"].items():
        for key in ("q", "z"):
            assert (key in one) == (key in made[name])
            if key in one:
                assert (one[key] == made[name][key]).all()
    assert (tuned["layers"]["a"]["s"] != made["a"]["s"]).any()
    assert tuned["layers"]["a"]["b"].abs().max() > 0  # a layer that had no bias gets one

    # Written into the policy a graph is exported from: the actions the tuning measured.
    core = ns["gptq_core"]()
    policy, teacher = _toy(torch), _toy(torch)
    before = {k: v.clone() for k, v in policy.model.state_dict().items()}
    undo = ns["put_tuned"](torch, np, core, policy, tuned)
    assert policy.model.a.bias is not None
    if target == "onnx":
        q, s = ns["rows_int8"](np, policy.model.table.weight.detach().numpy())
        table = policy.model.table.weight.detach().clone()
        policy.model.table.weight.data.copy_(torch.from_numpy(q * s))
        _, choose, _ = ns["tuning_frames"](torch, teacher, _toy_cal(), _toy_cal()["tune"])
        noise = ns["frame_noise"](torch, teacher, 16, _toy_cal()["tune"]["seed"] + 1)
        with torch.no_grad():
            got, want = (
                ns["policy_actions"](torch, p, choose, list(range(16)), noise, "cpu")
                for p in (policy, teacher)
            )
        assert float((got - want)[:, :1].abs().mean()) == pytest.approx(
            record["error_after"], rel=1e-3
        )
        policy.model.table.weight.data.copy_(table)
    undo()
    after = policy.model.state_dict()
    assert after.keys() == before.keys() and all((after[k] == v).all() for k, v in before.items())


def test_the_frames_held_out_are_of_other_episodes_padded_to_the_graphs_width(ns):
    torch = pytest.importorskip("torch")
    seen: dict[str, Any] = {}
    ns["calibration_dataset"] = _toy_dataset(torch, seen)
    fit, choose, record = ns["tuning_frames"](torch, _toy(torch), _toy_cal(), _toy_cal()["tune"])
    assert fit["observation.language.tokens"].shape == (96, 6)
    assert not fit["observation.language.attention_mask"][:, 5].any()
    assert choose["cam"].dtype == torch.float16 and len(choose["cam"]) == 16
    # The first row read is the one a frame's size is taken from.
    episode = [seen["episodes"][r // 4] for r in seen["rows"][1:]]
    assert not set(episode[:96]) & set(episode[96:])
    assert record["fit_episodes"] == len(set(episode[:96])) and record["tasks"] == 4
    assert record["choose_episodes"] == len(set(episode[96:]))


def test_tuning_that_gains_too_little_leaves_the_mix(ns):
    tuned, record = _tune(ns, "onnx", phases=[[2, 0.0]], min_gain=0.1)
    assert tuned is None and "less than 10% nearer" in record["reason"]


def test_a_loss_that_stops_being_a_number_ends_the_phases_and_keeps_the_best_step(ns):
    torch = pytest.importorskip("torch")
    actions, calls = ns["policy_actions"], []

    def failing(torch_: Any, policy: Any, *rest: Any) -> Any:
        out = actions(torch_, policy, *rest)
        if out.requires_grad:
            calls.append(1)
            if len(calls) > 80:
                return out * float("nan")
        return out

    ns["policy_actions"] = failing
    tuned, record = _tune(ns, "onnx")
    assert tuned is not None and "not finite at step 41" in record["stopped"]
    assert 0 < record["best_step"] <= 40 and record["checks"][-1][0] == 40
    assert all(torch.isfinite(o["b"]).all() for o in tuned["layers"].values())


@pytest.mark.parametrize("fits", (2, 0))
def test_out_of_memory_takes_a_smaller_micro_batch_and_then_the_mix(ns, fits):
    actions = ns["policy_actions"]

    def tight(torch_: Any, policy: Any, batch: Any, index: Any, *rest: Any) -> Any:
        out = actions(torch_, policy, batch, index, *rest)
        if out.requires_grad and len(index) > fits:
            raise RuntimeError("MPS backend out of memory")
        return out

    ns["policy_actions"] = tight
    tuned, record = _tune(ns, "onnx")
    if fits:
        assert tuned is not None and record["micro_batch"] == 2
    else:
        assert tuned is None and "out of memory" in record["reason"]


def test_the_graph_of_a_failed_backward_is_let_go_before_the_retry(ns, monkeypatch):
    torch = pytest.importorskip("torch")
    import weakref

    actions, backward = ns["policy_actions"], torch.Tensor.backward
    failed: list[Any] = []
    alive: list[bool] = []

    def watched(torch_: Any, *rest: Any) -> Any:
        if failed and not alive:
            alive.append(failed[0]() is not None)
        return actions(torch_, *rest)

    def once(self: Any, *a: Any, **kw: Any) -> Any:
        if not failed:
            failed.append(weakref.ref(self))
            raise RuntimeError("CUDA out of memory")
        return backward(self, *a, **kw)

    ns["policy_actions"] = watched
    monkeypatch.setattr(torch.Tensor, "backward", once)
    tuned, record = _tune(ns, "onnx")
    assert tuned is not None and record["micro_batch"] == 2
    assert alive == [False]


def test_large_pictures_give_fewer_frames(ns):
    torch = pytest.importorskip("torch")
    ns["calibration_dataset"] = _toy_dataset(torch, {})
    ns["FRAME_BYTES"] = 56 * 3 * 4 * 4 * 2  # half of the 112 frames asked for
    _, _, record = ns["tuning_frames"](
        torch, _toy(torch), _toy_cal(), {**_toy_cal()["tune"], "min_fit_frames": 1}
    )
    assert (record["fit_frames"], record["choose_frames"]) == (48, 8)
    assert record["hessian_episodes"] <= record["fit_episodes"] <= 48


# -- the ONNX path whole, exported for real --------------------------------------------------------


NAMES = ["cam", "state", "tokens", "mask", "noise"]


def _onnx_run(ns: dict[str, Any], tmp_path: Path) -> tuple[Any, ...]:
    """What `main` hands `int4_answer`, for the toy policy."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")
    import numpy as np

    policy = _toy(torch)

    nn: Any = torch.nn

    class Whole(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = policy.model

        def forward(self, cam: Any, state: Any, tokens: Any, mask: Any, noise: Any) -> Any:
            return self.model.sample_actions([cam], [None], tokens, mask, state, noise)

    whole = Whole().eval()
    g = torch.Generator().manual_seed(1)
    probe = (
        torch.rand((1, 3, 4, 4), generator=g),
        torch.randn((1, 32), generator=g),
        torch.randint(0, 50, (1, 6), generator=g),
        torch.ones((1, 6), dtype=torch.bool),
        torch.randn((1, 5, 8), generator=g),
    )

    def export(path: Path) -> None:
        with torch.no_grad():
            torch.onnx.export(
                whole,
                probe,
                str(path),
                dynamo=True,
                opset_version=18,
                external_data=True,
                input_names=NAMES,
                output_names=["actions"],
            )

    dirs = {r: tmp_path / r for r in ("fp32", "int4", "tuned_float")}
    dirs["fp32"].mkdir()
    export(dirs["fp32"] / "model.onnx")
    ns["load"] = lambda path: _toy(torch)
    ns["calibration_dataset"] = _toy_dataset(torch, {})
    ns["tuning_device"] = lambda torch, setting: ("cpu", 4)
    ns["TABLE_VALUES"] = 50 * 64
    spec = {
        "policy": "p",
        "dirs": {r: str(d) for r, d in dirs.items()},
        "tuned_float": str(dirs["tuned_float"]),
        "tuned_block": 16,
        "block": 32,
        "half_min_elements": 1024,
        "seed": 0,
        "calibration": {**_toy_cal(), "min_frames": 1, "batch": 1},
    }
    with torch.no_grad():
        refs = [whole(*probe).numpy()]
    return spec, (torch, np, policy, NAMES, [probe], refs, 7), export


def test_the_tuned_graph_is_the_tuned_policy_and_names_no_local_file(ns, tmp_path):
    spec, args, export = _onnx_run(ns, tmp_path)
    before = {k: v.clone() for k, v in args[2].model.state_dict().items()}
    kept: dict[str, Any] = {}
    real = ns["put_tuned"]

    def put(torch: Any, np: Any, core: Any, policy: Any, tuned: Any) -> Any:
        undo = real(torch, np, core, policy, tuned)
        table = policy.model.table.weight
        q, s = ns["rows_int8"](np, table.detach().numpy())
        was = table.detach().clone()
        table.data.copy_(torch.from_numpy(q * s))
        cam, state, tokens, mask, noise = args[4][0]
        with torch.no_grad():
            kept["actions"] = policy.model.sample_actions([cam], [None], tokens, mask, state, noise)
        table.data.copy_(was)
        return undo

    ns["put_tuned"] = put
    answer = ns["int4_answer"](spec, *args, export=export)
    assert answer["ok"] and vla_int4_tune.tuned(answer["int4_weights"])
    assert answer["int4_weights"]["file_check"]["differ"] == []
    assert answer["dtype_audit"]["matmul_nbits_by_block"] == {"16": 4}  # `dead` is not in it
    assert answer["int4_weights"]["layers_not_in_graph"] == ["dead"]
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    path = tmp_path / "int4" / "model.onnx"
    model = onnx.load(str(path))
    assert not any(n.metadata_props or n.doc_string for n in model.graph.node)
    assert b".py" not in path.read_bytes()
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = session.run(None, {n: v.numpy() for n, v in zip(NAMES, args[4][0], strict=True)})[0]
    # The bias and small tensors are float32, the large ones float16.
    assert abs(got - kept["actions"].numpy()).max() < 2e-3
    after = args[2].model.state_dict()
    assert after.keys() == before.keys() and all((after[k] == v).all() for k, v in before.items())


@pytest.mark.parametrize("fault", ("export", "held", "parity", "signature", "unreached"))
def test_a_tuned_graph_that_is_not_sound_is_gptq_unfinished_and_no_mix_is_made(
    ns, tmp_path, fault, capfd
):
    # The untuned GPTQ ran after it, on the CPU, as LiteRT's did.
    spec, args, export = _onnx_run(ns, tmp_path)
    mix: list[Any] = []

    def int4(spec: Any, torch: Any, np: Any, policy: Any, src: Any, dst: Any) -> Any:
        mix.append(src)
        for end in ("", ".data"):
            if src.with_name(src.name + end).is_file():
                dst.with_name(dst.name + end).write_bytes(
                    src.with_name(src.name + end).read_bytes()
                )
        return {"method": "gptq", "written": {}}

    ns["int4"] = int4
    if fault == "export":

        def export(path: Path) -> None:
            raise RuntimeError("no export")

    elif fault == "held":
        ns["int4_held"] = lambda np, path, written: {"differ": ["a"] if written else []}
    elif fault == "parity":
        real = ns["parity"]
        ns["parity"] = lambda *a: {**real(*a), "finite": bool(mix)}
    elif fault == "signature":
        real_parity = ns["parity"]
        ns["parity"] = lambda *a: real_parity(*a) if mix else {"probe_inputs": 1}
    else:
        tune = ns["tuned_int4"]

        def without_a_layer(*a: Any) -> Any:
            tuned, record = tune(*a)
            del tuned["layers"]["b"]
            return tuned, record

        ns["tuned_int4"] = without_a_layer
    answer = ns["int4_answer"](spec, *args, export=export)
    assert mix == [] and answer["ok"] is False and answer["phase"] == "gptq"
    int4 = answer["int4_weights"]
    assert int4["method"] == "gptq_unfinished" and "LITETUNE_DEVICE=cpu" in int4["reason"]
    tuning = int4["tuning"]
    assert tuning["tuned"] is False and tuning["error_after"] > 0
    assert "_not_written" not in tuning
    assert "litetune: int4: " in capfd.readouterr().err
    said = {
        "export": "RuntimeError: no export",
        "held": "1 packed weight(s) are not in the file",
        "parity": "actions are not finite",
        "signature": "it does not take the policy's inputs",
        "unreached": "1 layer(s) of the graph were not tuned: b",
    }[fault]
    assert said in tuning["reason"] and said in int4["reason"]


def test_no_parity_runs_after_a_rejected_tuned_file(ns, tmp_path):
    # The mix was quantized and compared again after the rejection.
    spec, args, export = _onnx_run(ns, tmp_path)
    real, calls = ns["parity"], []

    def parity(*a: Any) -> Any:
        calls.append(1)
        return {**real(*a), "finite": False}

    ns["parity"] = parity
    answer = ns["int4_answer"](spec, *args, export=export)
    assert len(calls) == 1 and answer["int4_weights"]["method"] == "gptq_unfinished"


def test_a_smaller_micro_batch_gives_the_same_gradient(ns, monkeypatch):
    torch = pytest.importorskip("torch")
    clip, first = torch.nn.utils.clip_grad_norm_, {}
    # Every value of the first step's gradient, not its norm, which a wrong sign keeps.
    for micro in (8, 2):
        steps: list[Any] = []

        def seen(params: Any, limit: float, steps: list[Any] = steps) -> Any:
            steps.append(torch.cat([p.grad.flatten() for p in params if p.grad is not None]))
            return clip(params, limit)

        monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", seen)
        _tune_with_micro(ns, micro)
        first[micro] = steps[0]
    assert torch.allclose(first[2], first[8], rtol=1e-3, atol=1e-5) and first[8].abs().max() > 1e-3


def _tune_with_micro(ns: dict[str, Any], micro: int) -> None:
    torch = pytest.importorskip("torch")
    import numpy as np

    ns["calibration_dataset"] = _toy_dataset(torch, {})
    ns["tuning_device"] = lambda torch, setting: ("cpu", micro)
    cal = _toy_cal(phases=[[1, 1e-3]])
    ns["tune_or_reason"](torch, np, lambda: _toy(torch), cal, "onnx", 16)


def test_litert_leaves_the_vision_encoders_norms_alone(ns):
    torch = pytest.importorskip("torch")
    model = torch.nn.ModuleDict(
        {"vision_model": torch.nn.LayerNorm(4), "text": torch.nn.LayerNorm(4)}
    )
    assert set(ns["tuned_norms"](torch, model, "onnx")) == {"vision_model", "text"}
    assert set(ns["tuned_norms"](torch, model, "litert")) == {"text"}


def test_a_graph_weight_that_is_no_tuned_layers_is_refused(ns, tmp_path):
    torch = pytest.importorskip("torch")
    onnx, np, _, _, model, _, _ = _tuned_graph(ns, tmp_path)
    policy = SimpleNamespace(model=torch.nn.Sequential(torch.nn.Linear(8, 8)))
    with pytest.raises(ValueError, match="equal no single layer"):
        ns["tuned_weights"](np, torch, policy, model, {"layers": {}}, TUNED)


# -- convert litertlm's half ----------------------------------------------------------------------


def _litert(tmp_path: Path, monkeypatch: Any) -> dict[str, Any]:
    ns = litert_base._script()
    folder = tmp_path / "core"
    folder.mkdir()
    (folder / "gptq_core.py").write_bytes(Path(vla_litert.int4_gptq.CORE_FILE).read_bytes())
    monkeypatch.syspath_prepend(str(folder))
    monkeypatch.delitem(sys.modules, "gptq_core", raising=False)
    ns["__file__"] = str(folder / "s.py")
    return ns


def test_the_tuned_policy_is_exported_on_the_readable_grid_and_given_back(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    import numpy as np

    ns = _litert(tmp_path, monkeypatch)
    tuned, record = _tune(ns, "litert")
    assert tuned is not None, record
    core = ns["gptq_core"]()
    # No two levels one step apart: the quantizer would read another scale off this block.
    tuned["layers"]["a"]["q"][0, :32] = np.resize(np.array([0, 2, -5], np.int8), 32)
    policy = _toy(torch)
    before = {k: v.clone() for k, v in policy.model.state_dict().items()}
    exported: dict[str, Any] = {}

    def convert(whole: Any, trace: Any, enable_x64: bool) -> Any:
        exported.update({k: v.clone() for k, v in policy.model.state_dict().items()})
        exported["held"] = "forward" in policy.model.norm.__dict__
        return SimpleNamespace(export=lambda path: Path(path).write_bytes(b"f"))

    ns["rescale_off_grid"] = lambda *a: []
    batch = {
        "cam": torch.rand((1, 3, 4, 4)),
        "observation.state": torch.zeros((1, 32)),
        "observation.language.tokens": torch.zeros((1, 6), dtype=torch.long),
        "observation.language.attention_mask": torch.ones((1, 6)),
    }

    def whole() -> Any:
        return ns["policy_actions"](torch, policy, batch, [0], torch.zeros((1, 5, 8)), "cpu")

    got = ns["int4_tuned"](
        {"gptq_float": str(tmp_path / "g" / "model.tflite"), "calibration": {"block": 32}},
        torch,
        np,
        SimpleNamespace(convert=convert),
        policy,
        whole,
        (),
        tuned,
        record,
    )
    # `b` reads the norm; the 72-wide and one-block-wide weights are in the grid by their
    # channelwise values, which `grid_check` matches by integers.
    assert exported["held"] and got["norms_held"] == 1 and got["repaired_blocks"] >= 1
    assert set(got["grid"]) == {"a", "b", "c", "out", "dead"} and "protected_weights" not in got
    for name, values in got["grid"].items():
        assert (exported[f"{name}.weight"].numpy() == values).all()
        if values.shape[1] % 32 == 0 and values.shape[1] > 32:
            assert core.readable(*core.readback(values)).all()
            assert (core.dequantize(*core.readback(values)) == values).all()
        else:
            # One scale a row: the quantizer's min-max reads back the tuned integers.
            q, _ = core.minmax_rows(values)
            assert np.abs(q).max() <= 7 and (np.abs(q).max(axis=1) == 7).all()
    assert exported["a.bias"].abs().max() > 0
    assert (exported["norm.weight"] != before["norm.weight"]).any()
    after = policy.model.state_dict()
    assert after.keys() == before.keys() and all((after[k] == v).all() for k, v in before.items())
    assert "forward" not in policy.model.norm.__dict__


def test_a_tuned_litert_file_that_is_not_sound_is_named(tmp_path, monkeypatch):
    ns = _litert(tmp_path, monkeypatch)
    held = {"shipped": 2, "unmatched": [], "absent": [], "not_int4_block32": []}
    ran = {"finite": True, "probe_inputs": 1, "per_input": [{}]}
    fc, no = "FULLY_CONNECTED", False
    # lerobot/smolvla_libero's own rows (2026-12-21), the unaligned ones int4 channelwise as the
    # rules now write them.
    rows = [
        ["EMBEDDING_LOOKUP", "INT8", True, no, no, no, no, 1],
        [fc, "INT4", True, no, no, True, no, 2],
        [fc, "INT4", True, True, no, no, no, 163],
        [fc, "INT4", True, no, True, no, True, 18],
        # The vision tower's patch convolution, its kernel float32.
        ["CONV_2D", "FLOAT32", no, no, no, no, no, 1],
    ]
    good = {
        "int4_weights": {"method": "gptq", "bundle_check": held},
        "parity": ran,
        "dtype_audit": {"weights": rows},
    }

    def judged(made: Any) -> Any:
        ns["recipe_answer"] = lambda *a, **kw: made
        return ns["tuned_answer"]({}, {}, None, [], [], 7, {})

    assert judged(good) == (good, None)
    for bad in (
        {**good, "parity": {**ran, "finite": False}},
        # The signature is not the interface's, and an output of another shape.
        {**good, "parity": {"probe_inputs": 1}},
        {**good, "parity": {**ran, "per_input": []}},
        *(
            {**good, "dtype_audit": {"weights": [*rows, bad]}}
            for bad in (
                [fc, "FLOAT32", no, no, True, no, no, 1],
                [fc, "INT8", True, no, no, no, no, 1],
                [fc, "INT8", True, no, True, no, no, 1],
                [fc, "INT4", True, True, True, no, no, 1],
                [fc, "INT4", True, no, no, no, no, 1],
                ["EMBEDDING_LOOKUP", "FLOAT32", no, no, no, no, no, 1],
            )
        ),
        {**good, "int4_weights": {"method": "round_to_nearest", "reason": "refused"}},
        *(
            {**good, "int4_weights": {"method": "gptq", "bundle_check": {**held, **over}}}
            for over in (
                {"unmatched": ["w"]},
                {"absent": ["w"]},
                {"not_int4_block32": ["w"]},
                {"readings_differ": ["w"]},
                {"shipped": 0},
            )
        ),
    ):
        made, problem = judged(bad)
        assert made is None and problem

    def stopped(*a: Any, **kw: Any) -> Any:
        raise ns["Stopped"]("audit", ValueError("unreadable"))

    ns["recipe_answer"] = stopped
    made, problem = ns["tuned_answer"]({}, {}, None, [], [], 7, {})
    assert made is None and problem.startswith("audit: ValueError: unreadable")


def _litert_main(
    ns: dict[str, Any], tmp_path: Path, problems: list[Any], **steps: Any
) -> tuple[Any, list[str]]:
    """The script's `main` with everything it calls replaced (`steps` for some of them), and the
    order of the calls."""
    import numpy as np

    order: list[str] = []
    policy = SimpleNamespace(model=SimpleNamespace())
    face = {"camera_keys": ["cam"], "action_dim": 7, "max_action_dim": 8}

    def says(name: str, value: Any = None) -> Any:
        def call(*a: Any, **kw: Any) -> Any:
            order.append(name)
            return value

        return call

    def tuned_file(*a: Any) -> Any:
        order.append("tuned file")
        return {"tuned": 1}, problems.pop()

    def recipe(spec: Any, entry: Any, *a: Any, **kw: Any) -> Any:
        order.append("recipe")
        return {"int4_weights": a[-1]}

    out = SimpleNamespace(numpy=lambda: np.zeros((1, 5, 8), np.float32))
    ns.update(
        load=lambda path: policy,
        interface=lambda policy: face,
        draw=lambda *a: (),
        wrapper=lambda *a: lambda *b: out,
        tune_or_reason=says("tune", ({}, dict(TUNED))),
        apply_patches=says("patch", {}),
        int4_tuned=says("tuned export", {"method": "gptq", "tuning": dict(TUNED)}),
        int4_by_gptq=says("untuned", {"method": "gptq"}),
        tuned_answer=tuned_file,
        recipe_answer=recipe,
    )
    ns.update(steps)
    fakes = {
        "litert_torch": SimpleNamespace(
            convert=lambda *a, **kw: SimpleNamespace(export=lambda path: None)
        ),
        "ai_edge_litert.compiled_model": SimpleNamespace(),
        "litert_quantizer.quantizer": SimpleNamespace(),
    }
    real = __import__
    ns["__builtins__"] = {
        **(__builtins__ if isinstance(__builtins__, dict) else vars(__builtins__)),
        "__import__": lambda name, *a, **kw: fakes[name] if name in fakes else real(name, *a, **kw),
    }
    spec = {
        "policy": "p",
        "seed": 0,
        "probe_inputs": 1,
        "float": str(tmp_path / "f" / "model.tflite"),
        "calibration": {"block": 32},
        "recipes": [{"name": "int4", "gptq": {"readback": "r"}}],
    }
    return ns["main"](spec, {"recipes": {}}), order


def test_litert_tunes_before_it_rewrites_the_policys_classes(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    ns = _litert(tmp_path, monkeypatch)
    answer, order = _litert_main(ns, tmp_path, [None])
    assert order == ["tune", "patch", "tuned export", "tuned file"]
    assert answer["recipes"]["int4"] == {"tuned": 1}


def test_a_tuned_litert_file_that_is_not_kept_is_gptq_unfinished_and_not_made_again(
    tmp_path, monkeypatch, capfd
):
    # The L4 run of 2026-12-31: after the tuned file was refused, GPTQ without tuning ran over
    # 80 minutes on the CPU. Now int4 is not written, and the reason is on stderr at once.
    pytest.importorskip("torch")
    ns = _litert(tmp_path, monkeypatch)
    answer, order = _litert_main(ns, tmp_path, ["quantize: refused"])
    # No rounded int4 is built and compared after it either.
    assert "untuned" not in order and "recipe" not in order and order[-1] == "tuned file"
    assert answer["recipes"]["int4"]["ok"] is False
    int4 = answer["recipes"]["int4"]["int4_weights"]
    assert int4["method"] == "gptq_unfinished"
    assert int4["reason"].startswith("the tuned file was not kept: quantize: refused; ")
    assert "LITETUNE_DEVICE=cpu" in int4["reason"]
    tuning = int4["tuning"]
    assert tuning["tuned"] is False and tuning["error_after"] == 0.0316
    assert tuning["reason"] == "the tuned file was not kept: quantize: refused"
    said = capfd.readouterr().err
    assert "litetune: int4: the tuned file was not kept: quantize: refused" in said


def test_a_tuned_policy_that_does_not_export_is_gptq_unfinished_and_not_made_again(
    tmp_path, monkeypatch, capfd
):
    pytest.importorskip("torch")
    ns = _litert(tmp_path, monkeypatch)

    def fails(*a: Any) -> Any:
        raise RuntimeError("no graph")

    answer, order = _litert_main(ns, tmp_path, [], int4_tuned=fails)
    assert "untuned" not in order and "tuned file" not in order and "recipe" not in order
    int4 = answer["recipes"]["int4"]["int4_weights"]
    assert int4["method"] == "gptq_unfinished"
    assert int4["reason"].startswith("the tuned policy was not exported: RuntimeError: no graph; ")
    assert "the tuned policy was not exported" in capfd.readouterr().err


# -- what the host says ---------------------------------------------------------------------------


def test_the_script_is_told_how_to_tune_and_the_operators_device(run, tmp_path, monkeypatch):
    model = _tune_output(tmp_path)
    _record_split(model, _split(tmp_path))
    monkeypatch.setenv("LITETUNE_DEVICE", "cpu")
    run_vla_onnx_export(_request(model, tmp_path, recipes=("int4",)))
    tune = run.spec["calibration"]["tune"]
    assert tune["device"] == "cpu" and tune["phases"] == [[160, 2e-4], [240, 1e-4]]
    assert run.spec["tuned_block"] == 16
    # Half of the default 8 h: the mix still fits when the tuned file is not kept.
    assert tune["max_seconds"] == 4 * 3600


def test_a_device_litetune_does_not_accept_is_refused_before_anything(run, tmp_path, monkeypatch):
    monkeypatch.setenv("LITETUNE_DEVICE", "gpu")
    result = run_vla_onnx_export(_request(_tune_output(tmp_path), tmp_path, recipes=("int4",)))
    assert "LITETUNE_DEVICE='gpu' is not a setting" in _detail(result, REQUEST_CHECK)
    assert not _published(tmp_path)


def test_the_report_of_a_tuned_int4_says_what_the_file_holds(run, tmp_path):
    audit = {
        "matmul_nbits_by_bits": {"4": 1379},
        "matmul_nbits_by_block": {"16": 1379},
        "weights_by_bits": {"4": 297},
    }
    _answering(run, int4=_int4_record(tuning=dict(TUNED)), audits={"int4": audit})
    model = _tune_output(tmp_path)
    _record_split(model, _split(tmp_path))
    result = run_vla_onnx_export(_request(model, tmp_path, recipes=("int4",)))
    (export,) = result.exports
    assert export.outcome is Outcome.PASSED, export.checks.as_dict()
    said = _detail(result, INT4_CHECK.format(recipe="int4"))
    assert "tuned on cuda for 400 steps" in said
    assert "0.0410 before, 0.0316 after" in said
    report = _report(tmp_path, "int4")
    nbits = report["exporter"]["matmul_nbits"]
    assert nbits["block_size"] == 16 and not any("protected" in k for k in nbits)
    assert nbits["zero_points"] and nbits["symmetric"] is False
    assert report["int4_weights"]["tuning"] == TUNED
    assert "zero point" in json.dumps(report["checks"])


def test_the_mix_says_why_it_was_not_tuned():
    record = {"tuning": {"tuned": False, "reason": "no GPU to tune int4 on"}}
    assert vla_int4_tune.tuned(record) is None
    # The untuned file keeps no layer at int8 in either format, and the note does not say it does.
    assert vla_int4_tune.tuning_note(record) == "; not tuned: no GPU to tune int4 on"
    assert vla_int4_tune.tuning_note({}) == "" and vla_int4_tune.tuned(None) is None


@pytest.mark.parametrize(
    ("bits", "block", "tuned", "outcome"),
    [
        ({"4": 3}, {"16": 3}, True, Outcome.PASSED),
        ({"4": 2, "8": 1}, {"16": 3}, True, Outcome.FAILED),
        ({"4": 3}, {"32": 3}, True, Outcome.FAILED),
        ({"4": 3}, {"16": 3}, False, Outcome.FAILED),
        ({"4": 2, "8": 1}, {"32": 3}, False, Outcome.FAILED),
        ({"4": 3}, {"32": 3}, False, Outcome.PASSED),
    ],
)
def test_the_audit_holds_each_int4_to_its_own_blocks(bits, block, tuned, outcome):
    audit = {
        "initializers_by_dtype": {"FLOAT": 3, "UINT8": 3},
        "quant_ops": 3,
        "quant_ops_by_type": {"MatMulNBits": 3},
        "quantizable_weights": 3,
        "float_weights": [],
        "matmul_nbits_by_bits": bits,
        "matmul_nbits_by_block": block,
    }
    assert audit_verdict("int4", audit, tuned=tuned).outcome is outcome


def test_the_litert_check_says_the_layers_were_tuned():
    record = {
        **litert_base._gptq_answer(),
        "tuning": dict(TUNED),
    }
    said = vla_litert.int4_verdict("int4", record)
    assert said.outcome is Outcome.PASSED and "tuned on cuda" in said.detail
