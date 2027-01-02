"""GPTQ for GR00T N1.7's int4: the host side of `vla_groot` with the split given, recorded or
made from the training dataset, and the script's GR00T stages on small torch stand-ins."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import test_vla_groot as groot_base
from test_vla_graphs_gptq import _gptq_answer, _prepare, _split_file, _train_config
from test_vla_groot import checks, detail, policy_dir
from test_vla_int4_gptq import BUNDLE_OK, SPLIT

from litetune import int4_gptq, recipes, vla_groot, vla_litert
from litetune.checks import Outcome
from litetune.vla_litert import VlaLitertExportRequest

run = groot_base.run
_home_elsewhere = groot_base._home_elsewhere


def _groot(tmp_path: Path, recipes_: tuple[str, ...] = ("int4",), **request: Any):
    model = tmp_path / "policy"
    if not model.exists():
        policy_dir(model)
    req = VlaLitertExportRequest(
        model=str(model), output_dir=tmp_path / "out", recipes=recipes_, **request
    )
    return vla_groot.run_groot_litert_export(req)


def _with_int4(run, account: dict[str, Any]) -> None:
    def answer(spec: dict[str, Any]) -> dict[str, Any]:
        got = groot_base.FakeGrootRun._answer(run, spec)
        got["recipes"]["int4"]["int4_weights"] = account
        return got

    run._answer = answer


def test_with_a_split_groots_int4_names_the_readback_rules_and_the_frames(tmp_path, run):
    result = _groot(tmp_path, calibration_data=_split_file(tmp_path))
    spec = run.calls[-1]["spec"]
    (entry,) = spec["recipes"]
    assert Path(entry["gptq"]["readback"]).name == vla_litert.READBACK_RULES_NAME
    assert entry["gptq"]["off_grid_rule"] == vla_litert.off_grid_rule()
    assert spec["calibration"]["episodes"] == SPLIT["train_episodes"]
    assert Path(spec["gptq_float_dir"]).name == vla_litert.GPTQ_FLOAT_DIR
    assert result.calibration is not None and result.calibration.origin == vla_litert.FROM_FLAG


def test_groots_int4_by_gptq_held_by_the_graphs_is_published_with_its_account(tmp_path, run):
    account = _gptq_answer()
    account["off_grid"] = {"llm": {"ops": [], "in_graph": [], "regex": None}}
    _with_int4(run, account)
    result = _groot(tmp_path, calibration_data=_split_file(tmp_path))
    assert result.outcome is Outcome.PASSED, [
        (n, v, detail(result, n)) for n, v in checks(result).items() if v != "passed"
    ]
    name = vla_litert.INT4_CHECK.format(recipe="int4")
    assert "int4 weights by GPTQ on 40 frames" in detail(result, name)
    report = json.loads((tmp_path / "out" / "int4" / "convert.json").read_text("utf-8"))
    assert report["int4_weights"]["method"] == int4_gptq.GPTQ
    # The graphs GPTQ wrote are quantized with the readback rules; the embed graph with int4's.
    assert report["recipe_rules"]["llm"] == vla_litert.recipe_rules(
        "int4", None, readback=True, off_grid=None
    )
    assert report["recipe_rules"]["embed"] == vla_litert.recipe_rules("int4", None)
    assert not any("rounded to nearest" in t for t in report["limitations"])


def test_groot_graphs_that_do_not_hold_gptqs_weights_fail_and_are_not_published(tmp_path, run):
    bad = {
        **BUNDLE_OK,
        "equal": 2,
        "unmatched": [{"tensor": "fc7", "closest": "m.fc7", "max_abs_diff": 0.01}],
    }
    _with_int4(run, _gptq_answer(bad))
    result = _groot(tmp_path, calibration_data=_split_file(tmp_path))
    name = vla_litert.INT4_CHECK.format(recipe="int4")
    assert checks(result)[name] == "failed"
    assert "embed.tflite, vision.tflite, llm.tflite, head.tflite" in detail(result, name)
    assert not (tmp_path / "out" / "int4").exists()


def test_int4_groots_script_rounded_to_nearest_is_gptq_unfinished_and_not_published(tmp_path, run):
    _with_int4(run, {"method": int4_gptq.ROUND_TO_NEAREST, "reason": "no frame fits"})
    result = _groot(tmp_path, calibration_data=_split_file(tmp_path))
    name = vla_litert.INT4_CHECK.format(recipe="int4")
    assert result.outcome is Outcome.UNCHECKED and checks(result)[name] == "could_not_check"
    assert detail(result, name).startswith("GPTQ did not finish: no frame fits")
    assert not (tmp_path / "out" / "int4").exists()


def test_an_untuned_groot_with_a_training_dataset_calibrates_on_prepares_split(
    tmp_path, run, monkeypatch
):
    model = policy_dir(tmp_path / "policy")
    _train_config(model, {"repo_id": "IPEC-COMMUNITY/libero_spatial_no_noops_1.0.0_lerobot"})
    monkeypatch.setenv("HF_LEROBOT_HOME", str(tmp_path / "nowhere"))
    calls = _prepare(monkeypatch, tmp_path)
    result = _groot(tmp_path)
    assert [c.data for c in calls] == ["IPEC-COMMUNITY/libero_spatial_no_noops_1.0.0_lerobot"]
    assert result.calibration is not None and result.calibration.origin == vla_litert.FROM_TRAINING
    assert run.calls[-1]["spec"]["recipes"][0]["gptq"] is not None


def test_calibration_data_without_int4_is_refused_for_groot(tmp_path, run):
    result = _groot(tmp_path, ("fp16",), calibration_data=_split_file(tmp_path))
    assert "none of fp16 is int4" in detail(result, "vla litert request") and run.calls == []


def test_groots_script_gets_the_gptq_arithmetic_beside_it(tmp_path, run, monkeypatch):
    seen: list[bool] = []
    original = run.__class__.__call__

    def call(self, args, *rest, **kwargs):
        seen.append((Path(args[1]).parent / int4_gptq.CORE_FILE.name).is_file())
        return original(self, args, *rest, **kwargs)

    monkeypatch.setattr(run.__class__, "__call__", call)
    _groot(tmp_path, calibration_data=_split_file(tmp_path))
    assert seen == [True]


# ---------------------------------------------------------------------------
# The script's GR00T pieces, on small torch stand-ins
# ---------------------------------------------------------------------------


def _ns() -> dict[str, Any]:
    ns: dict[str, Any] = {"__name__": "groot_script"}
    exec(compile(vla_groot.GROOT_EXPORT_SCRIPT, "groot_export", "exec"), ns)  # noqa: S102
    return ns


def test_a_table_linear_is_a_target_read_and_written_as_its_out_by_in_weight():
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    ns = _ns()

    class Table(torch.nn.Module):
        """GR00T's CategorySpecificLinear sliced to one category (`head_graph`)."""

        def __init__(self) -> None:
            super().__init__()
            self.W = torch.nn.Parameter(torch.randn(1, 6, 4))
            self.b = torch.nn.Parameter(torch.zeros(1, 4))

        def forward(self, x, cat):
            return torch.bmm(x, self.W[cat]) + self.b[cat].unsqueeze(1)

    class Holder(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.t = Table()
            self.l = torch.nn.Linear(4, 3)
            self.tall = torch.nn.Module()
            self.tall.W = torch.nn.Parameter(torch.randn(2, 6, 4))
            self.tall.b = torch.nn.Parameter(torch.zeros(2, 4))

    h = Holder()
    found = ns["policy_linears"](torch, h)
    # A table of more than one category is not one weight: only the sliced one is a target.
    assert sorted(found) == ["l", "t"]
    w = ns["weight_of"](torch, h.t)
    assert w.shape == (4, 6) and np.array_equal(w, h.t.W[0].detach().numpy().T)
    values = np.arange(24, dtype=np.float32).reshape(4, 6)
    ns["set_weight"](torch, h.t, values)
    assert np.array_equal(h.t.W[0].detach().numpy(), values.T)
    ns["set_weight"](torch, h.l, np.ones((3, 4), np.float32))
    assert float(h.l.weight.sum()) == 12.0


def test_groots_noise_is_the_action_heads_shape():
    ns = _ns()
    import types

    cfg = types.SimpleNamespace(action_horizon=16, max_action_dim=32)
    policy = types.SimpleNamespace(_groot_model=types.SimpleNamespace(config=cfg))
    assert ns["noise_shape"](policy) == (1, 16, 32)


def test_a_frame_fits_groots_graphs_only_with_their_grid_image_positions_and_embodiment():
    ns = _ns()
    lay = {"grid": [[1, 4, 4]], "image_positions": [1, 2], "embodiment_id": 3, "width": 8}
    said: dict[str, Any] = {}

    def layout(policy, records, width):
        said["width"] = width
        r = records[0]
        if r == "too wide":
            raise ValueError("over the export width")
        return {**lay, **r}

    ns["layout"] = layout
    fits = ns["fits_layout"](None, lay)
    assert fits({}) and said["width"] == 8
    assert not fits("too wide")
    assert not fits({"grid": [[1, 2, 2]]})
    assert not fits({"image_positions": [2, 3]})
    assert not fits({"embodiment_id": 4})


def test_groots_stages_feed_each_graph_as_the_chain_does_from_the_graphs_before():
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    ns = _ns()
    calls: dict[str, list[Any]] = {"vision": [], "llm": [], "head": []}

    class Vision(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale = 1.0
            self.layers = [torch.nn.Identity()]

        def forward(self, pv):
            calls["vision"].append(pv.shape)
            return (pv[:, :2] * self.scale, pv[:, :2] * 0)

    class Llm(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = [torch.nn.Identity()]

        def forward(self, emb, pos, *vis):
            calls["llm"].append((emb.shape, pos.shape, [v.clone() for v in vis]))
            return emb + vis[0].sum()

    def head(padded, mask, state, noise):
        calls["head"].append((padded.clone(), mask.clone()))
        return noise

    vision = Vision()
    modules = {"vision": vision, "llm": Llm(), "head": head}
    record = {
        "pixel_values": torch.ones(1, 4, 3),
        "input_ids": torch.tensor([[1, 2, 3]]),
        "position_ids": torch.zeros(4, 1, 3, dtype=torch.long),
        "state": torch.zeros(1, 2),
        "noise": torch.zeros(1, 2, 2),
    }
    lay = {"width": 5, "pad_token_id": 0}
    table = torch.arange(10.0).reshape(5, 2)
    vision_stage, llm_stage, head_stage = ns["groot_stages"](
        torch, np, modules, [record], lay, table
    )
    assert [s["name"] for s in (vision_stage, llm_stage, head_stage)] == ["vision", "llm", "head"]
    # The blocks are handed to `graphs_gptq` beside their graph, for it to replay one by one.
    assert vision_stage["modules"] == [vision, vision.layers]
    assert vision_stage["items"]() == [0]
    vision_stage["run"](0)
    assert calls["vision"] == [torch.Size([1, 4, 3])]
    # The language model's stage reads the vision graph as it is when the stage starts.
    vision.scale = 2.0
    assert llm_stage["items"]() == [0]
    llm_stage["run"](0)
    emb_shape, pos_shape, vis = calls["llm"][-1]
    assert emb_shape == (1, 5, 2) and pos_shape == (3, 1, 5)
    assert torch.equal(vis[0], torch.full((1, 2, 3), 2.0))
    assert head_stage["items"]() == [0]
    head_stage["run"](0)
    padded, mask = calls["head"][-1]
    # The prompt's 3 positions of the features, zeros past them, and the key mask over them.
    assert padded.shape == (1, 5, 2) and torch.equal(padded[:, 3:], torch.zeros(1, 2, 2))
    assert mask.tolist() == [[True, True, True, False, False]]


def test_the_split_is_left_out_of_groots_report(tmp_path, run):
    split = _split_file(tmp_path, "my-secret-split.json")
    account = _gptq_answer()
    account["off_grid"] = {"llm": {"ops": [], "in_graph": [], "regex": None}}
    _with_int4(run, {**account, "reason": f"{split} could not be read"})
    result = _groot(tmp_path, calibration_data=split)
    assert result.outcome is Outcome.PASSED
    text = (tmp_path / "out" / "int4" / "convert.json").read_text("utf-8")
    assert str(split) not in text and "could not be read" in text


@pytest.mark.parametrize(("made", "outcome"), [("none", "could_not_check"), ("failed", "failed")])
def test_an_untuned_groot_whose_training_dataset_prepare_cannot_split_converts_nothing(
    tmp_path, run, monkeypatch, made, outcome
):
    model = policy_dir(tmp_path / "policy")
    _train_config(model, {"repo_id": "IPEC-COMMUNITY/libero_spatial_no_noops_1.0.0_lerobot"})
    monkeypatch.setenv("HF_LEROBOT_HOME", str(tmp_path / "nowhere"))
    _prepare(monkeypatch, tmp_path, made)
    result = _groot(tmp_path)
    assert result.outcome.value == outcome
    assert checks(result)[vla_litert.CALIBRATION_CHECK] == outcome
    assert "prepare could not split IPEC-COMMUNITY/" in detail(result, vla_litert.CALIBRATION_CHECK)
    assert run.calls == [] and result.not_attempted == ("int4",)
    assert not (tmp_path / "out" / "int4").exists()


# ---------------------------------------------------------------------------
# The drop of int4 alone, the calibration frames, GPTQ by graph
# ---------------------------------------------------------------------------


def test_without_calibration_groot_drops_int4_alone_and_writes_the_other_recipes(
    tmp_path, run, monkeypatch
):
    model = policy_dir(tmp_path / "policy")
    _train_config(model, {"repo_id": "IPEC-COMMUNITY/libero_spatial_no_noops_1.0.0_lerobot"})
    monkeypatch.setenv("HF_LEROBOT_HOME", str(tmp_path / "nowhere"))
    _prepare(monkeypatch, tmp_path, "none")
    result = _groot(tmp_path, ("fp16", "int4"))
    assert [e["name"] for e in run.calls[-1]["spec"]["recipes"]] == ["fp16"]
    assert (tmp_path / "out" / "fp16").is_dir() and not (tmp_path / "out" / "int4").exists()
    assert checks(result)[vla_litert.CALIBRATION_CHECK] == "could_not_check"
    said = detail(result, vla_litert.CALIBRATION_CHECK)
    assert "int4 was not written" in said and "--calibration-data" in said


class _Done(Exception):
    pass


def _ns_main(ns: dict[str, Any], order: list[str], wants: bool) -> dict[str, Any]:
    """GR00T's `main` with every step a stand-in, up to the patch effect, which stops it."""
    import builtins
    import types

    fake_torch = types.SimpleNamespace(
        set_num_threads=lambda n: None,
        Generator=lambda: types.SimpleNamespace(manual_seed=lambda s: None),
        nn=types.SimpleNamespace(LayerNorm=types.SimpleNamespace(forward=None)),
    )
    real = builtins.__import__

    def fake_import(name, *args, **kw):
        if name == "torch":
            return fake_torch
        if name.split(".")[0] in {
            "numpy",
            "litert_torch",
            "ai_edge_litert",
            "litert_quantizer",
            "transformers",
        }:
            return types.SimpleNamespace()
        return real(name, *args, **kw)

    ns["__builtins__"] = {**builtins.__dict__, "__import__": fake_import}
    weight = types.SimpleNamespace(detach=lambda: types.SimpleNamespace(float=lambda: "table"))
    lm = types.SimpleNamespace(get_input_embeddings=lambda: types.SimpleNamespace(weight=weight))
    policy = types.SimpleNamespace(
        _groot_model=types.SimpleNamespace(
            config=types.SimpleNamespace(action_horizon=1, max_action_dim=1),
            backbone=types.SimpleNamespace(language_model=lm, visual="visual"),
            action_head="head",
        )
    )
    lay = {"embodiment_id": 3, "image_positions": [], "grid": [], "image_runs": []}

    def said(step: str, value: Any) -> Any:
        order.append(step)
        return value

    stand_ins = {
        "load": lambda path: policy,
        "processors": lambda p, path: (None, None),
        "record": lambda *a: [],
        "layout": lambda *a: dict(lay),
        "interface": lambda *a: {"pad_token_id": 0},
        "graph_inputs": lambda *a: {},
        "calibration_record": lambda torch, p: "record",
        "fits_layout": lambda p, lay_: "fits",
        "frames_now": lambda *a: said("calibration frames", lambda: ([], {})),
        "layer_norm_keepdim": lambda torch: None,
        "head_graph": lambda *a: said("head cut to one embodiment", (None, {})),
        "embed_graph": lambda *a: None,
        "vision_graph": lambda *a: None,
        "llm_graph": lambda *a: None,
        "torch_effect": lambda *a: (_ for _ in ()).throw(_Done()),
        "calibration_frames": lambda *a, **k: said("calibration frames", ([], {})),
    }
    ns.update(stand_ins)
    return {
        "threads": 1,
        "policy": "p",
        "width": 8,
        "seed": 0,
        "probe_inputs": 0,
        "calibration": {"min_frames": 1} if wants else None,
        "recipes": [{"name": "int4", "gptq": {"readback": "r"} if wants else None}],
    }


@pytest.mark.parametrize("wants", [True, False])
def test_groots_calibration_frames_go_through_the_policy_before_its_head_is_cut(wants):
    """`head_graph` slices the action head's embodiment tables to one row in place; a frame of
    embodiment 3 through the policy after it would index past them."""
    ns = _ns()
    order: list[str] = []
    spec = _ns_main(ns, order, wants)
    with pytest.raises(ns["Stopped"]):
        ns["main"](spec, {"recipes": {}})
    if wants:
        assert order == ["calibration frames", "head cut to one embodiment"]
    else:
        assert order == ["head cut to one embodiment"]


def test_gptq_takes_the_graphs_own_linear_layers_groots_vision_patch_projection_too(tmp_path):
    torch = pytest.importorskip("torch")
    ns = _ns()

    class Patches(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.kn = torch.nn.Parameter(torch.zeros(48, 16))

    class Vision(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.pe = Patches()
            self.proj = torch.nn.Linear(16, 16)

    policy = torch.nn.Module()
    policy.add_module("lin", torch.nn.Linear(4, 4))
    vision = Vision()
    # The graph holds a policy layer as well (`proj`): it stays under the policy's name.
    policy.add_module("visual_proj", vision.proj)
    seen: dict[str, Any] = {}

    def graphs_gptq(torch_, np_, core, stages, linears, *a: Any) -> Any:
        seen.update(linears)
        raise _Done()

    ns["graphs_gptq"] = graphs_gptq
    ns["gptq_core"] = lambda: None
    ns["calibration_frames"] = lambda *a, **k: (["r"], {"frames": 1})
    spec = {
        "calibration": {"min_frames": 1, "seed": 0, "block": 32},
        "gptq_float_dir": str(tmp_path / "g"),
    }
    got = ns["graphs_int4_by_gptq"](
        spec,
        torch,
        None,
        None,
        policy,
        {"vision": vision},
        {},
        None,
        None,
        lambda r, s: [],
        ("vision",),
    )
    assert got["method"] == int4_gptq.GPTQ_UNFINISHED
    assert sorted(seen) == ["lin", "vision.pe", "visual_proj"]
    assert seen["vision.pe"] is vision.pe
    # A module two graphs hold is GPTQ'd once, under the first graph's name.
    twice = ns["graph_linears"](torch, policy, {"vision": vision, "again": vision})
    assert sorted(twice) == ["lin", "vision.pe", "visual_proj"]


def _from_gptq(
    ns: dict[str, Any],
    tmp_path: Path,
    held: dict[str, Any],
    built: list[Any],
    stop: dict[str, str] | None = None,
) -> Any:
    """`int4_from_gptq` with litetune's readings of the files stood in for."""
    offs = {
        "vision": {
            "ops": ["v"],
            "rounded": [[1, "v"]],
            "in_graph": ["x1"],
            "multiples": [],
            "tensors": [{"tensor": "t1", "closest": "s1", "scale": 0.5, "residual": 0.0}],
        },
        "llm": {
            "ops": [],
            "rounded": [],
            "in_graph": [],
            "tensors": [],
            "multiples": [{"weight": "m1", "factor": 0.25, "subgraph": 0, "tensor": "w"}],
        },
        "head": {"ops": [], "rounded": [], "in_graph": [], "tensors": [], "multiples": []},
    }
    seen: dict[str, Any] = {}

    def build_graph(entry, src, dst, rules, g, vanishing_of, block, appended=None):
        built.append((g, src, rules, appended))
        if stop and g in stop:
            ns["phase"](stop[g], lambda: (_ for _ in ()).throw(RuntimeError("refused")))
        return []

    def grid_check_files(np, core, files, grid, block):
        seen["files"] = files
        return dict(held)

    ns["gptq_core"] = lambda: None
    ns["off_grid_fully_connected"] = lambda np, core, src, grid, block: offs[Path(src).stem]
    ns["build_graph"] = build_graph
    ns["grid_check_files"] = grid_check_files
    spec = {"float_dir": str(tmp_path / "float"), "gptq_float_dir": str(tmp_path / "gptq")}
    entry = {
        "quantizer": "rtn rules",
        "weight_block": 32,
        "gptq": {"readback": "readback rules", "off_grid_rule": "off rule"},
    }
    gptq = {
        "method": "gptq",
        "grid": {},
        "graphs": ["vision", "llm", "head"],
        "rescaled": [{"weight": "r1"}],
    }
    answer: dict[str, dict[str, Any]] = {g: {} for g in ns["GRAPHS"]}
    got = ns["int4_from_gptq"](spec, entry, None, gptq, answer, tmp_path / "out", "vanishing")
    return got, seen


def test_int4_from_gptq_builds_the_embed_graph_from_its_float_file_and_the_rest_from_gptqs(
    tmp_path,
):
    ns = _ns()
    built: list[Any] = []
    held = {"absent": ["r1", "s1", "x1", "d1"]}
    got, seen = _from_gptq(ns, tmp_path, held, built)
    by = {g: (src, rules, appended) for g, src, rules, appended in built}
    assert by["embed"] == (tmp_path / "float" / "embed.tflite", "rtn rules", None)
    for g in ("vision", "llm", "head"):
        assert by[g][0] == tmp_path / "gptq" / f"{g}.tflite"
        assert by[g][1] == "readback rules" and by[g][2][1] == "off rule"
    assert [f for f, _, _ in seen["files"]] == [
        str(tmp_path / "out" / f"{g}.tflite") for g in ("vision", "llm", "head")
    ]
    # Each file's rounded ops by graph and name, as its float file has them.
    assert [rounded for _, rounded, _ in seen["files"]] == [[[1, "v"]], [], []]
    # Each file's own constants, bound to its graph and tensor.
    assert [factors for _, _, factors in seen["files"]] == [{}, {(0, "w"): {"m1": [0.25]}}, {}]
    # Every absent weight is explained by what every graph's reading says, or is not.
    check = got["bundle_check"]
    assert check["absent_rescaled"] == ["r1"]
    assert check["absent_scaled"] == [{"weight": "s1", "scale": 0.5, "tensor": "t1"}]
    assert check["absent_not_in_graph"] == ["d1"]
    assert check["absent"] == ["x1"]
    assert "tensors" not in got["off_grid"]["vision"] and got["method"] == "gptq"


def test_int4_from_gptq_rounds_only_where_the_quantizer_refuses_and_stops_on_anything_else(
    tmp_path,
):
    ns = _ns()
    got, _ = _from_gptq(ns, tmp_path, {"absent": []}, [], {"llm": "quantize"})
    assert got["method"] == int4_gptq.ROUND_TO_NEAREST
    assert got["reason"].startswith("the quantizer did not take GPTQ's weights (quantize)")
    again = _ns()
    with pytest.raises(again["Stopped"]) as stopped:
        _from_gptq(again, tmp_path, {"absent": []}, [], {"llm": "recipe"})
    assert stopped.value.phase == "recipe"


@pytest.mark.parametrize("policy", ["groot", "pi05"])
def test_the_vanishing_weights_of_a_graph_are_read_once_a_file_not_once_a_graph(tmp_path, policy):
    """int4 reads `vision`'s GPTQ file, the audit after it the float one: each file's own."""
    from test_vla_graphs_gptq import _ns as pi05_ns

    ns = _ns() if policy == "groot" else pi05_ns()
    read: list[str] = []
    ns["vanishing_weights"] = lambda path, block: read.append(path) or ([path], 0)
    got: list[Any] = []

    def int4_from_gptq(spec, entry, np, gptq, answer, out_dir, vanishing_of):
        for path in ("gptq/vision.tflite", "float/vision.tflite", "gptq/vision.tflite"):
            got.append(vanishing_of("vision", path, 32)[0])
        raise _Done()

    ns["int4_from_gptq"] = int4_from_gptq
    entry = {"out_dir": str(tmp_path / "out"), "gptq": {"readback": "r"}}
    with pytest.raises(_Done):
        ns["recipe_answer"](
            {"float_dir": "float", "gptq_float_dir": "gptq"},
            entry,
            None,
            None,
            {},
            [],
            {},
            None,
            {},
            {"method": "gptq"},
        )
    assert read == ["gptq/vision.tflite", "float/vision.tflite"]
    assert got == [["gptq/vision.tflite"], ["float/vision.tflite"], ["gptq/vision.tflite"]]


def audited_as_int4(monkeypatch, name: str) -> None:
    """The stand-in scripts' audits of `name` as their int4's."""
    for table in (groot_base.TABLE, groot_base.CONSTANTS, groot_base.WEIGHTS):
        monkeypatch.setitem(table, name, table["int4"])


def test_a_block_32_int4_asked_for_by_its_own_name_passes_saying_it_is_rounded(
    tmp_path, run, monkeypatch
):
    name = vla_litert.LLM_INT4
    audited_as_int4(monkeypatch, name)
    result = _groot(tmp_path, (name,))
    (export,) = result.exports
    check = next(
        c for c in export.checks.checks if c.name == vla_groot.BUILD_CHECK.format(recipe=name)
    )
    assert check.outcome is Outcome.PASSED
    assert check.caveat == vla_litert.named_int4_caveat(name)
    assert "rounded to nearest" in check.caveat and vla_litert.VLA_INT4 in check.caveat


def test_only_a_block_32_int4_other_than_the_vla_int4_carries_the_named_caveat():
    assert vla_litert.named_int4_caveat(vla_litert.VLA_INT4) is None
    assert vla_litert.named_int4_caveat(vla_litert.VLA_INT8) is None
    assert vla_litert.named_int4_caveat("dynamic_wi4b32_afp32") is not None


def test_a_one_row_table_is_a_2d_linear_and_a_longer_input_keeps_lerobots_bmm():
    """litert_torch writes torch.bmm of a (1, 1, in) input as a BATCH_MATMUL no int4 rule takes,
    and a 2-D linear as a FULLY_CONNECTED (`one_row_tables_as_linear`)."""
    torch = pytest.importorskip("torch")
    ns = _ns()
    torch.manual_seed(0)
    table = torch.nn.Module()
    table.W = torch.nn.Parameter(torch.randn(1, 132, 64))
    table.b = torch.nn.Parameter(torch.randn(1, 64))
    called: list[Any] = []

    def bmm(x, cat_ids):
        called.append(tuple(x.shape))
        return torch.bmm(x, table.W[cat_ids]) + table.b[cat_ids].unsqueeze(1)

    linear = torch.nn.functional.linear
    seen: list[Any] = []

    def spy(x, w, b=None):
        seen.append(tuple(x.shape))
        return linear(x, w, b)

    forward = ns["one_row_as_linear"](torch, table, bmm)
    zero = torch.zeros(1, dtype=torch.long)
    one, many = torch.randn(1, 1, 132), torch.randn(1, 16, 132)
    try:
        torch.nn.functional.linear = spy
        got_one, got_many = forward(one, zero), forward(many, zero)
    finally:
        torch.nn.functional.linear = linear
    assert seen == [(1, 132)] and called == [(1, 16, 132)]
    assert got_one.shape == (1, 1, 64)
    assert torch.allclose(got_one, bmm(one, zero), atol=1e-4)
    assert torch.equal(got_many, bmm(many, zero))


def test_the_head_keeps_one_embodiments_tables_and_int4s_reads_a_one_row_input_as_linear(
    monkeypatch,
):
    torch = pytest.importorskip("torch")
    ns = _ns()
    torch.manual_seed(0)

    class Table(torch.nn.Module):
        """lerobot's CategorySpecificLinear: a weight and a bias for each embodiment."""

        def __init__(self) -> None:
            super().__init__()
            self.W = torch.nn.Parameter(torch.randn(3, 132, 64))
            self.b = torch.nn.Parameter(torch.randn(3, 64))

        def forward(self, x: Any, cat_ids: Any) -> Any:
            return torch.bmm(x, self.W[cat_ids]) + self.b[cat_ids].unsqueeze(1)

    head = torch.nn.Module()
    head.add_module("state", Table())
    head.add_module("plain", torch.nn.Linear(4, 4))
    x = torch.randn(1, 1, 132)
    want = head.state(x, torch.tensor([2]))
    assert ns["one_embodiment"](torch, head, 2) == 1
    assert tuple(head.state.W.shape) == (1, 132, 64)
    # The float graphs keep LeRobot's bmm (fp16 left its constant float32).
    assert "forward" not in head.state.__dict__
    assert ns["tables_as_linear"](torch, head) == 1
    assert ns["tables_as_linear"](torch, head) == 0
    linear = torch.nn.functional.linear
    seen: list[Any] = []

    def spy(x: Any, w: Any, b: Any = None) -> Any:
        seen.append(tuple(x.shape))
        return linear(x, w, b)

    monkeypatch.setattr(torch.nn.functional, "linear", spy)
    got = head.state(x, torch.zeros(1, dtype=torch.long))
    assert seen == [(1, 132)]
    assert torch.allclose(got, want, atol=1e-4)


@pytest.mark.parametrize("policy", ["groot", "pi05"])
def test_an_int4_the_quantizer_refused_gptqs_weights_for_is_not_rounded_in_their_place(
    tmp_path, policy
):
    """Decision 1: where the quantizer refuses GPTQ's weights, the recipe answers GPTQ's reason
    and no graph is quantized from its float file, rounded to nearest."""
    from test_vla_graphs_gptq import _ns as pi05_ns

    ns = _ns() if policy == "groot" else pi05_ns()
    refused = {"method": int4_gptq.ROUND_TO_NEAREST, "reason": "the quantizer did not take it"}
    ns["int4_from_gptq"] = lambda *args: dict(refused)

    def build_graph(*args, **kwargs):
        raise AssertionError("an int4 graph rounded to nearest")

    ns["build_graph"] = build_graph
    ns["phase"] = lambda name, fn: fn()
    entry = {"out_dir": str(tmp_path / "out"), "gptq": {"readback": "r"}, "quantizer": "rtn"}
    got = ns["recipe_answer"](
        {"float_dir": str(tmp_path / "float"), "gptq_float_dir": str(tmp_path / "gptq")},
        entry,
        None,
        None,
        {},
        [],
        {},
        None,
        {},
        {"method": "gptq", "grid": {}},
    )
    assert got == {
        "ok": False,
        "phase": "gptq",
        "reason": "the quantizer did not take it",
        "int4_weights": refused,
    }


def test_groots_gptq_graphs_are_given_the_readback_rules_its_report_records(tmp_path, run):
    """The script is handed the LLM's readback rules without its output-projection rule
    (`vla_litert.readback_rules`), the rules the report records for the graphs GPTQ wrote."""
    given: list[Any] = []

    def answer(spec: dict[str, Any]) -> dict[str, Any]:
        (entry,) = spec["recipes"]
        given.append(json.loads(Path(entry["gptq"]["readback"]).read_text(encoding="utf-8")))
        got = groot_base.FakeGrootRun._answer(run, spec)
        got["recipes"]["int4"]["int4_weights"] = account
        return got

    account = _gptq_answer()
    account["off_grid"] = {"llm": {"ops": [], "in_graph": [], "regex": None}}
    run._answer = answer
    result = _groot(tmp_path, calibration_data=_split_file(tmp_path))
    assert result.outcome is Outcome.PASSED, [
        (n, v, detail(result, n)) for n, v in checks(result).items() if v != "passed"
    ]
    report = json.loads((tmp_path / "out" / "int4" / "convert.json").read_text("utf-8"))
    recorded = report["recipe_rules"]["llm"]
    (rules,) = given
    assert rules == recorded[: len(rules)] == vla_litert.readback_base()
    assert recipes.HEAD_RULE_REGEX not in {r.get("regex") for r in rules}
    assert recipes.HEAD_RULE_REGEX in {
        r.get("regex") for r in recipes.readback_definition(vla_litert.LLM_INT4) or []
    }
