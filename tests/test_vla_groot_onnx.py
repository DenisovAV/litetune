"""GR00T N1.7 on the ONNX path (`litetune.vla_groot_onnx`): `convert onnx` of a `groot` policy into
five ONNX graphs per recipe, driven against a stand-in for `StageEnv.run` (`FakeOnnxRun`) that does
what the export script does inside `envs.VLA_GROOT`; the script's host loop and the verify
candidate run on numpy with stand-in sessions; `verify` routing a GR00T ONNX folder.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from test_script_names import _undefined_globals
from test_vla_groot import (
    CONFIG,
    POSITIONS,
    RAW,
    _closed_loop,
    groot_tree,
    policy_dir,
    prompt,
    run,  # noqa: F401 -- the fixture, for the CLI test's environment
)
from test_vla_int4_gptq import _split
from test_vla_verify import (
    FakeEnv,
    _sha,
    _write_json,
    offline_report,
    request,
    sim_handler,
)

from litetune import cli, envs, int4_gptq, vla_groot, vla_groot_onnx, vla_verify
from litetune import vla_litert as vl
from litetune.checks import Outcome
from litetune.vla_dataset import CONVERT_RECORD_NAME, is_vla_litert_folder, is_vla_onnx_folder
from litetune.vla_groot_onnx import (
    DATA_FILES,
    GRAPH_FILES,
    GRAPHS,
    GROOT_ONNX_EXPORT_SCRIPT,
    OUT_ROLES,
    RECIPES,
    ROLES,
    SCRIPT_NAME,
    WIDTH,
    GrootOnnxConvertError,
    GrootOnnxExportRequest,
    audit_verdict,
    chained_verdict,
    data_files,
    graph_parity_verdict,
    graph_signature_problem,
    groot_onnx_graphs,
    interface_block,
    raw_interface_problem,
    run_groot_onnx_export,
)

ONNX_RAW: dict[str, Any] = {**RAW, "num_timestep_buckets": 1000, "cross_attention_blocks": 16}

SHAPES: dict[str, tuple[list[tuple[str, list[int]]], list[tuple[str, list[int]]]]] = {
    "embed": ([("int64", [1, WIDTH])], [("float32", [1, WIDTH, 2048])]),
    "vision": ([("float32", [1, 512, 1536])], [("float32", [1, 128, 2048])] * 4),
    "llm": (
        [("float32", [1, WIDTH, 2048]), ("float32", [3, 1, WIDTH])]
        + [("float32", [1, 128, 2048])] * 4,
        [("float32", [1, WIDTH, 2048])],
    ),
    "head_prefix": (
        [("float32", [1, WIDTH, 2048]), ("bool", [1, WIDTH]), ("float32", [1, 1, 132])],
        [
            ("float32", [1, 1, 1536]),
            ("float32", [16, 32, WIDTH, 48]),
            ("float32", [16, 32, WIDTH, 48]),
            ("float32", [16, 1, 1, WIDTH]),
        ],
    ),
    "head_step": (
        [
            ("float32", [1, 40, 132]),
            ("float32", [1]),
            ("float32", [1, 1, 1536]),
            ("float32", [16, 32, WIDTH, 48]),
            ("float32", [16, 32, WIDTH, 48]),
            ("float32", [16, 1, 1, WIDTH]),
        ],
        [("float32", [1, 40, 132])],
    ),
}


def _named(names: tuple[str, ...], shapes: list[tuple[str, list[int]]]) -> list[dict[str, Any]]:
    return [{"name": n, "dtype": d, "shape": s} for n, (d, s) in zip(names, shapes, strict=True)]


SIGNATURES: dict[str, Any] = {
    g: {"inputs": _named(ROLES[g], SHAPES[g][0]), "outputs": _named(OUT_ROLES[g], SHAPES[g][1])}
    for g in GRAPHS
}

# Each recipe's graph as `audit` reports it: initializers by dtype, ops, weights covered, left.
AUDITS: dict[str, dict[str, Any]] = {
    "fp32": {"initializers_by_dtype": {"FLOAT": 40, "INT64": 4}, "ops": {"MatMul": 30}},
    "fp16": {"initializers_by_dtype": {"FLOAT": 10, "FLOAT16": 30}, "ops": {"Cast": 30}},
    "int8": {
        "initializers_by_dtype": {"FLOAT": 10, "UINT8": 60},
        "ops": {"MatMulNBits": 30},
        "matmul_nbits": 30,
        "matmul_nbits_bits": [8],
        "matmul_nbits_accuracy_levels": [4],
    },
    "int4": {
        "initializers_by_dtype": {"FLOAT": 10, "UINT8": 60},
        "ops": {"MatMulNBits": 30},
        "matmul_nbits": 30,
        "matmul_nbits_bits": [4],
        "matmul_nbits_accuracy_levels": [None],
    },
}


# The embed graph's table under int8 and int4: uint8 through a DequantizeLinear, as
# quantize_dynamic writes a Gather's (the random-policy run of 2026-12-17).
EMBED_8BIT: dict[str, Any] = {
    "initializers_by_dtype": {"FLOAT": 1, "UINT8": 2},
    "ops": {"DequantizeLinear": 1, "Gather": 1},
}


def graph_audit(recipe: str, graph: str = "llm", **over: Any) -> dict[str, Any]:
    weights = 0 if recipe == "fp32" else (1 if graph == "embed" else 30)
    base = EMBED_8BIT if graph == "embed" and recipe in ("int8", "int4") else AUDITS[recipe]
    return {
        **base,
        "nodes": 100,
        "quantizable_weights": weights,
        "float_weights": [],
        **over,
    }


def stats(**over: Any) -> dict[str, Any]:
    block = {
        "max_abs": 1e-5,
        "mean_abs": 1e-7,
        "reference_mean_abs": 0.3,
        "finite": True,
        "reference_finite": True,
        "probe_inputs": 4,
        "cosine": 0.99999,
    }
    block.update(over)
    return block


def int4_account(spec: dict[str, Any], weights: int = 40, **over: Any) -> dict[str, Any]:
    """The int4 recipe's `int4_weights` as the script writes it: rounded to nearest with the
    reason the spec gives when it names no split, every weight read back as written."""
    record: dict[str, Any] = {
        "method": "round_to_nearest",
        "reason": spec["calibration_reason"],
        "weights": weights,
        "weights_without_layer": [],
        "weights_rounded": [],
        "file_check": {"weights": weights, "equal": weights, "differ": []},
    }
    if spec.get("calibration"):
        # With frames to calibrate on, GPTQ's: what int4 needs to be written at all.
        record.update(method="gptq", reason=None, episodes=4, frames=40, tasks=1)
    return {**record, **over}


@dataclass
class FakeOnnxRun:
    """Stands in for `StageEnv.run` with the GR00T ONNX export script: writes each recipe's five
    graphs and their weights files into the staging folder and answers as the script does."""

    calls: list[dict[str, Any]] = field(default_factory=list)
    answer: Any = None
    # The answer file's text as the script left it, in place of `answer` ("null", say).
    answer_text: str | None = None
    graph_over: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)
    head_over: dict[str, dict[str, Any]] = field(default_factory=dict)
    e2e_over: dict[str, dict[str, Any]] = field(default_factory=dict)
    recipe_answer: dict[str, Any] = field(default_factory=dict)
    skip_file: str | None = None
    signatures: dict[str, Any] = field(default_factory=lambda: json.loads(json.dumps(SIGNATURES)))
    # The int4 recipe's `int4_weights`; None is `int4_of(spec)`, by default `int4_account`.
    int4: Any = None
    int4_of: Any = None
    # The recipe the script is killed while building, run through the script's own
    # `recipes_in_turn` (`_killed`): "gptq" for GPTQ, before every recipe, "after" for after its
    # final answer is in place; None for none.
    kill_in: str | None = None
    # How the killed script ends for the host: "signal" (-9), "crashed" (exit 1) or "timeout".
    killed_by: str = "signal"

    def __call__(self, args, timeout: int = 3600, env=None, **kwargs):
        self.calls.append({"argv": list(args), "timeout": timeout})
        self.calls[-1]["core"] = (Path(args[1]).parent / int4_gptq.CORE_FILE.name).is_file()
        assert args[0] == "python" and Path(args[1]).name == SCRIPT_NAME, args
        assert Path(args[1]).read_text(encoding="utf-8") == GROOT_ONNX_EXPORT_SCRIPT
        spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
        self.calls[-1]["spec"] = spec
        if self.kill_in is not None:
            return self._killed(args, spec)
        for entry in spec["recipes"]:
            out = Path(entry["out_dir"])
            out.mkdir(parents=True, exist_ok=True)
            for g in GRAPHS:
                for name in (GRAPH_FILES[g], DATA_FILES[g]):
                    if name != self.skip_file:
                        (out / name).write_bytes(f"{name} {entry['name']}".encode())
        answer = self.answer if self.answer is not None else self._answer(spec)
        text = self.answer_text if self.answer_text is not None else json.dumps(answer)
        Path(spec["answer"]).write_text(text, encoding="utf-8")
        return subprocess.CompletedProcess(args, 0, "", "")

    def _killed(self, args, spec: dict[str, Any]):
        """The script killed while it builds `kill_in`: its own `recipes_in_turn` over the
        recipes, each writing its graphs and weights, the killed one writing them all before the
        kill, so that only what the script answered can tell what was built."""
        ns: dict[str, Any] = {"__name__": "killed_script"}
        exec(compile(GROOT_ONNX_EXPORT_SCRIPT, "export_script", "exec"), ns)  # noqa: S102
        answer = self._answer(spec)
        built = answer.pop("recipes")
        answer["recipes"] = {}

        def one(entry):
            out = Path(entry["out_dir"])
            out.mkdir(parents=True, exist_ok=True)
            for g in GRAPHS:
                for name in (GRAPH_FILES[g], DATA_FILES[g]):
                    (out / name).write_bytes(f"{name} {entry['name']}".encode())
            if entry["name"] == self.kill_in:
                raise KeyboardInterrupt  # the process ends here; the host reads what is on disk
            return built[entry["name"]]

        if self.kill_in == "after":
            # The host's reading alone: a whole answer written as the script writes it, then a
            # kill before the process exits.
            for entry in spec["recipes"]:
                one(entry)
            Path(spec["answer"]).write_text(
                json.dumps({**answer, "recipes": built}), encoding="utf-8"
            )
            return subprocess.CompletedProcess(args, -9, "", "")
        try:
            if self.kill_in == "gptq":
                raise KeyboardInterrupt  # GPTQ runs before every recipe
            ns["write_answer"](spec, ns["recipes_in_turn"](spec, answer, one))
        except KeyboardInterrupt:
            pass
        if self.killed_by == "timeout":
            raise subprocess.TimeoutExpired(args, 1)
        if self.killed_by == "crashed":
            return subprocess.CompletedProcess(args, 1, "", "MemoryError")
        return subprocess.CompletedProcess(args, -9, "", "")

    def _answer(self, spec: dict[str, Any]) -> dict[str, Any]:
        recipes: dict[str, Any] = {}
        for entry in spec["recipes"]:
            name = entry["name"]
            if name in self.recipe_answer:
                recipes[name] = self.recipe_answer[name]
                continue
            graphs = {
                g: {
                    "dtype_audit": graph_audit(name, g),
                    "fold": {
                        "transposes_folded": 3,
                        "gemms_as_matmuls": 0,
                        "parity": {"probe_inputs": 4, "max_abs": 0.0, "finite": True},
                    },
                    "ort_inputs": SIGNATURES[g]["inputs"],
                    "ort_outputs": SIGNATURES[g]["outputs"],
                    "parity": stats(),
                    "external_data": [DATA_FILES[g]],
                    **self.graph_over.get((name, g), {}),
                }
                for g in GRAPHS
            }
            recipes[name] = {
                "ok": True,
                "graphs": graphs,
                "head": {**stats(), **self.head_over.get(name, {})},
                "e2e": {**stats(), "raw": stats(), **self.e2e_over.get(name, {})},
                "threads": 4,
                "seconds": 50.0,
            }
            if name == "int4":
                recipes[name]["int4_weights"] = (
                    self.int4 if self.int4 is not None else (self.int4_of or int4_account)(spec)
                )
        return {
            "ok": True,
            "versions": {"lerobot": "0.7.0", "torch": "2.14.1", "onnxruntime": "1.32.0"},
            "interface": ONNX_RAW,
            "signatures": self.signatures,
            "probes": [{"task": "pick the bowl", "prompt_tokens": 141}],
            "patches": {"counts": {"dit_blocks": 32}, "effect": {"head": stats()}},
            "export_seconds": {g: 10.0 for g in GRAPHS},
            "float_bytes": {g: 1000 for g in GRAPHS},
            "recipes": recipes,
        }

    @property
    def spec(self) -> dict[str, Any]:
        return self.calls[-1]["spec"]


@pytest.fixture
def onnx_run(run, monkeypatch) -> FakeOnnxRun:  # noqa: F811 -- builds on test_vla_groot's
    fake = FakeOnnxRun()
    monkeypatch.setattr(envs.StageEnv, "run", fake)
    return fake


def export(tmp_path: Path, recipes: tuple[str, ...] = ("fp32",), split: bool = True, **config: Any):
    """The export of `recipes`; int4 among them calibrates on prepare's default split of the
    training dataset (`trained_split`) unless `split` is False: without one, int4 is not
    written."""
    model = policy_dir(tmp_path / "policy", **config)
    req = GrootOnnxExportRequest(model=str(model), output_dir=tmp_path / "out", recipes=recipes)
    with pytest.MonkeyPatch.context() as mp:
        if split and "int4" in recipes:
            trained_split(mp, tmp_path)
        return run_groot_onnx_export(req)


def checks(result) -> dict[str, str]:
    every = [*result.checks.checks, *(c for e in result.exports for c in e.checks.checks)]
    return {c.name: c.outcome.value for c in every}


def detail(result, name: str) -> str:
    every = [*result.checks.checks, *(c for e in result.exports for c in e.checks.checks)]
    return next(c.detail for c in every if c.name == name)


# ---------------------------------------------------------------------------
# The request
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("recipes", [(), ("fp8",), ("fp32", "dynamic_wi8_afp32")])
def test_a_recipe_outside_the_four_is_refused_before_anything_runs(recipes):
    with pytest.raises(GrootOnnxConvertError):
        GrootOnnxExportRequest(model="m", output_dir=Path("o"), recipes=recipes)


def test_the_four_recipes_are_the_owner_rule():
    assert RECIPES == ("fp32", "fp16", "int8", "int4")
    req = GrootOnnxExportRequest(model="m", output_dir=Path("o"), recipes=(" int8", "int8"))
    assert req.recipes == ("int8",) and req.stage_env is envs.VLA_GROOT


def test_the_groot_environment_carries_the_onnx_exporter_and_runtime():
    pins = set(envs.VLA_GROOT.requirements)
    for pin in ("onnx==1.24.0", "onnx-ir==1.2.0", "onnxscript==0.7.2", "onnxruntime==1.32.0"):
        assert pin in pins and pin in envs.VLA.requirements
        assert pin in envs.VLA_GROOT_SIM.requirements


# ---------------------------------------------------------------------------
# convert onnx
# ---------------------------------------------------------------------------


def test_four_recipes_publish_five_graphs_and_their_weights_each(tmp_path, onnx_run):
    result = export(tmp_path, recipes=RECIPES)
    assert result.outcome is Outcome.PASSED, [
        (n, v, detail(result, n)) for n, v in checks(result).items() if v != "passed"
    ]
    for recipe in RECIPES:
        folder = tmp_path / "out" / recipe
        for g in GRAPHS:
            assert (folder / GRAPH_FILES[g]).is_file() and (folder / DATA_FILES[g]).is_file()
        record = json.loads((folder / CONVERT_RECORD_NAME).read_text(encoding="utf-8"))
        assert record["format"] == "onnx" and record["policy"] == "groot"
        assert record["recipe"] == recipe
        assert set(record["interface"]["graphs"]) == set(GRAPHS)
        assert record["interface"]["graphs"]["head_step"]["calls"] == "once per denoising step"
        assert "denoising" in record["interface"]["host"]
        assert set(record["files"]) >= {*GRAPH_FILES.values(), *DATA_FILES.values()}
        assert is_vla_onnx_folder(folder) and not is_vla_litert_folder(folder)
    spec = onnx_run.spec
    assert [r["name"] for r in spec["recipes"]] == list(RECIPES)
    assert spec["opset"] == 18 and spec["int4_block"] == 32 and spec["width"] == WIDTH
    assert spec["accuracy_levels"] == {"int8": 4, "int4": None}
    assert result.as_dict()["request"]["environment"]["name"] == "vla-groot"


def test_the_record_carries_head_and_end_to_end_parity_with_the_cosine(tmp_path, onnx_run):
    onnx_run.e2e_over["fp32"] = {"cosine": 0.99997}
    result = export(tmp_path)
    assert "cosine 0.999970" in detail(result, "vla onnx parity fp32 end to end")
    record = json.loads((tmp_path / "out/fp32" / CONVERT_RECORD_NAME).read_text(encoding="utf-8"))
    assert record["parity"]["e2e"]["cosine"] == 0.99997
    assert record["parity"]["head"]["max_abs"] == 1e-5
    assert set(record["parity"]["graphs"]) == set(GRAPHS)


@pytest.mark.parametrize("where", ["head", "e2e"])
def test_non_finite_chained_actions_fail_the_recipe(tmp_path, onnx_run, where):
    getattr(onnx_run, f"{where}_over")["fp32"] = {"finite": False}
    result = export(tmp_path)
    name = "head" if where == "head" else "end to end"
    assert checks(result)[f"vla onnx parity fp32 {name}"] == "failed"
    assert not (tmp_path / "out" / "fp32").exists()


def test_a_graph_whose_signature_is_not_the_interface_is_not_published(tmp_path, onnx_run):
    wrong = [{"name": "actions", "dtype": "float64", "shape": [1, 40, 132]}]
    onnx_run.graph_over[("fp32", "head_step")] = {
        "ort_inputs": wrong + SIGNATURES["head_step"]["inputs"][1:]
    }
    result = export(tmp_path)
    assert checks(result)["vla onnx parity fp32 head_step"] == "failed"
    assert not (tmp_path / "out" / "fp32").exists()


def test_requested_int8_that_wrote_float_fails_and_the_others_publish(tmp_path, onnx_run):
    onnx_run.graph_over[("int8", "llm")] = {
        "dtype_audit": graph_audit("int8", float_weights=["layers.0.mlp.up_proj.weight"])
    }
    result = export(tmp_path, recipes=("fp32", "int8"))
    assert checks(result)["vla onnx dtype audit int8 llm"] == "failed"
    assert not (tmp_path / "out" / "int8").exists()
    assert (tmp_path / "out" / "fp32" / CONVERT_RECORD_NAME).is_file()


def test_a_stopped_recipe_is_a_build_failure_and_the_others_publish(tmp_path, onnx_run):
    onnx_run.recipe_answer["int4"] = {"ok": False, "phase": "quantize", "reason": "boom"}
    result = export(tmp_path, recipes=("fp32", "int4"))
    assert checks(result)["vla onnx build int4"] == "failed"
    assert (tmp_path / "out" / "fp32" / CONVERT_RECORD_NAME).is_file()


def test_a_missing_weights_file_is_a_failed_build(tmp_path, onnx_run):
    onnx_run.skip_file = DATA_FILES["llm"]
    result = export(tmp_path)
    assert checks(result)["vla onnx build fp32"] == "failed"
    assert DATA_FILES["llm"] in detail(result, "vla onnx build fp32")


def test_a_float_graph_set_that_is_not_the_five_stops_the_export(tmp_path, onnx_run):
    del onnx_run.signatures["head_step"]
    result = export(tmp_path)
    assert checks(result)["vla onnx export"] == "could_not_check"
    assert result.exports == [] and result.not_attempted == ("fp32",)


def test_an_export_that_stops_at_the_policy_is_a_failure(tmp_path, onnx_run):
    onnx_run.answer = {"ok": False, "phase": "export", "reason": "unsupported op", "versions": {}}
    result = export(tmp_path)
    assert checks(result)["vla onnx export"] == "failed"
    onnx_run.answer = {"ok": False, "phase": "import", "reason": "no onnx", "versions": {}}
    result = export(tmp_path / "again")
    assert checks(result)["vla onnx export"] == "could_not_check"


def test_a_relative_action_policy_is_refused_before_anything_runs(tmp_path, onnx_run):
    result = export(tmp_path, use_relative_actions=True)
    assert checks(result)["vla onnx request"] == "could_not_check"
    assert onnx_run.calls == []


def test_an_existing_recipe_folder_is_not_written_over(tmp_path, onnx_run):
    (tmp_path / "out" / "fp32").mkdir(parents=True)
    result = export(tmp_path)
    assert "already exists" in detail(result, "vla onnx request")
    assert onnx_run.calls == []


def test_the_cli_routes_convert_onnx_of_a_groot_policy_to_its_own_export(
    tmp_path, onnx_run, capsys, monkeypatch
):
    trained_split(monkeypatch, tmp_path)
    model = policy_dir(tmp_path / "policy")
    code = cli.main(
        [
            "convert",
            "onnx",
            "--model",
            str(model),
            "--output-dir",
            str(tmp_path / "out"),
            "--recipe",
            "fp32",
            "--recipe",
            "int4",
            "--json",
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert code == 0, report
    assert report["schema"] == vla_groot_onnx.SCHEMA and len(onnx_run.calls) == 1
    assert (tmp_path / "out" / "int4" / "head_step.onnx").is_file()


def test_the_cli_refuses_an_llm_flag_for_a_groot_policy(tmp_path, onnx_run, capsys):
    model = policy_dir(tmp_path / "policy")
    code = cli.main(
        [
            "convert",
            "onnx",
            "--model",
            str(model),
            "--output-dir",
            str(tmp_path / "out"),
            "--recipe",
            "fp32",
            "--base-model",
            "x/y",
        ]
    )
    assert code != 0 and onnx_run.calls == []


# ---------------------------------------------------------------------------
# Verdicts and the interface
# ---------------------------------------------------------------------------


def test_a_matmulnbits_count_or_width_that_is_not_the_recipes_fails():
    assert audit_verdict("int8", "llm", graph_audit("int8", matmul_nbits_bits=[4])).outcome is (
        Outcome.FAILED
    )
    assert audit_verdict("int4", "llm", graph_audit("int4", matmul_nbits=29)).outcome is (
        Outcome.FAILED
    )
    dynamic = graph_audit("int8", ops={"MatMulNBits": 30, "MatMulInteger": 2})
    assert audit_verdict("int8", "llm", dynamic).outcome is Outcome.FAILED


@pytest.mark.parametrize(("recipe", "level"), [("int8", 4), ("int4", None)])
def test_the_script_quantizes_at_the_accuracy_level_the_spec_gives(tmp_path, recipe, level):
    ns = _namespace(GROOT_ONNX_EXPORT_SCRIPT)
    seen = []

    def build(np, recipe, g, src, dst, block, level, compare):
        seen.append((recipe, g, block, level))
        raise RuntimeError("stop after the first graph")

    ns["build"] = build
    spec = {
        "float_dir": str(tmp_path),
        "int4_block": 32,
        "threads": 1,
        "accuracy_levels": {"int8": 4, "int4": None},
    }
    entry = {"name": recipe, "out_dir": str(tmp_path / recipe)}
    lay = {"num_inference_timesteps": 4, "num_timestep_buckets": 1000}
    with pytest.raises(ns["Stopped"]):
        ns["onnx_recipe"](spec, entry, np, None, {}, [], lay, None)
    assert seen == [(recipe, "embed", 32, level)]


def _fake_onnx_modules(monkeypatch: pytest.MonkeyPatch, quantizer: Any = None) -> None:
    """`onnx` and onnxruntime's MatMulNBitsQuantizer as modules the script imports, for a run
    without either installed."""
    import types

    onnx = types.ModuleType("onnx")
    helper = types.ModuleType("onnx.helper")
    helper.get_attribute_value = lambda a: a.i  # type: ignore[attr-defined]
    onnx.helper = helper  # type: ignore[attr-defined]
    onnx.load = lambda path, load_external_data=True: ("model", str(path))  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onnx", onnx)
    monkeypatch.setitem(sys.modules, "onnx.helper", helper)
    if quantizer is not None:
        names = (
            "onnxruntime",
            "onnxruntime.quantization",
            "onnxruntime.quantization.matmul_nbits_quantizer",
        )
        for name in names:
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        sys.modules[names[2]].MatMulNBitsQuantizer = quantizer  # type: ignore[attr-defined]


@pytest.mark.parametrize("level", [4, None])
def test_nbits_hands_the_quantizer_its_accuracy_level(monkeypatch, tmp_path, level):
    ns = _namespace(GROOT_ONNX_EXPORT_SCRIPT)
    asked = []

    class Quantizer:
        def __init__(self, model: Any, **kw: Any) -> None:
            asked.append(kw)
            self.model = type("Wrapped", (), {"model": model})()

        def process(self) -> None:
            pass

    _fake_onnx_modules(monkeypatch, Quantizer)
    ns["folded"] = lambda np, src, dst: {"transposes_folded": 0, "gemms_as_matmuls": 0}
    ns["save_with_data"] = lambda model, dst: None
    ns["nbits"](np, tmp_path / "llm.onnx", tmp_path / "out.onnx", 8, 32, level, lambda p: {})
    assert asked == [
        {
            "bits": 8,
            "block_size": 32,
            "is_symmetric": True,
            "accuracy_level": level,
            "op_types_to_quantize": ("MatMul",),
        }
    ]


def test_the_audit_reads_each_matmulnbits_accuracy_level(monkeypatch):
    from types import SimpleNamespace as N

    ns = _namespace(GROOT_ONNX_EXPORT_SCRIPT)
    _fake_onnx_modules(monkeypatch)

    def node(op: str, **attrs: int) -> Any:
        return N(op_type=op, attribute=[N(name=k, i=v) for k, v in attrs.items()])

    model = N(
        graph=N(
            node=[
                node("MatMulNBits", bits=8, block_size=32, accuracy_level=4),
                node("MatMulNBits", bits=8, block_size=32),
                node("MatMul"),
            ]
        )
    )
    assert ns["accuracy_levels"](model) == [4, None]
    model.graph.node = model.graph.node[:1]
    assert ns["accuracy_levels"](model) == [4]


@pytest.mark.parametrize(
    ("recipe", "levels"),
    [("int8", [None]), ("int8", [None, 4]), ("int8", None), ("int4", [4])],
)
def test_a_matmulnbits_accuracy_level_that_is_not_the_recipes_fails(recipe, levels):
    """int8 computes at accuracy_level 4 (0.12.3's unset level turned the weights back into
    float32 in every call); int4 leaves it unset."""
    audit = graph_audit(recipe, matmul_nbits_accuracy_levels=levels)
    check = audit_verdict(recipe, "llm", audit)
    assert check.outcome is Outcome.FAILED
    assert f"at accuracy level {4 if recipe == 'int8' else None}" in check.detail


def test_the_fold_is_checked_before_quantizing():
    fold = {
        "transposes_folded": 2,
        "gemms_as_matmuls": 1,
        "parity": {"probe_inputs": 4, "max_abs": 0.0, "finite": True},
    }
    assert vla_groot_onnx.fold_verdict("int8", "llm", fold).outcome is Outcome.PASSED
    far = {**fold, "parity": {**fold["parity"], "max_abs": 1e-3}}
    assert vla_groot_onnx.fold_verdict("int8", "llm", far).outcome is Outcome.FAILED
    nan = {**fold, "parity": {**fold["parity"], "finite": False}}
    assert vla_groot_onnx.fold_verdict("int8", "llm", nan).outcome is Outcome.FAILED
    assert vla_groot_onnx.fold_verdict("int8", "llm", None).outcome is Outcome.UNCHECKED


def test_a_fold_that_moved_a_graph_is_not_published(tmp_path, onnx_run):
    onnx_run.graph_over[("int8", "vision")] = {
        "fold": {
            "transposes_folded": 1,
            "gemms_as_matmuls": 0,
            "parity": {"probe_inputs": 4, "max_abs": 0.5, "finite": True},
        }
    }
    result = export(tmp_path, recipes=("int8",))
    assert checks(result)["vla onnx fold int8 vision"] == "failed"
    assert not (tmp_path / "out" / "int8").exists()


def test_audit_verdict_follows_each_recipe():
    assert audit_verdict("fp32", "llm", graph_audit("fp32")).outcome is Outcome.PASSED
    narrow = graph_audit("fp32", initializers_by_dtype={"FLOAT": 3, "INT8": 1})
    assert audit_verdict("fp32", "llm", narrow).outcome is Outcome.FAILED
    for recipe in ("fp16", "int8", "int4"):
        assert audit_verdict(recipe, "llm", graph_audit(recipe)).outcome is Outcome.PASSED
        no_op = graph_audit(recipe, ops={"MatMul": 30})
        assert audit_verdict(recipe, "llm", no_op).outcome is Outcome.FAILED
        left = graph_audit(recipe, float_weights=["w"])
        assert audit_verdict(recipe, "llm", left).outcome is Outcome.FAILED
    # Every graph holds weights: an audit that found none did not see them.
    nothing = graph_audit("int8", quantizable_weights=0)
    assert audit_verdict("int8", "llm", nothing).outcome is Outcome.UNCHECKED
    # The table is the embed graph's own rule: 8-bit through DequantizeLinear, not MatMulInteger.
    for recipe in ("int8", "int4"):
        table = graph_audit(recipe, "embed")
        assert audit_verdict(recipe, "embed", table).outcome is Outcome.PASSED
        assert audit_verdict(recipe, "llm", table).outcome is Outcome.FAILED
        assert audit_verdict(recipe, "embed", graph_audit(recipe)).outcome is Outcome.FAILED
    assert audit_verdict("int8", "llm", None).outcome is Outcome.UNCHECKED
    assert audit_verdict("int8", "llm", {"ops": {}}).outcome is Outcome.UNCHECKED


def test_graph_parity_is_recorded_with_no_threshold_and_fails_only_non_finite():
    iface = interface_block(ONNX_RAW, SIGNATURES)
    got = {
        "ort_inputs": SIGNATURES["llm"]["inputs"],
        "ort_outputs": SIGNATURES["llm"]["outputs"],
        "parity": stats(max_abs=12.0, against="LeRobot's backbone features"),
    }
    check = graph_parity_verdict("int4", "llm", got, iface)
    assert check.outcome is Outcome.PASSED and "LeRobot's backbone features" in check.detail
    got["parity"] = stats(finite=False)
    assert graph_parity_verdict("int4", "llm", got, iface).outcome is Outcome.FAILED
    got["parity"] = stats(reference_finite=False)
    assert graph_parity_verdict("int4", "llm", got, iface).outcome is Outcome.UNCHECKED
    got["parity"] = {"max_abs": 1.0}
    assert graph_parity_verdict("int4", "llm", got, iface).outcome is Outcome.UNCHECKED
    assert graph_parity_verdict("int4", "llm", None, iface).outcome is Outcome.UNCHECKED


def test_chained_verdict():
    assert chained_verdict("x", stats(), "y").outcome is Outcome.PASSED
    assert chained_verdict("x", stats(max_abs=float("nan")), "y").outcome is Outcome.FAILED
    assert chained_verdict("x", stats(reference_finite=False), "y").outcome is (Outcome.UNCHECKED)
    assert chained_verdict("x", None, "y").outcome is Outcome.UNCHECKED


def test_signatures_must_be_the_five_graphs_with_their_roles():
    assert graph_signature_problem(SIGNATURES) is None
    moved = json.loads(json.dumps(SIGNATURES))
    moved["head_step"]["inputs"].reverse()
    assert "head_step takes" in (graph_signature_problem(moved) or "")
    assert graph_signature_problem({g: SIGNATURES[g] for g in GRAPHS[:4]}) is not None


def test_the_interface_needs_the_timestep_buckets():
    assert raw_interface_problem(ONNX_RAW) is None
    assert "num_timestep_buckets" in (
        raw_interface_problem({**ONNX_RAW, "num_timestep_buckets": 0}) or ""
    )
    assert raw_interface_problem({**ONNX_RAW, "width": 0}) is not None


def test_the_interface_describes_the_host_loop_and_each_graphs_calls():
    iface = interface_block(ONNX_RAW, SIGNATURES)
    assert iface["runtime"] == "onnxruntime" and iface["num_timestep_buckets"] == 1000
    assert iface["order"] == list(GRAPHS)
    host = iface["host"]
    assert "int(k / N * 1000)" in host["denoising"] and "(4)" in host["denoising"]
    assert "noise" not in host
    assert iface["graphs"]["embed"]["inputs"][0] == {
        "name": "input_ids",
        "dtype": "int64",
        "shape": [1, WIDTH],
        "role": "input_ids",
    }
    assert {iface["graphs"][g]["data"] for g in GRAPHS} == set(DATA_FILES.values())
    assert data_files({"interface": iface}) == [
        name for g in GRAPHS for name in (GRAPH_FILES[g], DATA_FILES[g])
    ]
    bad = json.loads(json.dumps(iface))
    bad["graphs"]["llm"]["data"] = "../llm.onnx.data"
    assert data_files({"interface": bad}) == []


def test_the_patches_the_onnx_path_keeps_are_the_litert_paths_names():
    names = {p["name"] for p in vla_groot.PATCHES}
    assert vla_groot_onnx.ONNX_PATCHES <= names
    # The LiteRT-only rewrites (the GPU delegate's) are not claimed for ONNX.
    assert "layer_norm_keepdim" not in vla_groot_onnx.ONNX_PATCHES
    assert "expand_by_matmul" not in vla_groot_onnx.ONNX_PATCHES


# ---------------------------------------------------------------------------
# The export script
# ---------------------------------------------------------------------------


def test_every_global_the_onnx_script_reads_is_defined():
    compile(GROOT_ONNX_EXPORT_SCRIPT, "onnx", "exec")
    assert _undefined_globals(GROOT_ONNX_EXPORT_SCRIPT, "onnx") == set()


def test_the_onnx_script_shares_the_litert_scripts_graphs_and_loader():
    for name in ("def vision_graph(", "def llm_graph(", "def record(", "def groot_load("):
        assert name in GROOT_ONNX_EXPORT_SCRIPT
    # One __main__, the ONNX script's own.
    assert GROOT_ONNX_EXPORT_SCRIPT.count('if __name__ == "__main__":') == 1
    assert "onnx_recipe(" in GROOT_ONNX_EXPORT_SCRIPT.split('if __name__ == "__main__":')[0]


def test_the_export_script_answers_when_it_cannot_import_the_toolchain(tmp_path):
    script = tmp_path / SCRIPT_NAME
    script.write_text(GROOT_ONNX_EXPORT_SCRIPT, encoding="utf-8")
    spec = {"answer": str(tmp_path / "answer.json"), "recipes": [], "threads": 1}
    (tmp_path / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    keep = ("SYSTEMROOT", "SystemRoot", "WINDIR", "TEMP", "TMP")
    env = {k: v for k, v in os.environ.items() if k in keep}
    env.update(PATH="", PYTHONPATH="")
    done = subprocess.run(
        # -S: no site-packages, so the toolchain is absent in any environment.
        [sys.executable, "-S", str(script), str(tmp_path / "spec.json")],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env=env,
    )
    assert (tmp_path / "answer.json").is_file(), (done.returncode, done.stderr[-2000:])
    answer = json.loads((tmp_path / "answer.json").read_text(encoding="utf-8"))
    assert done.returncode == 0 and answer["ok"] is False and answer["phase"] == "import"
    assert set(answer["versions"]) >= {"onnx", "onnxruntime", "onnxscript", "torch"}


def _namespace(source: str) -> dict[str, Any]:
    namespace: dict[str, Any] = {"__name__": "groot_onnx_test"}
    exec(compile(source, "<groot-onnx>", "exec"), namespace)
    return namespace


def test_the_step_buckets_are_lerobots():
    ns = _namespace(vla_groot_onnx.HEAD_SPLIT_SOURCE)
    assert ns["step_buckets"](4, 1000) == [0, 250, 500, 750]
    assert ns["step_buckets"](3, 1000) == [0, 333, 666]
    assert ns["step_buckets"](1, 1000) == [0]


def test_the_host_loop_is_lerobots_euler_loop():
    ns = _namespace(vla_groot_onnx.HEAD_SPLIT_SOURCE)
    rng = np.random.default_rng(0)
    noise = rng.standard_normal((1, 40, 132)).astype(np.float32)
    weights = rng.standard_normal((132, 132)).astype(np.float32) * 0.01
    seen: list[Any] = []

    def velocity(x, t):
        return x @ weights + t[0] / 1000.0

    got = ns["integrate"](np, velocity, noise, 4, 1000, seen)
    # LeRobot's euler_integrate, NOISE_AT_ZERO: x += (1 / N) * v at t = k / N.
    x = noise.copy()
    for k in range(4):
        x = x + np.float32(0.25) * velocity(x, np.array([k * 250.0], np.float32))
    np.testing.assert_allclose(got, x, rtol=0, atol=1e-6)
    assert [float(t[0]) for _, t in seen] == [0.0, 250.0, 500.0, 750.0]
    assert got.dtype == np.float32
    np.testing.assert_array_equal(seen[0][0], noise)


def test_the_head_split_is_lerobots_action_head():
    """head_prefix and head_step, with the host loop, against LeRobot's get_action on a random
    N1.7 head (4 DiT blocks): needs lerobot's groot extra, which the test environment has only
    where `envs.VLA_GROOT` is installed in it. The head module imports without diffusers, its
    action head does not (`require_package("diffusers", extra="groot")`)."""
    torch = pytest.importorskip("torch")
    groot_n1_7 = pytest.importorskip("lerobot.policies.groot.groot_n1_7")
    pytest.importorskip("diffusers")
    BatchFeature = pytest.importorskip("transformers.feature_extraction_utils").BatchFeature

    # The whole script: head_split keeps the embodiment's weights as `matmul_layer`s.
    ns = _namespace(GROOT_ONNX_EXPORT_SCRIPT)
    torch.manual_seed(0)
    cfg = groot_n1_7.GR00TN17Config(load_bf16=False)
    cfg.diffusion_model_cfg = {**cfg.diffusion_model_cfg, "num_layers": 4}
    cfg.vl_self_attention_cfg = {**cfg.vl_self_attention_cfg, "num_layers": 2}
    head = groot_n1_7.GR00TN17ActionHead(cfg).eval()
    with torch.no_grad():
        for p in head.parameters():
            p.normal_(0, 0.05)
    width, n, eid = 64, 50, 2
    positions = list(range(4, 20)) + list(range(22, 38))
    feats = torch.randn(1, width, 2048)
    mask = torch.zeros(1, width, dtype=torch.bool)
    mask[0, :n] = True
    image = torch.zeros(1, width, dtype=torch.bool)
    image[0, positions] = True
    state = torch.randn(1, 1, cfg.max_state_dim)
    noise = torch.randn(1, cfg.action_horizon, cfg.max_action_dim)
    with torch.no_grad():
        bo = BatchFeature(
            data={
                "backbone_features": feats[:, :n].clone(),
                "backbone_attention_mask": mask[:, :n].clone(),
                "image_mask": image[:, :n].clone(),
            }
        )
        ai = BatchFeature(data={"state": state.clone(), "embodiment_id": torch.tensor([eid])})
        ref = head.get_action(bo, ai, noise=noise.clone())["action_pred"].numpy()
        prefix, step, _ = ns["head_split"](torch, head, eid, width, positions)
        pre = prefix(feats, mask, state)

        def velocity(x, t):
            return step(torch.from_numpy(x), torch.from_numpy(t), *pre).numpy()

        got = ns["integrate"](np, velocity, noise.numpy(), 4, 1000)
    assert np.abs(got - ref).max() < 1e-3 * max(1.0, float(np.abs(ref).max()))


# ---------------------------------------------------------------------------
# The verify candidate
# ---------------------------------------------------------------------------


class FakeSessions:
    """Stand-ins for the five ONNX Runtime sessions: record what each was given; head_step
    answers a velocity of ones."""

    def __init__(self) -> None:
        self.given: dict[str, list[list[np.ndarray]]] = {}

    def __call__(self, g: str, *arrays: Any) -> list[np.ndarray]:
        self.given.setdefault(g, []).append([np.asarray(a) for a in arrays])
        if g == "embed":
            return [np.zeros((1, WIDTH, 4), np.float32)]
        if g == "vision":
            return [np.zeros((1, 2, 4), np.float32) for _ in range(4)]
        if g == "llm":
            return [np.ones((1, WIDTH, 4), np.float32)]
        if g == "head_prefix":
            return [np.full((1, 1, 3), 7.0, np.float32)] * 4
        return [np.ones((1, 40, 132), np.float32)]


def onnx_candidate(sessions: FakeSessions, steps: int = 4) -> Any:
    ns = _namespace(
        "class Refused(Exception):\n    def __init__(self, m, r):\n"
        "        super().__init__(m)\n        self.refusal = r\n" + vla_groot.GROOT_CANDIDATE_SOURCE
    )
    cand = object.__new__(ns["GrootOnnxCandidate"])
    cand.np = np
    cand.width = WIDTH
    cand.pad = RAW["pad_token_id"]
    cand.image_token_id = RAW["image_token_id"]
    cand.image_positions = list(POSITIONS)
    cand.embodiment_id = 2
    cand.steps = steps
    cand.buckets = 1000
    cand._run = sessions
    return cand, ns


def test_the_onnx_candidate_chains_the_graphs_and_runs_the_euler_loop():
    sessions = FakeSessions()
    cand, _ = onnx_candidate(sessions)
    n = 150
    positions = np.stack([np.arange(n)] * 4)[:, None, :]
    noise = np.zeros((1, 40, 132), np.float32)
    pred = cand.run(
        prompt(n),
        np.zeros((512, 1536), np.float32),
        positions,
        np.zeros((1, 1, 132), np.float32),
        np.array([2]),
        noise,
    )
    # Four steps of v = 1 at dt = 1/4 from zero noise.
    np.testing.assert_allclose(pred, np.ones((1, 40, 132)), atol=1e-6)
    (ids,) = sessions.given["embed"][0]
    assert ids.dtype == np.int64 and ids.shape == (1, WIDTH)
    assert ids[0, n:].tolist() == [RAW["pad_token_id"]] * (WIDTH - n)
    features, mask, state = sessions.given["head_prefix"][0]
    assert mask.dtype == bool and mask[0, :n].all() and not mask[0, n:].any()
    steps = sessions.given["head_step"]
    assert [float(s[1][0]) for s in steps] == [0.0, 250.0, 500.0, 750.0]
    assert all(s[1].dtype == np.float32 and len(s) == 6 for s in steps)
    assert all((s[2] == 7.0).all() for s in steps)
    np.testing.assert_allclose(steps[1][0], np.full((1, 40, 132), 0.25), atol=1e-7)


def test_the_onnx_candidate_takes_its_step_count_from_the_interface():
    sessions = FakeSessions()
    cand, _ = onnx_candidate(sessions, steps=2)
    cand.run(
        prompt(150),
        np.zeros((512, 1536)),
        np.zeros((4, 1, 150)),
        np.zeros((1, 1, 132)),
        np.array([2]),
        np.zeros((1, 40, 132)),
    )
    assert [float(s[1][0]) for s in sessions.given["head_step"]] == [0.0, 500.0]


def test_the_onnx_candidate_refuses_as_the_litert_one_does():
    cand, ns = onnx_candidate(FakeSessions())
    n = WIDTH + 1
    with pytest.raises(ns["Refused"]) as caught:
        cand.run(
            prompt(n),
            np.zeros((512, 1536)),
            np.zeros((4, 1, n)),
            np.zeros((1, 1, 132)),
            np.array([2]),
            np.zeros((1, 40, 132)),
        )
    assert caught.value.refusal["kind"] == "width"
    args = (np.zeros((512, 1536)), np.zeros((4, 1, 150)), np.zeros((1, 1, 132)))
    with pytest.raises(RuntimeError, match="embodiment 3"):
        cand.run(prompt(150), *args, np.array([3]), np.zeros((1, 40, 132)))


def test_groot_candidate_picks_the_runtime_the_folder_names(monkeypatch):
    ns = _namespace("class Refused(Exception):\n    pass\n" + vla_groot.GROOT_CANDIDATE_SOURCE)
    made = []
    for name in ("GrootCandidate", "GrootOnnxCandidate"):
        ns[name] = type(name, (), {"__init__": lambda self, g, t, n=name: made.append(n)})
    ns["groot_candidate"]({"runtime": "onnx"}, 1)
    ns["groot_candidate"]({"runtime": "litert"}, 1)
    ns["groot_candidate"]({}, 1)
    assert made == ["GrootOnnxCandidate", "GrootCandidate", "GrootCandidate"]
    with pytest.raises(RuntimeError, match="tflite"):
        ns["groot_candidate"]({"runtime": "tflite"}, 1)


def test_the_candidate_lists_the_export_graphs():
    ns = _namespace("class Refused(Exception):\n    pass\n" + vla_groot.GROOT_CANDIDATE_SOURCE)
    assert tuple(ns["GROOT_ONNX_GRAPHS"]) == GRAPHS


# ---------------------------------------------------------------------------
# verify
# ---------------------------------------------------------------------------


def onnx_tree(tmp_path: Path) -> tuple[Path, Path, Path]:
    """`groot_tree` as `convert onnx` writes it: five graphs and their weights files, an ONNX
    GR00T convert.json."""
    folder, tune, split = groot_tree(tmp_path)
    convert = json.loads((folder / CONVERT_RECORD_NAME).read_text(encoding="utf-8"))
    files = {k: v for k, v in convert["files"].items() if not k.endswith(".tflite")}
    for path in folder.glob("*.tflite"):
        path.unlink()
    for g in GRAPHS:
        for name in (GRAPH_FILES[g], DATA_FILES[g]):
            (folder / name).write_bytes(name.encode())
            files[name] = {"bytes": len(name), "sha256": _sha(folder / name)}
    convert.update(
        {
            "format": "onnx",
            "kind": "onnx",
            "policy": "groot",
            "interface": interface_block(ONNX_RAW, SIGNATURES),
            "files": files,
        }
    )
    _write_json(folder / CONVERT_RECORD_NAME, convert)
    return folder, tune, split


def onnx_runtime() -> dict[str, Any]:
    return {
        "name": "onnxruntime",
        "api": "InferenceSession",
        "providers": ["CPUExecutionProvider"],
        "accelerator": "cpu",
        "threads": 4,
        "graphs": list(GRAPHS),
    }


def test_an_onnx_groot_folder_is_an_onnx_folder_by_its_graphs(tmp_path):
    folder, _, _ = onnx_tree(tmp_path)
    assert is_vla_onnx_folder(folder) and not is_vla_litert_folder(folder)
    (folder / "head_step.onnx").unlink()
    assert not is_vla_onnx_folder(folder)


def test_verify_serves_an_onnx_groot_folder_with_the_groot_script(tmp_path):
    tree = onnx_tree(tmp_path)
    offline = FakeEnv("vla-groot", lambda spec: (0, offline_report(runtime=onnx_runtime())))
    result = vla_verify.run_vla_verify(request(tree, offline, platform="darwin"))
    assert offline.scripts == [vla_groot.OFFLINE_SCRIPT]
    groot = offline.specs[0]["groot"]
    assert groot["runtime"] == "onnx" and set(groot["paths"]) == set(GRAPHS)
    assert groot["interface"]["num_inference_timesteps"] == 4
    assert groot["interface"]["num_timestep_buckets"] == 1000
    assert result.manifest["model"]["kind"] == "vla-onnx-groot"
    assert result.manifest["model"]["format"] == "onnx"
    assert "GR00T N1.7 ONNX" in "\n".join(vla_verify.summarise(result.manifest))


def test_verify_refuses_an_onnx_groot_folder_on_another_backend(tmp_path):
    tree = onnx_tree(tmp_path)
    offline = FakeEnv("vla-groot", lambda spec: (0, offline_report()))
    result = vla_verify.run_vla_verify(request(tree, offline, backend="gpu"))
    assert offline.specs == [] and result.manifest["status"].startswith("failed")


def test_verify_refuses_an_onnx_groot_folder_whose_weights_are_not_recorded(tmp_path):
    folder, tune, split = onnx_tree(tmp_path)
    convert = json.loads((folder / CONVERT_RECORD_NAME).read_text(encoding="utf-8"))
    del convert["files"]["head_step.onnx.data"]
    _write_json(folder / CONVERT_RECORD_NAME, convert)
    offline = FakeEnv("vla-groot", lambda spec: (0, offline_report()))
    result = vla_verify.run_vla_verify(request((folder, tune, split), offline))
    assert "does not list head_step.onnx.data" in json.dumps(result.manifest["checks"])
    assert offline.specs == []


def test_verify_refuses_an_onnx_groot_record_without_its_weights_files(tmp_path):
    folder, tune, split = onnx_tree(tmp_path)
    convert = json.loads((folder / CONVERT_RECORD_NAME).read_text(encoding="utf-8"))
    for entry in convert["interface"]["graphs"].values():
        del entry["data"]
    _write_json(folder / CONVERT_RECORD_NAME, convert)
    offline = FakeEnv("vla-groot", lambda spec: (0, offline_report()))
    result = vla_verify.run_vla_verify(request((folder, tune, split), offline))
    assert offline.specs == [] and result.manifest["status"].startswith("failed")
    assert "embed.onnx.data" in json.dumps(result.manifest["checks"])


def test_groot_onnx_graphs_refuses_a_foreign_file_and_moved_roles(tmp_path):
    iface = interface_block(ONNX_RAW, SIGNATURES)
    got = groot_onnx_graphs(tmp_path, iface, "cpu")
    assert isinstance(got, dict) and got["paths"]["head_step"] == str(tmp_path / "head_step.onnx")
    bad = json.loads(json.dumps(iface))
    bad["graphs"]["vision"]["file"] = "../vision.onnx"
    assert isinstance(groot_onnx_graphs(tmp_path, bad, "cpu"), str)
    no_data = json.loads(json.dumps(iface))
    del no_data["graphs"]["llm"]["data"]
    assert isinstance(groot_onnx_graphs(tmp_path, no_data, "cpu"), str)
    moved = json.loads(json.dumps(iface))
    moved["graphs"]["head_step"]["inputs"].reverse()
    assert isinstance(groot_onnx_graphs(tmp_path, moved, "cpu"), str)
    assert isinstance(groot_onnx_graphs(tmp_path, iface, "gpu"), str)


@pytest.mark.parametrize("served", ["onnxruntime", "ai-edge-litert"])
def test_the_closed_loop_checks_onnx_runtime_served_the_candidate(tmp_path, served):
    tree = onnx_tree(tmp_path)
    offline = FakeEnv("vla-groot", lambda spec: (0, offline_report(runtime=onnx_runtime())))
    inner = sim_handler(*_closed_loop(0))

    def handler(spec):
        code, report = inner(spec)
        if report is not None and spec.get("side") == "candidate":
            report["runtime"] = {**onnx_runtime(), "name": served}
        return code, report

    sim = FakeEnv("vla-groot-sim", handler)
    result = vla_verify.run_vla_verify(request(tree, offline, sim))
    assert sim.scripts and all(s == vla_verify.GROOT_CLOSED_LOOP_SCRIPT for s in sim.scripts)
    assert all(s["groot"]["runtime"] == "onnx" for s in sim.specs if "groot" in s)
    said = [
        c
        for c in result.manifest["checks"]
        if c["name"] == vla_verify.ACCELERATOR_CHECK and c["detail"].startswith("closed loop:")
    ]
    if served == "onnxruntime":
        assert said == []
        assert result.manifest["closed_loop"]["status"] == "measured"
    else:
        assert said and said[0]["outcome"] != "passed" and "ONNX Runtime" in said[0]["detail"]
        assert result.manifest["closed_loop"]["status"] == "failed"


def test_a_groot_childs_memory_counts_the_onnx_weights(tmp_path):
    policy = tmp_path / "policy"
    policy.mkdir()
    (policy / "model.safetensors").write_bytes(b"w" * 1000)
    folder = tmp_path / "f"
    folder.mkdir()
    (folder / "llm.onnx").write_bytes(b"g" * 10)
    (folder / "llm.onnx.data").write_bytes(b"d" * 1000)
    (folder / "convert.json").write_bytes(b"{}" * 500)
    need = vla_verify.groot_memory(policy, folder)
    assert need["gpu"] == 1300 and need["ram"] == 1300 + int(1010 * 2.4)


def test_the_onnx_config_is_exported():
    assert vla_groot.config_refusal(CONFIG) is None


# ---------------------------------------------------------------------------
# The recipes on real ONNX graphs (where onnx and onnxruntime are importable)
# ---------------------------------------------------------------------------


def _tiny_graphs(tmp_path: Path) -> tuple[Any, Path, Path]:
    """A one-Gather embed graph, and a graph with a MatMul on an initializer, a MatMul on a
    Transpose of an initializer (as the dynamo export writes linear weights on SmolVLA) and a
    Gemm, float32, with external data."""
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    TensorProto, helper, numpy_helper = onnx.TensorProto, onnx.helper, onnx.numpy_helper

    rng = np.random.default_rng(0)
    ns = _namespace(GROOT_ONNX_EXPORT_SCRIPT)
    table = numpy_helper.from_array(rng.standard_normal((300, 64)).astype(np.float32), "table")
    embed = helper.make_model(
        helper.make_graph(
            [helper.make_node("Gather", ["table", "input_ids"], ["inputs_embeds"])],
            "embed",
            [helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, 8])],
            [helper.make_tensor_value_info("inputs_embeds", TensorProto.FLOAT, [1, 8, 64])],
            [table],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )
    w = numpy_helper.from_array(rng.standard_normal((64, 128)).astype(np.float32), "w")
    g = numpy_helper.from_array(rng.standard_normal((32, 128)).astype(np.float32), "g")
    wt = numpy_helper.from_array(rng.standard_normal((96, 64)).astype(np.float32), "wt")
    llm = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("MatMul", ["x", "w"], ["h"]),
                helper.make_node("Transpose", ["wt"], ["wt_t"], perm=[1, 0]),
                helper.make_node("MatMul", ["x", "wt_t"], ["k"]),
                helper.make_node("Gemm", ["t", "g"], ["u"], transB=1),
            ],
            "llm",
            [
                helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8, 64]),
                helper.make_tensor_value_info("t", TensorProto.FLOAT, [1, 128]),
            ],
            [
                helper.make_tensor_value_info("h", TensorProto.FLOAT, [1, 8, 128]),
                helper.make_tensor_value_info("k", TensorProto.FLOAT, [1, 8, 96]),
                helper.make_tensor_value_info("u", TensorProto.FLOAT, [1, 32]),
            ],
            [w, g, wt],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )
    float_dir = tmp_path / "_float"
    float_dir.mkdir()
    for name, model in (("embed", embed), ("llm", llm)):
        ns["save_with_data"](model, float_dir / f"{name}.onnx")
    return ns, float_dir, tmp_path


@pytest.mark.parametrize("recipe", RECIPES)
def test_each_recipe_writes_what_its_audit_passes(tmp_path, recipe):
    ns, float_dir, root = _tiny_graphs(tmp_path)
    out = root / recipe
    out.mkdir()
    for g in ("embed", "llm"):
        src, dst = float_dir / f"{g}.onnx", out / f"{g}.onnx"
        level = {"int8": 4, "int4": None}.get(recipe)
        fold = ns["build"](np, recipe, g, src, dst, 32, level, lambda path: {"max_abs": 0.0})
        if recipe in ("int8", "int4") and g == "llm":
            assert fold["transposes_folded"] == 1 and fold["gemms_as_matmuls"] == 1
        assert ns["external_locations"](dst) == [f"{g}.onnx.data"]
        assert os.stat(out / f"{g}.onnx.data").st_nlink == 1
        audit = ns["audit"](src, dst, recipe, g)
        check = audit_verdict(recipe, g, audit)
        assert check.outcome is Outcome.PASSED, (g, check.detail, audit)
        session = ns["Ort"](dst, 1)
        assert session.names == (["input_ids"] if g == "embed" else ["x", "t"])


@pytest.mark.parametrize(("recipe", "bits", "level"), [("int8", 8, 4), ("int4", 4, None)])
def test_int8_and_int4_fold_then_write_every_weight_as_matmulnbits(tmp_path, recipe, bits, level):
    ns, float_dir, root = _tiny_graphs(tmp_path)
    out = root / recipe
    out.mkdir()
    src, dst = float_dir / "llm.onnx", out / "llm.onnx"
    fold = ns["build"](
        np,
        recipe,
        "llm",
        src,
        dst,
        32,
        level,
        lambda path: ns["fold_parity"](
            np,
            src,
            path,
            [{"inputs": (np.ones((1, 8, 64), np.float32), np.ones((1, 128), np.float32))}],
            1,
        ),
    )
    assert fold["parity"]["max_abs"] < 1e-4 and fold["parity"]["finite"]
    audit = ns["audit"](src, dst, recipe, "llm")
    assert audit["forms"]["fp32"] == {
        "Gemm:initializer": 1,
        "MatMul:initializer": 1,
        "MatMul:transpose": 1,
    }
    assert audit["forms"]["written"] == {f"MatMulNBits:{bits}": 3}
    assert audit["matmul_nbits_accuracy_levels"] == [level]
    assert audit["quantizable_weights"] == 3 and audit["float_weights"] == []
    assert "MatMulInteger" not in audit["ops"] and "DynamicQuantizeLinear" not in audit["ops"]
    assert audit_verdict(recipe, "llm", audit).outcome is Outcome.PASSED


def test_int4_written_from_gptqs_account_passes_the_recipes_audit(tmp_path):
    """int4's own writer (`int4_onnx`): every weight of the folded graph a 4-bit MatMulNBits at
    accuracy_level unset, what int4's audit holds a graph to, whether GPTQ ran or not."""
    ns, float_dir, root = _tiny_graphs(tmp_path)
    ns["__file__"] = str(Path(vla_groot_onnx.__file__).parent / "script.py")
    out = root / "int4"
    out.mkdir()
    src, dst = float_dir / "llm.onnx", out / "llm.onnx"
    probe = [{"inputs": (np.ones((1, 8, 64), np.float32), np.ones((1, 128), np.float32))}]
    fold, part = ns["int4_onnx"](
        np,
        "llm",
        src,
        dst,
        {"method": "round_to_nearest", "reason": "no split"},
        32,
        lambda path: ns["fold_parity"](np, src, path, probe, 1),
    )
    assert fold["transposes_folded"] == 1 and fold["gemms_as_matmuls"] == 1
    assert fold["parity"]["max_abs"] < 1e-4
    assert part["weights"] == 3 and part["file_check"]["equal"] == 3
    audit = ns["audit"](src, dst, "int4", "llm")
    assert audit["forms"]["written"] == {"MatMulNBits:4": 3}
    assert audit["matmul_nbits_accuracy_levels"] == [None]
    assert audit_verdict("int4", "llm", audit).outcome is Outcome.PASSED, audit
    assert ns["external_locations"](dst) == ["llm.onnx.data"]
    assert sorted(p.name for p in out.iterdir()) == ["llm.onnx", "llm.onnx.data"]


def test_a_transpose_of_an_initializer_left_unquantized_fails_the_audit(tmp_path):
    """The defect quantize_dynamic hid on SmolVLA: a MatMul reading a Transpose of an initializer
    is not a weight to it, and stays float."""
    ns, float_dir, root = _tiny_graphs(tmp_path)
    out = root / "int8"
    out.mkdir()
    src, dst = float_dir / "llm.onnx", out / "llm.onnx"
    ns["int8_dynamic"](src, dst, ["MatMul", "Gemm"])
    audit = ns["audit"](src, dst, "int8", "llm")
    assert "wt_t" in audit["float_weights"]
    assert audit_verdict("int8", "llm", audit).outcome is Outcome.FAILED


@pytest.mark.parametrize(
    ("base", "name", "revision"),
    [
        ("/litetune-test-home/models/gr00t17-libero", "gr00t17-libero", None),
        (
            "/litetune-test-home/.cache/huggingface/hub/models--nvidia--GR00T-N1.7-3B/snapshots/"
            + "a" * 40,
            "nvidia/GR00T-N1.7-3B",
            "a" * 40,
        ),
    ],
)
def test_a_tune_output_whose_base_was_a_local_directory_is_published(
    tmp_path, onnx_run, capsys, monkeypatch, base, name, revision
):
    # Every GR00T tune output: tune trains GR00T from a local directory, and records it as given.
    monkeypatch.setenv("HOME", "/litetune-test-home")
    tuned = tmp_path / "tuned"
    policy_dir(tuned / "policy")
    (tuned / "litetune.json").write_text(
        json.dumps({"direction": "vla", "policy": "groot", "base_model": base}), encoding="utf-8"
    )
    code = cli.main(
        [
            "convert",
            "onnx",
            "--model",
            str(tuned),
            "--output-dir",
            str(tmp_path / "out"),
            "--recipe",
            "fp32",
            "--json",
        ]  # fmt: skip
    )
    report = json.loads(capsys.readouterr().out)
    assert code == 0, report
    text = (tmp_path / "out" / "fp32" / CONVERT_RECORD_NAME).read_text(encoding="utf-8")
    record = json.loads(text)
    assert record["source"]["base_model"] == name
    assert record["source"]["base_revision"] == revision
    assert "/litetune-test-home" not in text


# ---------------------------------------------------------------------------
# int4 by GPTQ
# ---------------------------------------------------------------------------


def gptq_account(spec: dict[str, Any], **over: Any) -> dict[str, Any]:
    return int4_account(
        spec,
        method="gptq",
        reason=None,
        episodes=4,
        frames=40,
        tasks=1,
        layers=["llm.0", "llm.1"],
        **over,
    )


def trained_split(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[Any]:
    """prepare's default split of the training dataset, as `vl.training_calibration` gives it for
    a policy that is not a tune output; returns what each call was given."""
    split = _split(tmp_path)
    made: list[Any] = []

    def training(calibration, policy_dir, output_dir, events, auto_provision=True):
        made.append((calibration.untuned, output_dir))
        return vl.Calibration(
            vl.read_split(split),
            vl.FROM_TRAINING,
            "the training episodes of the split prepare writes by default",
            vl._sha256(split),
            split,
        )

    monkeypatch.setattr(vl, "training_calibration", training)
    return made


def int4_export(tmp_path: Path, onnx_run, recipes=("int4",), **kw: Any):
    model = policy_dir(tmp_path / "policy")
    req = GrootOnnxExportRequest(
        model=str(model), output_dir=tmp_path / "out", recipes=recipes, **kw
    )
    return run_groot_onnx_export(req)


def int4_record(tmp_path: Path) -> dict[str, Any]:
    text = (tmp_path / "out" / "int4" / CONVERT_RECORD_NAME).read_text(encoding="utf-8")
    assert str(tmp_path) not in text
    return json.loads(text)


def int4_check(result):
    every = [*result.checks.checks, *(c for e in result.exports for c in e.checks.checks)]
    return next(c for c in every if c.name == "vla onnx int4 weights int4")


def test_int4_by_gptq_on_the_split_given_publishes_its_account(tmp_path, onnx_run, monkeypatch):
    made = trained_split(monkeypatch, tmp_path)
    onnx_run.int4_of = gptq_account
    result = int4_export(tmp_path, onnx_run)
    assert result.outcome is Outcome.PASSED, checks(result)
    spec = onnx_run.spec
    assert spec["calibration"]["episodes"] == [0, 1, 3, 5] and spec["calibration"]["frames"] == 256
    assert Path(spec["gptq_dir"]).parent == Path(spec["float_dir"]).parent
    assert onnx_run.calls[-1]["core"]
    check = int4_check(result)
    assert "by GPTQ on 40 frames of 4 training episodes" in check.detail
    assert check.caveat is None
    record = int4_record(tmp_path)
    assert record["int4_weights"]["method"] == "gptq"
    assert record["calibration"]["origin"] == vl.FROM_TRAINING
    assert made == [(True, tmp_path / "out")]
    assert record["calibration"]["split"]["name"] == "split.json"
    assert record["exporter"]["quantizer"] == {
        "package": "litetune",
        "recipe": vla_groot_onnx.RECIPE_RULES["int4"]["name"],
    }
    assert not any("rounded to nearest" in t for t in record["limitations"])


@pytest.mark.parametrize("recipes", [("int4",), ("fp16", "int4")])
def test_a_device_setting_that_is_not_one_refuses_int4_before_anything_runs(
    tmp_path, onnx_run, monkeypatch, recipes
):
    monkeypatch.setenv("LITETUNE_DEVICE", "gpu")
    result = int4_export(tmp_path, onnx_run, recipes=recipes)
    details = [c.detail for c in result.checks.checks]
    assert any("LITETUNE_DEVICE='gpu' is not a setting" in d for d in details), details
    assert result.outcome is not Outcome.PASSED and not result.exports
    assert not (tmp_path / "out").exists()


def test_only_the_int4_recipe_looks_for_a_split_or_reads_the_device_setting(monkeypatch):
    monkeypatch.setenv("LITETUNE_DEVICE", "gpu")
    assert vla_groot_onnx.int4_calibration("org/policy", ("fp32", "fp16", "int8"), 60) == (
        None,
        None,
    )
    monkeypatch.setenv("LITETUNE_DEVICE", "cpu")
    calibration, refused = vla_groot_onnx.int4_calibration("org/policy", ("int4",), 60)
    assert refused is None and calibration is not None and calibration.split is None
    # convert onnx has no --calibration-data to name.
    assert calibration.detail and "--calibration-data" not in calibration.detail


def test_without_a_split_int4_is_not_written_and_the_other_recipes_are(tmp_path, onnx_run):
    result = int4_export(tmp_path, onnx_run, recipes=("fp16", "int4"))
    assert result.outcome is Outcome.UNCHECKED
    assert [e["name"] for e in onnx_run.spec["recipes"]] == ["fp16"]
    said = detail(result, vl.CALIBRATION_CHECK)
    assert said.startswith("int4 was not written") and "litetune prepare" in said
    # convert onnx takes no --calibration-data: the text does not offer it.
    assert "--calibration-data" not in said
    assert (tmp_path / "out" / "fp16").is_dir() and not (tmp_path / "out" / "int4").exists()


def test_a_reason_naming_a_local_path_is_left_out_of_the_report(tmp_path, onnx_run, monkeypatch):
    trained_split(monkeypatch, tmp_path)
    onnx_run.int4_of = lambda spec: {
        **gptq_account(spec),
        "reason": f"gone: {tmp_path}/policy/x.json",
    }
    result = int4_export(tmp_path, onnx_run)
    assert result.outcome is Outcome.PASSED, checks(result)
    record = int4_record(tmp_path)
    assert "gone: <local path>/x.json" in record["int4_weights"]["reason"]


def test_a_layer_no_frame_reached_is_no_int4(tmp_path, onnx_run, monkeypatch):
    trained_split(monkeypatch, tmp_path)
    onnx_run.int4_of = lambda spec: gptq_account(spec, weights_rounded=["head_step:w"])
    result = int4_export(tmp_path, onnx_run)
    check = int4_check(result)
    assert check.outcome is Outcome.UNCHECKED
    assert "no calibration frame reached the layer(s) of 1 weight(s) (head_step:w)" in check.detail
    assert not (tmp_path / "out" / "int4").exists()


def test_a_weight_no_single_layer_equals_is_not_published(tmp_path, onnx_run, monkeypatch):
    # Such a weight is rounded to nearest; the file was published with a caveat.
    trained_split(monkeypatch, tmp_path)
    onnx_run.int4_of = lambda spec: gptq_account(spec, weights_without_layer=["vision:pos"])
    result = int4_export(tmp_path, onnx_run)
    check = int4_check(result)
    assert check.outcome is Outcome.UNCHECKED
    assert "1 weight(s) of the graphs no single torch layer equals (vision:pos)" in check.detail
    assert not (tmp_path / "out" / "int4").exists()


def test_a_file_that_does_not_hold_the_written_weights_is_not_published(
    tmp_path, onnx_run, monkeypatch
):
    trained_split(monkeypatch, tmp_path)
    onnx_run.int4_of = lambda spec: gptq_account(
        spec, file_check={"weights": 40, "equal": 39, "differ": ["llm:w"]}
    )
    result = int4_export(tmp_path, onnx_run)
    assert int4_check(result).outcome is Outcome.FAILED
    assert "holds 39 of the 40 packed weights" in int4_check(result).detail
    assert not (tmp_path / "out" / "int4").exists()


def test_an_int4_account_without_its_comparison_is_not_published(tmp_path, onnx_run, monkeypatch):
    trained_split(monkeypatch, tmp_path)
    onnx_run.int4 = {"method": "gptq"}
    result = int4_export(tmp_path, onnx_run)
    assert int4_check(result).outcome is Outcome.UNCHECKED
    assert not (tmp_path / "out" / "int4").exists()


def test_only_int4s_report_carries_the_split_and_the_int4_account(tmp_path, onnx_run, monkeypatch):
    trained_split(monkeypatch, tmp_path)
    onnx_run.int4_of = gptq_account
    recipes = ("fp32", "int8", "int4")
    result = int4_export(tmp_path, onnx_run, recipes=recipes)
    assert result.outcome is Outcome.PASSED, checks(result)
    quantizers = {}
    for recipe in recipes:
        text = (tmp_path / "out" / recipe / CONVERT_RECORD_NAME).read_text(encoding="utf-8")
        record = json.loads(text)
        quantizers[recipe] = record["exporter"]["quantizer"]
        if recipe != "int4":
            assert record["calibration"] is None and record["int4_weights"] is None
    assert quantizers["fp32"] is None
    assert quantizers["int8"] == {
        "package": "onnxruntime",
        "recipe": vla_groot_onnx.RECIPE_RULES["int8"]["name"],
    }
    assert quantizers["int4"]["package"] == "litetune"


@pytest.mark.parametrize(("made", "outcome"), [("none", "could_not_check"), ("failed", "failed")])
def test_an_untuned_groot_whose_training_dataset_prepare_cannot_split_converts_no_onnx(
    tmp_path, onnx_run, monkeypatch, made, outcome
):
    from test_vla_graphs_gptq import _prepare, _train_config

    model = policy_dir(tmp_path / "policy")
    _train_config(model, {"repo_id": "IPEC-COMMUNITY/libero_spatial_no_noops_1.0.0_lerobot"})
    monkeypatch.setenv("HF_LEROBOT_HOME", str(tmp_path / "nowhere"))
    _prepare(monkeypatch, tmp_path, made)
    result = run_groot_onnx_export(
        GrootOnnxExportRequest(model=str(model), output_dir=tmp_path / "out", recipes=("int4",))
    )
    said = {c.name: c for c in result.checks.checks}
    assert result.outcome.value == outcome
    assert said[vl.CALIBRATION_CHECK].outcome.value == outcome
    assert (
        "prepare could not split IPEC-COMMUNITY/libero_spatial_no_noops_1.0.0_lerobot"
        in said[vl.CALIBRATION_CHECK].detail
    )
    assert onnx_run.calls == [] and result.not_attempted == ("int4",)
    assert not (tmp_path / "out" / "int4").exists()


def test_a_gptq_step_that_did_not_finish_publishes_no_groot_onnx_int4(
    tmp_path, onnx_run, monkeypatch
):
    trained_split(monkeypatch, tmp_path)
    onnx_run.int4_of = lambda spec: {
        **gptq_account(spec),
        "method": "gptq_unfinished",
        "reason": "the GPTQ step failed: boom",
    }
    result = int4_export(tmp_path, onnx_run)
    check = int4_check(result)
    assert result.outcome is Outcome.UNCHECKED
    assert check.outcome is Outcome.UNCHECKED
    assert "GPTQ did not finish: the GPTQ step failed: boom" in check.detail
    assert not (tmp_path / "out" / "int4").exists()


@pytest.mark.parametrize("killed_by", ["signal", "crashed", "timeout"])
@pytest.mark.parametrize(("killed_in", "before"), [("fp16", ["fp32"]), ("int4", ["fp32", "fp16"])])
def test_a_script_killed_during_a_recipe_publishes_only_the_recipes_answered_before_it(
    tmp_path, onnx_run, killed_in, before, killed_by
):
    # The killed recipe wrote every file before the kill: only the answer says what was built.
    onnx_run.kill_in = killed_in
    onnx_run.killed_by = killed_by
    names = ("fp32", "fp16", "int4")
    result = export(tmp_path, recipes=names)
    said = checks(result)
    assert said["vla onnx export"] == "passed"
    for name in names:
        assert (said.get(f"vla onnx publish {name}") == "passed") is (name in before), name
        assert (tmp_path / "out" / name).is_dir() is (name in before), name
        if name not in before:
            assert said[f"vla onnx build {name}"] == "could_not_check"
            assert "not built: the script ended" in detail(result, f"vla onnx build {name}")


def test_a_script_killed_during_gptq_publishes_nothing_as_before(tmp_path, onnx_run):
    onnx_run.kill_in = "gptq"
    result = export(tmp_path, recipes=("fp32", "int4"))
    assert checks(result)["vla onnx export"] == "could_not_check"
    assert not (tmp_path / "out" / "fp32").exists() and not (tmp_path / "out" / "int4").exists()


def test_a_script_killed_after_its_final_answer_publishes_every_recipe(tmp_path, onnx_run):
    onnx_run.kill_in = "after"
    result = export(tmp_path, recipes=("fp32", "int4"))
    said = checks(result)
    assert said["vla onnx publish fp32"] == said["vla onnx publish int4"] == "passed"


@pytest.mark.parametrize("text", ["null", "[1]", '"done"'])
def test_a_script_that_exits_0_with_an_answer_that_is_no_object_is_not_checked(
    tmp_path, onnx_run, text
):
    # JSON null included: it is no answer the script wrote, and no recipe is published on it.
    onnx_run.answer_text = text
    result = export(tmp_path, recipes=("fp32",))
    assert checks(result)["vla onnx export"] == "could_not_check"
    assert "the export script's answer is not an object" in detail(result, "vla onnx export")
    assert not (tmp_path / "out" / "fp32").exists()


def test_what_an_export_script_said_is_quoted_with_its_credentials_masked(
    tmp_path, onnx_run, monkeypatch
):
    secret = "hf_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7"

    class Said:
        def __call__(self, args, timeout: int = 3600, env=None, **kwargs):
            onnx_run(args, timeout=timeout, env=env, **kwargs)
            return subprocess.CompletedProcess(
                args, 0, "", f"Traceback (most recent call last):\nOSError: token={secret} refused"
            )

    onnx_run.answer_text = "null"  # a check that quotes what the script said
    monkeypatch.setattr(envs.StageEnv, "run", Said())
    result = export(tmp_path, recipes=("fp32",))
    said = detail(result, "vla onnx export")
    assert "token=***" in said, said
    assert secret not in said
