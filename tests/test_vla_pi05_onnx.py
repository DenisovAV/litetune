"""π0.5 on the ONNX path (`litetune.vla_pi05_onnx`): `convert onnx` of a `pi05` policy into four
ONNX graphs per recipe, the denoising loop on the host, driven against a stand-in for
`StageEnv.run` (`FakePi05OnnxRun`) that does what the export script does inside `envs.VLA_PI05`;
`verify` routing a π0.5 ONNX folder.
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
from test_vla_groot_onnx import graph_audit, stats
from test_vla_int4_gptq import _split
from test_vla_pi05 import (
    CONFIG,
    PREFIX,
    RAW,
    TOKENIZER_FINGERPRINT,
    TUNED_TOKENIZER_FILES,
    WIDTH,
    pi05_tree,
    policy_dir,
    run,  # noqa: F401 -- the fixture, for the environment
    tune_output,
    tuned_interface,
)
from test_vla_verify import (
    FakeEnv,
    _closed_loop,
    _sha,
    _write_json,
    listing,
    offline_report,
    request,
    sim_handler,
)

from litetune import cli, envs, int4_gptq, vla_pi05, vla_pi05_onnx, vla_verify
from litetune import vla_litert as vl
from litetune.checks import Outcome
from litetune.vla_dataset import CONVERT_RECORD_NAME, is_vla_litert_folder, is_vla_onnx_folder
from litetune.vla_pi05_onnx import (
    DATA_FILES,
    GRAPH_FILES,
    GRAPHS,
    OUT_ROLES,
    PI05_ONNX_EXPORT_SCRIPT,
    ROLES,
    SCRIPT_NAME,
    Pi05OnnxConvertError,
    Pi05OnnxExportRequest,
    graph_signature_problem,
    interface_block,
    pi05_onnx_graphs,
    run_pi05_onnx_export,
)
from litetune.vla_pi05_verify import OFFLINE_SCRIPT

KV = [18, PREFIX, 256]
SHAPES: dict[str, tuple[list[tuple[str, list[int]]], list[tuple[str, list[int]]]]] = {
    "embed": ([("int64", [1, WIDTH])], [("float32", [1, WIDTH, 2048])]),
    "vision": ([("float32", [1, 3, 224, 224])], [("float32", [1, 256, 2048])]),
    "prefix": (
        [("float32", [1, PREFIX, 2048]), ("float32", [1, PREFIX]), ("float32", [1, PREFIX])],
        [("float32", KV), ("float32", KV)],
    ),
    "step": (
        [
            ("float32", [1, 50, 32]),
            ("float32", [1]),
            ("float32", KV),
            ("float32", KV),
            ("float32", [1, PREFIX]),
            ("float32", [1]),
        ],
        [("float32", [1, 50, 32])],
    ),
}


def _named(names: tuple[str, ...], shapes: list[tuple[str, list[int]]]) -> list[dict[str, Any]]:
    return [{"name": n, "dtype": d, "shape": s} for n, (d, s) in zip(names, shapes, strict=True)]


SIGNATURES: dict[str, Any] = {
    g: {"inputs": _named(ROLES[g], SHAPES[g][0]), "outputs": _named(OUT_ROLES[g], SHAPES[g][1])}
    for g in GRAPHS
}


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
class FakePi05OnnxRun:
    """Stands in for `StageEnv.run` with the π0.5 ONNX export script: writes each recipe's four
    graphs and their weights files into the staging folder and answers as the script does."""

    calls: list[dict[str, Any]] = field(default_factory=list)
    answer: Any = None
    # The answer file's text as the script left it, in place of `answer` ("null", say).
    answer_text: str | None = None
    head_over: dict[str, dict[str, Any]] = field(default_factory=dict)
    e2e_over: dict[str, dict[str, Any]] = field(default_factory=dict)
    interface: dict[str, Any] = field(default_factory=lambda: dict(RAW))
    recipe_answer: dict[str, Any] = field(default_factory=dict)
    skip_file: str | None = None
    # The embed graph's DequantizeLinear in int8 and int4, as the script reads it back.
    table: Any = field(default_factory=lambda: [{"scale_shape": [RAW["hidden"]], "axis": -1}])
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
        assert Path(args[1]).read_text(encoding="utf-8") == PI05_ONNX_EXPORT_SCRIPT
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
        exec(compile(PI05_ONNX_EXPORT_SCRIPT, "export_script", "exec"), ns)  # noqa: S102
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
                    "dtype_audit": {
                        **graph_audit(name, g),
                        **(
                            {"embed_table": self.table}
                            if g == "embed" and name in ("int8", "int4")
                            else {}
                        ),
                    },
                    "fold": {
                        "transposes_folded": 3,
                        "gemms_as_matmuls": 0,
                        "parity": {"probe_inputs": 4, "max_abs": 0.0, "finite": True},
                    },
                    "ort_inputs": SIGNATURES[g]["inputs"],
                    "ort_outputs": SIGNATURES[g]["outputs"],
                    "parity": stats(),
                    "external_data": [DATA_FILES[g]],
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
            "versions": {"lerobot": "0.7.1", "torch": "2.11.0", "onnxruntime": "1.32.0"},
            "interface": self.interface,
            "signatures": self.signatures,
            "probes": [{"task": "pick the bowl", "prompt_tokens": 45}],
            "patches": {"counts": {"step_parity_inputs": 40}, "effect": {"head": stats()}},
            "export_seconds": {g: 10.0 for g in GRAPHS},
            "float_bytes": {g: 1000 for g in GRAPHS},
            "peak_rss_bytes": 30 * 2**30,
            "recipes": recipes,
        }

    @property
    def spec(self) -> dict[str, Any]:
        return self.calls[-1]["spec"]


@pytest.fixture
def onnx_run(run, monkeypatch) -> FakePi05OnnxRun:  # noqa: F811 -- builds on test_vla_pi05's
    fake = FakePi05OnnxRun()
    monkeypatch.setattr(envs.StageEnv, "run", fake)
    return fake


def export(tmp_path: Path, recipes: tuple[str, ...] = ("fp32",), split: bool = True, **config: Any):
    """The export of `recipes`; int4 among them calibrates on prepare's default split of the
    training dataset (`trained_split`) unless `split` is False: without one, int4 is not
    written."""
    model = policy_dir(tmp_path / "policy", **config)
    req = Pi05OnnxExportRequest(model=str(model), output_dir=tmp_path / "out", recipes=recipes)
    with pytest.MonkeyPatch.context() as mp:
        if split and "int4" in recipes:
            trained_split(mp, tmp_path)
        return run_pi05_onnx_export(req)


def checks(result) -> dict[str, str]:
    every = [*result.checks.checks, *(c for e in result.exports for c in e.checks.checks)]
    return {c.name: c.outcome.value for c in every}


def detail(result, name: str) -> str:
    every = [*result.checks.checks, *(c for e in result.exports for c in e.checks.checks)]
    return next(c.detail for c in every if c.name == name)


@pytest.mark.parametrize("recipes", [(), ("int3",), ("fp32", "int4-tuned")])
def test_a_recipe_outside_the_four_is_refused_before_anything_runs(recipes):
    with pytest.raises(Pi05OnnxConvertError):
        Pi05OnnxExportRequest(model="m", output_dir=Path("o"), recipes=recipes)


def test_the_pi05_environment_carries_the_onnx_exporter_and_runtime():
    names = {r.split("==")[0].split("[")[0] for r in envs.VLA_PI05.requirements}
    assert {"lerobot", "onnx", "onnxscript", "onnx-ir", "onnxruntime", "peft"} <= names
    assert envs.VLA_PI05.requirements[0] == "lerobot[pi,peft,dataset]==0.7.1"
    assert envs.VLA_PI05_SIM.requirements[0] == "lerobot[pi,peft,dataset,libero]==0.7.1"


def test_four_recipes_publish_four_graphs_and_their_weights_each(tmp_path, onnx_run):
    result = export(tmp_path, recipes=("fp32", "fp16", "int8", "int4"))
    assert result.outcome is Outcome.PASSED, [
        (n, v, detail(result, n)) for n, v in checks(result).items() if v != "passed"
    ]
    spec = onnx_run.spec
    assert spec["opset"] == vla_pi05_onnx.OPSET and spec["int4_block"] == 32
    assert spec["accuracy_levels"] == {"int8": 4, "int4": None}
    for recipe in ("fp32", "fp16", "int8", "int4"):
        folder = tmp_path / "out" / recipe
        assert is_vla_onnx_folder(folder) and not is_vla_litert_folder(folder)
        record = json.loads((folder / CONVERT_RECORD_NAME).read_text(encoding="utf-8"))
        assert record["schema"] == vla_pi05_onnx.SCHEMA and record["policy"] == "pi05"
        assert record["format"] == "onnx" and record["environment"]["name"] == "vla-pi05"
        for g in GRAPHS:
            assert GRAPH_FILES[g] in record["files"] and DATA_FILES[g] in record["files"]
        iface = record["interface"]
        assert iface["runtime"] == "onnxruntime" and iface["graphs"]["step"]["calls"] == (
            "once per denoising step"
        )
        assert "x = x + (-1 / N) * step(" in iface["host"]["denoising"]
        assert "noise" not in iface["host"]
        applied = {p["name"] for p in record["patches"]["applied"]}
        assert "euler_steps_unrolled" not in applied and "step_per_call" in applied
        assert record["parity"]["head"] and record["parity"]["e2e"]
        assert record["peak_rss_bytes"] == 30 * 2**30
        assert str(tmp_path) not in (folder / CONVERT_RECORD_NAME).read_text(encoding="utf-8")


@pytest.mark.parametrize("where", ["head", "e2e"])
def test_non_finite_chained_actions_fail_the_recipe(tmp_path, onnx_run, where):
    over = onnx_run.head_over if where == "head" else onnx_run.e2e_over
    over["fp32"] = {"finite": False}
    result = export(tmp_path)
    assert result.outcome is Outcome.FAILED
    assert not (tmp_path / "out" / "fp32").exists()


@pytest.mark.parametrize(
    ("recipe", "over", "outcome", "said"),
    [
        ("fp32", {}, "passed", None),
        ("fp32", {"mean_abs": 0.3 * 2e-3}, "failed", "of the mean |action|, over 0.001"),
        ("fp32", {"cosine": 0.9995}, "failed", "cosine is 0.999500, under 0.9999"),
        ("fp32", {"cosine": float("nan")}, "failed", "cosine is not a finite number"),
        # An ONNX chain carries a cosine; one it does not give fails as one that is not finite.
        ("fp32", {"cosine": None}, "failed", "cosine is not a finite number"),
        ("int8", {"raw": {**stats(), "finite": False}}, "failed", "robot units"),
        ("int8", {"raw": {**stats(), "mean_abs": float("inf")}}, "failed", "robot units"),
        ("int8", {"raw": {**stats(), "reference_finite": False}}, "could_not_check", "robot units"),
        ("int8", {"mean_abs": 0.3 * 0.03, "cosine": 0.9991}, "passed", None),
    ],
)
def test_fp32_fails_when_its_chain_is_not_the_policys_function(
    tmp_path, onnx_run, recipe, over, outcome, said
):
    onnx_run.e2e_over[recipe] = over
    result = export(tmp_path, recipes=(recipe,))
    name = f"vla onnx parity {recipe} end to end"
    assert checks(result)[name] == outcome
    if said is not None:
        assert said in detail(result, name)
        assert not (tmp_path / "out" / recipe).exists()


@pytest.mark.parametrize("recipe", ["int8", "int4"])
@pytest.mark.parametrize(
    ("table", "outcome"),
    [
        ([{"scale_shape": [RAW["hidden"]], "axis": -1}], "passed"),
        # One scale for the whole table, GR00T's quantize_dynamic: the int8 chain's cosine 0.60.
        ([{"scale_shape": [], "axis": 1}], "failed"),
        ([{"scale_shape": [1], "axis": -1}], "failed"),
        ([{"scale_shape": [RAW["hidden"]], "axis": 0}], "failed"),
        ([], "failed"),
        (None, "could_not_check"),
    ],
)
def test_the_embed_table_must_carry_one_scale_per_hidden_column(
    tmp_path, onnx_run, recipe, table, outcome
):
    onnx_run.table = table
    result = export(tmp_path, recipes=(recipe,))
    name = f"vla onnx embed table {recipe}"
    assert checks(result)[name] == outcome
    if outcome != "passed":
        assert not (tmp_path / "out" / recipe).exists()


def test_a_missing_weights_file_is_a_failed_build(tmp_path, onnx_run):
    onnx_run.skip_file = DATA_FILES["prefix"]
    result = export(tmp_path)
    assert checks(result)["vla onnx build fp32"] == "failed"


def test_signatures_must_be_the_four_graphs_with_their_roles():
    assert graph_signature_problem(SIGNATURES) is None
    moved = json.loads(json.dumps(SIGNATURES))
    moved["step"]["inputs"].reverse()
    assert "step takes" in (graph_signature_problem(moved) or "")
    assert graph_signature_problem({g: SIGNATURES[g] for g in GRAPHS[:3]})


def test_a_memory_policy_is_refused_before_anything_runs(tmp_path, onnx_run):
    result = export(tmp_path, use_proprioceptive_memory=True)
    assert checks(result) == {"vla onnx request": "could_not_check"}
    assert onnx_run.calls == []


def test_the_cli_routes_convert_onnx_of_a_pi05_policy_to_its_own_export(tmp_path, onnx_run, capsys):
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
            "--json",
        ]
    )
    assert code == 0
    assert onnx_run.calls[-1]["timeout"] == vla_pi05_onnx.DEFAULT_TIMEOUT_S
    assert json.loads(capsys.readouterr().out)["schema"] == vla_pi05_onnx.SCHEMA


def test_every_global_the_onnx_script_reads_is_defined():
    compile(PI05_ONNX_EXPORT_SCRIPT, SCRIPT_NAME, "exec")
    assert _undefined_globals(PI05_ONNX_EXPORT_SCRIPT, SCRIPT_NAME) == set()


def test_the_onnx_script_shares_the_litert_scripts_graphs_and_loader():
    from litetune import vla_pi05_script as ps

    for part in (ps.LOADER_SOURCE, ps.GRAPHS_SOURCE):
        assert part in PI05_ONNX_EXPORT_SCRIPT and part in vla_pi05.PI05_EXPORT_SCRIPT


def test_the_export_script_answers_when_it_cannot_import_the_toolchain(tmp_path):
    script = tmp_path / SCRIPT_NAME
    script.write_text(PI05_ONNX_EXPORT_SCRIPT, encoding="utf-8")
    (tmp_path / "spec.json").write_text(
        json.dumps({"answer": str(tmp_path / "answer.json"), "recipes": []}), encoding="utf-8"
    )
    keep = ("SYSTEMROOT", "SystemRoot", "WINDIR", "TEMP", "TMP")
    env = {k: v for k, v in os.environ.items() if k in keep}
    env.update(PATH="", PYTHONPATH="")
    proc = subprocess.run(
        # -S: no site-packages, so the toolchain is absent in any environment.
        [sys.executable, "-S", str(script), str(tmp_path / "spec.json")],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env=env,
    )
    answer = json.loads((tmp_path / "answer.json").read_text(encoding="utf-8"))
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert answer["ok"] is False and answer["phase"] == "import"
    assert set(answer["versions"]) >= {"onnx", "onnxruntime", "onnxscript"}


def _namespace(source: str) -> dict[str, Any]:
    namespace: dict[str, Any] = {"__name__": "pi05_onnx_test"}
    exec(compile(source, "<pi05-onnx>", "exec"), namespace)
    return namespace


def test_the_host_loop_is_lerobots_euler_loop():
    ns = _namespace(PI05_ONNX_EXPORT_SCRIPT)
    seen: list[Any] = []
    got = ns["integrate"](np, lambda x, t: np.full_like(x, 2.0), np.zeros((1, 2, 3)), 10, seen=seen)
    assert [float(t[0]) for _, t in seen] == pytest.approx([1 - k / 10 for k in range(10)])
    assert got == pytest.approx(np.full((1, 2, 3), -2.0)) and got.dtype == np.float32


def test_the_host_loop_refuses_a_velocity_narrower_than_the_chunk():
    # (1, 1, 3) would broadcast over (1, 2, 3) and still give a chunk.
    ns = _namespace(PI05_ONNX_EXPORT_SCRIPT)
    with pytest.raises(ValueError, match=r"velocity of shape \(1, 1, 3\)"):
        ns["integrate"](np, lambda x, t: np.ones((1, 1, 3)), np.zeros((1, 2, 3)), 10)


def test_the_embedding_table_has_one_scale_per_hidden_column():
    # Column 0 is small and column 1 large: one scale for the table would round column 0 to a
    # few levels, one per column keeps it within half its own step.
    rng = np.random.default_rng(0)
    table = np.stack([rng.normal(0, 0.01, 64), rng.normal(0, 10.0, 64), np.zeros(64)], axis=1)
    table = table.astype(np.float32)
    q, scale, zero = _namespace(PI05_ONNX_EXPORT_SCRIPT)["table_columns_int8"](np, table)
    assert q.dtype == np.uint8 and q.shape == table.shape
    assert scale.dtype == np.float32 and scale.shape == (3,)
    assert zero.dtype == np.uint8 and set(zero.tolist()) == {128}
    back = (q.astype(np.float32) - zero.astype(np.float32)) * scale
    assert np.all(np.abs(back - table).max(axis=0) <= scale / 2 + 1e-7)
    assert scale[0] == pytest.approx(np.abs(table[:, 0]).max() / 127)
    assert scale[2] == 1.0 and np.all(back[:, 2] == 0)
    assert int(q.min()) >= 1 and int(q.max()) <= 255


def test_the_int8_and_int4_records_name_the_per_column_table():
    for recipe in ("int8", "int4"):
        what = vla_pi05_onnx.RECIPE_RULES[recipe]["what"]
        assert what.endswith(vla_pi05_onnx.TABLE_WHAT)
        assert "quantize_dynamic" not in what and "MatMulNBits" in what
    assert vla_pi05_onnx.RECIPE_RULES["fp16"] == vla_pi05_onnx.vgo.RECIPE_RULES["fp16"]


def test_the_export_writes_the_embed_table_with_its_own_quantizer():
    ns = _namespace(PI05_ONNX_EXPORT_SCRIPT)
    calls: list[tuple[str, ...]] = []
    ns["table_int8"] = lambda np_, src, dst: calls.append(("table", src, dst))
    ns["build"] = lambda np_, recipe, g, *rest: calls.append(("build", recipe, g)) or "fold"
    assert ns["pi05_build"](np, "int8", "embed", "s", "d", 32, 4, None) is None
    assert ns["pi05_build"](np, "int4", "embed", "s", "d", 32, None, None) is None
    assert ns["pi05_build"](np, "fp16", "embed", "s", "d", 32, None, None) == "fold"
    assert ns["pi05_build"](np, "int8", "prefix", "s", "d", 32, 4, None) == "fold"
    assert calls == [
        ("table", "s", "d"),
        ("table", "s", "d"),
        ("build", "fp16", "embed"),
        ("build", "int8", "prefix"),
    ]


# ---------------------------------------------------------------------------
# verify
# ---------------------------------------------------------------------------


def onnx_tree(tmp_path: Path) -> tuple[Path, Path, Path]:
    folder, tune, split = pi05_tree(tmp_path)
    convert = json.loads((folder / "convert.json").read_text(encoding="utf-8"))
    files = {n: e for n, e in convert["files"].items() if not n.endswith(".tflite")}
    for name in vla_pi05.GRAPH_FILES.values():
        (folder / name).unlink()
    for g in GRAPHS:
        for name in (GRAPH_FILES[g], DATA_FILES[g]):
            (folder / name).write_bytes(name.encode())
            files[name] = {"bytes": len(name), "sha256": _sha(folder / name)}
    convert.update(
        {
            "format": "onnx",
            "kind": "onnx",
            "interface": interface_block(RAW, SIGNATURES),
            "files": files,
        }
    )
    _write_json(folder / "convert.json", convert)
    return folder, tune, split


def onnx_runtime() -> dict[str, Any]:
    return {
        "name": "onnxruntime",
        "version": "1.32.0",
        "provider": "CPUExecutionProvider",
        "accelerator": "cpu",
        "threads": 4,
    }


def test_verify_serves_an_onnx_pi05_folder_with_the_pi05_script(tmp_path):
    tree = onnx_tree(tmp_path)
    assert is_vla_onnx_folder(tree[0])
    offline = FakeEnv("vla-pi05", lambda spec: (0, offline_report(runtime=onnx_runtime())))
    result = vla_verify.run_vla_verify(request(tree, offline, platform="darwin"))
    assert offline.scripts == [OFFLINE_SCRIPT]
    pi05 = offline.specs[0]["pi05"]
    assert pi05["runtime"] == "onnx" and set(pi05["paths"]) == set(GRAPHS)
    assert pi05["paths"]["step"].endswith("step.onnx")
    assert result.manifest["model"]["kind"] == "vla-onnx-pi05"
    assert outcomes_of(result)[vla_verify.FILES_CHECK] == "passed"


def outcomes_of(result) -> dict[str, str]:
    return {c["name"]: c["outcome"] for c in result.manifest["checks"]}


def test_verify_refuses_an_onnx_pi05_record_without_a_weights_file(tmp_path):
    folder, tune, split = onnx_tree(tmp_path)
    convert = json.loads((folder / "convert.json").read_text(encoding="utf-8"))
    del convert["files"][DATA_FILES["step"]]
    _write_json(folder / "convert.json", convert)
    offline = FakeEnv("vla-pi05", lambda spec: (0, offline_report()))
    result = vla_verify.run_vla_verify(request((folder, tune, split), offline))
    assert "does not list step.onnx.data" in json.dumps(result.manifest["checks"])
    assert offline.specs == []


def test_pi05_onnx_graphs_refuses_another_backend_and_moved_roles(tmp_path):
    iface = interface_block(RAW, SIGNATURES)
    got = pi05_onnx_graphs(tmp_path, iface, "cpu")
    assert isinstance(got, dict) and got["runtime"] == "onnx"
    assert got["interface"]["tokenizer_fingerprint"] == RAW["tokenizer_fingerprint"]
    older = {k: v for k, v in iface.items() if k != "tokenizer_fingerprint"}
    assert "convert the policy again" in str(pi05_onnx_graphs(tmp_path, older, "cpu"))
    assert isinstance(pi05_onnx_graphs(tmp_path, iface, "npu"), str)
    # A GPU run's provider is the host's: CUDA on Linux, WebGPU elsewhere.
    for platform, provider in (("linux", "cuda"), ("darwin", "webgpu"), ("win32", "webgpu")):
        gpu = pi05_onnx_graphs(tmp_path, iface, "gpu", platform)
        assert isinstance(gpu, dict)
        assert (gpu["accelerator"], gpu["provider"]) == ("gpu", provider)
    assert got["provider"] == "cpu" and got["accelerator"] == "cpu"
    moved = json.loads(json.dumps(iface))
    moved["graphs"]["step"]["inputs"].reverse()
    assert isinstance(pi05_onnx_graphs(tmp_path, moved, "cpu"), str)
    foreign = json.loads(json.dumps(iface))
    foreign["graphs"]["prefix"]["data"] = "../prefix.onnx.data"
    assert isinstance(pi05_onnx_graphs(tmp_path, foreign, "cpu"), str)


def test_the_onnx_config_is_exported():
    from litetune import vla_convert

    assert vla_convert.config_refusal(CONFIG, "convert onnx") is None


def test_a_tune_output_converts_to_an_onnx_folder_that_carries_its_tokenizer(
    tmp_path,
    onnx_run,
):
    tuned = tune_output(tmp_path / "tuned")
    onnx_run.interface = tuned_interface("tokenizer")
    req = Pi05OnnxExportRequest(model=str(tuned), output_dir=tmp_path / "out", recipes=("fp32",))
    result = run_pi05_onnx_export(req)
    assert result.outcome is Outcome.PASSED, result.as_dict()["checks"]
    folder = tmp_path / "out" / "fp32"
    text = (folder / CONVERT_RECORD_NAME).read_text(encoding="utf-8")
    assert str(tmp_path) not in text and "/home/lt" not in text
    record = json.loads(text)
    assert record["interface"]["tokenizer"] == "tokenizer"
    assert record["interface"]["tokenizer_fingerprint"] == TOKENIZER_FINGERPRINT
    for name in TUNED_TOKENIZER_FILES:
        assert (folder / name).is_file() and name in record["files"], name
    assert vla_pi05.TOKENIZER_IN_FOLDER.format(name="tokenizer") in record["limitations"]
    served = pi05_onnx_graphs(folder, record["interface"], "cpu")
    assert isinstance(served, dict), served


def test_an_onnx_export_naming_its_tokenizer_by_a_local_path_stops(tmp_path, onnx_run):
    tuned = tune_output(tmp_path / "tuned")
    onnx_run.interface = {**tuned_interface("tokenizer"), "tokenizer": "/home/lt/tokenizer"}
    req = Pi05OnnxExportRequest(model=str(tuned), output_dir=tmp_path / "out", recipes=("fp32",))
    result = run_pi05_onnx_export(req)
    assert result.outcome is not Outcome.PASSED
    assert not (tmp_path / "out" / "fp32").exists()


def test_an_onnx_export_whose_preprocessor_does_not_normalise_observation_state_stops(
    tmp_path, onnx_run
):
    onnx_run.interface = {
        **onnx_run.interface,
        "state_feature": {"key": "observation.robot_state", "type": "STATE", "mode": "MEAN_STD"},
    }
    result = export(tmp_path)
    assert result.outcome is not Outcome.PASSED
    assert "observation.state" in json.dumps(result.as_dict()["checks"])
    assert not (tmp_path / "out" / "fp32").exists()


# ---------------------------------------------------------------------------
# verify on a GPU execution provider
# ---------------------------------------------------------------------------


def gpu_runtime(provider: str = "WebGpuExecutionProvider") -> dict[str, Any]:
    runtime = {
        **onnx_runtime(),
        "provider": provider,
        "accelerator": "gpu",
        "placement": {g: {provider: {"MatMulNBits": 3, "Add": 1}} for g in GRAPHS},
    }
    if provider == "CUDAExecutionProvider":
        runtime["provider_options"] = {"use_tf32": "0"}
    return runtime


@pytest.mark.parametrize(
    ("platform", "provider"),
    [("darwin", "WebGpuExecutionProvider"), ("linux", "CUDAExecutionProvider")],
)
def test_verify_serves_an_onnx_pi05_folder_on_the_gpu_provider_of_its_host(
    tmp_path, platform, provider
):
    tree = onnx_tree(tmp_path)
    offline = FakeEnv("vla-pi05", lambda spec: (0, offline_report(runtime=gpu_runtime(provider))))
    result = vla_verify.run_vla_verify(request(tree, offline, backend="gpu", platform=platform))
    assert outcomes_of(result)[vla_verify.ACCELERATOR_CHECK] == "passed"
    asked = offline.specs[0]["pi05"]
    assert asked["accelerator"] == "gpu"
    assert asked["provider"] == ("webgpu" if platform == "darwin" else "cuda")
    assert provider in json.dumps(result.manifest["checks"])


@pytest.mark.parametrize(
    "broken",
    [
        {"provider": "CPUExecutionProvider"},
        {"accelerator": "cpu"},
        {"placement": None},
        {"placement": {g: {"WebGpuExecutionProvider": {"Add": 1}} for g in ("embed", "vision")}},
        {"name": "ai-edge-litert"},
    ],
)
def test_an_onnx_gpu_run_whose_record_is_not_the_provider_asked_is_not_counted(tmp_path, broken):
    tree = onnx_tree(tmp_path)
    runtime = {**gpu_runtime(), **broken}
    offline = FakeEnv("vla-pi05", lambda spec: (0, offline_report(runtime=runtime)))
    result = vla_verify.run_vla_verify(request(tree, offline, backend="gpu", platform="darwin"))
    assert outcomes_of(result)[vla_verify.ACCELERATOR_CHECK] == "could_not_check"
    assert result.manifest["offline"]["status"] == "failed"


def test_an_onnx_gpu_run_on_linux_uses_the_cuda_environment(tmp_path, monkeypatch):
    tree = onnx_tree(tmp_path)
    cuda = FakeEnv(
        "vla-pi05-cuda",
        lambda spec: (0, offline_report(runtime=gpu_runtime("CUDAExecutionProvider"))),
    )
    cpu = FakeEnv("vla-pi05", lambda spec: (0, offline_report(runtime=onnx_runtime())))
    monkeypatch.setattr(envs, "VLA_PI05_CUDA", cuda)
    monkeypatch.setattr(envs, "VLA_PI05", cpu)
    vla_verify.run_vla_verify(request(tree, cpu, backend="gpu", platform="linux", offline_env=None))
    assert len(cuda.specs) == 1 and cpu.specs == []
    vla_verify.run_vla_verify(
        request(onnx_tree(tmp_path / "b"), cpu, platform="linux", offline_env=None)
    )
    assert len(cpu.specs) == 1 and len(cuda.specs) == 1


def test_smolvla_and_groot_onnx_folders_stay_on_the_cpu(tmp_path):
    from test_vla_verify import make_tree

    tree = make_tree(tmp_path)
    offline = FakeEnv("vla", lambda spec: (0, offline_report()))
    result = vla_verify.run_vla_verify(request(tree, offline, backend="gpu"))
    assert "an ONNX folder on ONNX Runtime's CPU execution provider only" in json.dumps(
        result.manifest["checks"]
    )
    assert offline.specs == []


class _Session:
    """onnxruntime.InferenceSession as the candidate drives it: providers as given, the
    profile written at `end_profiling` from `kernels` (provider, op) pairs."""

    kernels: list[tuple[str, str]] = []
    # What onnxruntime reads back for an option it was given, as `ToProviderOptions` writes a
    # bool ("0" or "1"); CUDA's TF32 is on unless asked off (cuda_execution_provider_info.h).
    defaults: dict[str, dict[str, str]] = {"CUDAExecutionProvider": {"use_tf32": "1"}}

    # What a provider that fails to open falls back to, when the session is let fall back:
    # onnxruntime 1.32.0 opens it again on the CPU (`InferenceSession.__init__`).
    fails: bool = False

    def __init__(
        self, path: str, sess_options: Any = None, providers: Any = None, **kwargs: Any
    ) -> None:
        self.path, self.options = path, sess_options
        self.constructor_fallback = int(kwargs.get("enable_fallback", 1)) == 1
        given = providers or list(sess_options.devices)
        if _Session.fails:
            if not self.constructor_fallback:
                raise RuntimeError("EP failed to open the graph")
            given = ["CPUExecutionProvider"]
        self.providers = [p[0] if isinstance(p, tuple) else p for p in given]
        self.provider_options = {
            name: {**_Session.defaults.get(name, {}), **dict(opts)}
            for name, opts in (p if isinstance(p, tuple) else (p, {}) for p in given)
        }
        self.fallback = True
        _Session.opened.append(self)

    def get_provider_options(self) -> dict[str, dict[str, str]]:
        return self.provider_options

    opened: list[_Session] = []

    def disable_fallback(self) -> None:
        self.fallback = False

    def get_providers(self) -> list[str]:
        return [*self.providers, "CPUExecutionProvider"]

    # Each graph's inputs by file stem, as the session lists them (`_onnx_candidate` fills it
    # from convert.json's names).
    inputs: dict[str, list[str]] = {}

    def get_inputs(self) -> list[Any]:
        import types

        names = _Session.inputs.get(Path(self.path).name.split(".")[0], [])
        return [types.SimpleNamespace(name=n, type="tensor(float)") for n in names]

    def run(self, names: Any, feeds: Any) -> list[np.ndarray]:  # noqa: F811 -- onnxruntime's name
        return [np.zeros((1,), np.float32)]

    def end_profiling(self) -> str:
        path = Path(f"{self.options.profile_file_prefix}.json")
        events = [
            {"cat": "Node", "name": f"n{i}_kernel_time", "args": {"provider": p, "op_name": op}}
            for i, (p, op) in enumerate(self.kernels)
        ]
        events.append({"cat": "Session", "name": "model_run", "args": {}})
        path.write_text(json.dumps(events), encoding="utf-8")
        return str(path)


def _fake_ort(monkeypatch) -> dict[str, Any]:
    import types

    seen: dict[str, Any] = {"registered": [], "preloaded": 0}

    class SessionOptions:
        def __init__(self) -> None:
            self.devices: list[str] = []
            self.config: dict[str, str] = {}
            self.enable_profiling = False
            self.profile_file_prefix = ""

        def add_provider_for_devices(self, devices: list[Any], options: dict[str, str]) -> None:
            self.devices = [d.ep_name for d in devices]

        def add_session_config_entry(self, key: str, value: str) -> None:
            self.config[key] = value

    device = types.SimpleNamespace(ep_name="WebGpuExecutionProvider")

    def get_ep_devices() -> list[Any]:
        return [device] if seen["registered"] else []

    def preload_dlls() -> None:
        seen["preloaded"] += 1

    ort = types.ModuleType("onnxruntime")
    ort.__version__ = "1.32.0"  # type: ignore[attr-defined]
    ort.SessionOptions = SessionOptions  # type: ignore[attr-defined]
    ort.InferenceSession = _Session  # type: ignore[attr-defined]
    ort.get_ep_devices = get_ep_devices  # type: ignore[attr-defined]
    ort.register_execution_provider_library = (  # type: ignore[attr-defined]
        lambda name, path: seen["registered"].append((name, path))
    )
    ort.preload_dlls = preload_dlls  # type: ignore[attr-defined]
    plugin = types.ModuleType("onnxruntime_ep_webgpu")
    plugin.get_ep_name = lambda: "WebGpuExecutionProvider"  # type: ignore[attr-defined]
    plugin.get_library_path = lambda: "/lib/webgpu.dylib"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.setitem(sys.modules, "onnxruntime_ep_webgpu", plugin)
    _Session.opened = []
    monkeypatch.setattr(_Session, "fails", False)
    return seen


def _onnx_candidate(tmp_path: Path, platform: str, backend: str = "gpu") -> tuple[Any, Any]:
    served = pi05_onnx_graphs(tmp_path, interface_block(RAW, SIGNATURES), backend, platform)
    assert isinstance(served, dict)
    _Session.inputs = {
        Path(path).name.split(".")[0]: served["inputs"][g] for g, path in served["paths"].items()
    }
    ns = _namespace(OFFLINE_SCRIPT)
    return ns["Pi05Candidate"](served, 2), ns


def test_the_webgpu_candidate_registers_the_plugin_once_and_never_falls_back(tmp_path, monkeypatch):
    seen = _fake_ort(monkeypatch)
    _Session.kernels = [("WebGpuExecutionProvider", "MatMulNBits")]
    cand, _ = _onnx_candidate(tmp_path, "darwin")
    assert seen["registered"] == [("WebGpuExecutionProvider", "/lib/webgpu.dylib")]
    assert seen["preloaded"] == 0
    assert len(_Session.opened) == len(GRAPHS)
    assert all(s.options.devices == ["WebGpuExecutionProvider"] for s in _Session.opened)
    assert all(not s.fallback and s.options.enable_profiling for s in _Session.opened)
    for g in GRAPHS:
        cand._run(g)
    assert cand.runtime["placement"] == {
        g: {"WebGpuExecutionProvider": {"MatMulNBits": 1}} for g in GRAPHS
    }
    assert cand.runtime["provider"] == "WebGpuExecutionProvider"
    # The profile is read once, on the first run, and its file removed.
    cand._run("step")
    assert not list(Path(_Session.opened[0].options.profile_file_prefix).parent.glob("*.json"))


def test_the_cuda_candidate_loads_cuda_from_the_wheels_and_asks_for_its_provider(
    tmp_path, monkeypatch
):
    seen = _fake_ort(monkeypatch)
    _Session.kernels = [("CUDAExecutionProvider", "MatMul"), ("CUDAExecutionProvider", "Shape")]
    cand, _ = _onnx_candidate(tmp_path, "linux")
    assert seen["preloaded"] == 1 and seen["registered"] == []
    assert all(s.providers == ["CUDAExecutionProvider"] for s in _Session.opened)
    assert all(not s.fallback and not s.constructor_fallback for s in _Session.opened)
    # float32 stays float32: every session opened with CUDA's TF32 off, and the record says so.
    assert all(
        s.provider_options["CUDAExecutionProvider"]["use_tf32"] == "0" for s in _Session.opened
    )
    assert cand.runtime["provider_options"] == {"use_tf32": "0"}
    cand._run("vision")
    assert cand.runtime["placement"]["vision"] == {
        "CUDAExecutionProvider": {"MatMul": 1, "Shape": 1}
    }


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_a_gpu_session_that_would_open_again_on_the_cpu_is_refused(tmp_path, monkeypatch, platform):
    # The provider fails to open the graph: the session is never let reopen it on the CPU, and a
    # session that lists the CPU alone is refused, not run as the GPU's.
    _fake_ort(monkeypatch)
    monkeypatch.setattr(_Session, "fails", True)
    with pytest.raises(Exception) as caught:
        _onnx_candidate(tmp_path, platform)
    assert type(caught.value).__name__ == "Refused"
    assert "could not open" in str(caught.value)
    original = _Session.__init__

    def reopened_on_cpu(self: _Session, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **{**kwargs, "enable_fallback": 1})

    monkeypatch.setattr(_Session, "__init__", reopened_on_cpu)
    with pytest.raises(Exception) as caught:
        _onnx_candidate(tmp_path / "b", platform)
    assert type(caught.value).__name__ == "Refused"
    assert "lists ['CPUExecutionProvider'" in str(caught.value)


def test_the_profile_directory_is_removed_once_every_graph_is_read(tmp_path, monkeypatch):
    _fake_ort(monkeypatch)
    _Session.kernels = [("CUDAExecutionProvider", "MatMul")]
    cand, _ = _onnx_candidate(tmp_path, "linux")
    folder = Path(cand._profile_dir)
    for g in GRAPHS:
        assert folder.is_dir()
        cand._run(g)
    assert not folder.exists()


@pytest.mark.parametrize(
    ("platform", "kernels", "said"),
    [
        (
            "darwin",
            [("WebGpuExecutionProvider", "MatMul"), ("CPUExecutionProvider", "Add")],
            "kernels ran off WebGpuExecutionProvider",
        ),
        *(
            (
                "linux",
                [("CUDAExecutionProvider", "Add"), ("CPUExecutionProvider", op)],
                "kernels ran off CUDAExecutionProvider",
            )
            # The weight products, the patch embedding's Conv, the embedding table's Gather and
            # a shape computation: on CUDA nothing may run on the CPU.
            for op in ("MatMul", "MatMulNBits", "Gemm", "FusedMatMul", "Conv", "Gather", "Shape")
        ),
        ("linux", [], "no kernel run"),
    ],
)
def test_a_graph_that_ran_off_the_gpu_provider_is_refused(
    tmp_path, monkeypatch, platform, kernels, said
):
    _fake_ort(monkeypatch)
    _Session.kernels = kernels
    cand, ns = _onnx_candidate(tmp_path, platform)
    with pytest.raises(ns["Refused"]) as caught:
        cand._run("prefix")
    assert said in str(caught.value)
    assert caught.value.refusal["kind"] == "accelerator"
    assert caught.value.refusal["graph"] == "prefix"


def test_a_cuda_session_that_holds_tf32_on_is_refused(tmp_path, monkeypatch):
    _fake_ort(monkeypatch)
    _Session.kernels = [("CUDAExecutionProvider", "MatMul")]
    original = _Session.__init__

    def ignores_options(self: _Session, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **kwargs)
        self.provider_options = {"CUDAExecutionProvider": {"use_tf32": "1"}}

    monkeypatch.setattr(_Session, "__init__", ignores_options)
    with pytest.raises(Exception) as caught:
        _onnx_candidate(tmp_path, "linux")
    assert "holds {'use_tf32': '1'}" in str(caught.value)


def test_the_webgpu_candidate_records_no_provider_options(tmp_path, monkeypatch):
    _fake_ort(monkeypatch)
    _Session.kernels = [("WebGpuExecutionProvider", "MatMulNBits")]
    cand, _ = _onnx_candidate(tmp_path, "darwin")
    assert "provider_options" not in cand.runtime
    assert all(s.provider_options == {"WebGpuExecutionProvider": {}} for s in _Session.opened)


@pytest.mark.parametrize("held", [None, {"use_tf32": "1"}, {}])
def test_a_cuda_run_not_recorded_with_tf32_off_is_not_counted(tmp_path, held):
    tree = onnx_tree(tmp_path)
    runtime = {**gpu_runtime("CUDAExecutionProvider"), "provider_options": held}
    offline = FakeEnv("vla-pi05-cuda", lambda spec: (0, offline_report(runtime=runtime)))
    result = vla_verify.run_vla_verify(request(tree, offline, backend="gpu", platform="linux"))
    assert outcomes_of(result)[vla_verify.ACCELERATOR_CHECK] == "could_not_check"
    assert "use_tf32" in json.dumps(result.manifest["checks"])


def test_the_host_and_the_script_ask_cuda_for_the_same_options():
    ns = _namespace(OFFLINE_SCRIPT)
    assert ns["PI05_PROVIDER_OPTIONS"] == dict(vla_verify.ONNX_PROVIDER_OPTIONS)
    said = vla_verify.describe_runtime(gpu_runtime("CUDAExecutionProvider"))
    assert "CUDAExecutionProvider, TF32 off" in said


def test_the_cpu_candidate_is_not_profiled(tmp_path, monkeypatch):
    seen = _fake_ort(monkeypatch)
    _Session.kernels = []
    cand, _ = _onnx_candidate(tmp_path, "darwin", backend="cpu")
    assert all(s.providers == ["CPUExecutionProvider"] for s in _Session.opened)
    assert not any(s.options.enable_profiling for s in _Session.opened)
    cand._run("embed")
    assert cand.runtime["placement"] == {} and seen["registered"] == []


def test_a_spec_naming_no_known_provider_is_never_counted_as_run():
    runtime = {**gpu_runtime(), "provider": None}
    family = {"provider": "rocm", "accelerator": "gpu", "paths": {g: g for g in GRAPHS}}
    assert "names no ONNX Runtime provider" in str(vla_verify.onnx_runtime_problem(runtime, family))
    asked = {**family, "provider": "webgpu"}
    assert vla_verify.onnx_runtime_problem(gpu_runtime(), asked) is None


@pytest.mark.parametrize("placed", [True, False])
def test_the_closed_loop_holds_an_onnx_gpu_candidate_to_its_provider(tmp_path, placed):
    tree = onnx_tree(tmp_path)
    cuda = gpu_runtime("CUDAExecutionProvider")
    offline = FakeEnv("vla-pi05-cuda", lambda spec: (0, offline_report(runtime=cuda)))
    # The reference runs on the candidate's device class, CUDA, on a host whose torch sees it.
    inner = sim_handler(*_closed_loop(0), tasks=listing(cuda=True))
    side = cuda if placed else {**cuda, "placement": {}}

    def handler(spec):
        code, report = inner(spec)
        if report is not None and spec.get("side") == "candidate":
            report["runtime"] = side
            # π0.5's merge: each child's record; CUDA names no adapter.
            report["child_runtimes"] = {"child-0": side}
            report["adapter_lines"] = {"child-0": []}
        return code, report

    sim = FakeEnv("vla-pi05-sim-cuda", handler)
    result = vla_verify.run_vla_verify(request(tree, offline, sim, backend="gpu", platform="linux"))
    rollouts = [s for s in sim.specs if s["mode"] == "rollouts"]
    assert rollouts and all(s["pi05"]["provider"] == "cuda" for s in rollouts)
    # Each candidate child's graphs on the GPU are planned for (`pi05_memory`, on_gpu).
    assert all(s["groot_memory"].get("candidate_gpu", 0) > 0 for s in sim.specs)
    said = json.dumps(result.manifest["checks"])
    assert ("closed loop: the script's profile shows no kernel" in said) is not placed


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_every_gpu_session_refuses_cpu_kernels_at_load(tmp_path, monkeypatch, platform):
    _fake_ort(monkeypatch)
    _Session.kernels = [("CUDAExecutionProvider", "MatMul")]
    _onnx_candidate(tmp_path, platform)
    assert all(
        s.options.config == {"session.disable_cpu_ep_fallback": "1"} for s in _Session.opened
    )


def test_a_cpu_session_keeps_onnx_runtimes_defaults(tmp_path, monkeypatch):
    _fake_ort(monkeypatch)
    _onnx_candidate(tmp_path, "linux", backend="cpu")
    assert all(s.options.config == {} for s in _Session.opened)


@pytest.mark.parametrize(
    "inputs", [["b", "a"], ["a"], ["a", "b", "c", "d", "e", "f"]], ids=["order", "fewer", "more"]
)
def test_a_graph_whose_inputs_are_not_convert_jsons_is_refused(tmp_path, monkeypatch, inputs):
    _fake_ort(monkeypatch)
    served = pi05_onnx_graphs(tmp_path, interface_block(RAW, SIGNATURES), "gpu", "linux")
    assert isinstance(served, dict)
    _Session.inputs = {
        Path(path).name.split(".")[0]: served["inputs"][g] for g, path in served["paths"].items()
    }
    _Session.inputs["vision"] = inputs
    ns = _namespace(OFFLINE_SCRIPT)
    with pytest.raises(ns["Refused"]) as caught:
        ns["Pi05Candidate"](served, 2)
    assert caught.value.refusal == {"kind": "interface", "graph": "vision"}
    # The profiles the opened sessions would have written are gone with the refusal.
    assert not any(Path(tmp_path).glob("pi05-profile-*"))
    assert all(not Path(s.options.profile_file_prefix).parent.exists() for s in _Session.opened)


def test_a_refused_placement_and_a_failed_run_leave_no_profile_directory(tmp_path, monkeypatch):
    _fake_ort(monkeypatch)
    _Session.kernels = [("CPUExecutionProvider", "MatMul")]
    cand, ns = _onnx_candidate(tmp_path, "linux")
    folder = Path(cand._profile_dir)
    with pytest.raises(ns["Refused"]):
        cand._run("prefix")
    assert not folder.exists()
    cand2, _ = _onnx_candidate(tmp_path / "b", "linux")
    folder2 = Path(cand2._profile_dir)

    def broken(self: Any, names: Any, feeds: Any) -> Any:
        raise RuntimeError("CUDA error")

    monkeypatch.setattr(_Session, "run", broken)
    with pytest.raises(RuntimeError, match="CUDA error"):
        cand2._run("vision")
    assert not folder2.exists()


def test_a_profile_directory_that_cannot_be_removed_does_not_hide_the_refusal(
    tmp_path, monkeypatch, capsys
):
    # A directory inside the profile directory makes its removal fail (unlink of a directory);
    # the refusal still reaches the host, and the failure to remove is said on stderr.
    _fake_ort(monkeypatch)
    _Session.kernels = [("CPUExecutionProvider", "MatMul")]
    cand, ns = _onnx_candidate(tmp_path, "linux")
    folder = Path(cand._profile_dir)
    (folder / "stuck").mkdir()
    with pytest.raises(ns["Refused"]):
        cand._run("prefix")
    assert "pi05: could not remove" in capsys.readouterr().err
    # With nothing leaving, the same failure is raised, not said.
    with pytest.raises(OSError):
        ns["pi05_remove_dir"](folder, False)


def test_an_onnx_candidate_made_unopened_opens_its_graphs_in_run_all(tmp_path, monkeypatch):
    # The offline comparison makes its candidate with no graph open (`opened=False`) and lets
    # `run_all` open them, after every observation has been checked.
    _fake_ort(monkeypatch)
    _Session.kernels = [("WebGpuExecutionProvider", "MatMulNBits")]
    served = pi05_onnx_graphs(tmp_path, interface_block(RAW, SIGNATURES), "gpu", "darwin")
    assert isinstance(served, dict)
    _Session.inputs = {
        Path(path).name.split(".")[0]: served["inputs"][g] for g, path in served["paths"].items()
    }
    ns = _namespace(OFFLINE_SCRIPT)
    cand = ns["Pi05Candidate"](served, 2, opened=False)
    assert _Session.opened == [] and not cand.opened

    def observation(width: int) -> tuple[Any, ...]:
        images = [np.zeros((1, 3, 2, 2), np.float32)] * cand.cameras
        return images, list(cand.keeps), np.zeros((1, width), np.int64), None, None

    ran: list[int] = []
    cand.run = lambda *o: ran.append(o[2].shape[-1]) or np.zeros((1,), np.float32)
    with pytest.raises(ns["Refused"]):
        cand.run_all([observation(cand.width), observation(cand.width + 1)], tmp_path)
    # A refused observation opens nothing and runs nothing.
    assert _Session.opened == [] and ran == []
    out = cand.run_all([observation(cand.width)] * 3, tmp_path)
    assert len(out) == 3 and ran == [cand.width] * 3
    assert cand.opened and len(_Session.opened) == len(GRAPHS)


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
    req = Pi05OnnxExportRequest(
        model=str(model), output_dir=tmp_path / "out", recipes=recipes, **kw
    )
    return run_pi05_onnx_export(req)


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
        "recipe": vla_pi05_onnx.RECIPE_RULES["int4"]["name"],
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
        "recipe": vla_pi05_onnx.RECIPE_RULES["int8"]["name"],
    }
    assert quantizers["int4"]["package"] == "litetune"


@pytest.mark.parametrize(("made", "outcome"), [("none", "could_not_check"), ("failed", "failed")])
def test_an_untuned_pi05_whose_training_dataset_prepare_cannot_split_converts_no_onnx(
    tmp_path, onnx_run, monkeypatch, made, outcome
):
    from test_vla_graphs_gptq import _prepare, _train_config

    model = policy_dir(tmp_path / "policy")
    _train_config(model, {"repo_id": "HuggingFaceVLA/libero"})
    monkeypatch.setenv("HF_LEROBOT_HOME", str(tmp_path / "nowhere"))
    _prepare(monkeypatch, tmp_path, made)
    result = run_pi05_onnx_export(
        Pi05OnnxExportRequest(model=str(model), output_dir=tmp_path / "out", recipes=("int4",))
    )
    said = {c.name: c for c in result.checks.checks}
    assert result.outcome.value == outcome
    assert said[vl.CALIBRATION_CHECK].outcome.value == outcome
    assert "prepare could not split HuggingFaceVLA/libero" in said[vl.CALIBRATION_CHECK].detail
    assert onnx_run.calls == [] and result.not_attempted == ("int4",)
    assert not (tmp_path / "out" / "int4").exists()


def test_a_gptq_step_that_did_not_finish_publishes_no_pi05_onnx_int4(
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
