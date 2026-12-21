"""`convert onnx` of a VLA policy (`litetune.vla_convert`), driven against a stand-in for
`StageEnv.run` (`FakeRun`) that does what the export script does inside `envs.VLA`: writes
`model.onnx` and `model.onnx.data` into each recipe's staging folder and answers with the
interface, parity and dtype audit. The script itself runs for real once here, on the host
interpreter, where it stops before the policy (no lerobot) and must still answer.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from conftest import buildable_here, mark_provisioned
from test_script_names import _undefined_globals
from vla_processors import (
    PREPROCESSOR,
    PROCESSOR_FILES,
    SNAPSHOT_REVISION,
    hub_snapshot,
    shared_blob_snapshot,
    write_processors,
)

from litetune import cli, envs, vla_convert
from litetune.checks import Outcome
from litetune.onnx_convert import folder_digests
from litetune.vla_convert import (
    _EXPORT_SCRIPT,
    REPORT_NAME,
    SCRIPT_NAME,
    VLA_ONNX_SCHEMA,
    VlaConvertError,
    VlaOnnxExportRequest,
    audit_verdict,
    export_script,
    interface_block,
    parity_verdict,
    run_vla_onnx_export,
    summarise,
)
from litetune.vla_dataset import is_vla_onnx_folder

CAMERAS = ["observation.images.camera1", "observation.images.camera2"]
CONFIG: dict[str, Any] = {
    "type": "smolvla",
    "input_features": {
        "observation.state": {"type": "STATE", "shape": [6]},
        **{k: {"type": "VISUAL", "shape": [3, 256, 256]} for k in CAMERAS},
    },
    "output_features": {"action": {"type": "ACTION", "shape": [6]}},
    "device": "cuda",
    "chunk_size": 50,
    "n_action_steps": 50,
    "max_state_dim": 32,
    "max_action_dim": 32,
    "resize_imgs_with_padding": [512, 512],
    "empty_cameras": 0,
    "adapt_to_pi_aloha": False,
    "tokenizer_max_length": 48,
    "num_steps": 10,
    "vlm_model_name": "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
    "pad_language_to": "max_length",
}


def _policy_dir(folder: Path, config: dict[str, Any] | None = None) -> Path:
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps(config or CONFIG), encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"weights" * 64)
    write_processors(folder)
    # Not a processor file: named like one, referenced by neither config.
    (folder / "policy_preprocessor_stale.json").write_text("{}", encoding="utf-8")
    return folder


def _tune_output(tmp_path: Path, record: dict[str, Any] | None = None) -> Path:
    root = tmp_path / "tuned"
    _policy_dir(root / "policy")
    (root / "litetune.json").write_text(
        json.dumps(
            record
            or {"direction": "vla", "policy": "smolvla", "base_model": "lerobot/smolvla_base"}
        ),
        encoding="utf-8",
    )
    return root


def _raw_interface(config: dict[str, Any] = CONFIG, lang: int | None = None) -> dict[str, Any]:
    return {
        "camera_keys": [k for k, f in config["input_features"].items() if f["type"] == "VISUAL"],
        "image_hw": [config["resize_imgs_with_padding"][1], config["resize_imgs_with_padding"][0]],
        "lang_width": lang if lang is not None else config["tokenizer_max_length"],
        "tokenizer": config["vlm_model_name"],
        "pad_language_to": config["pad_language_to"],
        "state_dim": 6,
        "action_dim": 6,
        "max_state_dim": config["max_state_dim"],
        "max_action_dim": config["max_action_dim"],
        "chunk_size": config["chunk_size"],
        "n_action_steps": config["n_action_steps"],
        "num_steps": config["num_steps"],
    }


def _parity(interface: dict[str, Any], **over: Any) -> dict[str, Any]:
    block = {
        "ort_inputs": interface["inputs"],
        "ort_outputs": interface["outputs"],
        "probe_inputs": 4,
        "seed": 0,
        "shape": interface["outputs"][0]["shape"],
        "finite": True,
        "reference_finite": True,
        "max_abs": 5.7e-6,
        "mean_abs": 2.3e-7,
        "reference_mean_abs": 0.131,
        "action_dims": 6,
        "padded": {"max_abs": 9e-6, "mean_abs": 3e-7, "reference_mean_abs": 0.2},
        "per_input": [{"max_abs": 5.7e-6, "mean_abs": 2.3e-7, "language_tokens": 20}],
    }
    block.update(over)
    return block


def _fold(**over: Any) -> dict[str, Any]:
    """What int8's fold answers (the script's `int8`)."""
    parity = {"probe_inputs": 4, "max_abs": 0.0, "finite": True, "tolerance": 1e-4, "within": True}
    return {"transposes_folded": 189, "parity": {**parity, **over}}


def _audit(recipe: str) -> dict[str, Any]:
    if recipe == "int8":
        # What the script wrote for lerobot/smolvla_libero's int8 (2026-12-17).
        return {
            "initializers_by_dtype": {"BOOL": 14, "FLOAT": 755, "INT64": 32, "UINT8": 296},
            "quant_ops": 1269,
            "quant_ops_by_type": {"MatMulNBits": 1269},
            "unquantized_matmul_gemm": 399,
            "nodes": 12322,
            "eligible_matmuls": 1269,
            "matmul_nbits": 1269,
            "matmul_nbits_by_bits": {"8": 1269},
            "matmul_nbits_by_block": {"32": 1269},
            "matmul_nbits_by_accuracy_level": {"4": 1269},
            "float_weights_by_op": {
                "Conv": ["m.vision.patch_embedding.weight"],
                "Gather": ["m.text.embed_tokens.weight", "m.vision.position_embedding.weight"],
                "Gemm": ["m.state_proj.weight"],
            },
            "subgraphs": 0,
            "float_matmuls": [],
            "constant_gemms": ["m.state_proj.weight"],
        }
    return {
        "initializers_by_dtype": {"FLOAT": 600, "INT64": 30},
        "quant_ops": 0,
        "quant_ops_by_type": {},
        "unquantized_matmul_gemm": 237,
        "nodes": 8000,
    }


@dataclass
class FakeRun:
    """Stands in for `StageEnv.run` with the export script: writes what the script writes into
    the staging folders the spec names and answers as it answers."""

    calls: list[dict[str, Any]] = field(default_factory=list)
    returncode: int = 0
    raises: BaseException | None = None
    writes_answer: bool = True
    # The whole answer, in place of the one built from the spec.
    answer: Any = None
    lang_width: int | None = None
    # Per recipe: what replaces its entry in "recipes", or fields merged into its parity/audit.
    recipe_answer: dict[str, Any] = field(default_factory=dict)
    parity_over: dict[str, dict[str, Any]] = field(default_factory=dict)
    audit_over: dict[str, dict[str, Any]] = field(default_factory=dict)
    graph_bytes: bytes = b"onnx-graph" * 50
    on_run: Callable[[dict[str, Any]], None] | None = None

    def __call__(
        self, args, timeout: int = 3600, env=None, **kwargs
    ) -> subprocess.CompletedProcess:
        self.calls.append({"argv": list(args), "timeout": timeout, "env": env})
        assert args[0] == "python" and Path(args[1]).name == SCRIPT_NAME, args
        assert Path(args[1]).read_text(encoding="utf-8") == export_script()
        # The GPTQ arithmetic the script imports from beside it.
        assert (Path(args[1]).parent / "gptq_core.py").is_file()
        if self.raises is not None:
            raise self.raises
        spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
        self.calls[-1]["spec"] = spec
        for recipe, folder in spec["dirs"].items():
            out = Path(folder)
            out.mkdir(parents=True, exist_ok=True)
            (out / "model.onnx").write_bytes(self.graph_bytes + recipe.encode())
            (out / "model.onnx.data").write_bytes(b"\x01" * (4096 if recipe == "fp32" else 1024))
        if self.on_run is not None:
            self.on_run(spec)
        if self.writes_answer:
            answer = self.answer if self.answer is not None else self._answer(spec)
            Path(spec["answer"]).write_text(json.dumps(answer), encoding="utf-8")
        return subprocess.CompletedProcess(args, self.returncode, "", "script said no")

    def _answer(self, spec: dict[str, Any]) -> dict[str, Any]:
        raw = _raw_interface(lang=self.lang_width)
        interface = interface_block(raw)
        recipes: dict[str, Any] = {}
        for recipe in spec["recipes"]:
            if recipe in self.recipe_answer:
                recipes[recipe] = self.recipe_answer[recipe]
                continue
            recipes[recipe] = {
                "ok": True,
                "parity": _parity(interface, **self.parity_over.get(recipe, {})),
                "dtype_audit": {**_audit(recipe), **self.audit_over.get(recipe, {})},
                **({"fold": _fold()} if recipe == "int8" else {}),
                "seconds": 12.5,
            }
        return {
            "ok": True,
            "versions": {"lerobot": "0.7.0", "torch": "2.15.0", "onnxruntime": "1.32.0"},
            "interface": raw,
            "export_seconds": 243.0,
            "scrubbed": {"node_metadata_props": 10, "doc_strings": 0},
            "recipes": recipes,
        }

    @property
    def spec(self) -> dict[str, Any]:
        return self.calls[-1]["spec"]


@pytest.fixture(autouse=True)
def _home_elsewhere(monkeypatch):
    """The home folder is a needle (`local_paths`); keep it off the suite's temporary folders."""
    monkeypatch.setenv("HOME", "/litetune-test-home")
    monkeypatch.setenv("USERPROFILE", "/litetune-test-home")


@pytest.fixture
def provisions(monkeypatch, tmp_path) -> list[str]:
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))
    done: list[str] = []

    def provision(self, events=None, force: bool = False) -> Path:
        done.append(self.name)
        mark_provisioned(self)
        return self.path

    monkeypatch.setattr(envs.StageEnv, "provision", provision)
    buildable_here(monkeypatch)
    return done


@pytest.fixture
def run(monkeypatch, provisions) -> FakeRun:
    fake = FakeRun()
    monkeypatch.setattr(envs.StageEnv, "run", fake)
    return fake


def _request(model: Path | str, tmp_path: Path, **kw: Any) -> VlaOnnxExportRequest:
    return VlaOnnxExportRequest(
        model=str(model), output_dir=tmp_path / "out", recipes=kw.pop("recipes", ("fp32",)), **kw
    )


def _every(result) -> list:
    return [*result.checks.checks, *(c for e in result.exports for c in e.checks.checks)]


def _checks(result) -> dict[str, str]:
    return {c.name: c.outcome.value for c in _every(result)}


def _detail(result, name: str) -> str:
    return next(c.detail for c in _every(result) if c.name == name)


def _published(tmp_path: Path) -> list[str]:
    out = tmp_path / "out"
    return sorted(p.name for p in out.iterdir()) if out.exists() else []


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# The request
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "recipes, said",
    [
        ((), "needs --recipe"),
        (("int2",), "not one of them"),
        (("dynamic_wi8_afp32",), "for a VLA policy"),
    ],
)
def test_a_recipe_it_does_not_build_is_refused_before_anything(tmp_path, recipes, said):
    with pytest.raises(VlaConvertError, match=said):
        VlaOnnxExportRequest(model="m", output_dir=tmp_path, recipes=recipes)


@pytest.mark.parametrize("timeout", [0, -5, True])
def test_a_timeout_that_is_not_a_positive_whole_number_is_refused(tmp_path, timeout):
    with pytest.raises(VlaConvertError, match="--timeout-s"):
        VlaOnnxExportRequest(model="m", output_dir=tmp_path, recipes=("fp32",), timeout_s=timeout)


def test_a_repeated_recipe_is_built_once(tmp_path):
    request = VlaOnnxExportRequest(model="m", output_dir=tmp_path, recipes=(" int8", "int8"))
    assert request.recipes == ("int8",)
    with pytest.raises(AssertionError):
        request.dir_for("fp32")


def test_the_refusal_is_one_the_cli_reports_and_the_default_env_is_vla(tmp_path):
    assert issubclass(VlaConvertError, cli.REFUSALS)
    request = VlaOnnxExportRequest(model="m", output_dir=tmp_path, recipes=("fp32",))
    assert request.stage_env is envs.VLA
    assert request.as_dict()["environment"]["name"] == "vla"


# ---------------------------------------------------------------------------
# A run that publishes
# ---------------------------------------------------------------------------


def test_each_recipe_is_checked_and_published_with_its_report(run, provisions, tmp_path):
    model = _tune_output(tmp_path)
    result = run_vla_onnx_export(_request(model, tmp_path, recipes=("fp32", "int8"), timeout_s=77))

    assert result.outcome is Outcome.PASSED, result.as_dict()
    assert provisions == ["vla"]
    assert len(run.calls) == 1 and run.calls[0]["timeout"] == 77
    spec = run.spec
    assert spec["policy"] == str((model / "policy").absolute())
    assert spec["recipes"] == ["fp32", "int8"] and spec["opset"] == 18
    assert spec["probe_inputs"] == vla_convert.PARITY_INPUTS and spec["seed"] == 0
    assert _published(tmp_path) == ["fp32", "int8"]
    for recipe in ("fp32", "int8"):
        folder = tmp_path / "out" / recipe
        assert is_vla_onnx_folder(folder)
        for name, data in PROCESSOR_FILES.items():
            assert (folder / name).read_bytes() == data
        assert not (folder / "policy_preprocessor_stale.json").exists()
        text = (folder / REPORT_NAME).read_text(encoding="utf-8")
        report = json.loads(text)
        assert report["schema"] == VLA_ONNX_SCHEMA and report["direction"] == "vla"
        assert report["policy"] == "smolvla" and report["recipe"] == recipe
        assert report["verified"] is False and report["outcome"] == "passed"
        assert report["files"] == folder_digests(folder)[0].as_dict()
        assert {"model.onnx", "model.onnx.data", *PROCESSOR_FILES} == set(report["files"])
        assert "tokenizer/special/added_tokens.json" in report["files"]
        assert report["shipped_bytes"] == sum(f["bytes"] for f in report["files"].values())
        iface = report["interface"]
        assert iface["lang_width"] == 48 and iface["camera_keys"] == CAMERAS
        assert iface["inputs"][-4] == {"name": "lang_tokens", "dtype": "int64", "shape": [1, 48]}
        assert iface["inputs"][0] == {
            "name": "image0",
            "dtype": "float32",
            "shape": [1, 3, 512, 512],
        }
        assert iface["outputs"] == [{"name": "actions", "dtype": "float32", "shape": [1, 50, 32]}]
        assert report["source"]["litetune_json_sha256"] == _sha(model / "litetune.json")
        assert report["source"]["policy_weights_sha256"] == _sha(
            model / "policy" / "model.safetensors"
        )
        assert report["source"]["model"] == "tuned" and report["source"]["kind"] == "tune output"
        assert report["parity"]["max_abs"] == 5.7e-6 and report["parity"]["probe_inputs"] == 4
        assert report["parity"]["action_dims"] == 6
        assert report["parity"]["padded"]["max_abs"] == 9e-6
        unquantized = [t for t in report["limitations"] if "left unquantized" in t]
        assert unquantized == (
            [
                "weight initializers left unquantized, in float32, in the int8 graph (Conv: "
                "m.vision.patch_embedding.weight; Gather: m.text.embed_tokens.weight, "
                "m.vision.position_embedding.weight; Gemm: m.state_proj.weight); ONNX Runtime's "
                "MatMulNBitsQuantizer quantizes MatMul only"
            ]
            if recipe == "int8"
            else []
        )
        assert report["dtype_audit"] == _audit(recipe)
        names = [c["name"] for c in report["checks"]]
        assert report["versions"]["lerobot"] == "0.7.0"
        assert report["seconds"]["export_fp32"] == 243.0 and report["seconds"]["recipe"] == 12.5
        assert "quantize_dynamic" not in report["exporter"]
        nbits = report["exporter"]["matmul_nbits"]
        if recipe == "int8":
            assert nbits["bits"] == 8 and nbits["block_size"] == 32
            assert nbits["symmetric"] is True and nbits["accuracy_level"] == 4
            assert nbits["fold"] == _fold()
            assert "vla onnx fold int8" in names
        else:
            assert nbits is None and "vla onnx fold fp32" not in names
        assert report["exporter"]["scrubbed"] == {"node_metadata_props": 10, "doc_strings": 0}
        assert str(tmp_path) not in text
        assert f"vla onnx dtype audit {recipe}" in names
        assert f"vla onnx publish {recipe}" not in names
    assert all(e.published for e in result.exports)
    assert _checks(result)["vla onnx publish int8"] == "passed"
    assert result.as_dict()["exports"][1]["dtype_audit"]["quant_ops"] == 1269
    assert any("int8" in line and "bytes" in line for line in summarise(result))


def test_a_bare_lerobot_policy_directory_is_exported_with_no_record(run, tmp_path):
    model = _policy_dir(tmp_path / "smolvla_base")
    result = run_vla_onnx_export(_request(model, tmp_path, recipes=("int8",)))

    assert result.outcome is Outcome.PASSED, result.as_dict()
    assert run.spec["policy"] == str(model.absolute())
    # int8 is quantized from an fp32 export, which is written and then discarded.
    assert set(run.spec["dirs"]) == {"fp32", "int8"}
    assert _published(tmp_path) == ["int8"]
    report = json.loads((tmp_path / "out" / "int8" / REPORT_NAME).read_text(encoding="utf-8"))
    assert report["source"]["litetune_json_sha256"] is None
    assert report["source"]["kind"] == "LeRobot policy directory"


# ---------------------------------------------------------------------------
# Checks that fail a recipe
# ---------------------------------------------------------------------------


def test_fp32_with_quantization_operators_fails(run, tmp_path):
    run.audit_over["fp32"] = {"quant_ops": 3}
    result = run_vla_onnx_export(_request(_tune_output(tmp_path), tmp_path))
    assert _checks(result)["vla onnx dtype audit fp32"] == "failed"
    assert "requested fp32" in _detail(result, "vla onnx dtype audit fp32")
    assert _published(tmp_path) == []


@pytest.mark.parametrize(
    "over, outcome, said",
    [
        ({"finite": False}, "failed", "not finite"),
        ({"max_abs": float("nan")}, "failed", "not finite"),
        ({"shape": [1, 50, 6]}, "failed", "shape [1, 50, 6]"),
        ({"reference_finite": False}, "could_not_check", "torch reference"),
        ({"max_abs": "small"}, "could_not_check", "does not say"),
    ],
)
def test_parity_fails_only_on_a_broken_graph_and_never_on_a_threshold(
    run, tmp_path, over, outcome, said
):
    run.parity_over["fp32"] = over
    result = run_vla_onnx_export(_request(_tune_output(tmp_path), tmp_path))
    assert _checks(result)["vla onnx parity fp32"] == outcome
    assert said in _detail(result, "vla onnx parity fp32")
    assert _published(tmp_path) == []


def test_a_large_difference_is_recorded_not_judged(run, tmp_path):
    run.parity_over["int8"] = {"max_abs": 0.9, "mean_abs": 0.05}
    result = run_vla_onnx_export(_request(_tune_output(tmp_path), tmp_path, recipes=("int8",)))
    assert result.outcome is Outcome.PASSED
    report = json.loads((tmp_path / "out" / "int8" / REPORT_NAME).read_text(encoding="utf-8"))
    assert report["parity"]["max_abs"] == 0.9


def test_a_graph_whose_inputs_are_not_the_interface_fails(run, tmp_path):
    narrow = interface_block(_raw_interface(lang=16))
    run.parity_over["fp32"] = {"ort_inputs": narrow["inputs"]}
    result = run_vla_onnx_export(_request(_tune_output(tmp_path), tmp_path))
    assert _checks(result)["vla onnx parity fp32"] == "failed"
    assert "inputs are not the interface" in _detail(result, "vla onnx parity fp32")
    assert _published(tmp_path) == []


def test_an_export_narrower_than_tokenizer_max_length_fails_before_any_recipe(run, tmp_path):
    run.lang_width = 16
    result = run_vla_onnx_export(
        _request(_tune_output(tmp_path), tmp_path, recipes=("fp32", "int8"))
    )
    assert _checks(result)["vla onnx interface"] == "failed"
    assert "16 language tokens" in _detail(result, "vla onnx interface")
    assert result.exports == [] and result.not_attempted == ("fp32", "int8")
    assert _published(tmp_path) == []


def test_one_recipe_stopping_in_the_script_does_not_lose_the_other(run, tmp_path):
    run.recipe_answer["int8"] = {"ok": False, "phase": "quantize", "reason": "ValueError: no"}
    result = run_vla_onnx_export(
        _request(_tune_output(tmp_path), tmp_path, recipes=("fp32", "int8"))
    )
    assert _checks(result)["vla onnx build int8"] == "failed"
    assert "quantize" in _detail(result, "vla onnx build int8")
    assert _published(tmp_path) == ["fp32"]


def test_a_folder_naming_a_local_path_is_not_published(run, tmp_path):
    model = _tune_output(tmp_path)
    run.graph_bytes = b"stack trace from " + str(model.absolute()).encode()
    result = run_vla_onnx_export(_request(model, tmp_path))
    assert _checks(result)["vla onnx folder fp32"] == "failed"
    assert "model.onnx" in _detail(result, "vla onnx folder fp32")
    assert str(model) not in _detail(result, "vla onnx folder fp32")
    assert _published(tmp_path) == []


def test_a_destination_made_while_the_script_ran_is_not_replaced(run, tmp_path):
    def squat(spec: dict[str, Any]) -> None:
        (tmp_path / "out" / "fp32").mkdir()
        (tmp_path / "out" / "fp32" / "theirs").write_text("x", encoding="utf-8")

    run.on_run = squat
    result = run_vla_onnx_export(_request(_tune_output(tmp_path), tmp_path))
    assert _checks(result)["vla onnx publish fp32"] == "could_not_check"
    assert sorted(p.name for p in (tmp_path / "out" / "fp32").iterdir()) == ["theirs"]
    assert _published(tmp_path) == ["fp32"]


# ---------------------------------------------------------------------------
# The script stopping as a whole
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "setup, outcome, said",
    [
        (
            {"answer": {"ok": False, "phase": "export", "reason": "TorchExportError: x"}},
            "failed",
            "stopped at export",
        ),
        (
            {"answer": {"ok": False, "phase": "import", "reason": "ModuleNotFoundError"}},
            "could_not_check",
            "not at the policy",
        ),
        (
            {"answer": {"ok": False, "phase": "load", "reason": "ProxyError"}},
            "could_not_check",
            "'load'",
        ),
        ({"returncode": 1}, "could_not_check", "exited 1"),
        ({"writes_answer": False}, "could_not_check", "no readable answer"),
        ({"raises": subprocess.TimeoutExpired("python", 5)}, "could_not_check", "within 28800s"),
        ({"raises": FileNotFoundError("python")}, "could_not_check", "could not be started"),
        ({"answer": [1, 2]}, "could_not_check", "not an object"),
        ({"answer": {"ok": True, "interface": {}}}, "could_not_check", "camera keys"),
    ],
)
def test_a_script_that_stops_publishes_nothing_and_leaves_no_staging(
    run, tmp_path, setup, outcome, said
):
    for key, value in setup.items():
        setattr(run, key, value)
    result = run_vla_onnx_export(
        _request(_tune_output(tmp_path), tmp_path, recipes=("fp32", "int8"))
    )
    assert _checks(result)["vla onnx export"] == outcome
    assert said in _detail(result, "vla onnx export")
    assert result.exports == [] and result.not_attempted == ("fp32", "int8")
    # Nothing but nothing: no recipe folder and no staging folder left behind.
    assert _published(tmp_path) == []


# ---------------------------------------------------------------------------
# Refusals: nothing provisioned, nothing run
# ---------------------------------------------------------------------------


def _refused(run, provisions, tmp_path, model, said: str) -> None:
    result = run_vla_onnx_export(_request(model, tmp_path))
    assert result.outcome is Outcome.UNCHECKED
    assert _checks(result) == {"vla onnx request": "could_not_check"}
    assert said in _detail(result, "vla onnx request")
    assert run.calls == [] and provisions == []
    assert result.not_attempted == ("fp32",)


def test_a_hub_id_is_refused(run, provisions, tmp_path):
    _refused(run, provisions, tmp_path, "lerobot/smolvla_base", "a Hub id is not downloaded")


def test_a_checkpoint_that_is_not_a_vla_policy_is_refused(run, provisions, tmp_path):
    model = tmp_path / "gemma"
    model.mkdir()
    (model / "config.json").write_text('{"model_type": "gemma3_text"}', encoding="utf-8")
    _refused(run, provisions, tmp_path, model, "is not a VLA policy")


def test_another_lerobot_policy_type_is_refused(run, provisions, tmp_path):
    root = _tune_output(tmp_path)
    (root / "policy" / "config.json").write_text(
        json.dumps({**CONFIG, "type": "pi05"}), encoding="utf-8"
    )
    _refused(run, provisions, tmp_path, root, "type 'pi05'")


def test_a_tune_output_without_its_policy_folder_is_refused(run, provisions, tmp_path):
    root = tmp_path / "tuned"
    root.mkdir()
    (root / "litetune.json").write_text('{"direction": "vla"}', encoding="utf-8")
    _refused(run, provisions, tmp_path, root, "no policy/ folder")


@pytest.mark.parametrize(
    "missing", ["policy_preprocessor.json", "policy_postprocessor.json", "model.safetensors"]
)
def test_a_policy_missing_a_file_the_folder_needs_is_refused(run, provisions, tmp_path, missing):
    root = _tune_output(tmp_path)
    (root / "policy" / missing).unlink()
    _refused(run, provisions, tmp_path, root, missing)


def test_a_policy_without_its_declared_tokenizer_artifact_is_refused(run, provisions, tmp_path):
    # The 2026-12 e2e failure: make_pre_post_processors needs the declared `tokenizer/`.
    root = _tune_output(tmp_path)
    tokenizer = root / "policy" / "tokenizer"
    for path in sorted(tokenizer.rglob("*"), reverse=True):
        path.unlink() if path.is_file() else path.rmdir()
    tokenizer.rmdir()
    _refused(run, provisions, tmp_path, root, "artifact tokenizer, which is missing")


@pytest.mark.parametrize(
    "artifact",
    [
        "model.onnx",
        # Case-insensitive file systems (macOS, Windows) take these for the export's own files.
        "Model.ONNX",
        "model.onnx.DATA",
        "Convert.json/inner.json",
    ],
)
def test_a_processor_artifact_named_like_the_graph_is_refused(run, provisions, tmp_path, artifact):
    root = _tune_output(tmp_path)
    step = {"registry_name": "extra_step", "config": {}, "artifacts": {"x": artifact}}
    steps = [*PREPROCESSOR["steps"], step]
    (root / "policy" / "policy_preprocessor.json").write_text(
        json.dumps({**PREPROCESSOR, "steps": steps}), encoding="utf-8"
    )
    (root / "policy" / artifact).parent.mkdir(parents=True, exist_ok=True)
    (root / "policy" / artifact).write_bytes(b"not the graph")
    _refused(run, provisions, tmp_path, root, "a name the exported folder uses")


def test_a_processor_file_is_never_copied_over_one_already_there(run, tmp_path):
    def plant(spec: dict[str, Any]) -> None:
        (Path(spec["dirs"]["fp32"]) / "tokenizer").mkdir()
        (Path(spec["dirs"]["fp32"]) / "tokenizer" / "tokenizer.json").write_bytes(b"planted")

    run.on_run = plant
    result = run_vla_onnx_export(_request(_tune_output(tmp_path), tmp_path))
    assert _checks(result)["vla onnx folder fp32"] == "could_not_check"
    assert "FileExistsError" in _detail(result, "vla onnx folder fp32")
    assert _published(tmp_path) == []


@pytest.mark.parametrize(
    "setting, said",
    [
        ({"empty_cameras": 1}, "empty_cameras"),
        ({"adapt_to_pi_aloha": True}, "adapt_to_pi_aloha"),
        ({"rtc_config": {"enabled": True}}, "rtc_config.enabled"),
        ({"tokenizer_max_length": None}, "tokenizer_max_length"),
        ({"input_features": {"observation.state": {"type": "STATE"}}}, "no VISUAL"),
    ],
)
def test_a_policy_config_no_export_has_checked_is_refused(run, provisions, tmp_path, setting, said):
    model = _policy_dir(tmp_path / "policy", {**CONFIG, **setting})
    _refused(run, provisions, tmp_path, model, said)


def test_an_existing_destination_is_refused_before_anything(run, provisions, tmp_path):
    (tmp_path / "out" / "fp32").mkdir(parents=True)
    _refused(run, provisions, tmp_path, _tune_output(tmp_path), "already exists")


def test_an_environment_this_machine_cannot_build_is_refused(monkeypatch, tmp_path):
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))
    monkeypatch.setattr(envs.StageEnv, "refusal", lambda self: "python 3.11 is below 3.12")
    result = run_vla_onnx_export(_request(_tune_output(tmp_path), tmp_path))
    assert _detail(result, "vla onnx request") == "python 3.11 is below 3.12"


def test_a_provisioning_failure_is_a_check(monkeypatch, run, tmp_path):
    def broken(self, events=None, force: bool = False) -> Path:
        raise RuntimeError("pip failed")

    monkeypatch.setattr(envs.StageEnv, "provision", broken)
    result = run_vla_onnx_export(_request(_tune_output(tmp_path), tmp_path))
    assert _checks(result)["vla onnx environment"] == "could_not_check"
    assert "pip failed" in _detail(result, "vla onnx environment")
    assert run.calls == []


def test_an_injected_environment_is_the_one_run(run, provisions, tmp_path):
    other = envs.StageEnv(name="vla-other", requirements=("lerobot==0.7.0",))
    result = run_vla_onnx_export(_request(_tune_output(tmp_path), tmp_path, env=other))
    assert result.outcome is Outcome.PASSED
    assert provisions == ["vla-other"]
    report = json.loads((tmp_path / "out" / "fp32" / REPORT_NAME).read_text(encoding="utf-8"))
    assert report["environment"]["name"] == "vla-other"


# ---------------------------------------------------------------------------
# Verdicts and the script itself
# ---------------------------------------------------------------------------


def test_the_verdicts_name_the_failure_without_a_threshold():
    interface = interface_block(_raw_interface())
    assert parity_verdict("fp32", _parity(interface, max_abs=10.0), interface).outcome is (
        Outcome.PASSED
    )
    assert parity_verdict("fp32", None, interface).outcome is Outcome.UNCHECKED
    renamed = [{**interface["outputs"][0], "name": "output_0"}]
    assert parity_verdict("fp32", _parity(interface, ort_outputs=renamed), interface).outcome is (
        Outcome.FAILED
    )
    assert audit_verdict("int8", _audit("int8")).outcome is Outcome.PASSED
    assert audit_verdict("int8", {"quant_ops": True, "initializers_by_dtype": {}}).outcome is (
        Outcome.UNCHECKED
    )


def test_the_image_inputs_are_shaped_height_then_width():
    # The script reads resize_imgs_with_padding as (width, height), as prepare_images does; this
    # checks only that the interface shapes follow the image_hw it reports.
    raw = _raw_interface({**CONFIG, "resize_imgs_with_padding": [640, 480]})
    block = interface_block(raw)
    assert block["image_hw"] == [480, 640]
    assert block["inputs"][0]["shape"] == [1, 3, 480, 640]


def test_the_export_script_reads_no_undefined_global():
    assert _undefined_globals(export_script(), SCRIPT_NAME) == set()


def test_the_export_script_answers_when_it_stops_before_the_policy(tmp_path):
    script = tmp_path / SCRIPT_NAME
    script.write_text(export_script(), encoding="utf-8")
    answer = tmp_path / "answer.json"
    spec = tmp_path / "spec.json"
    spec.write_text(
        json.dumps(
            {
                "policy": str(tmp_path / "nowhere"),
                "recipes": ["fp32"],
                "dirs": {"fp32": str(tmp_path / "fp32")},
                "opset": 18,
                "probe_inputs": 1,
                "seed": 0,
                "answer": str(answer),
            }
        ),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, "-I", str(script), str(spec)],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    got = json.loads(answer.read_text(encoding="utf-8"))
    assert got["ok"] is False and got["phase"] in ("import", "load")
    assert set(got["versions"]) >= {"lerobot", "torch", "onnxruntime"}
    assert not (tmp_path / "fp32").exists()


@dataclass
class _Node:
    op_type: str
    attribute: list[Any] = field(default_factory=list)


@dataclass
class _Graph:
    node: list[_Node]
    initializer: list[Any] = field(default_factory=list)


@dataclass
class _Attribute:
    """A node attribute holding one subgraph (`g`), as an If or Loop node's branch does."""

    g: _Graph
    graphs: list[_Graph] = field(default_factory=list)

    def HasField(self, name: str) -> bool:  # noqa: N802 -- protobuf's spelling
        return name == "g"


def test_the_script_audit_counts_the_matmul_and_gemm_weights_left_in_float(monkeypatch):
    namespace: dict[str, Any] = {"__name__": "vla_onnx_export"}
    exec(compile(_EXPORT_SCRIPT, SCRIPT_NAME, "exec"), namespace)
    names = {1: "FLOAT", 3: "INT8"}
    inner = _Graph(node=[_Node("MatMul"), _Node("MatMulInteger")])
    graph = _Graph(
        node=[
            _Node("DynamicQuantizeLinear"),
            _Node("MatMulInteger"),
            _Node("MatMul"),
            _Node("Gemm"),
            _Node("If", [_Attribute(inner)]),
        ],
        initializer=[type("T", (), {"data_type": d})() for d in (1, 1, 3)],
    )
    model = type("M", (), {"graph": graph, "functions": [_Graph(node=[_Node("Gemm")])]})()
    fake = type(sys)("onnx")
    fake.load = lambda path, load_external_data: model
    fake.TensorProto = type(
        "TensorProto", (), {"DataType": type("DataType", (), {"Name": staticmethod(names.get)})}
    )
    monkeypatch.setitem(sys.modules, "onnx", fake)

    audit = namespace["audit"]("model.onnx")

    assert audit["initializers_by_dtype"] == {"FLOAT": 2, "INT8": 1}
    assert audit["quant_ops_by_type"] == {"DynamicQuantizeLinear": 1, "MatMulInteger": 2}
    assert audit["quant_ops"] == 3
    # Top level, the If branch and the local function: two MatMul, two Gemm.
    assert audit["unquantized_matmul_gemm"] == 4
    assert audit["nodes"] == 8


class _Tensor:
    """What the script's parity reads off a probe input: `.numpy()`, and `.sum()` of the mask."""

    def __init__(self, value: Any) -> None:
        self.value = value

    def numpy(self) -> Any:
        return self.value

    def sum(self) -> Any:
        return self.value.sum()


@dataclass
class _Port:
    name: str
    type: str
    shape: list[int]


def test_the_script_measures_parity_over_the_action_columns_and_keeps_the_padded(monkeypatch):
    np = pytest.importorskip("numpy")
    namespace: dict[str, Any] = {"__name__": "vla_onnx_export"}
    exec(compile(_EXPORT_SCRIPT, SCRIPT_NAME, "exec"), namespace)
    names = namespace["input_names"](1)
    ref = np.zeros((1, 2, 8), dtype=np.float32)
    # The graph differs from torch by 1e-3 in an action column and by 0.5 in a padded one.
    got = ref.copy()
    got[..., 0] = 1e-3
    got[..., 7] = 0.5

    class Session:
        def __init__(self, path: str, providers: list[str]) -> None:
            assert providers == ["CPUExecutionProvider"]

        def get_inputs(self) -> list[_Port]:
            return [_Port(n, "tensor(float)", [1]) for n in names]

        def get_outputs(self) -> list[_Port]:
            return [_Port("actions", "tensor(float)", [1, 2, 8])]

        def run(self, outputs: list[str], feeds: dict[str, Any]) -> list[Any]:
            assert outputs == ["actions"] and list(feeds) == names
            return [got]

    fake = type(sys)("onnxruntime")
    fake.InferenceSession = Session
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)
    probe = tuple(_Tensor(np.ones(3, dtype=bool) if n == "lang_mask" else ref) for n in names)
    block = namespace["parity"](np, "model.onnx", names, [probe], [ref], 0, 6)

    assert block["action_dims"] == 6 and block["shape"] == [1, 2, 8]
    assert block["max_abs"] == pytest.approx(1e-3)
    assert block["mean_abs"] == pytest.approx(1e-3 / 6)
    assert block["padded"]["max_abs"] == pytest.approx(0.5)
    assert block["per_input"] == [
        {"max_abs": pytest.approx(1e-3), "mean_abs": pytest.approx(1e-3 / 6), "language_tokens": 3}
    ]
    assert block["finite"] is True and block["reference_finite"] is True


# ---------------------------------------------------------------------------
# Where the policy came from: a local base, a Hub cache snapshot
# ---------------------------------------------------------------------------

SHA = "5e8d" * 10
LOCAL_BASES = [
    ("/litetune-test-home/models/smolvla-libero", "smolvla-libero", None),
    (
        "/litetune-test-home/.cache/huggingface/hub/models--lerobot--smolvla_base/snapshots/"
        + "5e8d" * 10,
        "lerobot/smolvla_base",
        "5e8d" * 10,
    ),
]


@pytest.mark.parametrize(("base", "name", "revision"), LOCAL_BASES)
def test_a_tune_output_whose_base_was_a_local_directory_is_published(
    run, tmp_path, base, name, revision
):
    # tune records the base as given; the home folder is a needle (`_home_elsewhere`).
    record = {"direction": "vla", "policy": "smolvla", "base_model": base, "base_revision": None}
    model = _tune_output(tmp_path, record)
    result = run_vla_onnx_export(_request(model, tmp_path))
    assert result.outcome is Outcome.PASSED, _checks(result)
    text = (tmp_path / "out" / "fp32" / REPORT_NAME).read_text(encoding="utf-8")
    source = json.loads(text)["source"]
    assert source["base_model"] == name and source["base_revision"] == revision
    assert "/litetune-test-home" not in text


def test_a_hub_base_keeps_its_id_and_the_revision_tune_recorded(run, tmp_path):
    record = {
        "direction": "vla",
        "policy": "smolvla",
        "base_model": "lerobot/smolvla_base",
        "base_revision": "b" * 40,
    }
    result = run_vla_onnx_export(_request(_tune_output(tmp_path, record), tmp_path))
    assert result.outcome is Outcome.PASSED, _checks(result)
    source = json.loads((tmp_path / "out" / "fp32" / REPORT_NAME).read_text("utf-8"))["source"]
    assert source["base_model"] == "lerobot/smolvla_base" and source["base_revision"] == "b" * 40


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        (None, (None, None)),
        ("lerobot/smolvla_base", ("lerobot/smolvla_base", None)),
        ("/a/b/models--IPEC-COMMUNITY--x.y/snapshots/" + SHA, ("IPEC-COMMUNITY/x.y", SHA)),
        ("/a/b/models--IPEC-COMMUNITY--x.y/snapshots/" + SHA + "/", ("IPEC-COMMUNITY/x.y", SHA)),
        ("/a/b/models--gpt2/snapshots/" + SHA, ("gpt2", SHA)),
        # A snapshot folder not named by a commit is a folder like any other.
        ("/data/models--foo/snapshots/v1", ("v1", None)),
        ("/a/b/snapshots/abc/models--x", ("models--x", None)),
        (r"C:\Users\me\models\gr00t-base", ("gr00t-base", None)),
        (
            r"C:\Users\me\.cache\huggingface\hub\models--nvidia--GR00T-N1.7-3B\snapshots"
            + "\\"
            + SHA,
            ("nvidia/GR00T-N1.7-3B", SHA),
        ),
        ("C:/Users/me/gr00t-base", ("gr00t-base", None)),
        (r"\\server\share\gr00t-base", ("gr00t-base", None)),
        # No folder name of their own: never the path, never a server's name.
        (r"\\server\share", (vla_convert.LOCAL_DIRECTORY, None)),
        ("C:\\", (vla_convert.LOCAL_DIRECTORY, None)),
        ("/", (vla_convert.LOCAL_DIRECTORY, None)),
        (".", (vla_convert.LOCAL_DIRECTORY, None)),
        ("..", (vla_convert.LOCAL_DIRECTORY, None)),
        ("/a/b/snapshots/abc", ("abc", None)),
        ("/a/models--org--name/refs/main", ("main", None)),
        ("/a/gr00t-base", ("gr00t-base", None)),
    ],
)
def test_shareable_base_names_a_local_base_without_its_path(name, expected):
    assert vla_convert.shareable_base(name) == expected


def test_a_hub_cache_snapshot_is_exported_as_tune_takes_it(run, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    files = {
        "config.json": json.dumps(CONFIG).encode(),
        "model.safetensors": b"weights" * 64,
        **PROCESSOR_FILES,
    }
    snapshot = hub_snapshot(tmp_path / "hub", files)
    result = run_vla_onnx_export(_request(snapshot, tmp_path))
    assert result.outcome is Outcome.PASSED, _checks(result)
    folder = tmp_path / "out" / "fp32"
    for name, data in PROCESSOR_FILES.items():
        assert not (folder / name).is_symlink() and (folder / name).read_bytes() == data
    source = json.loads((folder / REPORT_NAME).read_text(encoding="utf-8"))["source"]
    assert source["model"] == "lerobot/smolvla_base"
    assert source["model_revision"] == SNAPSHOT_REVISION
    assert source["kind"] == "LeRobot policy directory"
    assert source["policy_weights_sha256"] == hashlib.sha256(b"weights" * 64).hexdigest()


def test_a_refused_request_does_not_say_the_folder_is_not_a_policy(run, tmp_path):
    model = _policy_dir(tmp_path / "smolvla_base")
    (model / "policy_postprocessor.json").unlink()
    result = run_vla_onnx_export(_request(model, tmp_path))
    assert result.outcome is Outcome.UNCHECKED
    lines = summarise(result)
    assert "not a VLA policy" not in lines[1] and "(policy not read)" in lines[1]


def test_a_snapshot_whose_blobs_are_in_the_cache_wide_store_is_exported(run, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    files = {
        "config.json": json.dumps(CONFIG).encode(),
        "model.safetensors": b"weights" * 64,
        **PROCESSOR_FILES,
    }
    snapshot = shared_blob_snapshot(tmp_path / "hub", files)
    result = run_vla_onnx_export(_request(snapshot, tmp_path))
    assert result.outcome is Outcome.PASSED, _checks(result)
    for name, data in PROCESSOR_FILES.items():
        assert (tmp_path / "out" / "fp32" / name).read_bytes() == data
