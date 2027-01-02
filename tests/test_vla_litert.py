"""`convert litertlm` of a VLA policy (`litetune.vla_litert`), driven against a stand-in for
`StageEnv.run` (`FakeRun`) that does what the export script does inside
`envs.VLA_LITERT_EXPORT`: writes each recipe's `model.tflite` into the staging folder and answers
with the interface, the rewrites' effect, parity and the flatbuffer audit. The script itself runs
for real once here, on the host interpreter, where it stops before the policy and must still
answer; its parity and audit are run against stand-ins for ai-edge-litert.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from conftest import buildable_here, mark_provisioned
from test_script_names import _undefined_globals
from vla_processors import PROCESSOR_FILES, write_processors

from litetune import cli, envs, recipes, vla_litert
from litetune.checks import Outcome
from litetune.onnx_convert import folder_digests
from litetune.vla_convert import interface_block
from litetune.vla_dataset import CONVERT_RECORD_NAME, is_vla_onnx_folder
from litetune.vla_litert import (
    EXPORT_SCRIPT,
    MODEL_FILE,
    PATCHES,
    SCRIPT_NAME,
    VLA_LITERT_SCHEMA,
    VlaLitertConvertError,
    VlaLitertExportRequest,
    audit_verdict,
    litert_interface_block,
    parity_verdict,
    run_vla_litert_export,
    summarise,
)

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


# A split as `prepare` writes one: what GPTQ calibrates int4 on.
SPLIT: dict[str, Any] = {
    "kind": "lerobot-episodes",
    "schema": 1,
    "dataset": {
        "repo_id": "lerobot/libero",
        "path": None,
        "revision": "a" * 40,
        "info_sha256": "1" * 64,
        "episodes_meta_sha256": "2" * 64,
        "task_source": "data",
        "task_source_sha256": "3" * 64,
    },
    "seed": 0,
    "heldout_rule": "per task",
    "train_episodes": [0, 1, 3, 5],
    "heldout_episodes": [2],
    "tasks": {"pick": {"train": [0, 1, 3, 5], "heldout": [2]}},
    "frames": {"train": 40, "heldout": 10},
}


def split_file(tmp_path: Path, name: str = "split.json") -> Path:
    path = tmp_path / "data" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(SPLIT), encoding="utf-8")
    return path


def gptq_account() -> dict[str, Any]:
    """What the script answers for SmolVLA's int4 by GPTQ, every weight held by the file."""
    return {
        "method": "gptq",
        "episodes": 4,
        "tasks": 1,
        "frames": 40,
        "layers_gptq": 3,
        "layers_rounded": [],
        "off_grid": {
            "select": "off_grid",
            "ops": [],
            "weights": 0,
            "not_multiple": 0,
            "in_graph": [],
            "tensors": [],
            "regex": None,
        },
        "bundle_check": {
            "shipped": 3,
            "equal": 3,
            "unmatched": [],
            "duplicates": [],
            "absent": [],
            "not_int4_block32": [],
            "by_other_rules": {"9": 66},
        },
    }


def _policy_dir(folder: Path) -> Path:
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps(CONFIG), encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"weights" * 64)
    write_processors(folder)
    return folder


def _tune_output(tmp_path: Path) -> Path:
    root = tmp_path / "tuned"
    _policy_dir(root / "policy")
    (root / "litetune.json").write_text(
        json.dumps({"direction": "vla", "policy": "smolvla", "base_model": "lerobot/smolvla_base"}),
        encoding="utf-8",
    )
    return root


def _raw_interface(lang: int | None = None) -> dict[str, Any]:
    return {
        "camera_keys": list(CAMERAS),
        "image_hw": [512, 512],
        "lang_width": lang if lang is not None else CONFIG["tokenizer_max_length"],
        "tokenizer": CONFIG["vlm_model_name"],
        "pad_language_to": "max_length",
        "state_dim": 6,
        "action_dim": 6,
        "max_state_dim": 32,
        "max_action_dim": 32,
        "chunk_size": 50,
        "n_action_steps": 50,
        "num_steps": 10,
    }


def _signature(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"name": e["name"], "dtype": e["dtype"], "shape": e["shape"]} for e in entries]


def _parity(interface: dict[str, Any], **over: Any) -> dict[str, Any]:
    block = {
        "litert_inputs": _signature(interface["inputs"]),
        "litert_outputs": _signature(interface["outputs"]),
        "signature": "serving_default",
        "probe_inputs": 4,
        "seed": 0,
        "threads": 4,
        "accelerator": "cpu",
        "shape": interface["outputs"][0]["shape"],
        "finite": True,
        "reference_finite": True,
        "max_abs": 8.8e-6,
        "mean_abs": 3.2e-7,
        "reference_mean_abs": 0.131,
        "action_dims": 6,
        "padded": {"max_abs": 9e-6, "mean_abs": 3e-7, "reference_mean_abs": 0.2},
        "per_input": [{"max_abs": 8.8e-6, "mean_abs": 3.2e-7, "language_tokens": 20}],
    }
    block.update(over)
    return block


# What each precision's file holds, the shape the script's `audit` reports.
AUDITS: dict[str, dict[str, Any]] = {
    "fp32": {"FLOAT32": 900, "INT32": 40},
    "fp16": {"FLOAT32": 500, "FLOAT16": 400, "INT32": 40},
    "int8": {"FLOAT32": 500, "INT8": 400, "INT32": 40},
    # The VLA int4: int4 in blocks where 32 divides the input dimension, int4 channelwise for the
    # rest, int8 channelwise for the embeddings.
    "int4": {"FLOAT32": 133, "INT4": 297, "INT8": 2, "INT32": 73},
}
QUANTIZED: dict[str, dict[str, int]] = {"int8": {"INT8": 400}, "int4": {"INT4": 297, "INT8": 2}}
BLOCKS: dict[str, dict[str, int]] = {"int4": {"INT4": 231}}


# What `weight_audit` read off lerobot/smolvla_libero's files (Apple M5 Pro, the nine rewrites):
# fp32, fp16 and int8 converted on 2026-12-10, int4 with the single-block rule on 2026-12-12, its
# 66 unaligned weights written as `VLA_INT4` now writes them, int4 channelwise.
# [op, dtype, quantized, blockwise, unaligned, single_block, flattening, n].
WEIGHTS: dict[str, list[list[Any]]] = {
    "fp32": [
        ["EMBEDDING_LOOKUP", "FLOAT32", False, False, False, False, False, 1],
        ["FULLY_CONNECTED", "FLOAT32", False, False, False, False, False, 209],
        ["FULLY_CONNECTED", "FLOAT32", False, False, False, False, True, 20],
        ["FULLY_CONNECTED", "FLOAT32", False, False, False, True, False, 2],
        ["FULLY_CONNECTED", "FLOAT32", False, False, True, False, False, 64],
        ["FULLY_CONNECTED", "FLOAT32", False, False, True, False, True, 2],
    ],
    "fp16": [
        ["EMBEDDING_LOOKUP", "FLOAT32", False, False, False, False, False, 1],
        ["FULLY_CONNECTED", "FLOAT16", False, False, False, False, False, 209],
        ["FULLY_CONNECTED", "FLOAT16", False, False, False, False, True, 20],
        ["FULLY_CONNECTED", "FLOAT16", False, False, False, True, False, 2],
        ["FULLY_CONNECTED", "FLOAT16", False, False, True, False, False, 64],
        ["FULLY_CONNECTED", "FLOAT16", False, False, True, False, True, 2],
    ],
    "int8": [
        ["EMBEDDING_LOOKUP", "INT8", True, False, False, False, False, 1],
        ["FULLY_CONNECTED", "FLOAT16", False, False, False, False, True, 20],
        ["FULLY_CONNECTED", "FLOAT16", False, False, True, False, True, 2],
        ["FULLY_CONNECTED", "INT8", True, False, False, False, False, 209],
        ["FULLY_CONNECTED", "INT8", True, False, False, True, False, 2],
        ["FULLY_CONNECTED", "INT8", True, False, True, False, False, 64],
    ],
    "int4": [
        ["EMBEDDING_LOOKUP", "INT8", True, False, False, False, False, 1],
        ["FULLY_CONNECTED", "INT4", True, False, False, True, False, 2],
        ["FULLY_CONNECTED", "INT4", True, True, False, False, False, 209],
        ["FULLY_CONNECTED", "INT4", True, True, False, False, True, 20],
        ["FULLY_CONNECTED", "INT4", True, False, True, False, False, 64],
        ["FULLY_CONNECTED", "INT4", True, False, True, False, True, 2],
    ],
}


def _audit(recipe: str) -> dict[str, Any]:
    weights = [list(row) for row in WEIGHTS.get(recipe, [])]
    if recipe not in AUDITS:
        # A recipe given by its toolchain name: as the precision its weights are written in.
        recipe = "int4" if vla_litert.EXPECTED_WEIGHTS.get(recipe) == "INT4" else "int8"
    constants = AUDITS[recipe]
    quantized = QUANTIZED.get(recipe, {})
    return {
        "tensors_by_dtype": {k: v * 2 for k, v in constants.items()},
        "constants_by_dtype": dict(constants),
        "constant_bytes_by_dtype": {k: v * 1000 for k, v in constants.items()},
        "quantized_constants_by_dtype": dict(quantized),
        "blockwise_constants_by_dtype": dict(BLOCKS.get(recipe, {})),
        "ops": {"FULLY_CONNECTED": 400},
        "operators": 400,
        "subgraphs": 1,
        "file_bytes": 1000,
        "weights": weights,
    }


@dataclass
class FakeRun:
    """Stands in for `StageEnv.run` with the export script."""

    calls: list[dict[str, Any]] = field(default_factory=list)
    returncode: int = 0
    raises: BaseException | None = None
    writes_answer: bool = True
    answer: Any = None
    lang_width: int | None = None
    recipe_answer: dict[str, Any] = field(default_factory=dict)
    parity_over: dict[str, dict[str, Any]] = field(default_factory=dict)
    audit_over: dict[str, dict[str, Any]] = field(default_factory=dict)
    skip_file: set[str] = field(default_factory=set)
    graph_bytes: bytes = b"TFL3-graph" * 50
    on_run: Callable[[dict[str, Any]], None] | None = None

    def __call__(
        self, args, timeout: int = 3600, env=None, **kwargs
    ) -> subprocess.CompletedProcess:
        self.calls.append({"argv": list(args), "timeout": timeout})
        assert args[0] == "python" and Path(args[1]).name == SCRIPT_NAME, args
        assert Path(args[1]).read_text(encoding="utf-8") == EXPORT_SCRIPT
        if self.raises is not None:
            raise self.raises
        spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
        self.calls[-1]["spec"] = spec
        Path(spec["float"]).parent.mkdir(parents=True, exist_ok=True)
        Path(spec["float"]).write_bytes(self.graph_bytes)
        for entry in spec["recipes"]:
            if entry["name"] in self.skip_file:
                continue
            out = Path(entry["out"])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(self.graph_bytes + entry["name"].encode())
        if self.on_run is not None:
            self.on_run(spec)
        if self.writes_answer:
            answer = self.answer if self.answer is not None else self._answer(spec)
            Path(spec["answer"]).write_text(json.dumps(answer), encoding="utf-8")
        return subprocess.CompletedProcess(args, self.returncode, "", "script said no")

    def _answer(self, spec: dict[str, Any]) -> dict[str, Any]:
        raw = _raw_interface(lang=self.lang_width)
        interface = litert_interface_block(raw)
        answers: dict[str, Any] = {}
        for entry in spec["recipes"]:
            recipe = entry["name"]
            if recipe in self.recipe_answer:
                answers[recipe] = self.recipe_answer[recipe]
                continue
            answers[recipe] = {
                "ok": True,
                **({"int4_weights": gptq_account()} if entry.get("gptq") else {}),
                "parity": _parity(interface, **self.parity_over.get(recipe, {})),
                "dtype_audit": {**_audit(recipe), **self.audit_over.get(recipe, {})},
                "seconds": 60.0,
                "quantize_seconds": None if recipe == "fp32" else 30.0,
            }
        return {
            "ok": True,
            "versions": {"lerobot": "0.7.0", "torch": "2.14.1", "litert-torch": "0.11.1"},
            "interface": raw,
            "patches": {
                "counts": {"conv2d_valid_padding": 1},
                "effect": {"max_abs": 8.3e-7, "mean_abs": 1e-8},
            },
            "export_seconds": 224.0,
            "recipes": answers,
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


def _request(model: Path | str, tmp_path: Path, **kw: Any) -> VlaLitertExportRequest:
    return VlaLitertExportRequest(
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


# ---------------------------------------------------------------------------
# The request
# ---------------------------------------------------------------------------


def test_no_recipe_is_refused_with_the_precision_aliases(tmp_path):
    with pytest.raises(VlaLitertConvertError, match="needs --recipe") as caught:
        VlaLitertExportRequest(model="m", output_dir=tmp_path, recipes=())
    assert (
        "fp16 = weight_only_wf16_fc_afp32, int8 = dynamic_wi8_flat16_afp32, "
        "int4 = dynamic_wi4b32_fc4_emb8_afp32" in str(caught.value)
    )


@pytest.mark.parametrize("name", ["../up", "a/b", "", "-x"])
def test_a_recipe_that_cannot_name_a_folder_is_refused(tmp_path, name):
    with pytest.raises(VlaLitertConvertError, match="not a recipe name"):
        VlaLitertExportRequest(model="m", output_dir=tmp_path, recipes=("fp32", name))


@pytest.mark.parametrize("timeout", [0, -5, True])
def test_a_timeout_that_is_not_a_positive_whole_number_is_refused(tmp_path, timeout):
    with pytest.raises(VlaLitertConvertError, match="--timeout-s"):
        VlaLitertExportRequest(model="m", output_dir=tmp_path, recipes=("fp32",), timeout_s=timeout)


def test_a_repeated_recipe_is_built_once_and_the_default_env_is_the_litert_export_one(tmp_path):
    request = VlaLitertExportRequest(model="m", output_dir=tmp_path, recipes=(" int8", "int8"))
    assert request.recipes == ("int8",)
    assert request.stage_env is envs.VLA_LITERT_EXPORT
    assert issubclass(VlaLitertConvertError, cli.REFUSALS)


def test_the_spec_resolves_each_recipe_as_the_llm_path_does(run, tmp_path):
    names = ("fp32", "fp16", "int8", "int4", "dynamic_wi4_afp32")
    result = run_vla_litert_export(
        _request(
            _tune_output(tmp_path), tmp_path, recipes=names, calibration_data=split_file(tmp_path)
        )
    )
    assert result.outcome is Outcome.PASSED, result.as_dict()
    entries = {e["name"]: e for e in run.spec["recipes"]}
    assert [e["name"] for e in run.spec["recipes"]] == list(names)
    assert entries["fp32"]["resolved"] == recipes.NO_QUANTIZATION
    assert entries["fp32"]["quantizer"] is None
    name = "dynamic_wi4_afp32"
    assert entries[name]["resolved"] == name and entries[name]["quantizer"] == name
    assert entries[name]["generated"] is None
    # fp16: litetune's float16 rules without the embedding rule, handed over as rules.
    assert entries["fp16"]["resolved"] == vla_litert.VLA_FP16 == "weight_only_wf16_fc_afp32"
    llm_fp16 = recipes.definition_of("weight_only_wf16_afp32")
    assert entries["fp16"]["quantizer"] == [
        r for r in llm_fp16 if r["operation"] != "EMBEDDING_LOOKUP"
    ]
    assert [r["operation"] for r in entries["fp16"]["quantizer"]] == ["FULLY_CONNECTED"]
    assert entries["fp16"]["generated"] is None
    # int8: dynamic_wi8_afp32, then float16 for the weights of the flattening ops.
    assert entries["int8"]["resolved"] == vla_litert.VLA_INT8 == "dynamic_wi8_flat16_afp32"
    assert entries["int8"]["quantizer"] == "dynamic_wi8_afp32"
    (flat,) = entries["int8"]["generated"]
    assert flat["select"] == "flattening" and flat["rule"]["algorithm_key"] == "float_casting"
    assert flat["rule"]["operation"] == "FULLY_CONNECTED"
    assert flat["rule"]["op_config"]["weight_tensor_config"] == {"num_bits": 16, "dtype": "FLOAT"}
    # int4 is the LLM's int4 rules file made total: int4 channelwise where 32 does not divide,
    # then int4 channelwise where a weight's input is one block of 32. No linear weight is int8.
    assert entries["int4"]["resolved"] == vla_litert.VLA_INT4 == "dynamic_wi4b32_fc4_emb8_afp32"
    assert entries["int4"]["quantizer"].endswith("dynamic_wi4b32_emb8_afp32.json")
    extra, single = entries["int4"]["generated"]
    assert single["select"] == "single_block" and single["block"] == 32
    assert single["rule"]["algorithm_key"] == "min_max_uniform_quantize"
    assert single["rule"]["op_config"]["weight_tensor_config"] == {
        "num_bits": 4,
        "symmetric": True,
        "granularity": "CHANNELWISE",
        "dtype": "INT",
    }
    assert single["rule"]["op_config"]["compute_precision"] == "INTEGER"
    assert extra["select"] == "unaligned" and extra["block"] == 32
    assert extra["rule"]["operation"] == "FULLY_CONNECTED"
    assert extra["rule"]["op_config"]["weight_tensor_config"] == {
        "num_bits": 4,
        "symmetric": True,
        "granularity": "CHANNELWISE",
        "dtype": "INT",
    }
    assert extra["rule"]["op_config"]["compute_precision"] == "INTEGER"
    assert "protected" not in entries["int4"] and "protected_layers" not in run.spec
    assert run.spec["probe_inputs"] == vla_litert.PARITY_INPUTS and run.spec["seed"] == 0


def test_the_llm_int4_stays_reachable_by_its_own_name(run, tmp_path):
    name = "dynamic_wi4b32_emb8_afp32"
    result = run_vla_litert_export(_request(_tune_output(tmp_path), tmp_path, recipes=(name,)))
    (entry,) = run.spec["recipes"]
    assert entry["resolved"] == name and entry["generated"] is None
    # Rounded to nearest: its pass says so (`named_int4_caveat`).
    built = {c.name: c for c in result.exports[0].checks.checks}[
        vla_litert.BUILD_CHECK.format(recipe=name)
    ]
    assert built.caveat == vla_litert.named_int4_caveat(name)


@pytest.mark.parametrize("name", ["weight_only_wf16_afp32", "dynamic_wi8_afp32"])
def test_the_llm_fp16_and_int8_stay_reachable_by_their_own_names(run, tmp_path, name):
    run_vla_litert_export(_request(_tune_output(tmp_path), tmp_path, recipes=(name,)))
    (entry,) = run.spec["recipes"]
    assert entry["resolved"] == name and entry["generated"] is None
    assert entry["quantizer"] == recipes.toolchain_argument(name)


def test_the_int4_folder_records_the_rules_it_was_quantized_with(run, tmp_path):
    unaligned = {
        "select": "unaligned",
        "block": 32,
        "ops": ["a;b", "c"],
        "weights": 2,
        "weight_shapes": {"720x720": 2},
        "regex": "^(?:a\\;b|c);$",
    }
    single = {
        "select": "single_block",
        "block": 32,
        "ops": ["d"],
        "weights": 1,
        "weight_shapes": {"960x32": 1},
        "regex": "^(?:d);$",
    }
    run.recipe_answer["int4"] = {
        "ok": True,
        "parity": _parity(litert_interface_block(_raw_interface()), max_abs=2.3, mean_abs=0.25),
        "dtype_audit": _audit("int4"),
        "seconds": 60.0,
        "quantize_seconds": 42.0,
        "generated": [unaligned, single],
        "int4_weights": gptq_account(),
    }
    result = run_vla_litert_export(
        _request(
            _tune_output(tmp_path),
            tmp_path,
            recipes=("int4",),
            calibration_data=split_file(tmp_path),
        )
    )
    assert result.outcome is Outcome.PASSED, result.as_dict()
    built = _detail(result, "vla litert build int4")
    assert "2 fully connected weight(s) whose input dimension 32 does not divide" in built
    assert "1 fully connected weight(s) whose input dimension is one block of 32" in built
    assert built.endswith("(1 ops) as int4 channelwise")
    assert "231 of them blockwise" in _detail(result, "vla litert dtype audit int4")
    report = json.loads((tmp_path / "out" / "int4" / CONVERT_RECORD_NAME).read_text("utf-8"))
    assert report["recipe_name"] == vla_litert.VLA_INT4 and report["recipe_source"] == "litetune"
    assert report["generated_rule"] == [unaligned, single]
    rules = report["recipe_rules"]
    # GPTQ's weights are quantized with the rules that read them back.
    assert rules[:-2] == vla_litert.definition_of("int4", readback=True)[:-2]
    assert rules[-2] == {**vla_litert.UNALIGNED_INT4_RULE, "regex": unaligned["regex"]}
    assert rules[-1] == {**vla_litert.SINGLE_BLOCK_INT4_RULE, "regex": single["regex"]}


def test_the_int8_folder_says_which_weights_went_float16(run, tmp_path):
    flat = {
        "select": "flattening",
        "block": 32,
        "ops": ["a", "b", "c"],
        "weights": 2,
        "weight_shapes": {"768x3072": 2},
        "regex": "^(?:a|b|c);$",
    }
    run.recipe_answer["int8"] = {
        "ok": True,
        "parity": _parity(litert_interface_block(_raw_interface())),
        "dtype_audit": _audit("int8"),
        "seconds": 60.0,
        "quantize_seconds": 20.0,
        "generated": [flat],
    }
    result = run_vla_litert_export(_request(_tune_output(tmp_path), tmp_path, recipes=("int8",)))
    detail = _detail(result, "vla litert build int8")
    assert "dynamic_wi8_flat16_afp32 (litetune recipe)" in detail
    assert "2 fully connected weight(s) with an op taking a 3-D input to a 2-D output" in detail
    assert detail.endswith("(3 ops) as float16")
    report = json.loads((tmp_path / "out" / "int8" / CONVERT_RECORD_NAME).read_text("utf-8"))
    assert report["generated_rule"] == [flat]
    assert report["recipe_rules"][-1]["regex"] == "^(?:a|b|c);$"


def test_int4_with_nothing_generated_records_only_the_llm_rules():
    none = {"ops": [], "regex": None}
    rules = vla_litert.recipe_rules("int4", [none, none])
    assert rules == recipes.definition_of("dynamic_wi4b32_emb8_afp32")
    # Only the single-block rule applied: the unaligned one is left out, not left as a placeholder.
    rules = vla_litert.recipe_rules("int4", [none, {"ops": ["d"], "regex": "^(?:d);$"}])
    assert rules[-1] == {**vla_litert.SINGLE_BLOCK_INT4_RULE, "regex": "^(?:d);$"}
    assert (
        vla_litert.UNALIGNED_INT4_RULE not in rules
        and len(rules) == len(recipes.definition_of("dynamic_wi4b32_emb8_afp32") or []) + 1
    )
    # A report that does not say: the placeholders stay.
    assert vla_litert.recipe_rules("int4", None)[-2:] == [
        dict(vla_litert.UNALIGNED_INT4_RULE),
        dict(vla_litert.SINGLE_BLOCK_INT4_RULE),
    ]
    assert vla_litert.recipe_rules("dynamic_wi8_afp32", None) is None
    assert vla_litert.recipe_rules("int8", [none]) == [{"toolchain_recipe": "dynamic_wi8_afp32"}]
    flat = vla_litert.recipe_rules("int8", [{"ops": ["a"], "regex": "^(?:a);$"}])
    assert flat == [
        {"toolchain_recipe": "dynamic_wi8_afp32"},
        {**vla_litert.FLATTENING_FP16_RULE, "regex": "^(?:a);$"},
    ]
    assert vla_litert.source_of("fp16") == vla_litert.source_of("int8") == "litetune"


# ---------------------------------------------------------------------------
# A run that publishes
# ---------------------------------------------------------------------------


def test_each_recipe_is_checked_and_published_with_its_report(run, provisions, tmp_path):
    model = _tune_output(tmp_path)
    result = run_vla_litert_export(
        _request(model, tmp_path, recipes=("fp32", "int8"), timeout_s=77)
    )

    assert result.outcome is Outcome.PASSED, result.as_dict()
    assert provisions == ["vla-litert-export"]
    assert len(run.calls) == 1 and run.calls[0]["timeout"] == 77
    assert run.spec["policy"] == str((model / "policy").absolute())
    assert _published(tmp_path) == ["fp32", "int8"]
    for recipe in ("fp32", "int8"):
        folder = tmp_path / "out" / recipe
        assert (folder / MODEL_FILE).read_bytes() == run.graph_bytes + recipe.encode()
        # A LiteRT folder is not taken for an ONNX one.
        assert not is_vla_onnx_folder(folder)
        for name, data in PROCESSOR_FILES.items():
            assert (folder / name).read_bytes() == data
        report = json.loads((folder / CONVERT_RECORD_NAME).read_text(encoding="utf-8"))
        assert report["schema"] == VLA_LITERT_SCHEMA
        assert (report["direction"], report["format"]) == ("vla", "litert")
        assert report["recipe"] == recipe and report["recipe_name"] == vla_litert.resolve(recipe)
        assert report["verified"] is False and report["outcome"] == "passed"
        assert report["files"] == folder_digests(folder)[0].as_dict()
        assert report["parity"]["max_abs"] == 8.8e-6
        assert report["dtype_audit"] == _audit(recipe)
        assert [p["name"] for p in report["patches"]["applied"]] == [p["name"] for p in PATCHES]
        assert report["patches"]["effect"]["max_abs"] == 8.3e-7
        assert report["exporter"]["litert_torch_convert"]["enable_x64"] is False
        assert report["environment"]["name"] == "vla-litert-export"
        assert report["request"]["model"] == "tuned"
    fp32 = json.loads((tmp_path / "out" / "fp32" / CONVERT_RECORD_NAME).read_text("utf-8"))
    int8 = json.loads((tmp_path / "out" / "int8" / CONVERT_RECORD_NAME).read_text("utf-8"))
    assert fp32["exporter"]["quantizer"] is None
    assert int8["exporter"]["quantizer"] == {
        "package": "litert-quantizer",
        "recipe": "dynamic_wi8_flat16_afp32",
    }
    # Nothing but the recipe folders is left: no staging folder, no float file.
    assert not any(p.name.startswith(".") for p in (tmp_path / "out").iterdir())
    assert any("max |Δ| 8.8e-06" in line for line in summarise(result))


def test_the_interface_names_litert_torchs_inputs_with_their_roles():
    block = litert_interface_block(_raw_interface())
    assert [(i["name"], i["role"], i["dtype"]) for i in block["inputs"]] == [
        ("args_0", "image0", "float32"),
        ("args_1", "image1", "float32"),
        ("args_2", "image_mask", "bool"),
        ("args_3", "lang_tokens", "int32"),
        ("args_4", "lang_mask", "bool"),
        ("args_5", "state", "float32"),
        ("args_6", "noise", "float32"),
    ]
    (out,) = block["outputs"]
    assert (out["name"], out["role"], out["shape"]) == ("output_0", "actions", [1, 50, 32])
    assert block["signature"] == "serving_default" and "opset" not in block
    assert block["inputs"][0]["shape"] == interface_block(_raw_interface())["inputs"][0]["shape"]


# ---------------------------------------------------------------------------
# The audit: a file whose weights contradict its recipe fails
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "recipe, audit, said",
    [
        ("int8", {"quantized_constants_by_dtype": {}}, "wrote float"),
        ("int8", {"constants_by_dtype": {"FLOAT32": 900}}, "wrote float"),
        ("int4", {"quantized_constants_by_dtype": {"INT8": 10}}, "no INT4"),
        # requested int4, wrote float: nothing quantized at all
        (
            "int4",
            {
                "constants_by_dtype": {"FLOAT32": 900},
                "quantized_constants_by_dtype": {},
                "blockwise_constants_by_dtype": {},
            },
            "wrote float",
        ),
        # int4 written channelwise only: not the blocks the recipe asks for
        ("int4", {"blockwise_constants_by_dtype": {}}, "no blockwise INT4"),
        ("int4", {"blockwise_constants_by_dtype": {"INT8": 3}}, "no blockwise INT4"),
        ("fp16", {"constants_by_dtype": {"FLOAT32": 900}}, "no FLOAT16"),
        ("fp32", {"quantized_constants_by_dtype": {"INT8": 3}}, "no quantization"),
        ("fp32", {"constants_by_dtype": {"FLOAT32": 9, "FLOAT16": 1}}, "no quantization"),
        ("weight_only_wi2_afp32", {"constants_by_dtype": {"FLOAT32": 9}}, "wrote float"),
    ],
)
def test_a_file_whose_weights_contradict_its_recipe_fails_and_is_not_published(
    run, tmp_path, recipe, audit, said
):
    run.audit_over[recipe] = audit
    if recipe not in AUDITS:
        run.audit_over[recipe] = {**audit, "quantized_constants_by_dtype": {}}
    result = run_vla_litert_export(
        _request(
            _tune_output(tmp_path),
            tmp_path,
            recipes=(recipe,),
            calibration_data=split_file(tmp_path),
        )
        if recipe == "int4"
        else _request(_tune_output(tmp_path), tmp_path, recipes=(recipe,))
    )
    name = f"vla litert dtype audit {recipe}"
    assert _checks(result)[name] == "failed"
    assert said in _detail(result, name)
    assert _published(tmp_path) == []


@pytest.mark.parametrize("recipe", ["fp32", "fp16", "int8", "int4"])
def test_each_precisions_honest_file_passes_the_audit(recipe):
    assert audit_verdict(recipe, _audit(recipe)).outcome is Outcome.PASSED


@pytest.mark.parametrize(
    "recipe, row, value, said",
    [
        # One aligned weight left float32 among int4 blocks: one quantized constant of the right
        # type is no longer enough.
        (
            "int4",
            2,
            ["FULLY_CONNECTED", "FLOAT32", False, False, False, False, False, 1],
            "FLOAT32",
        ),
        ("int4", 4, ["FULLY_CONNECTED", "INT4", True, True, True, False, False, 64], "(unaligned)"),
        # A one-block weight left blockwise: what the Metal delegate refuses with sharing.
        (
            "int4",
            1,
            ["FULLY_CONNECTED", "INT4", True, True, False, True, False, 2],
            "(single block)",
        ),
        (
            "int8",
            1,
            ["FULLY_CONNECTED", "INT8", True, False, False, False, True, 20],
            "(flattening)",
        ),
        (
            "int8",
            0,
            ["EMBEDDING_LOOKUP", "FLOAT32", False, False, False, False, False, 1],
            "EMBEDD",
        ),
        (
            "fp16",
            0,
            ["EMBEDDING_LOOKUP", "FLOAT16", False, False, False, False, False, 1],
            "EMBEDD",
        ),
        ("fp16", 4, ["FULLY_CONNECTED", "FLOAT32", False, False, True, False, False, 64], "64 "),
        (
            "fp32",
            2,
            ["FULLY_CONNECTED", "INT8", True, False, False, False, True, 20],
            "not FLOAT32",
        ),
    ],
)
def test_each_weight_the_rules_select_is_audited(recipe, row, value, said):
    audit = _audit(recipe)
    audit["weights"][row] = value
    check = audit_verdict(recipe, audit)
    assert check.outcome is Outcome.FAILED, check.detail
    assert said in check.detail


@pytest.mark.parametrize("op", ["CONV_2D", "DEPTHWISE_CONV_2D", "CONV_3D", "TRANSPOSE_CONV"])
def test_a_robot_int4_with_a_quantized_convolution_kernel_fails_the_audit(op):
    # Every linear weight int4 as the recipe writes it, and one convolution kernel int8: the
    # robot int4 layout keeps convolutions float.
    audit = _audit("int4")
    audit["weights"] = [*audit["weights"], [op, "INT8", True, False, False, False, False, 1]]
    check = audit_verdict("int4", audit)
    assert check.outcome is Outcome.FAILED, check.detail
    assert f"1 {op} weight(s) are INT8 quantized, not FLOAT32" in check.detail
    # Its kernel float32: the file passes.
    audit["weights"][-1] = [op, "FLOAT32", False, False, False, False, False, 1]
    assert audit_verdict("int4", audit).outcome is Outcome.PASSED
    # The other precisions' convolution kernels are not held by this table: their audit is what
    # it was.
    for recipe in ("fp16", "int8"):
        other = _audit(recipe)
        other["weights"] = [*other["weights"], [op, "INT8", True, False, False, False, False, 1]]
        assert audit_verdict(recipe, other).outcome is Outcome.PASSED
    fp32 = _audit("fp32")
    fp32["weights"] = [*fp32["weights"], [op, "INT8", True, False, False, False, False, 1]]
    assert audit_verdict("fp32", fp32).outcome is Outcome.FAILED


@pytest.mark.parametrize("op", ["CONV_2D", "DEPTHWISE_CONV_2D", "CONV_3D", "TRANSPOSE_CONV"])
def test_a_robot_int4_whose_convolution_kernel_is_computed_from_constants_fails_the_audit(op):
    # A kernel `weight_audit` cannot read back to one constant (computed by an op that does more
    # than move one): its dtype is not known, so the int4 layout's float kernel is not shown.
    row = [op, "UNRESOLVED_CONSTANT", False, False, False, False, False, 1]
    audit = _audit("int4")
    audit["weights"] = [*audit["weights"], row]
    check = audit_verdict("int4", audit)
    assert check.outcome is Outcome.FAILED, check.detail
    assert f"1 {op} weight(s) are UNRESOLVED_CONSTANT, not FLOAT32" in check.detail
    # The other precisions do not hold their kernels to a dtype here.
    for recipe in ("fp32", "fp16", "int8"):
        other = _audit(recipe)
        other["weights"] = [*other["weights"], row]
        assert audit_verdict(recipe, other).outcome is Outcome.PASSED


def test_the_tuned_files_check_in_the_script_wants_what_the_hosts_audit_wants():
    # The script refuses a tuned int4 by `other_weights` before the host's audit would
    # (`expected_weight`): over every op `weight_audit` reads, every dtype and flag, the two agree.
    import itertools
    import re

    ns = _script()
    body = EXPORT_SCRIPT[EXPORT_SCRIPT.index("def weight_audit(path, block, marked=None):") :]
    ops = re.findall(r'schema\.BuiltinOperator\.\w+: \("(\w+)", \d\)', body)
    assert {"FULLY_CONNECTED", "BATCH_MATMUL", "CONV_2D", "TRANSPOSE_CONV"} <= set(ops)
    dtypes = ("INT4", "INT8", "FLOAT32", "FLOAT16", "UNRESOLVED_CONSTANT")
    flags = list(itertools.product((False, True), repeat=5))
    for op, dtype, (quantized, blockwise, unaligned, single, flattening) in itertools.product(
        ops, dtypes, flags
    ):
        row = [op, dtype, quantized, blockwise, unaligned, single, flattening, 1]
        host = vla_litert.weight_problems(vla_litert.VLA_INT4, [row])
        assert (host == []) is (ns["other_weights"]([row]) == []), row


def test_a_vla_recipe_without_its_weights_is_could_not_check():
    for recipe in ("fp32", "fp16", "int8", "int4"):
        assert audit_verdict(recipe, {**_audit(recipe), "weights": None}).outcome is (
            Outcome.UNCHECKED
        )
    # A toolchain recipe by name keeps the file-wide check.
    assert audit_verdict("dynamic_wi8_afp32", {**_audit("int8"), "weights": None}).outcome is (
        Outcome.PASSED
    )


def test_the_export_script_audits_every_weight():
    body = EXPORT_SCRIPT[EXPORT_SCRIPT.index("def weight_audit(path, block, marked=None):") :]
    body = body[: body.index("\ndef quantizer_recipe")]
    # Through a DEQUANTIZE to its constant, as a float16 or weight-only file holds it, and
    # through a TRANSPOSE or RESHAPE of one.
    for op in ("DEQUANTIZE", "TRANSPOSE", "RESHAPE"):
        assert f"schema.BuiltinOperator.{op}" in body
    assert 'weight_audit(out, entry["weight_block"])' in EXPORT_SCRIPT


def test_an_unreadable_audit_is_could_not_check():
    assert audit_verdict("int8", None).outcome is Outcome.UNCHECKED
    broken = {**_audit("int8"), "constants_by_dtype": {"INT8": -1}}
    assert audit_verdict("int8", broken).outcome is Outcome.UNCHECKED
    assert audit_verdict("int8", {**_audit("int8"), "constant_bytes_by_dtype": None}).outcome is (
        Outcome.UNCHECKED
    )
    no_blocks = {**_audit("int4"), "blockwise_constants_by_dtype": None}
    assert audit_verdict("int4", no_blocks).outcome is Outcome.UNCHECKED
    # A channelwise int4 recipe needs no blocks.
    assert audit_verdict("dynamic_wi4_afp32", no_blocks).outcome is Outcome.PASSED


# ---------------------------------------------------------------------------
# Parity: recorded, never judged by a threshold; a broken graph fails
# ---------------------------------------------------------------------------


def test_a_large_difference_is_recorded_not_judged(run, tmp_path):
    run.parity_over["int4"] = {"max_abs": 3.5, "mean_abs": 0.4}
    result = run_vla_litert_export(
        _request(
            _tune_output(tmp_path),
            tmp_path,
            recipes=("int4",),
            calibration_data=split_file(tmp_path),
        )
    )
    assert _checks(result)["vla litert parity int4"] == "passed"
    assert "max |Δ| 3.5" in _detail(result, "vla litert parity int4")
    assert _published(tmp_path) == ["int4"]


@pytest.mark.parametrize(
    "over, outcome, said",
    [
        ({"finite": False}, "failed", "not finite"),
        ({"max_abs": float("nan")}, "failed", "not finite"),
        ({"reference_finite": False}, "could_not_check", "torch reference"),
        ({"shape": [1, 50, 6]}, "failed", "of shape"),
        ({"max_abs": None}, "could_not_check", "does not say"),
        ({"litert_inputs": None}, "could_not_check", "what the graph takes"),
    ],
)
def test_parity_fails_only_on_a_broken_graph(run, tmp_path, over, outcome, said):
    run.parity_over["fp32"] = over
    result = run_vla_litert_export(_request(_tune_output(tmp_path), tmp_path))
    assert _checks(result)["vla litert parity fp32"] == outcome
    assert said in _detail(result, "vla litert parity fp32")
    assert _published(tmp_path) == []


def test_the_parity_verdict_records_the_runtime_and_threads_with_no_threshold():
    interface = litert_interface_block(_raw_interface())
    check = parity_verdict("int8", _parity(interface, max_abs=0.9, threads=1), interface)
    assert check.outcome is Outcome.PASSED
    assert "CompiledModel CPU (1 thread(s))" in check.detail and "no threshold" in check.detail
    assert parity_verdict("int8", None, interface).outcome is Outcome.UNCHECKED


@pytest.mark.parametrize("side", ["litert_inputs", "litert_outputs"])
def test_a_graph_whose_signature_is_not_the_interface_fails(run, tmp_path, side):
    interface = litert_interface_block(_raw_interface())
    entries = _signature(interface["inputs" if side == "litert_inputs" else "outputs"])
    entries[-1] = {**entries[-1], "dtype": "int64"}
    run.parity_over["fp32"] = {side: entries}
    result = run_vla_litert_export(_request(_tune_output(tmp_path), tmp_path))
    assert _checks(result)["vla litert parity fp32"] == "failed"
    assert _published(tmp_path) == []


def test_an_export_narrower_than_tokenizer_max_length_fails_before_any_recipe(run, tmp_path):
    run.lang_width = 32
    result = run_vla_litert_export(_request(_tune_output(tmp_path), tmp_path))
    assert _checks(result)["vla litert interface"] == "failed"
    assert result.exports == [] and _published(tmp_path) == []


# ---------------------------------------------------------------------------
# One recipe stopping does not lose the others
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "answer, outcome",
    [
        ({"ok": False, "phase": "quantize", "reason": "ValueError: no"}, "failed"),
        ({"ok": False, "phase": "recipe", "reason": "no recipe named x"}, "could_not_check"),
        (None, "could_not_check"),
    ],
)
def test_one_recipe_stopping_in_the_script_does_not_lose_the_other(run, tmp_path, answer, outcome):
    if answer is None:
        run.answer = run._answer({"recipes": [{"name": "fp32"}]})
    else:
        run.recipe_answer["int8"] = answer
    result = run_vla_litert_export(
        _request(_tune_output(tmp_path), tmp_path, recipes=("fp32", "int8"))
    )
    assert _checks(result)["vla litert build int8"] == outcome
    assert _published(tmp_path) == ["fp32"]


def test_a_recipe_the_quantizer_cannot_build_leads_with_the_quantizers_error(run, tmp_path):
    # What int4 (dynamic_wi4b32_emb8_afp32) said on lerobot/smolvla_base, 2026-12-10: SmolVLA's
    # action expert is 720 wide, and blocks of 32 do not divide it.
    error = (
        "ValueError: Failed to get quantization parameters for tensor: arith.constant268. Error: "
        "Quantized dimension 720 in tensor shape (720, 720) is not divisible by block size 32."
    )
    trace = "\n".join(f'  File "common_utils.py", line {n}, in f' for n in range(200))
    run.recipe_answer["int4"] = {"ok": False, "phase": "quantize", "reason": f"{error}\n{trace}"}
    result = run_vla_litert_export(
        _request(
            _tune_output(tmp_path),
            tmp_path,
            recipes=("int8", "int4"),
            calibration_data=split_file(tmp_path),
        )
    )
    detail = _detail(result, "vla litert build int4")
    assert detail.startswith(f"int4 stopped at quantize: {error}\n…")
    assert detail.endswith("line 199, in f") and len(detail) < len(error) + 1000
    assert _checks(result)["vla litert build int4"] == "failed"
    assert _published(tmp_path) == ["int8"]


def test_a_recipe_reported_built_with_no_file_fails(run, tmp_path):
    run.skip_file = {"int8"}
    result = run_vla_litert_export(
        _request(_tune_output(tmp_path), tmp_path, recipes=("fp32", "int8"))
    )
    assert _checks(result)["vla litert build int8"] == "failed"
    assert _published(tmp_path) == ["fp32"]


def test_a_folder_naming_a_local_path_is_not_published(run, tmp_path):
    model = _tune_output(tmp_path)
    run.graph_bytes = b"debug info from " + str(model.absolute()).encode()
    result = run_vla_litert_export(_request(model, tmp_path))
    assert _checks(result)["vla litert folder fp32"] == "failed"
    assert str(model) not in _detail(result, "vla litert folder fp32")
    assert _published(tmp_path) == []


def test_a_destination_made_while_the_script_ran_is_not_replaced(run, tmp_path):
    def squat(spec: dict[str, Any]) -> None:
        (tmp_path / "out" / "fp32").mkdir()
        (tmp_path / "out" / "fp32" / "theirs").write_text("x", encoding="utf-8")

    run.on_run = squat
    result = run_vla_litert_export(_request(_tune_output(tmp_path), tmp_path))
    assert _checks(result)["vla litert publish fp32"] == "could_not_check"
    assert sorted(p.name for p in (tmp_path / "out" / "fp32").iterdir()) == ["theirs"]


# ---------------------------------------------------------------------------
# The script stopping as a whole
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "setup, outcome, said",
    [
        (
            {"answer": {"ok": False, "phase": "export", "reason": "Lowering not found"}},
            "failed",
            "stopped at export",
        ),
        (
            {"answer": {"ok": False, "phase": "patch", "reason": "AttributeError"}},
            "failed",
            "stopped at patch",
        ),
        (
            {"answer": {"ok": False, "phase": "import", "reason": "ModuleNotFoundError"}},
            "could_not_check",
            "not at the policy",
        ),
        ({"returncode": 1}, "could_not_check", "exited 1"),
        ({"returncode": -9}, "could_not_check", "the export script"),
        ({"writes_answer": False}, "could_not_check", "no readable answer"),
        ({"raises": subprocess.TimeoutExpired("python", 5)}, "could_not_check", "within"),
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
    result = run_vla_litert_export(
        _request(_tune_output(tmp_path), tmp_path, recipes=("fp32", "int8"))
    )
    assert _checks(result)["vla litert export"] == outcome
    assert said in _detail(result, "vla litert export")
    assert result.exports == [] and result.not_attempted == ("fp32", "int8")
    assert _published(tmp_path) == []


# ---------------------------------------------------------------------------
# Refusals: nothing provisioned, nothing run
# ---------------------------------------------------------------------------


def _refused(run, provisions, tmp_path, model, said: str) -> None:
    result = run_vla_litert_export(_request(model, tmp_path))
    assert result.outcome is Outcome.UNCHECKED
    assert _checks(result) == {"vla litert request": "could_not_check"}
    assert said in _detail(result, "vla litert request")
    assert run.calls == [] and provisions == []
    assert result.not_attempted == ("fp32",)


def test_a_hub_id_is_refused(run, provisions, tmp_path):
    _refused(run, provisions, tmp_path, "lerobot/smolvla_base", "a Hub id is not downloaded")


def test_another_lerobot_policy_type_is_refused_naming_this_command(run, provisions, tmp_path):
    model = _tune_output(tmp_path)
    (model / "litetune.json").write_text(
        json.dumps({"direction": "vla", "policy": "pi0"}), encoding="utf-8"
    )
    _refused(run, provisions, tmp_path, model, "convert litertlm exports")


def test_an_existing_destination_is_refused_before_anything(run, provisions, tmp_path):
    (tmp_path / "out" / "fp32").mkdir(parents=True)
    _refused(run, provisions, tmp_path, _tune_output(tmp_path), "already exists")


def test_a_processor_file_named_like_the_graph_is_refused(run, provisions, tmp_path):
    model = _tune_output(tmp_path)
    config = model / "policy" / "policy_preprocessor.json"
    pipeline = json.loads(config.read_text(encoding="utf-8"))
    pipeline["steps"][1]["artifacts"] = {"tokenizer_name": "MODEL.tflite"}
    config.write_text(json.dumps(pipeline), encoding="utf-8")
    (model / "policy" / "MODEL.tflite").write_bytes(b"x")
    _refused(run, provisions, tmp_path, model, "MODEL.tflite")


def test_an_environment_this_machine_cannot_build_is_refused(monkeypatch, tmp_path):
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))
    monkeypatch.setattr(envs.StageEnv, "refusal", lambda self: "no litert-converter wheel")
    result = run_vla_litert_export(_request(_tune_output(tmp_path), tmp_path))
    assert _detail(result, "vla litert request") == "no litert-converter wheel"


def test_a_provisioning_failure_is_a_check(monkeypatch, run, tmp_path):
    def broken(self, events=None, force: bool = False) -> Path:
        raise RuntimeError("pip failed")

    monkeypatch.setattr(envs.StageEnv, "provision", broken)
    result = run_vla_litert_export(_request(_tune_output(tmp_path), tmp_path))
    assert _checks(result)["vla litert environment"] == "could_not_check"
    assert "pip failed" in _detail(result, "vla litert environment")
    assert run.calls == []


# ---------------------------------------------------------------------------
# The CLI: chosen by what --model is, LLM flags refused by name
# ---------------------------------------------------------------------------


def test_convert_litertlm_of_a_vla_policy_takes_the_litert_path(tmp_path, monkeypatch):
    seen: list[VlaLitertExportRequest] = []

    def fake(request, events=None):
        seen.append(request)
        return SimpleNamespace(outcome=Outcome.PASSED, as_dict=lambda: {"ok": True})

    monkeypatch.setattr(vla_litert, "run_vla_litert_export", fake)
    monkeypatch.setattr(vla_litert, "summarise", lambda result: ["ok"])
    code = cli.main(
        [
            "convert",
            "litertlm",
            "--model",
            str(_tune_output(tmp_path)),
            "--output-dir",
            str(tmp_path / "c"),
            "--recipe",
            "fp32",
            "--recipe",
            "int4",
            "--no-provision",
        ]
    )
    assert code == 0
    (request,) = seen
    assert request.recipes == ("fp32", "int4") and request.auto_provision is False
    assert request.timeout_s == vla_litert.DEFAULT_TIMEOUT_S


@pytest.mark.parametrize(
    "extra",
    [
        ["--base-model", "x/y"],
        ["--flag", "--x=1"],
        ["--no-externalize-embedder"],
        ["--npu", "SM8750"],
        ["--lora-slots", "8"],
        ["--kv-cache-length", "512"],
        ["--weights", "w"],
    ],
)
def test_convert_litertlm_of_a_vla_policy_refuses_llm_flags_by_name(
    tmp_path, monkeypatch, capsys, extra
):
    monkeypatch.setattr(
        vla_litert, "run_vla_litert_export", lambda req, events=None: pytest.fail("ran")
    )
    code = cli.main(
        [
            "convert",
            "litertlm",
            "--model",
            str(_tune_output(tmp_path)),
            "--output-dir",
            str(tmp_path / "c"),
            "--recipe",
            "fp32",
            *extra,
        ]
    )
    assert code != 0
    # `--no-externalize-embedder` is named as the flag it negates.
    assert extra[0].replace("--no-", "--") in capsys.readouterr().err


# ---------------------------------------------------------------------------
# The script itself
# ---------------------------------------------------------------------------


def test_the_export_script_reads_no_undefined_global():
    assert _undefined_globals(EXPORT_SCRIPT, SCRIPT_NAME) == set()


def test_the_export_script_answers_when_it_stops_before_the_policy(tmp_path):
    script = tmp_path / SCRIPT_NAME
    script.write_text(EXPORT_SCRIPT, encoding="utf-8")
    answer = tmp_path / "answer.json"
    spec = tmp_path / "spec.json"
    spec.write_text(
        json.dumps(
            {
                "policy": str(tmp_path / "nowhere"),
                "float": str(tmp_path / "_float" / MODEL_FILE),
                "recipes": [{"name": "fp32", "resolved": "none", "quantizer": None, "out": "x"}],
                "probe_inputs": 1,
                "seed": 0,
                "threads": 1,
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
    assert set(got["versions"]) >= {"lerobot", "torch", "litert-torch", "litert-quantizer"}
    assert not (tmp_path / "_float").exists()


def _script() -> dict[str, Any]:
    namespace: dict[str, Any] = {"__name__": "vla_litert_export"}
    exec(compile(EXPORT_SCRIPT, SCRIPT_NAME, "exec"), namespace)
    return namespace


def test_the_bucketize_rewrite_counts_the_boundaries_at_or_below_x():
    np = pytest.importorskip("numpy")
    bucketize = _script()["_bucketize_right"]
    boundaries = np.arange(1 / 32, 1.0, 1 / 32)
    x = np.array([0.0, 1 / 32, 0.5, 0.5 - 1e-9, 1.0 - 1e-6, 0.999])
    # torch.bucketize(x, b, right=True) is numpy's searchsorted(b, x, side="right").
    assert bucketize(x, boundaries).tolist() == np.searchsorted(boundaries, x, "right").tolist()


def test_the_timestep_rewrite_matches_lerobots_float64_table():
    torch = pytest.importorskip("torch")
    sinusoidal = _script()["sinusoidal_float32"]
    time = torch.tensor([0.0, 0.3, 1.0])
    got = sinusoidal(time, 8, 4e-3, 4.0)
    fraction = torch.linspace(0.0, 1.0, 4, dtype=torch.float64)
    period = 4e-3 * (4.0 / 4e-3) ** fraction
    x = (1.0 / period * 2 * torch.pi)[None, :] * time.to(torch.float64)[:, None]
    want = torch.cat([torch.sin(x), torch.cos(x)], dim=1)
    assert got.dtype == torch.float32
    # Arguments reach 2*pi/4e-3 ~ 1571 rad, where one float32 step is 1.2e-4: the rewrite is
    # LeRobot's table up to that rounding, and measured 1.0e-4 off at width 720 (PATCHES).
    assert torch.allclose(got.to(torch.float64), want, atol=2e-4)
    assert not torch.allclose(got.to(torch.float64), want.flip(-1), atol=2e-4)


class _Buffer:
    def __init__(self, value: Any = None) -> None:
        self.value = value

    def write(self, array: Any) -> None:
        self.value = array

    def read(self, count: int, dtype: Any) -> Any:
        return self.value.reshape(-1)[:count].astype(dtype)


class _Tensor:
    def __init__(self, value: Any) -> None:
        self.value = value

    def numpy(self) -> Any:
        return self.value

    def sum(self) -> Any:
        return self.value.sum()


def _fake_litert(monkeypatch, np, got: Any, n_inputs: int, fed: list[dict[str, Any]]) -> None:
    names = [f"args_{i}" for i in range(n_inputs)]

    class Model:
        def get_signature_list(self) -> dict[str, Any]:
            return {"serving_default": {"inputs": names, "outputs": ["output_0"]}}

        def get_input_tensor_details(self, key: str) -> dict[str, Any]:
            # ai-edge-litert 2.3.0 reports dtypes as numpy names ("float32", "int32", "bool").
            dtypes = {names[1]: "bool", names[-4]: "int32", names[-3]: "bool"}
            return {n: {"dtype": dtypes.get(n, "float32"), "shape": [1]} for n in names}

        def get_output_tensor_details(self, key: str) -> dict[str, Any]:
            return {"output_0": {"dtype": "float32", "shape": list(got.shape)}}

        def create_input_buffer_by_name(self, key: str, name: str) -> _Buffer:
            return _Buffer()

        def create_output_buffer_by_name(self, key: str, name: str) -> _Buffer:
            return _Buffer()

        def run_by_name(self, key: str, inputs: dict[str, Any], outputs: dict[str, Any]) -> None:
            fed.append({n: b.value for n, b in inputs.items()})
            outputs["output_0"].value = got

    opened: list[Any] = []

    class CompiledModel:
        @staticmethod
        def from_file(path: str, options: Any = None) -> Model:
            opened.append(options)
            return Model()

    class Options:
        def __init__(self, hardware_accelerators: Any, cpu_options: Any) -> None:
            assert hardware_accelerators == "CPU"
            self.cpu_options = cpu_options

    class CpuOptions:
        def __init__(self, num_threads: int) -> None:
            self.num_threads = num_threads

    modules: dict[str, dict[str, Any]] = {
        "ai_edge_litert": {},
        "ai_edge_litert.compiled_model": {"CompiledModel": CompiledModel},
        "ai_edge_litert.hardware_accelerator": {
            "HardwareAccelerator": type("HA", (), {"CPU": "CPU"})
        },
        "ai_edge_litert.options": {"Options": Options, "CpuOptions": CpuOptions},
    }
    for name, attrs in modules.items():
        module = type(sys)(name)
        for key, value in attrs.items():
            setattr(module, key, value)
        monkeypatch.setitem(sys.modules, name, module)


def test_the_script_measures_parity_over_the_action_columns_and_feeds_int32_tokens(monkeypatch):
    np = pytest.importorskip("numpy")
    ns = _script()
    ref = np.zeros((1, 2, 8), dtype=np.float32)
    got = ref.copy()
    got[..., 0] = 1e-3
    got[..., 7] = 0.5
    fed: list[dict[str, Any]] = []
    # One camera: image, image mask, tokens, language mask, state, noise.
    _fake_litert(monkeypatch, np, got, 6, fed)
    probe = (
        _Tensor(np.ones((1, 3), dtype=np.float32)),
        _Tensor(np.ones((1, 1), dtype=bool)),
        _Tensor(np.array([[7, 8, 9]], dtype=np.int64)),
        _Tensor(np.array([[True, True, False]])),
        _Tensor(np.ones((1, 4), dtype=np.float32)),
        _Tensor(ref),
    )
    block = ns["parity"](np, "model.tflite", [probe], [ref], 0, 6, 3)

    assert fed[0]["args_2"].dtype == np.int32 and fed[0]["args_2"].tolist() == [[7, 8, 9]]
    assert block["action_dims"] == 6 and block["shape"] == [1, 2, 8] and block["threads"] == 3
    assert block["max_abs"] == pytest.approx(1e-3)
    assert block["mean_abs"] == pytest.approx(1e-3 / 6)
    assert block["padded"]["max_abs"] == pytest.approx(0.5)
    assert block["per_input"][0]["language_tokens"] == 2
    assert block["finite"] is True and block["reference_finite"] is True
    assert block["litert_outputs"] == [{"name": "output_0", "dtype": "float32", "shape": [1, 2, 8]}]


def test_the_script_quantizes_with_the_rules_file_or_the_quantizers_own_function(monkeypatch):
    ns = _script()
    module = type(sys)("litert_quantizer.recipe")
    module.dynamic_wi8_afp32 = lambda: [{"rule": "int8"}]
    monkeypatch.setitem(sys.modules, "litert_quantizer", type(sys)("litert_quantizer"))
    sys.modules["litert_quantizer"].recipe = module
    monkeypatch.setitem(sys.modules, "litert_quantizer.recipe", module)
    assert ns["quantizer_recipe"]("/x/weight_only_wf16_afp32.json") == (
        "/x/weight_only_wf16_afp32.json"
    )
    assert ns["quantizer_recipe"]("dynamic_wi8_afp32") == [{"rule": "int8"}]
    inline = [{"operation": "FULLY_CONNECTED"}]
    assert ns["quantizer_recipe"](inline) is inline  # a VLA recipe's rules, handed over whole
    with pytest.raises(ValueError, match="no recipe named 'dynamic_wi3_afp32'"):
        ns["quantizer_recipe"]("dynamic_wi3_afp32")


class _FbTensor:
    def __init__(self, name: str, shape: list[int], buffer: int) -> None:
        self._name, self._shape, self._buffer = name, shape, buffer

    def Name(self) -> bytes:  # noqa: N802 -- flatbuffers' spelling
        return self._name.encode()

    def ShapeLength(self) -> int:  # noqa: N802
        return len(self._shape)

    def ShapeAsNumpy(self) -> list[int]:  # noqa: N802
        return self._shape

    def Buffer(self) -> int:  # noqa: N802
        return self._buffer


class _FbOp:
    def __init__(self, code: int, inputs: list[int], output: int) -> None:
        self.code, self.inputs, self.output = code, inputs, output

    def OpcodeIndex(self) -> int:  # noqa: N802
        return self.code

    def InputsLength(self) -> int:  # noqa: N802
        return len(self.inputs)

    def Inputs(self, i: int) -> int:  # noqa: N802
        return self.inputs[i]

    def OutputsLength(self) -> int:  # noqa: N802
        return 1

    def Outputs(self, i: int) -> int:  # noqa: N802
        return self.output


def _fake_schema(monkeypatch, tensors: list[_FbTensor], ops: list[_FbOp]) -> None:
    fc, other = 9, 3

    class Code:
        def __init__(self, builtin: int) -> None:
            self.builtin = builtin

        def BuiltinCode(self) -> int:  # noqa: N802
            return self.builtin

        def DeprecatedBuiltinCode(self) -> int:  # noqa: N802
            return 0

    class Sub:
        def OperatorsLength(self) -> int:  # noqa: N802
            return len(ops)

        def Operators(self, i: int) -> _FbOp:  # noqa: N802
            return ops[i]

        def Tensors(self, i: int) -> _FbTensor:  # noqa: N802
            return tensors[i]

    class Model:
        @staticmethod
        def GetRootAs(buf: Any, offset: int) -> Model:  # noqa: N802
            return Model()

        def OperatorCodesLength(self) -> int:  # noqa: N802
            return 2

        def OperatorCodes(self, i: int) -> Code:  # noqa: N802
            return Code((fc, other)[i])

        def SubgraphsLength(self) -> int:  # noqa: N802
            return 1

        def Subgraphs(self, i: int) -> Sub:  # noqa: N802
            return Sub()

    schema = type(sys)("ai_edge_litert.schema_py_generated")
    schema.Model = Model  # type: ignore[attr-defined]
    schema.BuiltinOperator = type("BuiltinOperator", (), {"FULLY_CONNECTED": fc})  # type: ignore[attr-defined]
    package = type(sys)("ai_edge_litert")
    package.schema_py_generated = schema  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ai_edge_litert", package)
    monkeypatch.setitem(sys.modules, "ai_edge_litert.schema_py_generated", schema)


def test_the_script_lists_the_fully_connected_weights_a_block_does_not_divide(
    monkeypatch, tmp_path
):
    ns = _script()
    tensors = [
        _FbTensor("x", [1, 720], 0),
        _FbTensor("w720", [720, 720], 5),  # input 720: 32 does not divide it
        _FbTensor("w960", [720, 960], 6),  # input 960 = 30 x 32
        _FbTensor("vision/fc1;out", [3072, 720], 0),
        _FbTensor("vision/fc2;out", [720, 720], 0),
        _FbTensor("expert.mlp|x", [2048, 720], 0),
        _FbTensor("w_runtime", [720, 720], 0),  # computed at run time, not a constant weight
        _FbTensor("w3d", [2, 720, 720], 7),
        _FbTensor("conv", [3, 3], 8),
        _FbTensor("w_odd_out", [33, 64], 9),  # output 33, input 64: aligned
    ]
    ops = [
        _FbOp(0, [0, 1], 3),  # unaligned
        _FbOp(0, [0, 1], 5),  # the same weight shared by a second op (the Euler steps)
        _FbOp(0, [0, 2], 4),  # aligned
        _FbOp(0, [0, 6], 4),  # weight not a constant
        _FbOp(0, [0, 7], 4),  # not 2-D
        _FbOp(1, [0, 1], 4),  # not FULLY_CONNECTED
        _FbOp(0, [0, 9], 4),  # aligned on the input dimension
        _FbOp(0, [0], 4),  # no weight input
    ]
    _fake_schema(monkeypatch, tensors, ops)
    graph = tmp_path / "model.tflite"
    graph.write_bytes(b"TFL3" * 16)
    got = ns["generated_fully_connected"](str(graph), "unaligned", 32)
    assert got["ops"] == ["expert.mlp|x", "vision/fc1;out"]
    assert got["weights"] == 1 and got["weight_shapes"] == {"720x720": 1}
    import re

    regex = re.compile(got["regex"])
    # Matched as litert-quantizer matches a rule: re.search against "<scope>;".
    assert regex.search("vision/fc1;out;") and regex.search("expert.mlp|x;")
    assert not regex.search("vision/fc2;out;") and not regex.search("vision/fc1;out;more;")
    assert not regex.search("expert.mlp|x/sub;") and not regex.search("x;")


def test_the_script_lists_every_op_of_a_weight_one_of_whose_ops_flattens(monkeypatch, tmp_path):
    ns = _script()
    tensors = [
        _FbTensor("x3", [1, 50, 720], 0),
        _FbTensor("x2", [50, 720], 0),
        _FbTensor("w_a", [32, 720], 5),
        _FbTensor("w_b", [720, 720], 6),
        _FbTensor("head/a3", [1, 50, 32], 0),
        _FbTensor("head/a2", [50, 32], 0),
        _FbTensor("mlp/b3", [1, 50, 720], 0),
        _FbTensor("mlp/b2", [50, 720], 0),
    ]
    ops = [
        _FbOp(0, [0, 2], 5),  # 3-D in, 2-D out: weight a is chosen
        _FbOp(0, [0, 2], 4),  # weight a again, 3-D out: chosen with it
        _FbOp(0, [0, 3], 6),  # 3-D in, 3-D out
        _FbOp(0, [1, 3], 7),  # 2-D in, 2-D out
    ]
    _fake_schema(monkeypatch, tensors, ops)
    graph = tmp_path / "model.tflite"
    graph.write_bytes(b"TFL3" * 16)
    got = ns["generated_fully_connected"](str(graph), "flattening", 32)
    assert got["select"] == "flattening" and got["ops"] == ["head/a2", "head/a3"]
    assert got["weights"] == 1 and got["weight_shapes"] == {"32x720": 1}
    with pytest.raises(ValueError, match="no selection named"):
        ns["generated_fully_connected"](str(graph), "everything", 32)


def test_the_script_picks_the_weights_one_block_wide(monkeypatch, tmp_path):
    ns = _script()
    tensors = [
        _FbTensor("state", [1, 32], 0),
        _FbTensor("x", [1, 64], 0),
        _FbTensor("w_one", [960, 32], 5),  # input dimension 32: one block
        _FbTensor("w_two", [720, 64], 6),  # two blocks
        _FbTensor("w_odd", [720, 720], 7),  # unaligned, not one block
        _FbTensor("proj/state", [1, 960], 0),
        _FbTensor("proj/x", [1, 720], 0),
        _FbTensor("proj/odd", [1, 720], 0),
    ]
    ops = [_FbOp(0, [0, 2], 5), _FbOp(0, [1, 3], 6), _FbOp(0, [6, 4], 7)]
    _fake_schema(monkeypatch, tensors, ops)
    graph = tmp_path / "model.tflite"
    graph.write_bytes(b"TFL3" * 16)
    got = ns["generated_fully_connected"](str(graph), "single_block", 32)
    assert got["select"] == "single_block" and got["ops"] == ["proj/state"]
    assert got["weights"] == 1 and got["weight_shapes"] == {"960x32": 1}
    odd = ns["generated_fully_connected"](str(graph), "unaligned", 32)
    assert odd["ops"] == ["proj/odd"]


class _WTensor:
    """A tensor as `weight_audit` reads it: type, shape, constant buffer, quantization."""

    def __init__(self, kind: int, shape: list[int], buffer: int, q: Any = None) -> None:
        self.kind, self.shape, self.buffer, self.q = kind, shape, buffer, q

    def Type(self) -> int:  # noqa: N802 -- flatbuffers' spelling
        return self.kind

    def ShapeLength(self) -> int:  # noqa: N802
        return len(self.shape)

    def ShapeAsNumpy(self) -> list[int]:  # noqa: N802
        return self.shape

    def Buffer(self) -> int:  # noqa: N802
        return self.buffer

    def Quantization(self) -> Any:  # noqa: N802
        return self.q

    def Name(self) -> bytes:  # noqa: N802
        return self.name.encode()

    name = "t"


class _WQuant:
    def __init__(self, details: int = 0, scales: int = 1, dim: int = 0) -> None:
        self.details, self.scales, self.dim = details, scales, dim

    def ScaleLength(self) -> int:  # noqa: N802
        return self.scales

    def QuantizedDimension(self) -> int:  # noqa: N802
        return self.dim

    def DetailsType(self) -> int:  # noqa: N802
        return self.details


def test_the_script_audits_each_weight_with_its_flags(monkeypatch, tmp_path):
    ns = _script()
    fc, emb, deq, gather = 9, 7, 6, 36
    f32, f16, i8, i4 = 0, 1, 9, 17
    block = 3  # BlockwiseQuantization's DetailsType
    tensors = [
        _WTensor(f32, [1, 50, 64], 0),  # 0 a 3-D input
        _WTensor(f32, [50, 960], 0),  # 1 its 2-D output: flattening
        _WTensor(i4, [960, 32], 5, _WQuant()),  # 2 one block, channelwise int4
        _WTensor(i4, [720, 64], 6, _WQuant(block)),  # 3 two blocks, blockwise
        _WTensor(i8, [720, 720], 7, _WQuant()),  # 4 unaligned, int8
        _WTensor(f16, [720, 64], 8),  # 5 a float16 constant behind a DEQUANTIZE
        _WTensor(f32, [720, 64], 0),  # 6 that DEQUANTIZE's output
        _WTensor(f32, [1, 720], 0),  # 7 an output
        _WTensor(i8, [1000, 64], 9, _WQuant(scales=1000)),  # 8 an int8 table, a scale a row
        _WTensor(f32, [1, 50, 720], 0),  # 9 a 3-D output
        _WTensor(f32, [500, 64], 10),  # 10 a float32 table read by GATHER
        _WTensor(f32, [1, 8], 0),  # 11 an activation GATHER reads: no weight
        _WTensor(i8, [768, 16, 16, 3], 11, _WQuant(scales=768)),  # 12 an int8 conv kernel
        _WTensor(f32, [1, 32, 32, 3], 0),  # 13 a picture
        _WTensor(f32, [1, 3, 3, 64], 12),  # 14 a float32 depthwise kernel
        _WTensor(i8, [3, 3, 64], 13, _WQuant(scales=64)),  # 15 an int8 kernel stored 3-D
        _WTensor(i8, [1, 3, 3, 64], 0),  # 16 EXPAND_DIMS of it
        _WTensor(f32, [1, 3, 3, 64], 0),  # 17 DEQUANTIZE of that, the kernel a conv reads
        _WTensor(f32, [1, 3, 3, 64], 14),  # 18 a float32 constant
        _WTensor(f32, [1, 3, 3, 64], 15),  # 19 another
        _WTensor(f32, [1, 3, 3, 64], 0),  # 20 their product: computed from constants alone
        _WTensor(f32, [1, 3, 3, 64], 0),  # 21 the picture times 18: an activation
    ]
    tensors[1].name = "first/fc"
    tensors[9].name = "second/fc"
    ops = [
        _FbOp(0, [0, 2], 1),  # 3-D in, 2-D out: weight 2 is single-block and flattening
        _FbOp(0, [7, 3], 7),
        _FbOp(0, [7, 4], 9),
        _FbOp(2, [5], 6),  # DEQUANTIZE 5 -> 6
        _FbOp(0, [7, 6], 7),  # reads weight 5 through it
        _FbOp(1, [7, 8], 9),  # EMBEDDING_LOOKUP of table 8
        _FbOp(3, [10, 7], 9),  # GATHER of table 10 (its first input)
        _FbOp(3, [11, 7], 9),  # GATHER of an activation
        _FbOp(4, [13, 12], 9),  # CONV_2D: its kernel, the second input
        _FbOp(5, [13, 14], 9),  # DEPTHWISE_CONV_2D
        _FbOp(6, [15], 16),  # EXPAND_DIMS 15 -> 16
        _FbOp(2, [16], 17),  # DEQUANTIZE 16 -> 17
        _FbOp(5, [13, 17], 9),  # DEPTHWISE_CONV_2D of the int8 kernel behind both
        _FbOp(7, [18, 19], 20),  # MUL of two constants
        _FbOp(4, [13, 20], 9),  # CONV_2D whose kernel is that product
        _FbOp(7, [13, 18], 21),  # MUL of the picture and a constant
        _FbOp(4, [13, 21], 9),  # CONV_2D whose kernel is an activation: not a weight
    ]
    codes = [fc, emb, deq, gather, 3, 4, 70, 18]

    class Code:
        def __init__(self, builtin: int) -> None:
            self.builtin = builtin

        def BuiltinCode(self) -> int:  # noqa: N802
            return self.builtin

        def DeprecatedBuiltinCode(self) -> int:  # noqa: N802
            return 0

    class Sub:
        def OperatorsLength(self) -> int:  # noqa: N802
            return len(ops)

        def Operators(self, i: int) -> _FbOp:  # noqa: N802
            return ops[i]

        def Tensors(self, i: int) -> _WTensor:  # noqa: N802
            return tensors[i]

    class Model:
        @staticmethod
        def GetRootAs(buf: Any, offset: int) -> Any:  # noqa: N802
            return Model()

        def OperatorCodesLength(self) -> int:  # noqa: N802
            return len(codes)

        def OperatorCodes(self, i: int) -> Code:  # noqa: N802
            return Code(codes[i])

        def SubgraphsLength(self) -> int:  # noqa: N802
            return 1

        def Subgraphs(self, i: int) -> Sub:  # noqa: N802
            return Sub()

        def Buffers(self, i: int) -> Any:  # noqa: N802
            # Every buffer past 0 holds a constant's bytes.
            return SimpleNamespace(DataLength=lambda: 4, Offset=lambda: 0)

    schema = type(sys)("ai_edge_litert.schema_py_generated")
    schema.Model = Model
    schema.BuiltinOperator = type(
        "BuiltinOperator",
        (),
        {
            "FULLY_CONNECTED": fc,
            "EMBEDDING_LOOKUP": emb,
            "DEQUANTIZE": deq,
            "GATHER": gather,
            "BATCH_MATMUL": 126,
            "TRANSPOSE": 39,
            "RESHAPE": 22,
            "EXPAND_DIMS": 70,
            "SQUEEZE": 43,
            "CONV_2D": 3,
            "DEPTHWISE_CONV_2D": 4,
            "CONV_3D": 113,
            "TRANSPOSE_CONV": 67,
        },
    )
    schema.TensorType = type(
        "TensorType", (), {"FLOAT32": f32, "FLOAT16": f16, "INT8": i8, "INT4": i4}
    )
    schema.QuantizationDetails = type("QuantizationDetails", (), {"BlockwiseQuantization": block})
    package = type(sys)("ai_edge_litert")
    package.schema_py_generated = schema
    monkeypatch.setitem(sys.modules, "ai_edge_litert", package)
    monkeypatch.setitem(sys.modules, "ai_edge_litert.schema_py_generated", schema)
    graph = tmp_path / "model.tflite"
    graph.write_bytes(b"TFL3" * 16)
    rows = ns["weight_audit"](str(graph), 32)
    assert sorted(rows, key=str) == sorted(
        [
            ["FULLY_CONNECTED", "INT4", True, False, False, True, True, 1],
            ["FULLY_CONNECTED", "INT4", True, True, False, False, False, 1],
            ["FULLY_CONNECTED", "INT8", True, False, True, False, False, 1],
            ["FULLY_CONNECTED", "FLOAT16", False, False, False, False, False, 1],
            ["EMBEDDING_LOOKUP", "INT8", True, False, False, False, False, 1],
            ["GATHER", "FLOAT32", False, False, False, False, False, 1],
            ["CONV_2D", "INT8", True, False, False, False, False, 1],
            ["DEPTHWISE_CONV_2D", "FLOAT32", False, False, False, False, False, 1],
            ["DEPTHWISE_CONV_2D", "INT8", True, False, False, False, False, 1],
            ["CONV_2D", "UNRESOLVED_CONSTANT", False, False, False, False, False, 1],
        ],
        key=str,
    )
    # Marked by op scope (each op's output tensor name): a ninth field before the count, set for
    # every weight one of whose ops is marked.
    marked = ns["weight_audit"](str(graph), 32, {"first/fc"})
    assert all(len(row) == 9 for row in marked)
    assert [row for row in marked if row[7]] == [
        ["FULLY_CONNECTED", "INT4", True, False, False, True, True, True, 1]
    ]


def test_the_unaligned_rule_is_appended_last_and_only_when_some_weight_needs_it(tmp_path):
    ns = _script()
    base = tmp_path / "int4.json"
    base.write_text(json.dumps([{"regex": ".*", "operation": "FULLY_CONNECTED"}]), "utf-8")
    rule = dict(vla_litert.UNALIGNED_INT4_RULE)
    got = ns["with_generated"](str(base), {"regex": "^(?:a);$"}, rule)
    assert got == [{"regex": ".*", "operation": "FULLY_CONNECTED"}, {**rule, "regex": "^(?:a);$"}]
    assert ns["with_generated"](str(base), {"regex": None}, rule) == got[:1]
    assert ns["with_generated"]([{"r": 1}], {"regex": "z"}, rule)[-1]["regex"] == "z"


# ---------------------------------------------------------------------------
# The rewrites for LiteRT's GPU delegate. The torch ones run where torch is installed (the
# export environment); the suite's environment skips them.
# ---------------------------------------------------------------------------


def test_the_gpu_rewrites_are_recorded_with_their_reasons():
    names = [p["name"] for p in PATCHES]
    assert names[-4:] == [
        "smolvlm_full_grid_position_ids",
        "grouped_query_attention_4d",
        "expand_by_matmul",
        "cumsum_float32",
    ]
    for patch in PATCHES:
        assert set(patch) == {"name", "where", "why", "how", "effect"}


def test_only_lerobot_and_transformers_callers_get_the_scoped_torch_functions():
    ns = _script()
    seen: list[bool] = []

    def patched() -> None:
        seen.append(ns["_from_model_code"]())

    for module in ("lerobot.policies.smolvla.modeling_smolvla", "transformers.x", "torch._refs"):
        caller = type(sys)(module)
        exec("def call(f):\n    f()\n", caller.__dict__)
        caller.call(patched)
    assert seen == [True, True, False]


def test_expand_by_matmul_gives_expands_values_for_every_dtype():
    torch = pytest.importorskip("torch")
    ns = _script()
    expand = torch.Tensor.expand
    cases = [
        (torch.tensor([[True], [False]]), (2, 5)),
        (torch.tensor([[3, -7]], dtype=torch.int64), (4, 2)),
        (torch.randn(1, 1, 7), (1, 50, 7)),
        (torch.randn(1, 1, 7).to(torch.float16), (1, 3, 7)),
        (torch.tensor([float("inf"), -0.0, float("nan")])[None], (2, 3)),
        (torch.randn(3), (2, 3)),  # a new leading dimension
        (torch.randn(1, 4), (-1, 4)),  # -1 keeps the size
        (torch.randn(2, 1, 1), (2, 3, 4)),  # two dimensions at once
    ]
    for x, sizes in cases:
        got = ns["expand_by_matmul"](expand, x, sizes)
        want = expand(x, *sizes)
        assert got.dtype == want.dtype and got.shape == want.shape
        # Made, not a view: a stride of 0 is an expand, which the converter writes as BROADCAST_TO.
        assert all(st != 0 for st, n in zip(got.stride(), got.shape, strict=True) if n > 1)
        assert torch.equal(got.isnan(), want.isnan())
        assert torch.equal(torch.nan_to_num(got), torch.nan_to_num(want))
        if x.is_floating_point():
            # The sign survives everywhere but on a zero: the matmul's sum turns -0.0 into 0.0.
            nonzero = want != 0
            assert torch.equal(torch.signbit(got)[nonzero], torch.signbit(want)[nonzero])
    # A size torch.Size given whole, as expand_as hands it.
    x = torch.randn(1, 3)
    assert torch.equal(ns["expand_by_matmul"](expand, x, (torch.Size([2, 3]),)), x.expand(2, 3))


def test_cumsum_float32_returns_what_torch_cumsum_returns():
    torch = pytest.importorskip("torch")
    ns = _script()
    mask = torch.tensor([[True, True, False, True], [False, True, True, True]])
    got = ns["cumsum_float32"](torch.cumsum, mask, 1)
    assert got.dtype == torch.int64 and torch.equal(got, torch.cumsum(mask, dim=1))
    ints = torch.tensor([[1, 2, 3]], dtype=torch.int32)
    assert torch.equal(ns["cumsum_float32"](torch.cumsum, ints, 1), torch.cumsum(ints, 1))
    floats = torch.randn(2, 5)
    assert torch.equal(ns["cumsum_float32"](torch.cumsum, floats, 1), torch.cumsum(floats, 1))


def test_grouped_attention_equals_lerobots_repeat_of_the_key_value_heads():
    torch = pytest.importorskip("torch")
    ns = _script()

    class Heads:
        num_attention_heads = 15
        num_key_value_heads = 5

    def lerobot(attention_mask, batch_size, head_dim, query_states, key_states, value_states):
        # lerobot 0.7.0 SmolVLMWithExpertModel.eager_attention_forward, as written there.
        groups, kv, seq = 3, 5, key_states.shape[1]
        key_states = key_states[:, :, :, None, :].expand(batch_size, seq, kv, groups, head_dim)
        key_states = key_states.reshape(batch_size, seq, kv * groups, head_dim)
        value_states = value_states[:, :, :, None, :].expand(batch_size, seq, kv, groups, head_dim)
        value_states = value_states.reshape(batch_size, seq, kv * groups, head_dim)
        q = query_states.to(torch.float32).transpose(1, 2)
        k = key_states.to(torch.float32).transpose(1, 2)
        w = torch.matmul(q, k.transpose(2, 3)) * head_dim**-0.5
        w = torch.where(attention_mask[:, None], w, torch.finfo(w.dtype).min)
        p = torch.softmax(w, dim=-1).to(value_states.dtype)
        out = torch.matmul(p, value_states.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)
        return out.reshape(batch_size, -1, kv * groups * head_dim)

    g = torch.Generator().manual_seed(3)
    q = torch.randn(1, 7, 15, 64, generator=g)
    k = torch.randn(1, 11, 5, 64, generator=g)
    v = torch.randn(1, 11, 5, 64, generator=g)
    mask = torch.rand(1, 7, 11, generator=g) > 0.3
    mask[..., 0] = True
    got = ns["grouped_attention_forward"](Heads(), mask, 1, 64, q, k, v)
    want = lerobot(mask, 1, 64, q, k, v)
    assert got.shape == want.shape == (1, 7, 15 * 64)
    assert float((got - want).abs().max()) < 1e-5
    # Every head is its own: the query heads are not interchangeable.
    swapped = q.clone()
    swapped[:, :, [0, 1]] = q[:, :, [1, 0]]
    assert (
        float(
            (ns["grouped_attention_forward"](Heads(), mask, 1, 64, swapped, k, v) - want)
            .abs()
            .max()
        )
        > 1e-3
    )


def test_the_full_grid_ids_are_transformers_ids_for_an_all_ones_mask():
    torch = pytest.importorskip("torch")
    ns = _script()

    class Embeddings:
        num_patches_per_side = 32

    ids = ns["full_grid_position_ids"](Embeddings(), 32, 32)
    assert ids.dtype == torch.int64 and ids.shape == (1, 1024)
    # Every patch valid on the tower's own grid: patch (h, w) is position h * 32 + w.
    assert torch.equal(ids[0], torch.arange(1024))
    # The general rewrite, run on the same all-ones mask, agrees with the constant.
    side = torch.arange(1 / 32, 1.0, 1 / 32)
    frac = torch.clamp(torch.arange(32, dtype=torch.float32) * (1.0 / 32), max=1.0 - 1e-6)
    buckets = ns["_bucketize_right"](frac, side)
    assert torch.equal(ids[0], (buckets[:, None] * 32 + buckets[None, :]).reshape(-1))


def test_the_tower_hands_its_embeddings_the_grid_only_for_a_call_without_a_mask():
    torch = pytest.importorskip("torch")
    ns = _script()
    grid = torch.arange(4).reshape(1, 4)
    seen: list[Any] = []

    class Embeddings:
        _litetune_grids = {(2, 2): grid}
        _litetune_full_grid = None

    class Tower:
        patch_size = 16
        embeddings = Embeddings()

    def original(self, pixel_values, patch_attention_mask=None, **kwargs):
        seen.append((patch_attention_mask, self.embeddings._litetune_full_grid))
        return "out"

    forward = ns["vision_transformer_forward"](original)
    tower = Tower()
    assert forward(tower, torch.zeros(1, 3, 32, 32)) == "out"
    assert seen[-1][0] is None and seen[-1][1][0] == (2, 2) and seen[-1][1][1] is grid
    assert tower.embeddings._litetune_full_grid is None
    mask = torch.ones(1, 2, 2, dtype=torch.bool)
    forward(tower, torch.zeros(1, 3, 32, 32), mask)
    assert seen[-1] == (mask, None)
    forward(tower, torch.zeros(1, 3, 48, 48))  # a grid not computed: transformers' own path
    assert seen[-1] == (None, None)


@pytest.mark.parametrize(
    ("base", "name", "revision"),
    [
        ("/litetune-test-home/models/smolvla-libero", "smolvla-libero", None),
        (
            "/litetune-test-home/.cache/huggingface/hub/models--lerobot--smolvla_base/snapshots/"
            + "5e8d" * 10,
            "lerobot/smolvla_base",
            "5e8d" * 10,
        ),
    ],
)
def test_a_tune_output_whose_base_was_a_local_directory_is_published(
    run, tmp_path, base, name, revision
):
    # tune records the base as given; the home folder is a needle (`_home_elsewhere`).
    model = _tune_output(tmp_path)
    (model / "litetune.json").write_text(
        json.dumps({"direction": "vla", "policy": "smolvla", "base_model": base}), encoding="utf-8"
    )
    result = run_vla_litert_export(_request(model, tmp_path))
    assert result.outcome is Outcome.PASSED, _checks(result)
    text = (tmp_path / "out" / "fp32" / CONVERT_RECORD_NAME).read_text(encoding="utf-8")
    source = json.loads(text)["source"]
    assert source["base_model"] == name and source["base_revision"] == revision
    assert "/litetune-test-home" not in text
