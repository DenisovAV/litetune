"""π0.5 on the VLA path (`litetune.vla_pi05`, `vla_pi05_verify`): `convert litertlm` of a `pi05`
policy into four LiteRT graphs, driven against a stand-in for `StageEnv.run` (`FakePi05Run`) that
does what the export script does inside `envs.VLA_PI05`; the scripts' host glue run on numpy with
stand-in graphs; `verify` and `tune` routing a π0.5 folder and policy to their π0.5 halves.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from conftest import buildable_here, mark_provisioned
from test_script_names import _undefined_globals
from test_vla_groot import graph_audit, parity_block
from test_vla_int4_gptq import BUNDLE_OK as _BUNDLE_OK
from test_vla_int4_gptq import SPLIT as _SPLIT
from test_vla_verify import (
    FakeEnv,
    _closed_loop,
    _sha,
    _write_json,
    listing,
    make_tree,
    offline_report,
    outcomes,
    request,
    sim_handler,
)

from litetune import (
    cli,
    envs,
    vla_convert,
    vla_litert,
    vla_npu,
    vla_pi05,
    vla_pi05_verify,
    vla_tune,
    vla_verify,
)
from litetune import vla_pi05_script as ps
from litetune.checks import Outcome
from litetune.vla_dataset import (
    CONVERT_RECORD_NAME,
    groot_graph_files,
    is_vla_litert_folder,
    is_vla_policy,
)
from litetune.vla_litert import VlaLitertExportRequest
from litetune.vla_pi05 import (
    GRAPH_FILES,
    GRAPHS,
    PI05_EXPORT_SCRIPT,
    SCRIPT_NAME,
    config_refusal,
    interface_block,
    is_pi05_policy,
    pi05_graphs,
    run_pi05_litert_export,
)
from litetune.vla_pi05_script import LOADER_SOURCE
from litetune.vla_pi05_verify import OFFLINE_SCRIPT, PI05_CANDIDATE_SOURCE

CAMERAS = ["observation.images.image", "observation.images.image2"]
EMPTY = ["observation.images.empty_camera_0"]
# lerobot/pi05_libero_finetuned_v044's config.json, the fields convert and verify read.
CONFIG: dict[str, Any] = {
    "type": "pi05",
    "input_features": {
        **{k: {"type": "VISUAL", "shape": [3, 256, 256]} for k in CAMERAS},
        "observation.state": {"type": "STATE", "shape": [8]},
        EMPTY[0]: {"type": "VISUAL", "shape": [3, 224, 224]},
    },
    "output_features": {"action": {"type": "ACTION", "shape": [7]}},
    "device": "cuda",
    "paligemma_variant": "gemma_2b",
    "action_expert_variant": "gemma_300m",
    "dtype": "bfloat16",
    "chunk_size": 50,
    "n_action_steps": 50,
    "max_state_dim": 32,
    "max_action_dim": 32,
    "num_inference_steps": 10,
    "image_resolution": [224, 224],
    "empty_cameras": 1,
    "tokenizer_max_length": 200,
    "compile_model": True,
    "gradient_checkpointing": True,
}
PRE_STATS = "policy_preprocessor_step_2_normalizer_processor.safetensors"
POST_STATS = "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
PREPROCESSOR = {
    "name": "policy_preprocessor",
    "steps": [{"registry_name": "normalizer_processor", "config": {}, "state_file": PRE_STATS}],
}
POSTPROCESSOR = {
    "name": "policy_postprocessor",
    "steps": [{"registry_name": "unnormalizer_processor", "config": {}, "state_file": POST_STATS}],
}
PROCESSORS = {
    "policy_preprocessor.json": json.dumps(PREPROCESSOR).encode(),
    PRE_STATS: b"stats",
    "policy_postprocessor.json": json.dumps(POSTPROCESSOR).encode(),
    POST_STATS: b"stats",
}
WIDTH, PER, HIDDEN, LAYERS, HEAD_DIM = 200, 256, 2048, 18, 256
# What a tokenizer computes, as `vla_pi05_script.tokenizer_fingerprint` writes it.
TOKENIZER_FINGERPRINT = "ab" * 32
PINNED_TOKENIZER = {
    "model": "google/paligemma-3b-pt-224",
    "revision": "c" * 40,
    "fingerprint": TOKENIZER_FINGERPRINT,
}
PREFIX = 3 * PER + WIDTH
RAW: dict[str, Any] = {
    "camera_keys": [*CAMERAS, *EMPTY],
    "cameras": list(CAMERAS),
    "empty_cameras": list(EMPTY),
    "camera_shapes": {k: [3, 256, 256] for k in CAMERAS} | {EMPTY[0]: [3, 224, 224]},
    "image_resolution": [224, 224],
    "state_dim": 8,
    "action_dim": 7,
    "max_state_dim": 32,
    "max_action_dim": 32,
    "chunk_size": 50,
    "n_action_steps": 50,
    "num_inference_steps": 10,
    "width": WIDTH,
    "tokens_per_image": PER,
    "prefix_length": PREFIX,
    "layers": LAYERS,
    "head_dim": HEAD_DIM,
    "hidden": HIDDEN,
    "tokenizer": "google/paligemma-3b-pt-224",
    "tokenizer_source": "hub",
    "tokenizer_fingerprint": TOKENIZER_FINGERPRINT,
    "pad_token_id": 0,
    "template": "Task: {task}, State: {state};\nAction: ",
    "normalization": {"ACTION": "MEAN_STD", "STATE": "MEAN_STD", "VISUAL": "IDENTITY"},
    "state_feature": {"key": "observation.state", "type": "STATE", "mode": "MEAN_STD"},
    # v044's postprocessor handles the action alone (policy_postprocessor.json's features).
    "postprocessor_normalization": {"ACTION": "MEAN_STD"},
    "config_normalization": {"ACTION": "MEAN_STD", "STATE": "MEAN_STD", "VISUAL": "IDENTITY"},
}


def _entries(shapes: list[tuple[str, list[int]]], prefix: str) -> list[dict[str, Any]]:
    return [
        {"name": f"{prefix}_{i}", "dtype": dtype, "shape": shape}
        for i, (dtype, shape) in enumerate(shapes)
    ]


KV = [LAYERS, PREFIX, HEAD_DIM]
SIGNATURES: dict[str, Any] = {
    "embed": {
        "inputs": _entries([("int32", [1, WIDTH])], "args"),
        "outputs": _entries([("float32", [1, WIDTH, HIDDEN])], "output"),
    },
    "vision": {
        "inputs": _entries([("float32", [1, 3, 224, 224])], "args"),
        "outputs": _entries([("float32", [1, PER, HIDDEN])], "output"),
    },
    "prefix": {
        "inputs": _entries(
            [("float32", [1, PREFIX, HIDDEN]), ("float32", [1, PREFIX]), ("float32", [1, PREFIX])],
            "args",
        ),
        "outputs": _entries([("float32", KV), ("float32", KV)], "output"),
    },
    "head": {
        "inputs": _entries(
            [
                ("float32", KV),
                ("float32", KV),
                ("float32", [1, PREFIX]),
                ("float32", [1]),
                ("float32", [1, 50, 32]),
            ],
            "args",
        ),
        "outputs": _entries([("float32", [1, 50, 32])], "output"),
    },
}


@dataclass
class FakePi05Run:
    """Stands in for `StageEnv.run` with the π0.5 export script: writes each recipe's four graphs
    into the staging folder and answers as the script does."""

    calls: list[dict[str, Any]] = field(default_factory=list)
    answer: Any = None
    # The answer file's text as the script left it, in place of `answer` ("null", say).
    answer_text: str | None = None
    e2e_over: dict[str, dict[str, Any]] = field(default_factory=dict)
    recipe_answer: dict[str, Any] = field(default_factory=dict)
    # How the script ends during GPTQ, if it does: "timeout", "crashed", or "before" it wrote an
    # answer (`_ended`).
    ends: str | None = None
    # The recipe the script is killed while building ("gptq" for GPTQ itself), run through the
    # script's own `recipes_then_int4` (`_killed`); None for none.
    kill_in: str | None = None
    interface: dict[str, Any] = field(default_factory=lambda: json.loads(json.dumps(RAW)))

    def __call__(self, args, timeout: int = 3600, env=None, **kwargs):
        self.calls.append({"argv": list(args), "timeout": timeout})
        assert args[0] == "python" and Path(args[1]).name == SCRIPT_NAME, args
        assert Path(args[1]).read_text(encoding="utf-8") == PI05_EXPORT_SCRIPT
        spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
        self.calls[-1]["spec"] = spec
        if self.kill_in is not None:
            return self._killed(args, spec)
        for entry in spec["recipes"]:
            out = Path(entry["out_dir"])
            out.mkdir(parents=True, exist_ok=True)
            for g in GRAPHS:
                (out / GRAPH_FILES[g]).write_bytes(f"TFL3 {g} {entry['name']}".encode())
        answer = self.answer if self.answer is not None else self._answer(spec)
        if self.ends is not None:
            return self._ended(args, timeout, spec, answer)
        text = self.answer_text if self.answer_text is not None else json.dumps(answer)
        Path(spec["answer"]).write_text(text, encoding="utf-8")
        return subprocess.CompletedProcess(args, 0, "", "")

    def _killed(self, args, spec: dict[str, Any]):
        """The script killed while it builds `kill_in`: its own `recipes_then_int4` over the
        recipes, each writing its four graphs, the killed one writing them all before the kill,
        so that only what the script answered can tell what was built."""
        ns: dict[str, Any] = {"__name__": "killed_script"}
        exec(compile(PI05_EXPORT_SCRIPT, "export_script", "exec"), ns)  # noqa: S102
        answer = self._answer(spec)
        built = answer.pop("recipes")
        answer["recipes"] = {}

        def one(entry, gptq):
            out = Path(entry["out_dir"])
            out.mkdir(parents=True, exist_ok=True)
            for g in GRAPHS:
                (out / GRAPH_FILES[g]).write_bytes(f"TFL3 {g} {entry['name']}".encode())
            if entry["name"] == self.kill_in:
                raise KeyboardInterrupt  # the process ends here; the host reads what is on disk
            return built[entry["name"]]

        def make_gptq():
            if self.kill_in == "gptq":
                raise KeyboardInterrupt
            return {"method": "gptq", "grid": {}}

        try:
            ns["write_answer"](spec, ns["recipes_then_int4"](spec, answer, one, make_gptq))
        except KeyboardInterrupt:
            return subprocess.CompletedProcess(args, -9, "", "")
        raise AssertionError(f"nothing was killed in {self.kill_in}")

    def _ended(self, args, timeout, spec: dict[str, Any], answer: dict[str, Any]):
        """The script ending during GPTQ (`ends`): the answer it wrote before GPTQ, with int4
        pending and no int4 file, unless it ends "before" writing one. "killed_after" and
        "timeout_after" end it after its final answer was renamed into place;
        "partial_after" likewise, but that answer lacks a recipe."""
        if self.ends is not None and self.ends.endswith("_after"):
            if self.ends == "partial_after":
                del answer["recipes"][spec["recipes"][0]["name"]]
            Path(spec["answer"]).write_text(json.dumps(answer), encoding="utf-8")
            if self.ends == "timeout_after":
                raise subprocess.TimeoutExpired(args, timeout)
            return subprocess.CompletedProcess(args, -9, "", "")
        if self.ends != "before":
            for entry in spec["recipes"]:
                if entry.get("gptq"):
                    del answer["recipes"][entry["name"]]
                    for g in GRAPHS:
                        (Path(entry["out_dir"]) / GRAPH_FILES[g]).unlink()
            answer[vla_litert.PENDING_INT4] = [e["name"] for e in spec["recipes"] if e.get("gptq")]
            Path(spec["answer"]).write_text(json.dumps(answer), encoding="utf-8")
        if self.ends == "crashed":
            return subprocess.CompletedProcess(args, 1, "", "MemoryError")
        raise subprocess.TimeoutExpired(args, timeout)

    def _answer(self, spec: dict[str, Any]) -> dict[str, Any]:
        recipes: dict[str, Any] = {}
        for entry in spec["recipes"]:
            name = entry["name"]
            if name in self.recipe_answer:
                recipes[name] = self.recipe_answer[name]
                continue
            graphs = {
                g: {
                    "generated": None,
                    "quantize_seconds": None,
                    "dtype_audit": graph_audit(name, g),
                    "litert_inputs": SIGNATURES[g]["inputs"],
                    "litert_outputs": SIGNATURES[g]["outputs"],
                    "parity": parity_block(),
                    "rank2_fully_connected": 0 if name == "fp32" else 3,
                }
                for g in GRAPHS
            }
            recipes[name] = {
                "ok": True,
                "graphs": graphs,
                **({"int4_weights": int4_account()} if entry.get("gptq") else {}),
                "e2e": {
                    **parity_block(),
                    "prediction": parity_block(),
                    "raw": parity_block(),
                    **self.e2e_over.get(name, {}),
                },
                "threads": 1,
                "seconds": 100.0,
            }
        return {
            "ok": True,
            "versions": {"lerobot": "0.7.1", "torch": "2.11.0"},
            "interface": self.interface,
            "signatures": SIGNATURES,
            "embed_ops": ["EMBEDDING_LOOKUP", "MUL"],
            "probes": [{"task": "pick the bowl", "prompt_tokens": 45}],
            "patches": {"counts": {"vision_parity_inputs": 8}, "effect": {"empty_camera": {}}},
            "export_seconds": {g: 10.0 for g in GRAPHS},
            "float_bytes": {g: 1000 for g in GRAPHS},
            "peak_rss_bytes": 21 * 2**30,
            "recipes": recipes,
        }

    @property
    def spec(self) -> dict[str, Any]:
        return self.calls[-1]["spec"]


@pytest.fixture(autouse=True)
def _home_elsewhere(monkeypatch):
    monkeypatch.setenv("HOME", "/litetune-test-home")
    monkeypatch.setenv("USERPROFILE", "/litetune-test-home")


@pytest.fixture
def run(monkeypatch, tmp_path) -> FakePi05Run:
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))

    def provision(self, events=None, force: bool = False) -> Path:
        mark_provisioned(self)
        return self.path

    monkeypatch.setattr(envs.StageEnv, "provision", provision)
    buildable_here(monkeypatch)
    fake = FakePi05Run()
    monkeypatch.setattr(envs.StageEnv, "run", fake)
    return fake


LM_HEAD = "model.paligemma_with_expert.paligemma.lm_head.weight"
# A safetensors file's layout: an 8-byte little-endian header length, the JSON header, the data.
WEIGHT_SHAPES: dict[str, list[int]] = {"model.w": [3, 4], LM_HEAD: [5, 2]}


def safetensors_bytes(shapes: dict[str, list[int]]) -> bytes:
    header: dict[str, Any] = {}
    offset = 0
    for name, shape in shapes.items():
        size = 4 * int(np.prod(shape))
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    text = json.dumps(header).encode()
    return len(text).to_bytes(8, "little") + text + b"\0" * offset


def policy_dir(folder: Path, **config: Any) -> Path:
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps({**CONFIG, **config}), encoding="utf-8")
    (folder / "model.safetensors").write_bytes(safetensors_bytes(WEIGHT_SHAPES))
    for name, data in PROCESSORS.items():
        (folder / name).write_bytes(data)
    return folder


def export(tmp_path: Path, recipes: tuple[str, ...] = ("fp32",), split: bool = True, **config: Any):
    """The export of `recipes`; int4 among them with a split (`--calibration-data`) unless
    `split` is False, which GPTQ needs for int4 to be written at all."""
    model = policy_dir(tmp_path / "policy", **config)
    given = None
    if split and any(vla_litert.gptq_applies(r) for r in recipes):
        given = tmp_path / "data" / "split.json"
        given.parent.mkdir(parents=True, exist_ok=True)
        given.write_text(json.dumps(_SPLIT), encoding="utf-8")
    req = VlaLitertExportRequest(
        model=str(model), output_dir=tmp_path / "out", recipes=recipes, calibration_data=given
    )
    return run_pi05_litert_export(req)


def int4_account() -> dict[str, Any]:
    """What the script answers for int4 GPTQ computed, every weight held by the graphs."""
    return {
        "method": "gptq",
        "episodes": 4,
        "tasks": 1,
        "frames": 40,
        "layers_gptq": 12,
        "layers_rounded": [],
        "off_grid": {
            "prefix": {"ops": [], "in_graph": [], "regex": None, "weights": 0, "not_multiple": 0}
        },
        "bundle_check": dict(_BUNDLE_OK),
    }


def checks(result) -> dict[str, str]:
    every = [*result.checks.checks, *(c for e in result.exports for c in e.checks.checks)]
    return {c.name: c.outcome.value for c in every}


def detail(result, name: str) -> str:
    every = [*result.checks.checks, *(c for e in result.exports for c in e.checks.checks)]
    return next(c.detail for c in every if c.name == name)


# ---------------------------------------------------------------------------
# What the checkpoint is
# ---------------------------------------------------------------------------


def test_a_pi05_policy_is_a_vla_policy_and_a_pi05_one(tmp_path):
    folder = policy_dir(tmp_path / "p")
    assert is_vla_policy(folder) and is_pi05_policy(folder)
    tuned = tmp_path / "t"
    tuned.mkdir()
    (tuned / "litetune.json").write_text(
        json.dumps({"direction": "vla", "policy": "pi05"}), encoding="utf-8"
    )
    assert is_pi05_policy(tuned)
    (tuned / "litetune.json").write_text(
        json.dumps({"direction": "vla", "policy": "groot"}), encoding="utf-8"
    )
    assert not is_pi05_policy(tuned)
    # A record that names no policy: its policy/ folder says.
    (tuned / "litetune.json").write_text(json.dumps({"direction": "vla"}), encoding="utf-8")
    policy_dir(tuned / "policy")
    assert is_pi05_policy(tuned)
    assert not is_pi05_policy(tmp_path / "missing")


@pytest.mark.parametrize(
    ("over", "said"),
    [
        ({"type": "smolvla"}, "not 'pi05'"),
        ({"paligemma_variant": "gemma_300m"}, "paligemma_variant"),
        ({"action_expert_variant": "gemma_2b"}, "action_expert_variant"),
        ({"input_features": {"observation.state": {"type": "STATE"}}}, "no VISUAL"),
        ({"image_resolution": [224, 192]}, "not square"),
        ({"use_visual_memory": True}, "MEM observation memory"),
        ({"use_proprioceptive_memory": True}, "MEM observation memory"),
        ({"rtc_training_max_delay": 4}, "real-time chunking"),
        # PI05Config types it int (configuration_pi05.py:79); anything else is a config problem,
        # not a TypeError from comparing it with 0.
        ({"rtc_training_max_delay": "4"}, "rtc_training_max_delay '4' is not an integer"),
        ({"rtc_training_max_delay": True}, "rtc_training_max_delay True is not an integer"),
        ({"use_relative_actions": True}, "use_relative_actions"),
        ({"use_peft": True}, "PEFT adapter"),
        ({"tokenizer_max_length": None}, "tokenizer_max_length"),
    ],
)
def test_config_refusal_names_what_no_export_has_checked(over, said):
    assert said in (config_refusal({**CONFIG, **over}) or "")


def test_the_libero_checkpoint_config_is_exported_by_both_formats():
    assert config_refusal(CONFIG) is None
    assert vla_convert.config_refusal(CONFIG, "convert litertlm") is None
    refused = {**CONFIG, "use_relative_actions": True}
    assert vla_convert.config_refusal(refused, "convert onnx") == config_refusal(refused)


# ---------------------------------------------------------------------------
# convert litertlm
# ---------------------------------------------------------------------------


def test_four_recipes_publish_four_graphs_each_with_the_interface(tmp_path, run):
    result = export(tmp_path, recipes=("fp32", "fp16", "int8", "int4"))
    assert result.outcome is Outcome.PASSED, [
        (n, v, detail(result, n)) for n, v in checks(result).items() if v != "passed"
    ]
    spec = run.spec
    assert spec["probe_inputs"] == 4 and spec["seed"] == 0
    # GPTQ and its calibration on every core, whatever the parity runs take.
    assert spec["gptq_threads"] == (os.cpu_count() or 1)
    assert [e["name"] for e in spec["recipes"]] == ["fp32", "fp16", "int8", "int4"]
    # SigLIP's MLP (4304 columns) is not divisible by int4's block of 32: GR00T's rule writes such
    # weights int8, per channel.
    assert [g["select"] for g in spec["recipes"][3]["generated"]] == [
        "unaligned_or_vanishing",
        "single_block",
    ]
    caveats = {e.recipe: [c.caveat for c in e.checks.checks if c.caveat] for e in result.exports}
    # int4 by GPTQ on the split given: a plain pass, like the others.
    assert caveats == {"fp32": [], "fp16": [], "int8": [], "int4": []}
    assert spec["calibration"] is not None and spec["recipes"][3]["gptq"] is not None
    for recipe in ("fp32", "fp16", "int8", "int4"):
        folder = tmp_path / "out" / recipe
        assert is_vla_litert_folder(folder)
        record = json.loads((folder / CONVERT_RECORD_NAME).read_text(encoding="utf-8"))
        assert record["policy"] == "pi05" and record["format"] == "litert"
        assert record["schema"] == vla_pi05.SCHEMA
        assert record["environment"]["name"] == "vla-pi05"
        assert groot_graph_files(record) == [f"{g}.tflite" for g in GRAPHS]
        for name in (*GRAPH_FILES.values(), *PROCESSORS):
            assert name in record["files"], name
        iface = record["interface"]
        assert iface["width"] == WIDTH and iface["prefix_length"] == PREFIX
        assert iface["empty_cameras"] == EMPTY and iface["cameras"] == CAMERAS
        assert [e["role"] for e in iface["graphs"]["head"]["inputs"]] == [
            "keys",
            "values",
            "pad_mask",
            "offset",
            "noise",
        ]
        assert "never cut" in iface["host"]["preprocess"]
        assert "not encoded" in iface["host"]["images"]
        assert {p["name"] for p in record["patches"]["applied"]} == {
            p["name"] for p in vla_pi05.PATCHES
        }
        assert record["peak_rss_bytes"] == 21 * 2**30
        assert record["verified"] is False
        assert str(tmp_path) not in (folder / CONVERT_RECORD_NAME).read_text(encoding="utf-8")
    assert result.as_dict()["peak_rss_bytes"] == 21 * 2**30
    assert not any(p.name.startswith(".vla-litert") for p in (tmp_path / "out").iterdir())


# A tune output as `tune` writes one for π0.5: litetune.json naming the base by the tuning
# machine's path, and the policy whose preprocessor names the tokenizer LeRobot saved into it as
# a processor artifact (lerobot 0.7.1 processor/pipeline.py: "artifacts": {"tokenizer_name":
# "tokenizer"}), which LeRobot resolves to this machine's path when it loads the policy.
TUNED_PREPROCESSOR = {
    "name": "policy_preprocessor",
    "steps": [
        {
            "registry_name": "tokenizer_processor",
            "config": {"max_length": 200, "tokenizer_name": "tokenizer"},
            "artifacts": {"tokenizer_name": "tokenizer"},
        },
        {"registry_name": "normalizer_processor", "config": {}, "state_file": PRE_STATS},
    ],
}
TUNED_TOKENIZER_FILES = ("tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json")


def tune_output(folder: Path) -> Path:
    policy = policy_dir(folder / "policy")
    (policy / "policy_preprocessor.json").write_text(json.dumps(TUNED_PREPROCESSOR), "utf-8")
    (policy / "tokenizer").mkdir()
    for name in TUNED_TOKENIZER_FILES:
        (policy / name).write_text("{}", encoding="utf-8")
    record = {"direction": "vla", "policy": "pi05", "base_model": "/home/lt/s/hf/v044"}
    (folder / "litetune.json").write_text(json.dumps(record), encoding="utf-8")
    return folder


def tuned_interface(script_names: str) -> dict[str, Any]:
    """The interface the script answers for a tune output: the tokenizer by its folder in the
    policy (`tokenizer_reference`), or, as before the fix, by the path LeRobot resolved."""
    named = {"tokenizer": script_names, "tokenizer_source": "folder"}
    return {**json.loads(json.dumps(RAW)), **named}


def test_a_tune_output_converts_to_a_folder_that_carries_its_tokenizer(tmp_path, run):
    tuned = tune_output(tmp_path / "tuned")
    run.interface = tuned_interface("tokenizer")
    req = VlaLitertExportRequest(model=str(tuned), output_dir=tmp_path / "out", recipes=("fp32",))
    result = run_pi05_litert_export(req)
    assert result.outcome is Outcome.PASSED, [
        (n, v, detail(result, n)) for n, v in checks(result).items() if v != "passed"
    ]
    folder = tmp_path / "out" / "fp32"
    text = (folder / CONVERT_RECORD_NAME).read_text(encoding="utf-8")
    assert str(tmp_path) not in text and "/home/lt" not in text
    record = json.loads(text)
    assert record["interface"]["tokenizer"] == "tokenizer"
    assert record["interface"]["tokenizer_source"] == "folder"
    assert record["interface"]["tokenizer_fingerprint"] == TOKENIZER_FINGERPRINT
    for name in TUNED_TOKENIZER_FILES:
        assert (folder / name).is_file() and name in record["files"], name
    assert vla_pi05.TOKENIZER_IN_FOLDER.format(name="tokenizer") in record["limitations"]
    assert vla_pi05.TOKENIZER_MODEL not in record["limitations"]
    # verify's loader reads the published folder as it is.
    served = vla_pi05.pi05_graphs(folder, record["interface"], "cpu")
    assert isinstance(served, dict), served


def test_a_tune_outputs_tokenizer_named_by_a_local_path_stops_before_publishing(tmp_path, run):
    # What the A100 run's convert wrote (2026-12-25): the path LeRobot resolved the artifact to.
    tuned = tune_output(tmp_path / "tuned")
    run.interface = {**tuned_interface("x"), "tokenizer": "/home/lt/s/run/tuned/policy/tokenizer"}
    run.interface["tokenizer_source"] = "hub"
    req = VlaLitertExportRequest(model=str(tuned), output_dir=tmp_path / "out", recipes=("fp32",))
    result = run_pi05_litert_export(req)
    assert checks(result)["vla litert export"] == "could_not_check"
    assert "neither a Hub id" in detail(result, "vla litert export")
    assert not (tmp_path / "out" / "fp32").exists()


def test_non_finite_chained_actions_fail_the_recipe(tmp_path, run):
    run.e2e_over["fp32"] = {"finite": False}
    result = export(tmp_path)
    assert checks(result)["vla litert parity fp32 end to end"] == "failed"
    assert not (tmp_path / "out" / "fp32").exists()


@pytest.mark.parametrize(
    ("raw", "outcome"),
    [
        # The normalized chunk can be finite while the postprocessor's robot units are not
        # (a zero std, an inf in the stats): the actions a robot would get.
        ({"finite": False}, "failed"),
        ({"max_abs": float("nan")}, "failed"),
        ({"reference_finite": False}, "could_not_check"),
    ],
)
def test_non_finite_actions_in_robot_units_stop_the_recipe(tmp_path, run, raw, outcome):
    run.e2e_over["int8"] = {"raw": {**parity_block(), **raw}}
    result = export(tmp_path, recipes=("int8",))
    name = "vla litert parity int8 end to end"
    assert checks(result)[name] == outcome
    assert "robot units" in detail(result, name)
    assert not (tmp_path / "out" / "int8").exists()


def test_an_fp32_chain_with_a_nan_cosine_fails(tmp_path, run):
    run.e2e_over["fp32"] = {"cosine": float("nan")}
    result = export(tmp_path)
    name = "vla litert parity fp32 end to end"
    assert checks(result)[name] == "failed"
    assert "cosine" in detail(result, name)


@pytest.mark.parametrize(
    ("recipe", "mean_abs", "outcome"),
    [
        # 2.4e-6 of the mean |action| is what fp32 measured on v044; 4e-4 still is the policy.
        ("fp32", 0.3 * 2.4e-6, "passed"),
        ("fp32", 0.3 * 4e-4, "passed"),
        # A sign flipped in the prefix mask moves the chain by percent, not by parts per million.
        ("fp32", 0.3 * 2e-3, "failed"),
        # int8 is recorded, not held to fp32's bound.
        ("int8", 0.3 * 0.19, "passed"),
    ],
)
def test_fp32_fails_when_its_chain_is_not_the_policys_function(
    tmp_path, run, recipe, mean_abs, outcome
):
    run.e2e_over[recipe] = {"mean_abs": mean_abs}
    result = export(tmp_path, recipes=(recipe,))
    name = f"vla litert parity {recipe} end to end"
    assert checks(result)[name] == outcome
    if outcome == "failed":
        assert "of the mean |action|, over 0.001" in detail(result, name)
        assert not (tmp_path / "out" / recipe).exists()


def test_an_fp32_chain_without_a_reference_magnitude_fails(tmp_path, run):
    run.e2e_over["fp32"] = {"reference_mean_abs": 0.0}
    result = export(tmp_path)
    assert checks(result)["vla litert parity fp32 end to end"] == "failed"


def test_a_stopped_recipe_is_a_failed_build_and_the_others_publish(tmp_path, run):
    run.recipe_answer["int4"] = {"ok": False, "phase": "quantize", "reason": "boom"}
    result = export(tmp_path, recipes=("fp32", "int4"))
    assert checks(result)["vla litert build int4"] == "failed"
    assert (tmp_path / "out" / "fp32").is_dir() and not (tmp_path / "out" / "int4").exists()


def test_an_interface_whose_prefix_does_not_add_up_stops_the_export(tmp_path, run):
    run.interface["prefix_length"] = PREFIX - 1
    result = export(tmp_path)
    assert checks(result)["vla litert export"] == "could_not_check"
    assert "not 3 cameras x 256 + 200" in detail(result, "vla litert export")


def test_the_interface_records_the_checkpoints_horizon_and_the_closed_loops():
    for block in (
        interface_block({**RAW, "n_action_steps": 50}, SIGNATURES),
        vla_pi05_onnx_interface({**RAW, "n_action_steps": 50}),
    ):
        assert block["n_action_steps"] == 50
        assert block["closed_loop_n_action_steps"] == vla_verify.PI05_ACTION_STEPS == 10
        assert "closed_loop_n_action_steps" in json.dumps(block["host"])


def vla_pi05_onnx_interface(raw: dict[str, Any]) -> dict[str, Any]:
    from test_vla_pi05_onnx import SIGNATURES as ONNX_SIGNATURES

    from litetune import vla_pi05_onnx

    return vla_pi05_onnx.interface_block(raw, ONNX_SIGNATURES)


def test_processors_that_normalise_unlike_the_config_stop_the_export(tmp_path, run):
    run.interface["normalization"] = {"ACTION": "QUANTILES", "STATE": "QUANTILES"}
    result = export(tmp_path)
    assert checks(result)["vla litert export"] == "could_not_check"
    said = detail(result, "vla litert export")
    assert "normalise differently" in said and "QUANTILES" in said


@pytest.mark.parametrize(
    ("field", "value", "said"),
    [
        (
            "postprocessor_normalization",
            {"ACTION": "QUANTILES"},
            "ACTION: QUANTILES against MEAN_STD",
        ),
        ("normalization", {"STATE": "MEAN_STD", "VISUAL": "MEAN_STD"}, "VISUAL: MEAN_STD against"),
        ("postprocessor_normalization", {"STATE": "MEAN_STD"}, "does not unnormalize the action"),
        # The state reaches the prompt as bins of its normalised value: a preprocessor that
        # leaves it out would bin the raw state, which the comparison above cannot see.
        (
            "normalization",
            {"ACTION": "MEAN_STD", "VISUAL": "IDENTITY"},
            "does not normalise the state",
        ),
    ],
)
def test_each_processor_is_held_to_the_config_on_the_types_it_handles(field, value, said):
    raw = {**RAW, field: value}
    assert said in (vla_pi05.raw_interface_problem(raw) or "")


def test_a_postprocessor_that_handles_only_the_action_agrees_with_the_config():
    # The postprocessor's ACTION is the config's; STATE and VISUAL are not its to normalise. A
    # type the config leaves out is IDENTITY, as in LeRobot's normalizer.
    raw = {
        **RAW,
        "normalization": {"ACTION": "MEAN_STD", "STATE": "MEAN_STD", "VISUAL": "IDENTITY"},
        "postprocessor_normalization": {"ACTION": "MEAN_STD"},
        "config_normalization": {"ACTION": "MEAN_STD", "STATE": "MEAN_STD"},
    }
    assert vla_pi05.raw_interface_problem(raw) is None


def test_the_interface_records_the_processors_normalization_not_the_configs():
    import enum
    import types

    class Kind(enum.Enum):
        STATE = "STATE"
        ACTION = "ACTION"
        VISUAL = "VISUAL"

    class Mode(enum.Enum):
        QUANTILES = "QUANTILES"
        MEAN_STD = "MEAN_STD"

    def feature(kind: Kind) -> Any:
        return types.SimpleNamespace(type=kind)

    def normalizer(norm_map: dict[Any, Any], *kinds: Kind) -> Any:
        return types.SimpleNamespace(
            norm_map=norm_map, features={f"f{i}": feature(k) for i, k in enumerate(kinds)}
        )

    ns = _namespace(ps.LOADER_SOURCE + ps.GRAPHS_SOURCE)
    every = {Kind.STATE: Mode.MEAN_STD, Kind.ACTION: Mode.QUANTILES}
    # The types the step handles, each at its mode or IDENTITY; the rest of norm_map is not its.
    assert ns["processor_normalization"](
        types.SimpleNamespace(steps=[types.SimpleNamespace(), normalizer(every, Kind.ACTION)])
    ) == {"ACTION": "QUANTILES"}
    assert ns["processor_normalization"](
        types.SimpleNamespace(steps=[normalizer(every, Kind.STATE, Kind.VISUAL)])
    ) == {"STATE": "MEAN_STD", "VISUAL": "IDENTITY"}
    with pytest.raises(RuntimeError, match="2 normalizing steps"):
        ns["processor_normalization"](
            types.SimpleNamespace(steps=[normalizer(every, Kind.STATE)] * 2)
        )
    with pytest.raises(RuntimeError, match="handles no feature"):
        ns["processor_normalization"](types.SimpleNamespace(steps=[normalizer(every)]))

    # pi05_interface records each processor's own map, and the config's apart from them.
    ns["camera_shape"] = lambda feature: [3, 224, 224]
    tokenizer = type("TokenizerProcessorStep", (), {})()
    tokenizer.tokenizer_name = "google/paligemma-3b-pt-224"
    tokenizer.input_tokenizer = _FingerprintedTokenizer(VOCAB)
    tokenizer.input_tokenizer.pad_token_id = 0
    pre = types.SimpleNamespace(
        steps=[tokenizer, normalizer({Kind.STATE: Mode.QUANTILES}, Kind.STATE)]
    )
    post = types.SimpleNamespace(steps=[normalizer({Kind.ACTION: Mode.MEAN_STD}, Kind.ACTION)])
    shaped = types.SimpleNamespace(shape=(8,))
    config = types.SimpleNamespace(
        robot_state_feature=shaped,
        action_feature=shaped,
        image_features={"cam": None},
        image_resolution=(224, 224),
        max_state_dim=32,
        max_action_dim=32,
        chunk_size=50,
        n_action_steps=50,
        num_inference_steps=10,
        normalization_mapping={"ACTION": "IDENTITY"},
    )
    layer = types.SimpleNamespace(self_attn=types.SimpleNamespace(head_dim=256))
    model = types.SimpleNamespace(
        paligemma_with_expert=types.SimpleNamespace(
            gemma_expert=types.SimpleNamespace(model=types.SimpleNamespace(layers=[layer])),
            paligemma=types.SimpleNamespace(
                config=types.SimpleNamespace(text_config=types.SimpleNamespace(hidden_size=2048))
            ),
        )
    )
    lay = {
        "camera_order": ["cam"],
        "cameras": ["cam"],
        "empty_cameras": [],
        "width": 200,
        "tokens_per_image": 256,
        "prefix_length": 456,
    }
    got = ns["pi05_interface"](
        types.SimpleNamespace(config=config, model=model), pre, lay, post, "/policy"
    )
    assert got["normalization"] == {"STATE": "QUANTILES"}
    assert got["postprocessor_normalization"] == {"ACTION": "MEAN_STD"}
    assert got["config_normalization"] == {"ACTION": "IDENTITY"}
    assert got["tokenizer"] == "google/paligemma-3b-pt-224"
    assert got["tokenizer_source"] == "hub"
    assert got["tokenizer_fingerprint"] == ns["tokenizer_fingerprint"](tokenizer.input_tokenizer)
    # Its STATE-typed feature is not named observation.state, the key the prompt reads.
    assert got["state_feature"] is None

    # The state as LeRobot's tokenizer step reads it: by its key, at its type's mode.
    def state_normalizer(features: dict[str, Kind]) -> Any:
        norm_map = {Kind.STATE: Mode.QUANTILES, Kind.ACTION: Mode.MEAN_STD}
        named = {key: feature(kind) for key, kind in features.items()}
        return types.SimpleNamespace(norm_map=norm_map, features=named)

    def state_of(features: dict[str, Kind]) -> Any:
        return ns["state_normalization"](types.SimpleNamespace(steps=[state_normalizer(features)]))

    assert state_of({"observation.state": Kind.STATE}) == {
        "key": "observation.state",
        "type": "STATE",
        "mode": "QUANTILES",
    }
    assert state_of({"observation.state": Kind.ACTION})["type"] == "ACTION"
    assert state_of({"observation.robot_state": Kind.STATE}) is None


def test_a_tune_outputs_tokenizer_is_named_by_its_folder_in_the_policy(tmp_path):
    # LeRobot saves a tuned policy's tokenizer into it and resolves the artifact to this
    # machine's path when it loads the policy; the folder names it relative to the policy, the
    # folder `convert` copies with the processor files. A Hub id stays a Hub id.
    import types

    ns = _namespace(ps.LOADER_SOURCE)
    policy = tmp_path / "tuned" / "policy"
    (policy / "tokenizer").mkdir(parents=True)

    def step(name: str) -> Any:
        return types.SimpleNamespace(tokenizer_name=name)

    assert ns["tokenizer_reference"](step(str(policy / "tokenizer")), str(policy)) == {
        "tokenizer": "tokenizer",
        "tokenizer_source": "folder",
    }
    assert ns["tokenizer_reference"](step("google/paligemma-3b-pt-224"), str(policy)) == {
        "tokenizer": "google/paligemma-3b-pt-224",
        "tokenizer_source": "hub",
    }
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    with pytest.raises(RuntimeError, match="outside the policy") as raised:
        ns["tokenizer_reference"](step(str(elsewhere)), str(policy))
    assert str(tmp_path) not in str(raised.value)
    with pytest.raises(RuntimeError, match="names no tokenizer"):
        ns["tokenizer_reference"](step(None), str(policy))


@pytest.mark.parametrize(
    ("over", "files", "said"),
    [
        ({}, (), None),
        ({"tokenizer": "tokenizer", "tokenizer_source": "folder"}, ("tokenizer/a.json",), None),
        (
            {"tokenizer": "tokenizer", "tokenizer_source": "folder"},
            ("policy_preprocessor.json",),
            "processor files do not declare",
        ),
        ({"tokenizer": "/home/lt/s/run/tuned/policy/tokenizer"}, (), "neither a Hub id"),
        ({"tokenizer": "C:\\tuned\\tokenizer"}, (), "neither a Hub id"),
        (
            {"tokenizer": "/abs/tokenizer", "tokenizer_source": "folder"},
            ("/abs/tokenizer/a.json",),
            "do not declare",
        ),
        ({"tokenizer_source": "disk"}, (), "tokenizer_source"),
        ({"tokenizer_fingerprint": None}, (), "tokenizer_fingerprint"),
        ({"tokenizer_fingerprint": "AB" * 32}, (), "tokenizer_fingerprint"),
        ({"tokenizer": ""}, (), "names no tokenizer"),
    ],
)
def test_a_folder_names_its_tokenizer_by_hub_id_or_a_folder_it_carries(over, files, said):
    problem = vla_pi05.tokenizer_problem({**RAW, **over}, files)
    assert problem is None if said is None else said in (problem or ""), problem
    assert "no interface" in (vla_pi05.tokenizer_problem(None, files) or "")


@pytest.mark.parametrize(
    ("state", "said"),
    [
        ({"key": "observation.state", "type": "STATE", "mode": "MEAN_STD"}, None),
        # A preprocessor whose STATE feature is named otherwise: the prompt's state, read by
        # observation.state, is not normalised.
        (None, "does not normalise observation.state"),
        ({"key": "observation.robot_state", "type": "STATE", "mode": "MEAN_STD"}, "does not"),
        ({"key": "observation.state", "type": "ACTION", "mode": "MEAN_STD"}, "types"),
        ({"key": "observation.state", "type": "STATE", "mode": "QUANTILES"}, "normalises"),
    ],
)
def test_the_state_the_prompt_carries_is_normalised_by_its_key(state, said):
    problem = vla_pi05.state_problem({**RAW, "state_feature": state})
    assert problem is None if said is None else said in (problem or ""), problem
    assert "no interface" in (vla_pi05.state_problem(None) or "")


def test_an_export_whose_preprocessor_does_not_normalise_observation_state_stops(tmp_path, run):
    run.interface["state_feature"] = None
    result = export(tmp_path)
    assert checks(result)["vla litert export"] == "could_not_check"
    assert "observation.state" in detail(result, "vla litert export")
    assert not (tmp_path / "out" / "fp32").exists()


def test_litert_holds_fp32_to_its_mean_alone_and_onnx_to_a_finite_cosine():
    block = {"mean_abs": 0.3 * 1e-6, "reference_mean_abs": 0.3}
    assert vla_pi05.fp32_problem("fp32", block) is None
    assert vla_pi05.fp32_problem("fp32", {**block, "cosine": None}) is None
    for cosine in ({}, {"cosine": None}, {"cosine": float("nan")}, {"cosine": "1"}):
        problem = vla_pi05.fp32_problem("fp32", {**block, **cosine}, cosine_required=True)
        assert "not a finite number" in (problem or ""), cosine
    assert vla_pi05.fp32_problem("fp32", {**block, "cosine": 1.0}, cosine_required=True) is None
    assert vla_pi05.fp32_problem("int8", block, cosine_required=True) is None
    # "none" is fp32 by another name, and held to the same bound.
    far = {"mean_abs": 0.3 * 2e-3, "reference_mean_abs": 0.3}
    assert "not the policy's function" in (vla_pi05.fp32_problem("none", far) or "")
    assert "not the policy's function" in (vla_pi05.fp32_problem("fp32", far) or "")


def _layout_record(cams: int, masks: list[bool]) -> dict[str, Any]:
    width, per_image = 4, 2
    pad = np.ones((1, cams * per_image + width), bool)
    return {
        "tokens": np.zeros((1, width)),
        "image_embs": [np.zeros((1, per_image, 8))] * cams,
        "images": [None] * cams,
        "prefix_embs": np.zeros((1, cams * per_image + width, 8)),
        "pad": pad,
        "positions": np.cumsum(pad, axis=1) - 1,
        "img_masks": [np.array([m]) for m in masks],
    }


def test_the_layout_holds_the_cameras_in_lerobots_prefix_order():
    import types

    # PI05Pytorch._preprocess_images (modeling_pi05.py:1369-1370): the cameras in the batch in
    # config.image_features order, then the missing ones, which LeRobot masks.
    ns = _namespace(ps.LOADER_SOURCE + ps.GRAPHS_SOURCE)
    ns["torch_positions"] = lambda pad: np.cumsum(pad, axis=1) - 1
    keys = [
        "observation.images.wrist",
        "observation.images.empty_camera_0",
        "observation.images.top",
    ]
    config = types.SimpleNamespace(
        image_features=dict.fromkeys(keys),
        empty_cameras=1,
        chunk_size=50,
        max_action_dim=32,
        num_inference_steps=10,
    )
    policy = types.SimpleNamespace(config=config)
    lay = ns["layout"](policy, [_layout_record(3, [True, True, False])] * 2)
    assert lay["camera_order"] == [keys[0], keys[2], keys[1]]
    assert lay["cameras"] == [keys[0], keys[2]] and lay["empty_cameras"] == [keys[1]]
    with pytest.raises(ValueError, match="image masks"):
        ns["layout"](policy, [_layout_record(3, [False, True, True])])


def test_an_interface_with_an_empty_camera_first_is_not_served(tmp_path, run):
    run.interface["camera_keys"] = [*EMPTY, *CAMERAS]
    result = export(tmp_path)
    assert "present cameras first" in detail(result, "vla litert export")


def test_an_export_that_stops_at_the_policy_is_a_failure_not_the_environment(tmp_path, run):
    run.answer = {"ok": False, "phase": "export", "reason": "Lowering not found", "versions": {}}
    assert checks(export(tmp_path))["vla litert export"] == "failed"
    run.answer = {"ok": False, "phase": "import", "reason": "no torch", "versions": {}}
    assert checks(export(tmp_path / "again"))["vla litert export"] == "could_not_check"


def test_a_memory_policy_is_refused_before_anything_runs(tmp_path, run):
    result = export(tmp_path, use_visual_memory=True)
    assert checks(result) == {"vla litert request": "could_not_check"}
    assert run.calls == []


@pytest.mark.parametrize("recipes", [("int4",), ("fp16", "int4")])
def test_calibration_data_that_is_not_a_split_stops_before_anything_runs(tmp_path, run, recipes):
    """A split the user gave that cannot be read is their error: the run stops before any
    recipe, fp16 included (the owner's decision; `--help` says so)."""
    model = policy_dir(tmp_path / "policy")
    req = VlaLitertExportRequest(
        model=str(model),
        output_dir=tmp_path / "out",
        recipes=recipes,
        calibration_data=tmp_path / "split.json",
    )
    result = run_pi05_litert_export(req)
    assert "is not a VLA split" in detail(result, "vla litert request") and run.calls == []
    assert result.exports == [] and not (tmp_path / "out" / "fp16").exists()


def test_calibration_data_without_int4_is_refused_rather_than_ignored(tmp_path, run):
    model = policy_dir(tmp_path / "policy")
    req = VlaLitertExportRequest(
        model=str(model),
        output_dir=tmp_path / "out",
        recipes=("fp16",),
        calibration_data=tmp_path / "split.json",
    )
    result = run_pi05_litert_export(req)
    assert "none of fp16 is int4" in detail(result, "vla litert request") and run.calls == []


def test_the_cli_routes_a_pi05_policy_to_its_own_export(tmp_path, run, capsys):
    model = policy_dir(tmp_path / "policy")
    argv = ["convert", "litertlm", "--model", str(model), "--output-dir", str(tmp_path / "out")]
    code = cli.main([*argv, "--recipe", "fp32", "--json"])
    assert code == 0
    assert run.calls and run.calls[-1]["timeout"] == vla_pi05.DEFAULT_TIMEOUT_S
    assert json.loads(capsys.readouterr().out)["schema"] == vla_pi05.SCHEMA
    split = tmp_path / "split.json"
    split.write_text("{}", encoding="utf-8")
    code = cli.main(
        [*argv[:-1], str(tmp_path / "o2"), "--recipe", "int4", "--calibration-data", str(split)]
    )
    # The split reaches π0.5's own export, which reads it for GPTQ and refuses this one.
    assert code != 0 and len(run.calls) == 1
    assert "is not a VLA split" in capsys.readouterr().err


def test_npu_is_refused_for_a_pi05_policy():
    said = vla_npu.request_problem(("QCS8275",), (), groot=False, pi05=True)
    assert said is not None and "π0.5" in said
    with pytest.raises(vla_npu.VlaNpuError):
        vla_npu.VlaNpuRequest(model="m", output_dir=Path("o"), socs=("QCS8275",), pi05=True)


def test_interface_block_gives_every_graph_input_its_role():
    block = interface_block(RAW, SIGNATURES)
    assert block["order"] == list(GRAPHS)
    assert block["graphs"]["prefix"]["outputs"][1]["role"] == "values"
    assert block["graphs"]["vision"]["calls"] == "once per present camera"
    assert "cumsum(pad_mask) - 1" in block["host"]["position_ids"]


# ---------------------------------------------------------------------------
# The scripts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "source"),
    [
        ("vla_pi05_litert_export.py", PI05_EXPORT_SCRIPT),
        ("vla_pi05_offline.py", OFFLINE_SCRIPT),
        ("vla_pi05_closed_loop.py", vla_verify.PI05_CLOSED_LOOP_SCRIPT),
        ("vla_train_script.py", vla_tune._VLA_TRAIN_SCRIPT),
    ],
    ids=lambda value: value if isinstance(value, str) and value.endswith(".py") else "",
)
def test_every_global_a_pi05_script_reads_is_defined(name, source):
    compile(source, name, "exec")
    assert _undefined_globals(source, name) == set()


def test_the_loader_source_is_shared_by_the_export_verify_and_tune_scripts():
    for source in (PI05_EXPORT_SCRIPT, PI05_CANDIDATE_SOURCE, vla_tune._VLA_TRAIN_SCRIPT):
        assert LOADER_SOURCE in source


def test_the_export_script_answers_when_it_cannot_import_the_toolchain(tmp_path):
    script = tmp_path / SCRIPT_NAME
    script.write_text(PI05_EXPORT_SCRIPT, encoding="utf-8")
    spec = {
        "policy": str(tmp_path),
        "float_dir": str(tmp_path / "f"),
        "recipes": [],
        "probe_inputs": 1,
        "seed": 0,
        "threads": 1,
        "answer": str(tmp_path / "answer.json"),
    }
    (tmp_path / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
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
    assert (tmp_path / "answer.json").is_file(), (proc.returncode, proc.stderr[-2000:])
    answer = json.loads((tmp_path / "answer.json").read_text(encoding="utf-8"))
    assert proc.returncode == 0
    assert answer["ok"] is False and answer["phase"] == "import"
    assert set(answer["versions"]) >= {"lerobot", "torch", "litert-torch"}
    # The resource module, which reads it, is not on Windows.
    assert (
        answer["peak_rss_bytes"] is None
        if sys.platform == "win32"
        else answer["peak_rss_bytes"] > 0
    )


def _namespace(source: str) -> dict[str, Any]:
    namespace: dict[str, Any] = {"__name__": "pi05_test"}
    exec(compile(source, "<pi05>", "exec"), namespace)
    return namespace


_REFUSED = (
    "class Refused(Exception):\n    def __init__(self, m, r):\n"
    "        super().__init__(m)\n        self.refusal = r\n"
)


class FakeGraphs:
    """Stand-ins for the compiled graphs: record each call, answer with fixed arrays."""

    def __init__(self) -> None:
        self.given: dict[str, list[list[np.ndarray]]] = {}

    def __call__(self, g: str, *arrays: Any) -> list[np.ndarray]:
        self.given.setdefault(g, []).append([np.asarray(a) for a in arrays])
        if g == "embed":
            return [np.full((1, WIDTH, 4), 2.0, np.float32)]
        if g == "vision":
            return [np.ones((1, PER, 4), np.float32)]
        if g == "prefix":
            return [np.zeros((2, PREFIX, 3), np.float32), np.zeros((2, PREFIX, 3), np.float32)]
        if g == "step":
            return [np.ones((1, 50, 32), np.float32)]
        return [np.full((1, 50, 32), 0.5, np.float32)]


def candidate(graphs: FakeGraphs, kind: str = "litert") -> tuple[Any, Any]:
    ns = _namespace(_REFUSED + PI05_CANDIDATE_SOURCE)
    cand = object.__new__(ns["Pi05Candidate"])
    cand.np = np
    cand.kind = kind
    cand.width, cand.per, cand.hidden, cand.cameras = WIDTH, PER, 4, 3
    # convert.json's camera_keys with its present cameras first: image, image2, then the empty one.
    cand.keeps = [True, True, False]
    cand.chunk, cand.max_action_dim, cand.steps = 50, 32, 10
    cand._run = graphs
    return cand, ns


def observation(n: int = 30) -> tuple[list[np.ndarray], list[bool], np.ndarray, np.ndarray]:
    images = [np.full((1, 3, 224, 224), i, np.float32) for i in (1, 2, -1)]
    tokens = np.zeros((1, WIDTH), np.int64)
    masks = np.zeros((1, WIDTH), bool)
    masks[0, :n] = True
    return images, [True, True, False], tokens, masks


def test_the_candidate_skips_the_empty_camera_and_builds_the_prefix_as_convert_json_says():
    graphs = FakeGraphs()
    cand, _ = candidate(graphs)
    images, keeps, tokens, masks = observation(30)
    pred = cand.run(images, keeps, tokens, masks, np.zeros((1, 50, 32), np.float32))
    assert pred.shape == (1, 50, 32)
    # The vision graph runs once per present camera, never on the empty one.
    assert [call[0][0, 0, 0, 0] for call in graphs.given["vision"]] == [1.0, 2.0]
    embs, pad, pos = graphs.given["prefix"][0]
    assert embs.shape == (1, PREFIX, 4)
    assert (embs[0, :512] == 1).all() and (embs[0, 512:768] == 0).all()
    assert (embs[0, 768:] == 2).all()
    assert pad[0, :512].sum() == 512 and pad[0, 512:768].sum() == 0
    assert pad[0, 768:].sum() == 30
    assert pos[0, 511] == 511 and pos[0, 768] == 512 and pos.dtype == np.float32
    offset = graphs.given["head"][0][3]
    assert offset.tolist() == [542.0]


def test_the_onnx_candidate_runs_lerobots_euler_loop_on_the_host():
    graphs = FakeGraphs()
    cand, _ = candidate(graphs, kind="onnx")
    images, keeps, tokens, masks = observation(10)
    pred = cand.run(images, keeps, tokens, masks, np.zeros((1, 50, 32), np.float32))
    times = [float(call[1][0]) for call in graphs.given["step"]]
    assert times == pytest.approx([1.0 - k / 10 for k in range(10)])
    # x + dt * v with v = 1 ten times from 0: -1.
    assert pred == pytest.approx(np.full((1, 50, 32), -1.0))


class _NarrowStep(FakeGraphs):
    """A step graph whose velocity is one action wide: it would broadcast over the chunk."""

    def __call__(self, g: str, *arrays: Any) -> list[np.ndarray]:
        if g == "step":
            super().__call__(g, *arrays)
            return [np.ones((1, 1, 32), np.float32)]
        return super().__call__(g, *arrays)


def test_the_onnx_candidate_refuses_a_velocity_narrower_than_the_chunk():
    cand, _ = candidate(_NarrowStep(), kind="onnx")
    images, keeps, tokens, masks = observation(10)
    with pytest.raises(ValueError, match=r"velocity of shape \(1, 1, 32\)"):
        cand.run(images, keeps, tokens, masks, np.zeros((1, 50, 32), np.float32))


def test_the_candidate_refuses_an_observation_missing_a_camera_the_export_takes():
    # LeRobot pads a camera the batch lacks with -1 and a False mask (modeling_pi05.py
    # _preprocess_images), so a missing wrist camera still reaches the model as three images:
    # the image, then two masked ones. Only the masks show it.
    graphs = FakeGraphs()
    cand, _ = candidate(graphs)
    images, _, tokens, masks = observation()
    with pytest.raises(RuntimeError, match="cameras"):
        cand.run(images, [True, False, False], tokens, masks, np.zeros((1, 50, 32), np.float32))
    assert "vision" not in graphs.given


def test_the_candidate_refuses_a_prompt_wider_than_the_export():
    cand, ns = candidate(FakeGraphs())
    images, keeps, _, _ = observation()
    wide = np.zeros((1, WIDTH + 1))
    with pytest.raises(ns["Refused"]) as caught:
        cand.run(images, keeps, wide, wide, np.zeros((1, 50, 32)))
    assert caught.value.refusal["kind"] == "width"
    with pytest.raises(RuntimeError, match="2 cameras"):
        cand.run(images[:2], keeps[:2], np.zeros((1, WIDTH)), np.zeros((1, WIDTH)), None)


class _Tokenizer:
    def __call__(self, text, truncation=None, padding=None, **kw):
        assert truncation is False
        return {"input_ids": text.split()}


class _Step:
    max_length = 6

    def __init__(self) -> None:
        self.input_tokenizer = _Tokenizer()
        self.cut: list[str] = []

    def _tokenize_text(self, text):
        self.cut.append(text)
        return {"input_ids": text}


def test_a_prompt_the_tokenizer_would_cut_is_refused_on_both_paths(monkeypatch):
    import types

    module = types.ModuleType("lerobot.processor.tokenizer_processor")
    module.TokenizerProcessorStep = _Step
    for name in ("lerobot", "lerobot.processor"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "lerobot.processor.tokenizer_processor", module)
    monkeypatch.setattr(_Step, "_tokenize_text", _Step._tokenize_text)
    ns = _namespace(_REFUSED + PI05_CANDIDATE_SOURCE)
    step = _Step()
    seen = ns["pi05_refuse_truncation"](type("Pre", (), {"steps": [step]})())
    step._tokenize_text("a b c")
    assert seen["longest"] == 3 and step.cut == ["a b c"]
    with pytest.raises(ns["Pi05Truncated"]):
        step._tokenize_text("a b c d e f g")
    ns["pi05_refuse_truncation_everywhere"]()
    other = _Step()
    with pytest.raises(ns["Refused"]) as caught:
        other._tokenize_text(["a b", "a b c d e f g"])
    assert caught.value.refusal == {"kind": "width", "width": 6, "tokens": 7}


def test_the_listing_counts_a_prompt_with_its_widest_state():
    ns = _namespace(_REFUSED + PI05_CANDIDATE_SOURCE)
    # The listing finds the step by its class name.
    tokenizer_step = type("TokenizerProcessorStep", (), {"input_tokenizer": _Tokenizer()})()
    pre = type("Pre", (), {"steps": [tokenizer_step]})()
    config = type("Config", (), {"robot_state_feature": type("F", (), {"shape": (8,)})()})()
    # Split on whitespace: "Task:", the 3 words, "State:", the 8 bins ("255;" last), "Action:".
    assert ns["pi05_prompt_tokens"](pre, config, "pick_the bowl\n") == 1 + 3 + 1 + 8 + 1


class _FakePolicy:
    """PI05Policy as the loader drives it; load_state_dict checks keys as torch's does."""

    keys = {"model.a", "model.b"}

    def __init__(self, config: Any, **kw: Any) -> None:
        self.config = config

    def _convert_openpi_state_dict(self, state: dict[str, Any]) -> dict[str, Any]:
        return dict(state)

    def load_state_dict(self, state: dict[str, Any], strict: bool = True) -> Any:
        missing, unexpected = self.keys - set(state), set(state) - self.keys
        if strict and (missing or unexpected):
            raise RuntimeError(f"Missing key(s) in state_dict: {sorted(missing)}")
        return missing, unexpected

    def eval(self) -> _FakePolicy:
        return self

    def to(self, *a: Any) -> _FakePolicy:
        return self


def _loader(monkeypatch, state: dict[str, Any], source: str = LOADER_SOURCE) -> dict[str, Any]:
    import contextlib
    import types

    def module(name: str, **attrs: Any) -> None:
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        monkeypatch.setitem(sys.modules, name, m)

    config = types.SimpleNamespace()
    pretrained = types.SimpleNamespace(from_pretrained=lambda *a, **k: config)
    for name in ("lerobot", "lerobot.policies", "lerobot.configs", "safetensors", "transformers"):
        module(name)
    module("torch", float32="float32")
    module("lerobot.policies.pi05", PI05Policy=type("PI05Policy", (_FakePolicy,), {}))
    module("lerobot.configs.policies", PreTrainedConfig=pretrained)
    module("safetensors.torch", load_file=lambda path: dict(state))
    module("transformers.initialization", no_init_weights=contextlib.nullcontext)
    module("transformers.utils", cached_file=lambda path, name, **kw: f"{path}/{name}")
    return _namespace(source)


def test_the_loaders_stop_on_a_missing_weight(monkeypatch):
    ns = _loader(monkeypatch, {"model.a": 1})
    with pytest.raises(RuntimeError, match="model.b"):
        ns["pi05_load"]("/policy")
    ns["pi05_strict_from_pretrained"]()
    cls = sys.modules["lerobot.policies.pi05"].PI05Policy
    with pytest.raises(RuntimeError, match="model.b"):
        cls.from_pretrained("/policy")
    # LeRobot's own `strict=False` keyword does not loosen it.
    with pytest.raises(RuntimeError, match="model.b"):
        cls.from_pretrained("/policy", strict=False)


def test_the_loaders_load_a_complete_checkpoint(monkeypatch):
    ns = _loader(monkeypatch, {"model.a": 1, "model.b": 2})
    assert isinstance(ns["pi05_load"]("/policy"), _FakePolicy)
    ns["pi05_strict_from_pretrained"](lambda config: setattr(config, "adjusted", True))
    policy = sys.modules["lerobot.policies.pi05"].PI05Policy.from_pretrained("/policy")
    assert policy.config.adjusted is True


def _pi05_child(
    tmp_path: Path,
    monkeypatch,
    chunk_size: int,
    units: list[list[Any]] | None = None,
    configs: list[str] | None = None,
) -> tuple[list[Any], dict[str, Any]]:
    """run_child of a π0.5 reference side, the strict loader and `pi05_eval_loader` real, LeRobot
    faked as far as lerobot-eval's config path: each run reads --policy.n_action_steps into the
    config as draccus would, checks it against chunk_size as PI05Config.__post_init__ does, and
    asks lerobot_eval.make_policy for the policy, as eval_main does, which builds it through
    PI05Policy.from_pretrained. `configs` names each run's config, in order (a run that asks for
    another policy). Every policy lerobot-eval was handed, and the child's report."""
    import types

    ns = _loader(monkeypatch, {"model.a": 1, "model.b": 2}, vla_verify.PI05_CLOSED_LOOP_SCRIPT)
    noised: list[Any] = []

    def seed_pi05_noise(lerobot_eval: Any, modeling: Any) -> dict[str, int]:
        noised.append(modeling)
        return {"draws": 0}

    for name, value in {
        "choose_render": lambda given: {"variables": {}},
        "write_libero_config": lambda directory: str(directory),
        "eval_info_episodes": lambda info, seed: [],
        "versions": lambda: {},
        "observe_policy_device": lambda lerobot_eval, seen: None,
        "seed_pi05_noise": seed_pi05_noise,
        "pi05_refuse_truncation_everywhere": lambda: None,
        "pi05_pin_tokenizer": lambda tokenizer: pinned.append(dict(tokenizer)),
    }.items():
        ns[name] = value
    pinned: list[Any] = []
    handed: list[Any] = []
    policies = sys.modules["lerobot.policies.pi05"]
    names = list(configs or [])

    @dataclass
    class _Config:
        chunk_size: int
        n_action_steps: int
        name: str = "pi05"

    def make_policy(cfg: Any, env_cfg: Any = None, rename_map: Any = None) -> Any:
        return policies.PI05Policy.from_pretrained("/policy", config=cfg)

    def main() -> None:
        given = [a.split("=", 1)[1] for a in sys.argv if a.startswith("--policy.n_action_steps=")]
        config = _Config(chunk_size=chunk_size, n_action_steps=50)
        if names:
            config.name = names.pop(0)
        if given:
            config.n_action_steps = int(given[-1])
        if config.n_action_steps > config.chunk_size:
            raise ValueError("n_action_steps cannot be greater than chunk_size")
        handed.append(eval_mod.make_policy(config, env_cfg=None, rename_map={}))
        out = next(a.split("=", 1)[1] for a in sys.argv if a.startswith("--output_dir="))
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "eval_info.json").write_text("{}", encoding="utf-8")

    eval_mod = types.ModuleType("lerobot.scripts.lerobot_eval")
    eval_mod.main = main  # type: ignore[attr-defined]
    eval_mod.make_policy = make_policy  # type: ignore[attr-defined]
    scripts = types.ModuleType("lerobot.scripts")
    scripts.lerobot_eval = eval_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "lerobot.scripts", scripts)
    monkeypatch.setitem(sys.modules, "lerobot.scripts.lerobot_eval", eval_mod)
    policies.modeling_pi05 = types.ModuleType("lerobot.policies.pi05.modeling_pi05")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "lerobot.policies.pi05.modeling_pi05", policies.modeling_pi05)
    # SmolVLA's child imports its modeling module before seeding the noise; π0.5 seeds its own.
    smolvla = types.ModuleType("lerobot.policies.smolvla")
    smolvla.modeling_smolvla = types.ModuleType("lerobot.policies.smolvla.modeling_smolvla")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "lerobot.policies.smolvla", smolvla)
    monkeypatch.setitem(
        sys.modules, "lerobot.policies.smolvla.modeling_smolvla", smolvla.modeling_smolvla
    )
    torch = sys.modules["torch"]
    torch.set_num_threads = lambda n: None  # type: ignore[attr-defined]
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    report = ns["run_child"](
        {
            "render": None,
            "libero_config_dir": str(tmp_path / "cfg"),
            "device": "cpu",
            "threads": 1,
            "side": "reference",
            "policy": "/policy",
            "units": units or [["libero_spatial", None]],
            "output_dir": str(tmp_path / "out"),
            "episodes_per_task": 10,
            "seed": 0,
            "rename_map": {},
            "pi05": {"runtime": "litert"},
            "pi05_action_steps": vla_verify.PI05_ACTION_STEPS,
            "pi05_tokenizer": PINNED_TOKENIZER,
        }
    )
    assert pinned == [PINNED_TOKENIZER]
    assert noised == [policies.modeling_pi05]
    assert "--policy.n_action_steps=10" in report["argv"]["libero_spatial"]
    assert sys.modules["lerobot.scripts.lerobot_eval"].main is main
    assert sys.modules["lerobot.scripts.lerobot_eval"].make_policy is make_policy
    return handed, report


def test_lerobot_eval_builds_the_policy_running_ten_actions_per_chunk(tmp_path, monkeypatch):
    (policy,), _ = _pi05_child(tmp_path, monkeypatch, chunk_size=50)
    assert policy.config.n_action_steps == 10
    assert policy.config.dtype == "float32" and policy.config.compile_model is False


def test_a_child_builds_one_policy_for_all_its_suites(tmp_path, monkeypatch):
    # A lerobot-eval run per suite, each asking make_policy for the same policy: one is built
    # and handed to both, so a child never holds two (the 2026-12-25 run's memory kill).
    handed, report = _pi05_child(
        tmp_path, monkeypatch, chunk_size=50, units=[["libero_spatial", [8]], ["libero_goal", [2]]]
    )
    assert len(handed) == 2 and handed[0] is handed[1]
    assert report["policy_builds"] == 1 and report["policy_reuses"] == 1
    assert list(report["argv"]) == ["libero_spatial", "libero_goal"]


def test_a_child_refuses_a_later_suite_asking_for_another_policy(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="other than the one this child built"):
        _pi05_child(
            tmp_path,
            monkeypatch,
            chunk_size=50,
            units=[["libero_spatial", [8]], ["libero_goal", [2]]],
            configs=["pi05", "another"],
        )


def test_a_short_chunk_stops_the_eval_loader_with_the_reason(tmp_path, monkeypatch):
    ns = _loader(monkeypatch, {"model.a": 1, "model.b": 2}, _REFUSED + PI05_CANDIDATE_SOURCE)
    ns["pi05_eval_loader"](10)
    import types

    short = types.SimpleNamespace(chunk_size=8, n_action_steps=8)
    with pytest.raises(RuntimeError, match="chunk_size 8"):
        sys.modules["lerobot.policies.pi05"].PI05Policy.from_pretrained("/p", config=short)


class _T:
    """A tensor as pi05_serve reads one: numpy underneath."""

    def __init__(self, a: Any) -> None:
        self.a = np.asarray(a)
        self.shape = self.a.shape
        self.device = "cpu"

    def detach(self) -> _T:
        return self

    def float(self) -> _T:
        return self

    def cpu(self) -> _T:
        return self

    def numpy(self) -> Any:
        return self.a

    def reshape(self, *shape: Any) -> _T:
        return _T(self.a.reshape(*shape))

    def to(self, device: Any) -> _T:
        return self

    def __getitem__(self, i: Any) -> Any:
        return self.a[i]


def _served(monkeypatch, **config: Any):
    import types

    modeling = types.ModuleType("lerobot.policies.pi05.modeling_pi05")
    modeling.PI05Pytorch = type("PI05Pytorch", (), {})  # type: ignore[attr-defined]
    package = types.ModuleType("lerobot.policies.pi05")
    package.modeling_pi05 = modeling  # type: ignore[attr-defined]
    for name in ("lerobot", "lerobot.policies"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "lerobot.policies.pi05", package)
    monkeypatch.setitem(sys.modules, "lerobot.policies.pi05.modeling_pi05", modeling)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(from_numpy=_T))
    ns = _namespace(_REFUSED + PI05_CANDIDATE_SOURCE)
    calls: list[Any] = []

    class Candidate:
        steps = 10

        def run(self, images, keeps, tokens, masks, noise):
            calls.append((len(images), keeps, noise))
            return np.zeros((1, 50, 32), dtype=np.float32)

    served: dict[str, Any] = {}
    sample = ns["pi05_serve"](Candidate(), served)
    assert modeling.PI05Pytorch.sample_actions is sample  # type: ignore[attr-defined]
    policy = types.SimpleNamespace(
        config=types.SimpleNamespace(
            **{"chunk_size": 50, "max_action_dim": 32, "num_inference_steps": 10, **config}
        ),
        sample_noise=lambda shape, device: _T(np.ones(shape)),
    )
    images = [_T(np.zeros((1, 3, 4, 4))), _T(np.zeros((1, 3, 4, 4)))]
    masks = [_T(np.array([True])), _T(np.array([False]))]
    tokens = _T(np.zeros((1, 6), dtype=np.int64))

    def call(**kw: Any) -> Any:
        return sample(policy, images, masks, tokens, _T(np.ones((1, 6), bool)), **kw)

    return call, calls, served


def test_pi05_serve_draws_noise_as_lerobot_does_and_serves_the_graphs(monkeypatch):
    call, calls, served = _served(monkeypatch, rtc_config=None)
    out = call()
    assert out.shape == (1, 50, 32) and served["calls"] == 1
    ((n, keeps, noise),) = calls
    assert n == 2 and keeps == [True, False] and noise.shape == (1, 50, 32) and noise.min() == 1


@pytest.mark.parametrize(
    ("kw", "said"),
    [
        ({"inference_delay": 3}, "real-time chunking options"),
        ({"prev_chunk_left_over": 1}, "real-time chunking options"),
        ({"num_steps": 5}, "denoising steps"),
        ({"states": 1}, "memory states"),
    ],
)
def test_pi05_serve_refuses_what_the_graphs_do_not_take(monkeypatch, kw, said):
    call, calls, _ = _served(monkeypatch, rtc_config=None)
    with pytest.raises(RuntimeError, match=said):
        call(**kw)
    assert not calls


def test_pi05_serve_refuses_a_config_whose_step_count_is_not_the_exports(monkeypatch):
    # Given no num_steps, LeRobot's sample_actions runs config.num_inference_steps; the graphs
    # run the export's, so the reference and the candidate would integrate different counts.
    call, calls, _ = _served(monkeypatch, rtc_config=None, num_inference_steps=5)
    with pytest.raises(RuntimeError, match="num_inference_steps 5"):
        call()
    assert not calls


def test_pi05_serve_refuses_a_policy_with_rtc_enabled(monkeypatch):
    import types

    call, calls, _ = _served(monkeypatch, rtc_config=types.SimpleNamespace(enabled=True))
    with pytest.raises(RuntimeError, match="rtc_config.enabled"):
        call()
    off, _, _ = _served(monkeypatch, rtc_config=types.SimpleNamespace(enabled=False))
    assert off().shape == (1, 50, 32)


class _CharTokenizer:
    """One token per character but spaces: a bin's width shows in the count."""

    def __call__(self, text, truncation=None, padding=None, **kw):
        assert truncation is False
        return {"input_ids": [c for c in text if c != " "]}


def test_the_listing_counts_every_state_bin_at_its_widest():
    ns = _namespace(_REFUSED + PI05_CANDIDATE_SOURCE)
    tokenizer_step = type("TokenizerProcessorStep", (), {"input_tokenizer": _CharTokenizer()})()
    pre = type("Pre", (), {"steps": [tokenizer_step]})()
    config = type("Config", (), {"robot_state_feature": type("F", (), {"shape": (8,)})()})()
    widest = "Task: pick the bowl, State: " + " ".join(["255"] * 8) + ";\nAction: "
    got = ns["pi05_prompt_tokens"](pre, config, "pick_the bowl")
    assert got == len(widest.replace(" ", ""))


class _MinusTokenizer(_CharTokenizer):
    """`_CharTokenizer`, with a minus sign worth five tokens: -1 is the widest bin."""

    def __call__(self, text, truncation=None, padding=None, **kw):
        ids = super().__call__(text, truncation, padding)["input_ids"]
        return {"input_ids": ids + ["-"] * 4 * text.count("-")}


def test_a_state_below_minus_one_counts_as_the_bin_it_takes():
    # LeRobot writes a state below -1 as the bin -1 (np.digitize's 0, less one).
    ns = _namespace(_REFUSED + PI05_CANDIDATE_SOURCE)
    tokenizer_step = type("TokenizerProcessorStep", (), {"input_tokenizer": _MinusTokenizer()})()
    pre = type("Pre", (), {"steps": [tokenizer_step]})()
    config = type("Config", (), {"robot_state_feature": type("F", (), {"shape": (8,)})()})()
    widest = "Task: go, State: " + " ".join(["-1"] * 8) + ";\nAction: "
    assert ns["pi05_prompt_tokens"](pre, config, "go") == len(widest.replace(" ", "")) + 4 * 8


def test_lerobot_train_runs_with_the_strict_loader_and_the_truncation_guard(monkeypatch):
    import runpy

    ns = _namespace(vla_tune._VLA_TRAIN_SCRIPT)
    order: list[str] = []
    ns["pi05_strict_from_pretrained"] = lambda: order.append("strict")
    ns["pi05_refuse_every_truncation"] = lambda: order.append("guard")
    ns["pi05_preflight_prompts"] = lambda: order.append("preflight")
    ns["groot_base_from_defaults"] = lambda: order.append("groot")
    monkeypatch.setattr(runpy, "run_module", lambda *a, **k: order.append("train"))
    monkeypatch.setattr(sys, "argv", ["script", "--lerobot-train-pi05", "--steps=1"])
    ns["lerobot_train"]("pi05")
    assert order == ["strict", "preflight", "guard", "train"]


def _train_with_tasks(monkeypatch, tasks: list[str]) -> tuple[dict[str, Any], list[str]]:
    """lerobot-train's order as lerobot 0.7.1 scripts/lerobot_train.py has it (dataset, then
    processors, then the optimizer and its steps), with the preflight installed first."""
    import types

    datasets = types.ModuleType("lerobot.datasets")
    policies = types.ModuleType("lerobot.policies")
    tokenizer_step = type("TokenizerProcessorStep", (), {"input_tokenizer": _CharTokenizer()})()
    tokenizer_step.max_length = 60
    pre = types.SimpleNamespace(steps=[tokenizer_step])
    meta = types.SimpleNamespace(tasks=types.SimpleNamespace(index=tasks))
    datasets.make_train_eval_datasets = lambda cfg: (  # type: ignore[attr-defined]
        types.SimpleNamespace(meta=meta),
        None,
    )
    policies.make_pre_post_processors = lambda **k: (pre, None)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "lerobot", types.ModuleType("lerobot"))
    monkeypatch.setitem(sys.modules, "lerobot.datasets", datasets)
    monkeypatch.setitem(sys.modules, "lerobot.policies", policies)
    ns = _namespace(vla_tune._VLA_TRAIN_SCRIPT)
    ns["pi05_preflight_prompts"]()
    updates: list[str] = []
    config = types.SimpleNamespace(robot_state_feature=types.SimpleNamespace(shape=(4,)))
    sys.modules["lerobot.datasets"].make_train_eval_datasets(object())
    sys.modules["lerobot.policies"].make_pre_post_processors(policy_cfg=config)
    updates.extend(f"step {i}" for i in range(3))
    return ns, updates


def test_the_preflight_reads_the_tasks_of_the_episodes_it_trains_on(monkeypatch):
    import types

    tokenizer_step = type("TokenizerProcessorStep", (), {"input_tokenizer": _CharTokenizer()})()
    tokenizer_step.max_length = 60
    pre = types.SimpleNamespace(steps=[tokenizer_step])
    config = types.SimpleNamespace(robot_state_feature=types.SimpleNamespace(shape=(4,)))
    rows = [{"tasks": ["pick it up"]}, {"tasks": ["x" * 40]}, {"tasks": ["pick it up", "put"]}]
    # The dataset-wide table lists the long task too; only the episodes trained on count.
    meta = types.SimpleNamespace(
        tasks=types.SimpleNamespace(index=["pick it up", "x" * 40, "put"]), episodes=rows
    )

    def run(episodes):
        datasets = types.ModuleType("lerobot.datasets")
        policies = types.ModuleType("lerobot.policies")
        datasets.make_train_eval_datasets = lambda cfg: (
            types.SimpleNamespace(meta=meta, episodes=episodes),
            None,
        )
        policies.make_pre_post_processors = lambda **k: (pre, None)
        monkeypatch.setitem(sys.modules, "lerobot", types.ModuleType("lerobot"))
        monkeypatch.setitem(sys.modules, "lerobot.datasets", datasets)
        monkeypatch.setitem(sys.modules, "lerobot.policies", policies)
        ns = _namespace(vla_tune._VLA_TRAIN_SCRIPT)
        ns["pi05_preflight_prompts"]()
        sys.modules["lerobot.datasets"].make_train_eval_datasets(object())
        sys.modules["lerobot.policies"].make_pre_post_processors(policy_cfg=config)
        return ns

    ns = run([0, 2])
    assert ns["pi05_trained_tasks"](types.SimpleNamespace(meta=meta, episodes=[0, 2])) == [
        "pick it up",
        "put",
    ]
    with pytest.raises(Exception, match="keeps 60"):
        run([0, 1])
    with pytest.raises(Exception, match="keeps 60"):
        run(None)


def test_tune_refuses_a_task_too_long_for_the_tokenizer_before_the_first_update(monkeypatch):
    # 60 tokens: "Task:" 5, "," 1, "State:" 6, four "255" bins 12, ";" 1, "\nAction:" 8 leave 27 for
    # the task's characters.
    with pytest.raises(Exception, match="keeps 60") as caught:
        _train_with_tasks(monkeypatch, ["pick it up", "x" * 40])
    assert type(caught.value).__name__ == "Pi05Truncated"
    ns, updates = _train_with_tasks(monkeypatch, ["pick it up", "x" * 26])
    assert updates == ["step 0", "step 1", "step 2"]
    # The boundary: a prompt of exactly 60 tokens is kept whole, one of 61 is refused.
    _, updates = _train_with_tasks(monkeypatch, ["x" * 27])
    assert updates == ["step 0", "step 1", "step 2"]
    with pytest.raises(Exception, match="a prompt is 61 tokens"):
        _train_with_tasks(monkeypatch, ["x" * 28])


def test_the_shared_guard_refuses_a_prompt_lerobot_would_cut(monkeypatch):
    import types

    module = types.ModuleType("lerobot.processor.tokenizer_processor")
    module.TokenizerProcessorStep = _Step
    for name in ("lerobot", "lerobot.processor"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "lerobot.processor.tokenizer_processor", module)
    monkeypatch.setattr(_Step, "_tokenize_text", _Step._tokenize_text)
    ns = _namespace(LOADER_SOURCE)
    ns["pi05_refuse_every_truncation"]()
    step = _Step()
    step._tokenize_text("a b c d e f")
    assert step.cut == ["a b c d e f"]
    with pytest.raises(ns["Pi05Truncated"]) as caught:
        step._tokenize_text("a b c d e f g")
    assert (caught.value.tokens, caught.value.width) == (7, 6) and len(step.cut) == 1


@pytest.mark.parametrize(
    ("over", "said"),
    [
        ({"use_proprioceptive_memory": True}, "MEM observation memory"),
        ({"use_visual_memory": True}, "MEM observation memory"),
        ({"rtc_training_max_delay": 4}, "real-time chunking"),
        ({"rtc_config": {"enabled": True}}, "rtc_config.enabled"),
        ({"use_relative_actions": True}, "use_relative_actions"),
        ({"action_expert_variant": "gemma_2b"}, "action_expert_variant"),
    ],
)
def test_tune_refuses_what_convert_refuses(tmp_path, over, said):
    model = policy_dir(tmp_path / "policy", **over)
    req = vla_tune.VlaTuneRequest(
        data=split_file(tmp_path), output_dir=tmp_path / "T", model=str(model)
    )
    with pytest.raises(vla_tune.VlaTuneError, match=re.escape(said)):
        vla_tune._read_request(req)


def test_an_enabled_rtc_config_is_refused_whatever_its_training_delay():
    assert "rtc_config.enabled" in (config_refusal({**CONFIG, "rtc_config": {}}) or "")
    assert config_refusal({**CONFIG, "rtc_config": {"enabled": False}}) is None
    assert config_refusal({**CONFIG, "rtc_config": None}) is None


def _lerobot_lr(step: int, steps: int, warmup: int, decay: int, peak: float, floor: float):
    """LeRobot 0.7.1's CosineDecayWithWarmupSchedulerConfig.build (optim/schedulers.py:145-183),
    transcribed: the rate at `step` of a run of `steps`."""
    import math

    if steps < decay:
        warmup, decay = int(warmup * steps / decay), steps
    if step < warmup:
        frac = 1 - step / warmup
        return peak * ((1 / (warmup + 1) - 1) * frac + 1)
    cosine = 0.5 * (1 + math.cos(math.pi * min(step, decay) / decay))
    alpha = floor / peak
    return peak * ((1 - alpha) * cosine + alpha)


@pytest.mark.parametrize("steps", [3_000, 30_000, 45_000])
def test_a_pi05_run_decays_its_rate_over_the_whole_run(tmp_path, steps):
    # v044's own config.json decays over 6,000 steps; the run passes its own schedule.
    model = policy_dir(tmp_path / "policy", scheduler_decay_steps=6_000)
    req = vla_tune.VlaTuneRequest(
        data=split_file(tmp_path), output_dir=tmp_path / "T", model=str(model)
    )
    argv = vla_tune.train_argv(req, vla_tune.read_split(req.data), steps=steps, device="cuda")
    given = dict(a[2:].split("=", 1) for a in argv if a.startswith("--policy.scheduler_"))
    warmup = int(given["policy.scheduler_warmup_steps"])
    decay = int(given["policy.scheduler_decay_steps"])
    floor = float(given["policy.scheduler_decay_lr"])
    lr = [
        _lerobot_lr(s, steps, warmup, decay, req.rate, floor)
        for s in (steps // 5, steps // 2, steps * 9 // 10, steps)
    ]
    assert lr[0] > lr[1] > lr[2] > floor * 1.0001
    assert lr[3] == pytest.approx(floor)


# ---------------------------------------------------------------------------
# verify
# ---------------------------------------------------------------------------


def pi05_tree(tmp_path: Path) -> tuple[Path, Path, Path]:
    """`make_tree`'s split and tune output as π0.5: the policy of type pi05, the folder with the
    four graphs and a π0.5 convert.json."""
    folder, tune, split = make_tree(tmp_path, camera_keys=CAMERAS)
    convert = json.loads((folder / "convert.json").read_text(encoding="utf-8"))
    (folder / "model.onnx").unlink()
    (folder / "model.onnx.data").unlink()
    config = tune / "policy" / "config.json"
    _write_json(config, {**CONFIG})
    files = {
        name: entry for name, entry in convert["files"].items() if not name.startswith("model.")
    }
    for g in GRAPHS:
        (folder / GRAPH_FILES[g]).write_bytes(f"TFL3 {g}".encode())
        files[GRAPH_FILES[g]] = {"bytes": 1, "sha256": _sha(folder / GRAPH_FILES[g])}
    convert["source"]["policy_config_sha256"] = _sha(config)
    weights = tune / "policy" / "model.safetensors"
    weights.write_bytes(safetensors_bytes(WEIGHT_SHAPES))
    convert["source"]["policy_weights_sha256"] = _sha(weights)
    convert.update(
        {
            "format": "litert",
            "kind": "litert",
            "policy": "pi05",
            "recipe": "fp32",
            "interface": interface_block(RAW, SIGNATURES),
            "files": files,
        }
    )
    _write_json(folder / "convert.json", convert)
    return folder, tune, split


# The line LiteRT's GPU accelerator and Dawn write on stderr for the adapter they selected, as
# an NVIDIA L4 printed it (2026-12-27).
L4_ADAPTER = (
    "I0000 environment.cc:571] Selected adapter: NVIDIA L4, arch=lovelace, vendor=nvidia, "
    "backend=Vulkan, adapterType=Discrete GPU"
)


def _ran(
    report: dict[str, Any], runtime: dict[str, Any], adapters: list[str] | None = None
) -> None:
    """A candidate side's report as π0.5's merge writes it: one child, its runtime record and
    the adapter lines its log holds."""
    report["runtime"] = runtime
    report["child_runtimes"] = {"child-0": runtime}
    report["adapter_lines"] = {"child-0": list(adapters or [])}


def pi05_runtime() -> dict[str, Any]:
    return {
        "name": "ai-edge-litert",
        "api": "CompiledModel",
        "accelerator": "cpu",
        "threads": 1,
        "fully_accelerated": True,
        "graphs": {g: True for g in GRAPHS},
    }


def test_verify_serves_a_pi05_folder_with_its_own_script_and_environment(tmp_path):
    tree = pi05_tree(tmp_path)
    offline = FakeEnv("vla-pi05", lambda spec: (0, offline_report(runtime=pi05_runtime())))
    result = vla_verify.run_vla_verify(request(tree, offline, platform="darwin"))
    assert outcomes(result.manifest)["the export runs on the accelerator asked for"] == "passed"
    assert offline.scripts == [OFFLINE_SCRIPT]
    pi05 = offline.specs[0]["pi05"]
    assert set(pi05["paths"]) == set(GRAPHS) and pi05["accelerator"] == "cpu"
    assert pi05["runtime"] == "litert" and pi05["threads"] is not None
    assert pi05["interface"]["width"] == WIDTH
    assert result.manifest["model"]["kind"] == "vla-litert-pi05"
    assert "π0.5 LiteRT" in "\n".join(vla_verify.summarise(result.manifest))


def test_the_offline_and_sim_environments_are_pi05s_own():
    req = vla_verify.VlaVerifyRequest(model=Path("m"), reference=Path("r"), data=Path("d"))
    assert req.resolved_offline_env(pi05=True) is envs.VLA_PI05
    assert req.resolved_sim_env(pi05=True) is envs.VLA_PI05_SIM


def test_the_offline_and_sim_environments_on_cuda_carry_onnxruntime_gpu_alone():
    req = vla_verify.VlaVerifyRequest(model=Path("m"), reference=Path("r"), data=Path("d"))
    assert req.resolved_offline_env(pi05=True, cuda=True) is envs.VLA_PI05_CUDA
    assert req.resolved_sim_env(pi05=True, cuda=True) is envs.VLA_PI05_SIM_CUDA
    for cpu, cuda in (
        (envs.VLA_PI05, envs.VLA_PI05_CUDA),
        (envs.VLA_PI05_SIM, envs.VLA_PI05_SIM_CUDA),
    ):
        assert "onnxruntime-gpu==1.32.0" in cuda.requirements
        assert not any(r.startswith("onnxruntime==") for r in cuda.requirements)
        # Everything else is the CPU environment's, in its order.
        swapped = [r for r in cuda.requirements if r != "onnxruntime-gpu==1.32.0"]
        assert swapped == [r for r in cpu.requirements if r != "onnxruntime==1.32.0"]
    assert "onnxruntime-ep-webgpu==0.6.0" in envs.VLA_PI05.requirements
    with pytest.raises(ValueError, match="no onnxruntime"):
        envs._on_cuda(("numpy==2.5.5",))


def test_verify_serves_a_pi05_litert_folder_on_the_gpu_only_fully_accelerated(tmp_path):
    tree = pi05_tree(tmp_path)
    gpu = {**pi05_runtime(), "accelerator": "gpu"}
    offline = FakeEnv("vla-pi05", lambda spec: (0, offline_report(runtime=gpu)))
    result = vla_verify.run_vla_verify(request(tree, offline, backend="gpu", platform="darwin"))
    assert outcomes(result.manifest)[vla_verify.ACCELERATOR_CHECK] == "passed"
    assert offline.specs[0]["pi05"]["accelerator"] == "gpu"
    part = {**gpu, "fully_accelerated": False, "graphs": {**gpu["graphs"], "prefix": False}}
    offline = FakeEnv("vla-pi05", lambda spec: (0, offline_report(runtime=part)))
    result = vla_verify.run_vla_verify(
        request(pi05_tree(tmp_path / "b"), offline, backend="gpu", platform="darwin")
    )
    assert outcomes(result.manifest)[vla_verify.ACCELERATOR_CHECK] == "could_not_check"
    assert "not fully accelerated" in json.dumps(result.manifest["checks"])


def test_verify_refuses_a_pi05_folder_on_the_npu(tmp_path):
    tree = pi05_tree(tmp_path)
    offline = FakeEnv("vla-pi05", lambda spec: (0, offline_report()))
    result = vla_verify.run_vla_verify(request(tree, offline, backend="npu"))
    assert "builds no π0.5 folder for an NPU" in json.dumps(
        result.manifest["checks"], ensure_ascii=False
    )
    assert offline.specs == []


def _answer(arrays: list[Any], k: int) -> float:
    """A number every byte of `arrays` moves: a fake graph's k-th output."""
    import hashlib

    digest = hashlib.sha256(b"".join(np.ascontiguousarray(a).tobytes() for a in arrays))
    return int.from_bytes(digest.digest()[:2], "little") / 64 + k


def _pi05_litert_modules(monkeypatch) -> dict[str, Any]:
    """ai_edge_litert's CompiledModel and options faked for π0.5's four graphs, each compile's
    options recorded by graph; `fail` names a graph whose compile raises. A model runs: each
    output is filled with a number its inputs' bytes give (`_answer`), every run's inputs are
    recorded in "runs", and "most" counts the models alive at once."""
    seen: dict[str, Any] = {"options": {}, "fail": None, "runs": [], "alive": 0, "most": 0}

    class Buffer:
        def __init__(self) -> None:
            self.value: np.ndarray | None = None

        def write(self, value: np.ndarray) -> None:
            self.value = value.copy()

        def read(self, n: int, dtype: Any) -> np.ndarray:
            assert self.value is not None and self.value.size == n
            return self.value.astype(dtype, copy=False)

    class Model:
        def __init__(self, graph: str) -> None:
            self.graph = graph
            seen["alive"] += 1
            seen["most"] = max(seen["most"], seen["alive"])

        def __del__(self) -> None:
            seen["alive"] -= 1

        def create_input_buffer_by_name(self, key: str, name: str) -> Buffer:
            return Buffer()

        def create_output_buffer_by_name(self, key: str, name: str) -> Buffer:
            return Buffer()

        def run_by_name(self, key: str, given: dict[str, Buffer], out: dict[str, Buffer]) -> None:
            arrays = [given[e["name"]].value for e in SIGNATURES[self.graph]["inputs"]]
            seen["runs"].append((self.graph, arrays, seen["alive"]))
            for k, e in enumerate(SIGNATURES[self.graph]["outputs"]):
                out[e["name"]].value = np.full(e["shape"], _answer(arrays, k), np.float32)

        def get_signature_list(self) -> dict[str, Any]:
            sig = SIGNATURES[self.graph]
            return {
                "serving_default": {
                    "inputs": [e["name"] for e in sig["inputs"]],
                    "outputs": [e["name"] for e in sig["outputs"]],
                }
            }

        def get_input_tensor_details(self, key: str) -> dict[str, Any]:
            return {e["name"]: e for e in SIGNATURES[self.graph]["inputs"]}

        def get_output_tensor_details(self, key: str) -> dict[str, Any]:
            return {e["name"]: e for e in SIGNATURES[self.graph]["outputs"]}

        def is_fully_accelerated(self) -> bool:
            return self.graph != seen.get("partial")

    class CompiledModel:
        @staticmethod
        def from_file(path: str, options: Any = None) -> Model:
            if Path(path).stem == seen["fail"]:
                raise RuntimeError("Failed to apply delegate")
            seen["options"][Path(path).stem] = options
            return Model(Path(path).stem)

    class Options:
        def __init__(self, hardware_accelerators: Any, cpu_options: Any, gpu_options: Any) -> None:
            self.accelerators, self.cpu, self.gpu = hardware_accelerators, cpu_options, gpu_options

    class GpuOptions:
        def __init__(self, enforce_f32: bool = False, constant_tensor_sharing: bool = False):
            self.enforce_f32 = enforce_f32
            self.constant_tensor_sharing = constant_tensor_sharing

    class CpuOptions:
        def __init__(self, num_threads: int) -> None:
            self.num_threads = num_threads

    accelerator = type("HardwareAccelerator", (), {"CPU": 1, "GPU": 2, "NPU": 4})

    modules: dict[str, dict[str, Any]] = {
        "ai_edge_litert": {},
        "ai_edge_litert.compiled_model": {"CompiledModel": CompiledModel},
        "ai_edge_litert.hardware_accelerator": {"HardwareAccelerator": accelerator},
        "ai_edge_litert.options": {
            "Options": Options,
            "CpuOptions": CpuOptions,
            "GpuOptions": GpuOptions,
        },
    }
    for name, attrs in modules.items():
        module = type(sys)(name)
        for key, value in attrs.items():
            setattr(module, key, value)
        monkeypatch.setitem(sys.modules, name, module)
    return seen


@pytest.mark.parametrize("platform", ["darwin", "linux"])
@pytest.mark.parametrize("accelerator", ["cpu", "gpu"])
def test_the_litert_candidate_on_the_gpu_takes_float32_and_shares_constants_by_its_table(
    tmp_path, monkeypatch, accelerator, platform
):
    # Constants are shared on a Mac's Metal GPU alone: on Linux's WebGPU sharing stopped the
    # process compiling every graph (an NVIDIA L4, 2026-12-27).
    monkeypatch.setattr(sys, "platform", platform)
    seen = _pi05_litert_modules(monkeypatch)
    served = pi05_graphs(tmp_path, interface_block(RAW, SIGNATURES), accelerator)
    assert isinstance(served, dict)
    ns = _namespace(OFFLINE_SCRIPT)
    asked: list[str] = []

    def no_float_table(path: str) -> bool:
        asked.append(Path(path).stem)
        return Path(path).stem != "embed"

    ns["no_float_embedding_table"] = no_float_table
    # The stub folder's graphs are not flatbuffers: none has an op Linux's GPU refuses.
    ns["pi05_rank3_int4_fc"] = lambda path: 0
    cand = ns["Pi05Candidate"](served, 3)
    gpu = accelerator == "gpu"
    metal = gpu and platform == "darwin"
    expected = {g: metal and g != "embed" for g in GRAPHS}
    assert {g: seen["options"][g].gpu.constant_tensor_sharing for g in GRAPHS} == expected
    assert all(seen["options"][g].gpu.enforce_f32 for g in GRAPHS)
    assert {seen["options"][g].accelerators for g in GRAPHS} == {2 if gpu else 1}
    assert asked == (list(GRAPHS) if metal else [])
    assert cand.runtime["accelerator"] == accelerator
    assert cand.runtime["constant_tensor_sharing"] == (expected if gpu else None)
    assert cand.runtime["gpu_precision"] == ("float32" if gpu else None)
    assert cand.runtime["fully_accelerated"] is True


def test_the_litert_candidate_reports_a_graph_the_gpu_did_not_take(tmp_path, monkeypatch):
    seen = _pi05_litert_modules(monkeypatch)
    monkeypatch.setattr(sys, "platform", "darwin")  # the GPU rules off Linux
    served = pi05_graphs(tmp_path, interface_block(RAW, SIGNATURES), "gpu")
    assert isinstance(served, dict)
    ns = _namespace(OFFLINE_SCRIPT)
    ns["no_float_embedding_table"] = lambda path: True
    seen["partial"] = "prefix"
    cand = ns["Pi05Candidate"](served, 3)
    assert cand.runtime["fully_accelerated"] is False
    assert cand.runtime["graphs"]["prefix"] is False
    seen["fail"] = "vision"
    with pytest.raises(ns["Refused"]) as caught:
        ns["Pi05Candidate"](served, 3)
    assert caught.value.refusal["kind"] == "accelerator"
    assert caught.value.refusal["graph"] == "vision"
    assert "Failed to apply delegate" in caught.value.refusal["error"]


def _observations(n: int) -> list[Any]:
    rng = np.random.default_rng(5)
    out = []
    for i in range(n):
        images = [rng.standard_normal((1, 3, 224, 224)).astype(np.float32) for _ in range(2)]
        images.append(np.full((1, 3, 224, 224), -1.0, np.float32))
        tokens = rng.integers(0, 1000, (1, WIDTH)).astype(np.int64)
        masks = np.zeros((1, WIDTH), bool)
        masks[0, : 20 + i] = True
        noise = rng.standard_normal((1, 50, 32)).astype(np.float32)
        out.append((images, [True, True, False], tokens, masks, noise))
    return out


def test_the_litert_graphs_run_stage_by_stage_as_they_run_together(tmp_path, monkeypatch, capsys):
    seen = _pi05_litert_modules(monkeypatch)
    monkeypatch.setattr(sys, "platform", "darwin")  # the GPU rules off Linux
    served = pi05_graphs(tmp_path, interface_block(RAW, SIGNATURES), "gpu")
    assert isinstance(served, dict)
    ns = _namespace(OFFLINE_SCRIPT)
    ns["no_float_embedding_table"] = lambda path: True
    observations = _observations(3)
    together = ns["Pi05Candidate"](served, 3)
    in_process = [together.run(*o) for o in observations]
    runs_together = [(g, arrays) for g, arrays, _ in seen["runs"]]
    assert seen["most"] == 4
    del together
    seen.update(runs=[], most=0)
    work = tmp_path / "work"
    work.mkdir()
    staged = ns["Pi05Candidate"](served, 3, opened=False)
    assert seen["alive"] == 0
    rooms: list[tuple[int, str]] = []
    ns["stage_room"] = lambda at, need, stage: rooms.append((need, stage))
    capsys.readouterr()
    chunks = staged.run_all(observations, work)
    # Each stage says which graph it opens before it opens it: a native crash while one
    # compiles leaves that line last in the log.
    said = [line for line in capsys.readouterr().err.splitlines() if "pi05 stage" in line]
    assert said == [f"pi05 stage: opening {g}" for g in GRAPHS]
    # Each stage asks for the rest of its observations' bytes before writing them: the first's
    # bytes times the two others.
    assert [stage for _, stage in rooms] == ["embed", "vision", "prefix"]
    assert all(need > 0 and need % 2 == 0 for need, _ in rooms)
    # The same chunks to the bit, and every graph given the same arrays, a graph at a time.
    assert len(chunks) == 3
    assert all(
        a.dtype == b.dtype and a.tobytes() == b.tobytes()
        for a, b in zip(chunks, in_process, strict=True)
    )
    runs_staged = [(g, arrays) for g, arrays, _ in seen["runs"]]
    assert sorted(runs_staged, key=lambda r: GRAPHS.index(r[0])) == runs_staged
    for g in GRAPHS:
        mine = [a for h, a in runs_staged if h == g]
        theirs = [a for h, a in runs_together if h == g]
        assert len(mine) == len(theirs) > 0
        for x, y in zip(mine, theirs, strict=True):
            assert all(
                p.dtype == q.dtype and p.shape == q.shape and p.tobytes() == q.tobytes()
                for p, q in zip(x, y, strict=True)
            )
    assert seen["most"] == 1 and {alive for _, _, alive in seen["runs"]} == {1}
    assert seen["alive"] == 0 and list(work.iterdir()) == []
    assert staged.runtime["fully_accelerated"] is True
    assert set(staged.runtime["graphs"]) == set(GRAPHS)


def test_an_observation_the_export_refuses_is_refused_before_a_graph_opens(tmp_path, monkeypatch):
    seen = _pi05_litert_modules(monkeypatch)
    monkeypatch.setattr(sys, "platform", "darwin")  # the GPU rules off Linux
    served = pi05_graphs(tmp_path, interface_block(RAW, SIGNATURES), "gpu")
    assert isinstance(served, dict)
    ns = _namespace(OFFLINE_SCRIPT)
    ns["no_float_embedding_table"] = lambda path: True
    observations = _observations(2)
    images, _, tokens, masks, noise = observations[1]
    observations[1] = (images, [True, False, False], tokens, masks, noise)
    staged = ns["Pi05Candidate"](served, 3, opened=False)
    with pytest.raises(RuntimeError, match="cameras"):
        staged.run_all(observations, tmp_path)
    assert seen["most"] == 0 and seen["runs"] == []


def test_the_closed_loop_runs_ten_actions_per_chunk_with_the_empty_camera_left_out(tmp_path):
    tree = pi05_tree(tmp_path)
    offline = FakeEnv("vla-pi05", lambda spec: (0, offline_report(runtime=pi05_runtime())))
    inner = sim_handler(*_closed_loop(0))

    def handler(spec):
        code, report = inner(spec)
        if report is not None and spec.get("side") == "candidate":
            _ran(report, pi05_runtime())
        return code, report

    sim = FakeEnv("vla-pi05-sim", handler)
    vla_verify.run_vla_verify(request(tree, offline, sim))
    assert sim.scripts and all(s == vla_verify.PI05_CLOSED_LOOP_SCRIPT for s in sim.scripts)
    assert all("pi05" in s and s["pi05_action_steps"] == 10 for s in sim.specs)
    rollouts = [s for s in sim.specs if s["mode"] == "rollouts"]
    # LIBERO's two cameras are the policy's own names; the empty one is LeRobot's to fill, and
    # the cameras are rendered at the size the policy declares for them.
    assert rollouts and rollouts[0]["rename_map"] == {}
    assert rollouts[0]["observation_hw"] == [256, 256]
    assert "--policy.n_action_steps={spec['pi05_action_steps']}" in (
        vla_verify.PI05_CLOSED_LOOP_SCRIPT
    )


def _closed_loop_run(tmp_path: Path, **config: Any) -> tuple[Any, FakeEnv, Path, Path]:
    tree = pi05_tree(tmp_path)
    if config:
        policy_config = tree[1] / "policy" / "config.json"
        _write_json(policy_config, {**CONFIG, **config})
        convert = json.loads((tree[0] / "convert.json").read_text(encoding="utf-8"))
        convert["source"]["policy_config_sha256"] = _sha(policy_config)
        _write_json(tree[0] / "convert.json", convert)
    offline = FakeEnv("vla-pi05", lambda spec: (0, offline_report(runtime=pi05_runtime())))
    inner = sim_handler(*_closed_loop(0))

    def handler(spec):
        code, report = inner(spec)
        if report is not None and spec.get("side") == "candidate":
            _ran(report, pi05_runtime())
        return code, report

    sim = FakeEnv("vla-pi05-sim", handler)
    result = vla_verify.run_vla_verify(request(tree, offline, sim))
    return result, sim, tree[0], tree[1] / "policy"


def test_the_closed_loop_plans_each_child_from_the_policys_parameters(tmp_path):
    _, sim, folder, policy = _closed_loop_run(tmp_path)
    want = vla_pi05_verify.pi05_memory(policy / "model.safetensors", folder)
    # 12 + 10 elements, and the lm_head's 10 again: LeRobot copies it into the embedding.
    assert vla_pi05_verify.policy_parameters(policy / "model.safetensors") == 32
    assert want["gpu"] == int(32 * 4 * vla_pi05_verify.POLICY_OVERHEAD)
    assert sim.specs and all(s["groot_memory"] == want for s in sim.specs)


def _sizes(monkeypatch) -> dict[Path, int]:
    """Sizes `Path.stat` reports for files written without their bytes. A truncated file holds
    no blocks on macOS and Linux, but NTFS allocates all of it, and these files are the size of
    π0.5's graphs."""
    sizes: dict[Path, int] = {}
    real = Path.stat

    def stat(self: Path, *args: Any, **kwargs: Any) -> os.stat_result:
        st = real(self, *args, **kwargs)
        if self not in sizes:
            return st
        fields = list(st)
        fields[6] = sizes[self]  # st_size
        return os.stat_result(fields)

    monkeypatch.setattr(Path, "stat", stat)
    return sizes


def _sparse_policy(sizes: dict[Path, int], path: Path, shapes: dict[str, list[int]]) -> Path:
    header: dict[str, Any] = {}
    offset = 0
    for name, shape in shapes.items():
        size = 4 * int(np.prod(shape))
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    text = json.dumps(header).encode()
    path.write_bytes(len(text).to_bytes(8, "little") + text)
    sizes[path] = 8 + len(text) + offset
    return path


def _sparse(sizes: dict[Path, int], path: Path, size: int) -> None:
    path.write_bytes(b"")
    sizes[path] = size


@pytest.mark.parametrize(
    ("files", "peak"),
    [
        # Offline verify's measured peaks on v044 (MEASUREMENTS.md, *A robot policy: π0.5
        # in LIBERO*), each with the graphs' sizes it ran: 2026-12-25, and the earlier build's.
        ({"head.tflite": 15_227_248_779}, 35.11e9),
        ({"head.tflite": 3_975_830_379}, 27.92e9),
        ({"step.onnx": 1_000, "step.onnx.data": 12_978_468_452}, 25.71e9),
        ({"step.onnx": 1_000, "step.onnx.data": 3_590_219_889}, 25.71e9),
        ({"head.tflite": 15_227_248_779}, 36.00e9),
        ({"step.onnx": 1_000, "step.onnx.data": 12_978_468_452}, 27.60e9),
    ],
)
def test_a_pi05_childs_plan_covers_the_measured_peaks(tmp_path, monkeypatch, files, peak):
    sizes = _sizes(monkeypatch)
    rest = 3_616_757_520 - 257_152 * 2_048
    weights = _sparse_policy(
        sizes, tmp_path / "model.safetensors", {"model.rest": [rest], LM_HEAD: [257_152, 2_048]}
    )
    assert vla_pi05_verify.policy_parameters(weights) == 4_143_404_816
    folder = tmp_path / "folder"
    folder.mkdir()
    for name, size in files.items():
        _sparse(sizes, folder / name, size)
    plan = vla_pi05_verify.pi05_memory(weights, folder)
    assert plan["gpu"] >= 4_143_404_816 * 4
    assert plan["ram"] >= peak


def test_a_gpu_candidate_plans_its_graphs_on_the_gpu(tmp_path, monkeypatch):
    sizes = _sizes(monkeypatch)
    weights = _sparse_policy(sizes, tmp_path / "model.safetensors", {"model.rest": [1_000]})
    folder = tmp_path / "folder"
    folder.mkdir()
    _sparse(sizes, folder / "step.onnx.data", 6_000_000_000)
    _sparse(sizes, folder / "head.tflite", 1_000_000_000)
    on_cpu = vla_pi05_verify.pi05_memory(weights, folder)
    assert "candidate_gpu" not in on_cpu
    factor = vla_pi05_verify.GPU_GRAPH_FACTOR
    for recipe in ("fp32", "fp16", "int8", "int4"):
        on_gpu = vla_pi05_verify.pi05_memory(weights, folder, on_gpu=True, recipe=recipe)
        assert on_gpu["candidate_gpu"] == int(7e9 * factor[recipe])
    # A recipe with no measured factor is planned at the largest.
    unknown = vla_pi05_verify.pi05_memory(weights, folder, on_gpu=True)
    assert unknown["candidate_gpu"] == int(7e9 * max(factor.values()))


@pytest.mark.parametrize(
    ("recipe", "peak_mib", "graphs_gib"),
    # The L4's measured GPU peaks over each ONNX folder of v044 (2026-12-27).
    [("fp32", 16_742, 12.1), ("fp16", 16_744, 6.0), ("int8", 6_444, 3.3), ("int4", 4_378, 2.1)],
)
def test_each_recipes_gpu_factor_covers_its_measured_peak(recipe, peak_mib, graphs_gib):
    factor = vla_pi05_verify.GPU_GRAPH_FACTOR[recipe]
    assert factor * graphs_gib * 2**30 >= peak_mib * 2**20
    # fp32's folder (12.98 GB of graphs) fits a 24 GiB GPU, as it ran on the L4.
    if recipe == "fp32":
        assert factor * 12_978_469_452 < 24 * 2**30


def test_the_closed_loop_bounds_gpu_candidate_children_by_the_gpus_memory(monkeypatch):
    import types

    ns = _namespace(vla_verify.PI05_CLOSED_LOOP_SCRIPT)
    ram = 512 * 2**30
    gpu = types.SimpleNamespace(total_memory=24 * 2**30)
    cuda = types.SimpleNamespace(is_available=lambda: True, get_device_properties=lambda i: gpu)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
    need = {"gpu": 23 * 2**30, "ram": 30 * 2**30, "candidate_gpu": 17 * 2**30}
    candidate = {"pi05": {"paths": {}}, "side": "candidate", "groot_memory": need}
    # 17 RAM-sized children fit, one 17 GiB copy of the graphs fits the 24 GiB GPU.
    assert ns["memory_children"](candidate, ram) == 1
    small = {**need, "candidate_gpu": 5 * 2**30}
    assert ns["memory_children"]({**candidate, "groot_memory": small}, ram) == 4
    # A CPU candidate's plan names no GPU need: RAM alone bounds it.
    cpu = {k: v for k, v in need.items() if k != "candidate_gpu"}
    assert ns["memory_children"]({**candidate, "groot_memory": cpu}, ram) == 17
    # One child's graphs larger than the GPU: the side stops, it does not launch one anyway.
    big = {**need, "candidate_gpu": 25 * 2**30}
    with pytest.raises(ns["Stopped"], match="GPU has 25.8 GB"):
        ns["memory_children"]({**candidate, "groot_memory": big}, ram)
    exact = {**need, "candidate_gpu": 24 * 2**30}
    assert ns["memory_children"]({**candidate, "groot_memory": exact}, ram) == 1
    # Where torch cannot read the GPU's size, one child: the one process offline verify ran.
    cuda.is_available = lambda: False
    assert ns["memory_children"](candidate, ram) == 1


# v044's float policy in a closed-loop child: 4,143,404,816 parameters at 4 bytes, times the
# overhead, as `pi05_memory` plans it.
V044_HELD = int(4_143_404_816 * 4 * vla_pi05_verify.POLICY_OVERHEAD)
ROOT = Path(__file__).resolve().parents[1]
GB = 10**9


@pytest.mark.parametrize(
    ("recipe", "memory", "fits"),
    [
        ("int4", 64 * GB, True),
        ("int8", 64 * GB, False),
        ("fp16", 64 * GB, False),
        ("fp32", 64 * GB, False),
        ("int8", 96 * GB, True),
        ("fp32", 96 * GB, False),
        ("fp32", 128 * GB, True),
    ],
)
def test_the_linux_gpu_plan_adds_each_graphs_measured_peak_to_the_policy(recipe, memory, fits):
    plan = vla_pi05_verify.linux_litert_gpu_plan(recipe, V044_HELD, memory)
    peaks = vla_pi05_verify.LINUX_LITERT_GPU_PEAKS[recipe]
    assert set(peaks) == {"embed", "vision", "prefix", "head"}
    assert plan["graph_peaks"] == dict(peaks)
    assert plan["graphs"] == sum(peaks.values())
    assert plan["need"] == V044_HELD + plan["graphs"]
    assert plan["memory"] == memory
    assert plan["fits"] is fits
    assert (vla_pi05_verify.linux_litert_gpu_refusal(plan) is None) is fits


def test_the_linux_gpu_plan_is_the_l4s_per_graph_peaks():
    # int4 with all four graphs open: about 19 GB of graphs beside a 23 GB policy.
    int4 = vla_pi05_verify.LINUX_LITERT_GPU_PEAKS["int4"]
    assert sum(int4.values()) == 18_729_348 * 1024
    assert vla_pi05_verify.LINUX_LITERT_GPU_PEAKS["fp32"]["head"] == 38_263_404 * 1024


def test_the_linux_gpu_plan_refuses_what_it_cannot_size():
    unknown = vla_pi05_verify.linux_litert_gpu_plan("int2", V044_HELD, 512 * GB)
    assert unknown["fits"] is False and unknown["graph_peaks"] is None
    assert "int2" in (vla_pi05_verify.linux_litert_gpu_refusal(unknown) or "")
    blind = vla_pi05_verify.linux_litert_gpu_plan("int4", V044_HELD, None)
    assert blind["fits"] is False
    assert "memory" in (vla_pi05_verify.linux_litert_gpu_refusal(blind) or "")


def _linux_gpu_run(
    tmp_path,
    monkeypatch,
    recipe,
    memory,
    offline_stderr=L4_ADAPTER,
    candidate=None,
    rewritten=True,
    offline_handler=None,
):
    tree = pi05_tree(tmp_path)
    convert = json.loads((tree[0] / "convert.json").read_text(encoding="utf-8"))
    rank2 = {g: 3 for g in GRAPHS} if rewritten else None
    _write_json(
        tree[0] / "convert.json", {**convert, "recipe": recipe, "rank2_fully_connected": rank2}
    )
    monkeypatch.setattr(vla_verify, "memory_bytes", lambda: memory)
    monkeypatch.setattr(vla_pi05_verify, "policy_parameters", lambda weights: 4_143_404_816)
    # The stub folder's graphs as large as v044's at the recipe (`linux_litert_gpu_plan` scales).
    sizes = dict(vla_pi05_verify.V044_GRAPH_FILES.get(recipe, {}))
    monkeypatch.setattr(vla_verify, "pi05_files", lambda model: sizes)
    gpu = {**pi05_runtime(), "accelerator": "gpu"}
    offline = FakeEnv(
        "vla-pi05",
        offline_handler or (lambda spec: (0, offline_report(runtime=gpu))),
        stderr=offline_stderr,
    )
    inner = sim_handler(*_closed_loop(0), tasks=listing(cuda=True))

    def handler(spec):
        code, report = inner(spec)
        if report is not None and spec.get("side") == "candidate":
            _ran(report, gpu, [L4_ADAPTER])
            if candidate is not None:
                candidate(report)
        return code, report

    sim = FakeEnv("vla-pi05-sim", handler)
    result = vla_verify.run_vla_verify(request(tree, offline, sim, backend="gpu", platform="linux"))
    return result, sim, offline


@pytest.mark.parametrize("recipe", ["int8", "fp16", "fp32"])
def test_the_closed_loop_refuses_a_linux_gpu_folder_its_graphs_do_not_fit(
    tmp_path, monkeypatch, recipe
):
    # Without constant tensor sharing (LiteRT#13533) each graph compiles its own weights: the
    # four held open beside the float policy outgrow a 64 GB machine.
    result, sim, offline = _linux_gpu_run(tmp_path, monkeypatch, recipe, 64 * GB)
    closed = result.manifest["closed_loop"]
    assert closed["status"] == "not_run" and sim.specs == []
    assert "LiteRT#13533" in closed["reason"]
    plan = closed["memory_plan"]
    assert plan["recipe"] == recipe and plan["fits"] is False and plan["memory"] == 64 * GB
    assert plan["policy"] == V044_HELD
    assert f"{plan['need'] / GB:.1f} GB" in closed["reason"]
    assert offline.specs and offline.specs[0]["pi05"]["accelerator"] == "gpu"


def test_the_closed_loop_runs_an_int4_folder_on_linuxs_gpu(tmp_path, monkeypatch):
    result, sim, _ = _linux_gpu_run(tmp_path, monkeypatch, "int4", 64 * GB)
    closed = result.manifest["closed_loop"]
    assert closed["status"] != "not_run" and sim.specs, closed.get("reason")
    plan = closed["protocol"]["memory_plan"]
    assert plan["fits"] is True and plan["recipe"] == "int4"
    # The GPU is planned at four times the largest graph's measured peak on the L4.
    assert plan["gpu_graphs"] == 4 * 2_103 * 2**20
    # Each child is planned with the compiled graphs' peaks, not the file-size factor.
    candidates = [s for s in sim.specs if s.get("side") == "candidate"]
    assert candidates and all(s["groot_memory"]["ram"] == plan["need"] for s in candidates)
    assert all(s["groot_memory"]["candidate_gpu"] == plan["gpu_graphs"] for s in candidates)


def test_the_closed_loop_runs_an_int8_folder_where_the_memory_holds_it(tmp_path, monkeypatch):
    result, sim, _ = _linux_gpu_run(tmp_path, monkeypatch, "int8", 96 * GB)
    closed = result.manifest["closed_loop"]
    assert closed["status"] != "not_run" and sim.specs
    assert closed["protocol"]["memory_plan"]["fits"] is True


@pytest.mark.parametrize(("gpu_gb", "children"), [(24, None), (64, 1)], ids=str)
def test_an_int8_candidate_on_linuxs_gpu_is_bounded_by_the_gpus_memory(
    tmp_path, monkeypatch, gpu_gb, children
):
    # The RAM plan passes at 96 GB; each child's graphs on the GPU are what bounds the children:
    # on a 24 GB GPU, as an L4 has, not even one fits, and the run stops before it starts one.
    _, sim, _ = _linux_gpu_run(tmp_path, monkeypatch, "int8", 96 * GB)
    spec = next(s for s in sim.specs if s.get("side") == "candidate")
    per_child = spec["groot_memory"]["candidate_gpu"]
    gpu = types.SimpleNamespace(total_memory=gpu_gb * GB)
    cuda = types.SimpleNamespace(is_available=lambda: True, get_device_properties=lambda i: gpu)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
    ns = _namespace(vla_verify.PI05_CLOSED_LOOP_SCRIPT)
    if children is None:
        assert per_child > 24 * GB
        with pytest.raises(ns["Stopped"]):
            ns["memory_children"](spec, 96 * GB)
    else:
        assert ns["memory_children"](spec, 96 * GB) == children


def test_the_closed_loop_on_a_mac_gpu_is_refused_for_the_platform(tmp_path):
    tree = pi05_tree(tmp_path)
    gpu = {**pi05_runtime(), "accelerator": "gpu"}
    offline = FakeEnv("vla-pi05", lambda spec: (0, offline_report(runtime=gpu)))
    sim = FakeEnv("vla-pi05-sim", sim_handler(*_closed_loop(0)))
    mac = vla_verify.run_vla_verify(request(tree, offline, sim, backend="gpu", platform="darwin"))
    assert "Linux only" in mac.manifest["closed_loop"]["reason"] and sim.specs == []


def test_the_closed_loop_runs_a_litert_folder_on_linuxs_cpu(tmp_path):
    result, sim, _, _ = _closed_loop_run(tmp_path)
    assert result.manifest["closed_loop"]["status"] != "not_run" and sim.specs
    assert "memory_plan" not in result.manifest["closed_loop"].get("protocol", {})


def test_a_truncated_weights_file_stops_the_memory_plan(tmp_path):
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"weights" * 64)
    with pytest.raises(ValueError, match="header claims"):
        vla_pi05_verify.policy_parameters(weights)


def test_a_chunk_shorter_than_libero_s_horizon_is_refused_before_the_simulator(tmp_path):
    result, sim, _, _ = _closed_loop_run(tmp_path, chunk_size=8, n_action_steps=8)
    closed = result.manifest["closed_loop"]
    assert closed["status"] == "not_applicable"
    assert "chunk_size is 8" in closed["reason"] and "10 actions" in closed["reason"]
    assert not sim.specs
    assert vla_pi05_verify.closed_loop_refusal({"chunk_size": 10}) is None
    assert "chunk_size" in (vla_pi05_verify.closed_loop_refusal({"chunk_size": "50"}) or "")


def test_a_config_without_chunk_size_runs_at_lerobots_default():
    # LeRobot fills a missing chunk_size with PI05Config's default, 50, which holds 10 actions.
    assert vla_pi05_verify.closed_loop_refusal({}) is None
    assert vla_pi05_verify.DEFAULT_CHUNK_SIZE == 50


# sha256 of SmolVLA's and GR00T's closed-loop scripts, which their cached references are keyed on
# (`reference_key_fields`' closed_loop_script_sha256), and the whole key test_vla_reference_cache's
# `_fields` gives each of them. π0.5 runs its own script; a change here is a change to those
# policies' keys and must be one on purpose. The last one: their candidates' constant tensor
# sharing, off on Linux (`vla_litert.gpu_sharing`, LiteRT#13533); at origin/main 85a253a0 they
# were 3135691a… and fd54f090….
MAIN_CLOSED_LOOP_SHA256 = {
    "smolvla": "88a68e44c940e5a82981174a01cbec34402a6d095ff0f5993c0f42e00b7425f6",
    "groot": "ed80b9ecdd09d5e6b8063ca0cb27cb13c65e2472c99d7744fbec7cfcbfc301df",
}
MAIN_REFERENCE_KEY = {
    "smolvla": "61008ead31597f009d68b1487120a334d71f6db8aca8d3290a5dbe98e76a3e14",
    "groot": "2c1da6f80bbfd004f62677dddec49d834f6ac6d1f39904db0a7f3b6f40d22cca",
}
# The key `_closed_loop_run`'s π0.5 run caches its reference under: its script less the
# candidate's serving code (`vla_verify.PI05_REFERENCE_KEY_SCRIPT`), its horizon and its pinned
# tokenizer and what that computes. A change to any of them changes it, and must be one on purpose.
PI05_REFERENCE_KEY = "47344231c2754d3e87e5d908ab4e1ee404dac0c4f361bba6579655367c6cf4b0"


# litetune's version is in every key; the tests that compare the keys above pin it to 0.13.1.
KEYED_VERSION = "0.13.1"


def test_smolvla_and_groot_keep_the_closed_loop_scripts_their_references_were_keyed_on(
    tmp_path, monkeypatch
):
    import hashlib

    monkeypatch.setattr(vla_verify, "__version__", KEYED_VERSION)

    from test_vla_reference_cache import _fields, _policy

    scripts = {
        "smolvla": vla_verify.CLOSED_LOOP_SCRIPT,
        "groot": vla_verify.GROOT_CLOSED_LOOP_SCRIPT,
    }
    policy = _policy(tmp_path)
    for name, script in scripts.items():
        assert hashlib.sha256(script.encode("utf-8")).hexdigest() == MAIN_CLOSED_LOOP_SHA256[name]
        assert vla_pi05_verify.PI05_CANDIDATE_SOURCE not in script
        fields = _fields(policy, script=script)
        assert fields["code"]["closed_loop_script_sha256"] == MAIN_CLOSED_LOOP_SHA256[name]
        assert "n_action_steps" not in fields["protocol"]
        assert "pi05_tokenizer" not in fields["protocol"]
        assert vla_verify.reference_key(fields) == MAIN_REFERENCE_KEY[name]
    # π0.5's script is theirs with its candidate and hooks, the __main__ block still last.
    pi05 = vla_verify.PI05_CLOSED_LOOP_SCRIPT
    assert vla_pi05_verify.PI05_CANDIDATE_SOURCE in pi05
    assert pi05.rstrip().endswith('if __name__ == "__main__":\n    main()')
    assert pi05.index("_PI05_LISTING = {}") < pi05.index('if __name__ == "__main__":')


def test_the_action_horizon_keys_the_reference(tmp_path, monkeypatch):
    from test_vla_reference_cache import _fields, _policy

    monkeypatch.setattr(vla_verify, "__version__", KEYED_VERSION)

    policy = _policy(tmp_path)
    plain = vla_verify.reference_key(_fields(policy))
    ten = vla_verify.reference_key(_fields(policy, protocol={"n_action_steps": 10}))
    five = vla_verify.reference_key(_fields(policy, protocol={"n_action_steps": 5}))
    assert len({plain, ten, five}) == 3
    result, _, _, _ = _closed_loop_run(tmp_path / "run")
    closed = result.manifest["closed_loop"]
    assert closed["protocol"]["n_action_steps"] == 10
    # The key the run cached its reference under is the one that horizon gives.
    assert closed["reference_run"].get("cache_key") == PI05_REFERENCE_KEY


def test_the_closed_loop_pins_the_tokenizer_and_keys_the_reference_on_what_it_computes(tmp_path):
    from test_vla_verify import TOKENIZER_COMMIT

    result, sim, _, _ = _closed_loop_run(tmp_path)
    closed = result.manifest["closed_loop"]
    assert closed["status"] == "measured", closed
    pinned = {
        "source": "hub",
        "model": "google/paligemma-3b-pt-224",
        "requested": None,
        "revision": TOKENIZER_COMMIT,
        "fingerprint": TOKENIZER_FINGERPRINT,
    }
    (listing_spec,) = [s for s in sim.specs if s["mode"] == "tasks"]
    assert listing_spec["pi05_tokenizer_model"] == "google/paligemma-3b-pt-224"
    rollouts = [s for s in sim.specs if s["mode"] == "rollouts"]
    assert rollouts and all(s["pi05_tokenizer"] == pinned for s in rollouts)
    # The key names the tokenizer by what it computes, not where it was read from.
    assert closed["protocol"]["pi05_tokenizer"] == {"fingerprint": TOKENIZER_FINGERPRINT}
    cached = json.loads(Path(closed["reference_run"]["cache_path"]).read_text("utf-8"))
    assert cached["fields"]["protocol"]["pi05_tokenizer"] == {"fingerprint": TOKENIZER_FINGERPRINT}


@pytest.mark.parametrize(
    "listed",
    [
        {"model": "google/paligemma-3b-pt-224"},
        {"source": "hub", "model": "google/paligemma-3b-pt-224", "fingerprint": "ab" * 32},
        {"source": "hub", "model": "someone/else", "revision": "c" * 40, "fingerprint": "ab" * 32},
        {"source": "disk", "fingerprint": "ab" * 32},
        {"source": "folder"},
    ],
)
def test_a_listing_that_does_not_say_which_tokenizer_it_loaded_stops_the_closed_loop(
    tmp_path, listed
):
    tree = pi05_tree(tmp_path)
    offline = FakeEnv("vla-pi05", lambda spec: (0, offline_report(runtime=pi05_runtime())))
    sim = FakeEnv(
        "vla-pi05-sim", sim_handler(*_closed_loop(0), tasks={**listing(), "pi05_tokenizer": listed})
    )
    result = vla_verify.run_vla_verify(request(tree, offline, sim))
    assert result.manifest["closed_loop"]["status"] == "failed"
    assert "tokenizer" in result.manifest["closed_loop"]["reason"]
    assert not [s for s in sim.specs if s["mode"] == "rollouts"]


def test_a_tokenizer_that_changed_since_the_convert_stops_the_closed_loop(tmp_path):
    # The same processor files and the same Hub id, but the Hub's tokenizer computes otherwise now:
    # both sides would load the new one alike, so only the export's fingerprint shows it.
    tree = pi05_tree(tmp_path)
    offline = FakeEnv("vla-pi05", lambda spec: (0, offline_report(runtime=pi05_runtime())))
    changed = {
        "source": "hub",
        "model": "google/paligemma-3b-pt-224",
        "requested": None,
        "revision": "d" * 40,
        "fingerprint": "cd" * 32,
    }
    sim = FakeEnv(
        "vla-pi05-sim",
        sim_handler(*_closed_loop(0), tasks={**listing(), "pi05_tokenizer": changed}),
    )
    result = vla_verify.run_vla_verify(request(tree, offline, sim))
    closed = result.manifest["closed_loop"]
    assert closed["status"] == "failed"
    assert "the export was converted with" in closed["reason"] and "ab" * 32 in closed["reason"]
    assert not [s for s in sim.specs if s["mode"] == "rollouts"]


def test_a_folder_tokenizer_needs_no_hub_id_or_commit_in_the_listing():
    interface = {"tokenizer_fingerprint": TOKENIZER_FINGERPRINT}
    folder = {"source": "folder", "fingerprint": TOKENIZER_FINGERPRINT}
    assert (
        vla_verify.pi05_listed_tokenizer_problem(folder, "google/paligemma-3b-pt-224", interface)
        is None
    )
    # An interface with no fingerprint holds the listing to nothing: refused.
    assert "the export was converted with" in (
        vla_verify.pi05_listed_tokenizer_problem(folder, "google/paligemma-3b-pt-224", {}) or ""
    )
    pinned = {
        "source": "hub",
        "model": "google/paligemma-3b-pt-224",
        "revision": "c" * 40,
        "fingerprint": TOKENIZER_FINGERPRINT,
    }
    # A config that pins its tokenizer's revision names the same repository.
    assert (
        vla_verify.pi05_listed_tokenizer_problem(pinned, "google/paligemma-3b-pt-224@v1", interface)
        is None
    )


def test_the_tokenizers_fingerprint_is_in_the_reference_key(tmp_path):
    from test_vla_reference_cache import _fields, _policy

    policy = _policy(tmp_path)
    one = _fields(policy, protocol={"pi05_tokenizer": {"fingerprint": "ab" * 32}})
    other = _fields(policy, protocol={"pi05_tokenizer": {"fingerprint": "cd" * 32}})
    assert vla_verify.reference_key(one) != vla_verify.reference_key(other)
    assert "pi05_tokenizer" not in _fields(policy)["protocol"]


class _Backend:
    """A tokenizers backend as `tokenizer_fingerprint` reads it."""

    def __init__(self, vocab: dict[str, int], padding: Any = None) -> None:
        self._data = {"truncation": padding, "padding": padding, "model": {"vocab": vocab}}

    def to_str(self) -> str:
        return json.dumps(self._data)


class _FingerprintedTokenizer:
    def __init__(self, vocab: dict[str, int], padding: Any = None) -> None:
        self.backend_tokenizer = _Backend(vocab, padding)


VOCAB = {"<pad>": 0, "a": 1}


def test_a_tokenizer_is_fingerprinted_by_what_it_computes_not_its_padding():
    ns = _namespace(ps.LOADER_SOURCE)
    plain = ns["tokenizer_fingerprint"](_FingerprintedTokenizer(VOCAB))
    # LeRobot's tokenizer step sets truncation and padding on each call; save_pretrained then
    # writes them, so a tune output's copy carries them and the Hub's files do not.
    saved = ns["tokenizer_fingerprint"](_FingerprintedTokenizer(VOCAB, {"Fixed": 200}))
    other = ns["tokenizer_fingerprint"](_FingerprintedTokenizer({**VOCAB, "b": 2}))
    assert plain == saved != other
    assert len(plain) == 64 and set(plain) <= set("0123456789abcdef")


HUB = "google/paligemma-3b-pt-224"
# The commit each revision resolves to on the fake Hub.
COMMITS = {None: "c" * 40, "v1": "e" * 40}


def _pin_harness(monkeypatch, tmp_path, hub: bool = True):
    """The closed-loop script's namespace with a fake LeRobot tokenizer step and Hub: what each
    AutoTokenizer load was, and what each hf_hub_download asked for. `hub=False` is a host with
    Hub access off and nothing cached: every download raises."""
    import types

    from test_vla_reference_cache import _fake_torch

    monkeypatch.setitem(sys.modules, "torch", _fake_torch())
    monkeypatch.setenv("HF_HUB_OFFLINE", "1" if not hub else "0")
    loaded: list[tuple[Any, ...]] = []
    downloads: list[tuple[Any, ...]] = []
    vocabs: dict[str, dict[str, int]] = {HUB: VOCAB}

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(repo_id, revision=None, code_revision=None, **kw):
            loaded.append((str(repo_id), revision, code_revision))
            return _FingerprintedTokenizer(vocabs[str(repo_id)], {"Fixed": 200})

    tokenizer_processor = types.SimpleNamespace(AutoTokenizer=AutoTokenizer, original=AutoTokenizer)
    processor = types.SimpleNamespace(tokenizer_processor=tokenizer_processor)
    for name in ("lerobot", "lerobot.configs"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "lerobot.processor", processor)
    monkeypatch.setitem(sys.modules, "lerobot.processor.tokenizer_processor", tokenizer_processor)

    def hf_hub_download(repo, filename, revision=None):
        downloads.append((repo, filename, revision))
        if not hub:
            raise OSError("offline and not in the cache")
        return str(tmp_path / "snapshots" / COMMITS[revision] / filename)

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=hf_hub_download)
    )
    ns = _namespace(vla_verify.PI05_CLOSED_LOOP_SCRIPT)
    return ns, tokenizer_processor, loaded, vocabs, downloads


def _listing_of(monkeypatch, ns, tokenizer_processor, name: str, revision: str | None = None):
    """`list_tasks` as the closed loop's listing runs it, LeRobot's part replaced by a listing that
    builds a preprocessor whose tokenizer step loads `name` as TokenizerProcessorStep does."""
    import types

    tokenizer_processor.AutoTokenizer = tokenizer_processor.original  # a listing per process
    step = type("TokenizerProcessorStep", (), {})()
    pre = types.SimpleNamespace(steps=[step])

    def smolvla_list_tasks(spec):
        step.input_tokenizer = tokenizer_processor.AutoTokenizer.from_pretrained(
            name, revision=revision, code_revision=revision
        )
        ns["_PI05_LISTING"]["pre"] = pre
        return {"suites": {}}

    configs = types.SimpleNamespace(
        PreTrainedConfig=types.SimpleNamespace(from_pretrained=lambda path: object())
    )
    monkeypatch.setitem(sys.modules, "lerobot.policies", types.ModuleType("lerobot.policies"))
    monkeypatch.setitem(sys.modules, "lerobot.configs.policies", configs)
    ns["_smolvla_list_tasks"] = smolvla_list_tasks
    return ns["list_tasks"]({"policy": "/policy"})["pi05_tokenizer"]


def test_the_listing_records_a_hub_tokenizer_at_the_commit_its_revision_resolves_to(
    monkeypatch, tmp_path
):
    ns, tp, loaded, _, downloads = _pin_harness(monkeypatch, tmp_path)
    fingerprint = ns["tokenizer_fingerprint"](_FingerprintedTokenizer(VOCAB))
    assert _listing_of(monkeypatch, ns, tp, HUB) == {
        "source": "hub",
        "model": HUB,
        "requested": None,
        "revision": COMMITS[None],
        "fingerprint": fingerprint,
    }
    assert loaded == [(HUB, COMMITS[None], COMMITS[None])]
    # A revision the processor names is the one resolved, not main.
    listed = _listing_of(monkeypatch, ns, tp, HUB, revision="v1")
    assert (listed["requested"], listed["revision"]) == ("v1", COMMITS["v1"])
    assert loaded[-1] == (HUB, COMMITS["v1"], COMMITS["v1"])
    assert downloads[-1] == (HUB, "tokenizer_config.json", "v1")


def test_a_tune_outputs_folder_tokenizer_lists_with_no_hub_access(monkeypatch, tmp_path):
    # A tuned policy carries its tokenizer (lerobot 0.7.1 saves it as a processor artifact): a
    # host with HF_HUB_OFFLINE=1 and the gated repository not cached lists it all the same.
    ns, tp, loaded, vocabs, downloads = _pin_harness(monkeypatch, tmp_path, hub=False)
    folder = tmp_path / "tuned" / "policy" / "tokenizer"
    folder.mkdir(parents=True)
    vocabs[str(folder)] = VOCAB
    listed = _listing_of(monkeypatch, ns, tp, str(folder))
    assert listed == {
        "source": "folder",
        "fingerprint": ns["tokenizer_fingerprint"](_FingerprintedTokenizer(VOCAB)),
    }
    assert downloads == [] and loaded == [(str(folder), None, None)]


def test_a_tuned_and_an_untuned_policy_with_one_tokenizer_key_their_tokenizer_alike(
    monkeypatch, tmp_path
):
    # The two real sources: the Hub's tokenizer and a tune output's own copy of it (saved with
    # its padding set). Their tokenizer identity is one; the keys still differ by the policy.
    from test_vla_reference_cache import _fields, _policy

    ns, tp, _, vocabs, _ = _pin_harness(monkeypatch, tmp_path)
    folder = tmp_path / "tuned" / "policy" / "tokenizer"
    folder.mkdir(parents=True)
    vocabs[str(folder)] = dict(VOCAB)
    hub = _listing_of(monkeypatch, ns, tp, HUB)
    tuned = _listing_of(monkeypatch, ns, tp, str(folder))
    assert hub["source"] == "hub" and tuned["source"] == "folder"
    assert hub["fingerprint"] == tuned["fingerprint"]
    one, other = _policy(tmp_path / "a"), _policy(tmp_path / "b")
    (other / "model.safetensors").write_bytes(b"other weights")
    identity = {"pi05_tokenizer": {"fingerprint": hub["fingerprint"]}}
    same = {"pi05_tokenizer": {"fingerprint": tuned["fingerprint"]}}
    assert vla_verify.reference_key(_fields(one, protocol=identity)) == vla_verify.reference_key(
        _fields(one, protocol=same)
    )
    assert vla_verify.reference_key(_fields(one, protocol=identity)) != vla_verify.reference_key(
        _fields(other, protocol=same)
    )


def test_a_child_loads_what_the_listing_loaded_and_refuses_the_rest(monkeypatch, tmp_path):
    ns, tp, loaded, vocabs, _ = _pin_harness(monkeypatch, tmp_path)
    fingerprint = ns["tokenizer_fingerprint"](_FingerprintedTokenizer(VOCAB))
    hub = {
        "source": "hub",
        "model": HUB,
        "requested": "v1",
        "revision": COMMITS["v1"],
        "fingerprint": fingerprint,
    }
    ns["pi05_pin_tokenizer"](hub)
    pinned = tp.AutoTokenizer
    for asked in (None, "v1", COMMITS["v1"]):
        pinned.from_pretrained(HUB, revision=asked, code_revision=asked)
    assert loaded == [(HUB, COMMITS["v1"], COMMITS["v1"])] * 3
    with pytest.raises(RuntimeError, match="pinned"):
        pinned.from_pretrained("someone/else", revision=None, code_revision=None)
    with pytest.raises(RuntimeError, match="pinned"):
        pinned.from_pretrained(HUB, revision="d" * 40, code_revision="d" * 40)
    # A local folder loads as it is, held to what the listing's tokenizer computes.
    same, other = tmp_path / "same", tmp_path / "other"
    same.mkdir()
    other.mkdir()
    vocabs[str(same)], vocabs[str(other)] = VOCAB, {**VOCAB, "b": 2}
    pinned.from_pretrained(str(same), revision=None, code_revision=None)
    with pytest.raises(RuntimeError, match="does not compute what this run pinned"):
        pinned.from_pretrained(str(other), revision=None, code_revision=None)
    with pytest.raises(RuntimeError, match="pinned"):
        pinned.from_pretrained(str(tmp_path / "missing"), revision=None, code_revision=None)
    # A listing that loaded a folder lets no side load the Hub's instead.
    tp.AutoTokenizer = tp.original
    ns["pi05_pin_tokenizer"]({"source": "folder", "fingerprint": fingerprint})
    with pytest.raises(RuntimeError, match="pinned"):
        tp.AutoTokenizer.from_pretrained(HUB, revision=None, code_revision=None)


def test_the_scripts_pin_the_tokenizer_before_lerobot_builds_it():
    source = vla_verify.PI05_CLOSED_LOOP_SCRIPT
    listing_body = source[source.rindex("def list_tasks(spec):") :]
    assert listing_body.index("pi05_pin_tokenizer(") < listing_body.index("_smolvla_list_tasks(")
    assert "tokenizer_fingerprint(step.input_tokenizer)" in listing_body
    child = source[source.rindex("def run_child(spec):") :]
    assert 'pi05_pin_tokenizer(spec["pi05_tokenizer"])' in child
    assert child.index("pi05_pin_tokenizer(") < child.index("_smolvla_run_child(spec)")


def test_the_listing_refuses_a_preprocessor_loading_from_two_sources(monkeypatch, tmp_path):
    ns, tp, _, vocabs, _ = _pin_harness(monkeypatch, tmp_path)
    folder = tmp_path / "tokenizer"
    folder.mkdir()
    vocabs[str(folder)] = VOCAB
    ns["pi05_pin_tokenizer"]({})
    tp.AutoTokenizer.from_pretrained(HUB, revision=None, code_revision=None)
    with pytest.raises(RuntimeError, match="two sources"):
        tp.AutoTokenizer.from_pretrained(str(folder), revision=None, code_revision=None)


def test_a_listing_that_measures_no_tokenizer_fingerprint_stops_the_closed_loop(tmp_path):
    from test_vla_verify import TOKENIZER_COMMIT

    tree = pi05_tree(tmp_path)
    offline = FakeEnv("vla-pi05", lambda spec: (0, offline_report(runtime=pi05_runtime())))
    unmeasured = {
        **listing(),
        "pi05_tokenizer": {"model": "google/paligemma-3b-pt-224", "revision": TOKENIZER_COMMIT},
    }
    sim = FakeEnv("vla-pi05-sim", sim_handler(*_closed_loop(0), tasks=unmeasured))
    result = vla_verify.run_vla_verify(request(tree, offline, sim))
    assert result.manifest["closed_loop"]["status"] == "failed"
    assert "what it computes" in result.manifest["closed_loop"]["reason"]
    assert not [s for s in sim.specs if s["mode"] == "rollouts"]


def test_a_pi05_child_draws_its_noise_per_episode_through_sample_noise(monkeypatch):
    import types

    from test_vla_reference_cache import _fake_torch

    monkeypatch.setitem(sys.modules, "torch", _fake_torch())
    body = vla_verify.PI05_CLOSED_LOOP_SCRIPT
    # π0.5's hooks: its child loads the policy before SmolVLA's child serves the candidate,
    # whose noise seeding goes to π0.5's (the call order is run in _pi05_child).
    child = body[body.rindex("def run_child(spec):") :]
    assert child.index("pi05_eval_loader(") < child.index("_smolvla_run_child(spec)")
    seed = body[body.rindex("def seed_episode_noise(") :]
    assert "seed_pi05_noise(lerobot_eval, modeling_pi05)" in seed[: seed.index("\ndef ")]
    ns = _namespace(body)
    policy = types.SimpleNamespace()
    current: dict[str, Any] = {}
    drawn: list[Any] = []

    def run_one(task_group, task_id, env, **kwargs):
        current["key"] = (task_group, task_id)
        lerobot_eval.rollout(env=env, seeds=[7])

    def rollout(**kwargs):
        # As PI05Pytorch.sample_actions draws it when given no noise.
        drawn.append(modeling.PI05Pytorch.sample_noise(policy, (1, 50, 32), "cpu"))

    lerobot_eval = types.SimpleNamespace(run_one=run_one, rollout=rollout)
    modeling = types.SimpleNamespace(PI05Pytorch=type("PI05Pytorch", (), {}))
    counted = ns["seed_pi05_noise"](lerobot_eval, modeling)
    lerobot_eval.run_one("libero_spatial", 3, env=None)
    assert counted["draws"] == 1 and len(drawn) == 1


def test_pi05_graphs_reads_the_interface_and_refuses_a_foreign_file(tmp_path):
    iface = interface_block(RAW, SIGNATURES)
    got = pi05_graphs(tmp_path, iface, "cpu")
    assert isinstance(got, dict) and got["runtime"] == "litert"
    assert got["paths"]["head"] == str(tmp_path / "head.tflite")
    assert got["interface"]["camera_keys"] == [*CAMERAS, *EMPTY]
    # The offline run holds the policy's tokenizer to the export's.
    assert got["interface"]["tokenizer_fingerprint"] == TOKENIZER_FINGERPRINT
    # A folder whose interface records no fingerprint is refused, with what to do.
    for fingerprint in (None, "AB" * 32):
        older = {k: v for k, v in iface.items() if k != "tokenizer_fingerprint"}
        if fingerprint is not None:
            older["tokenizer_fingerprint"] = fingerprint
        refused = pi05_graphs(tmp_path, older, "cpu")
        assert isinstance(refused, str) and "tokenizer_fingerprint" in refused, refused
        assert "convert the policy again" in refused
    bad = json.loads(json.dumps(iface))
    bad["graphs"]["head"]["file"] = "../x.tflite"
    assert isinstance(pi05_graphs(tmp_path, bad, "cpu"), str)
    assert isinstance(pi05_graphs(tmp_path, iface, "npu"), str)


# ---------------------------------------------------------------------------
# tune
# ---------------------------------------------------------------------------


def split_file(tmp_path: Path) -> Path:
    _, _, split = make_tree(tmp_path / "tree")
    return split


def test_a_pi05_tune_runs_in_vla_pi05_with_pi05configs_defaults(tmp_path):
    model = policy_dir(tmp_path / "policy")
    req = vla_tune.VlaTuneRequest(
        data=split_file(tmp_path), output_dir=tmp_path / "T", model=str(model)
    )
    assert req.policy_type == "pi05" and req.env is envs.VLA_PI05
    assert req.batch == 64 and req.rate == 2.5e-5 and req.decay_rate == pytest.approx(2.5e-6)
    split = vla_tune.read_split(req.data)
    plan = vla_tune.plan_run(req, 1000)
    assert plan.steps == vla_tune.PI05_DEFAULT_STEPS == 30_000
    argv = vla_tune.train_argv(req, split, steps=plan.steps, device="cuda")
    assert "--policy.optimizer_lr=2.5e-05" in argv
    assert any(a.startswith("--policy.scheduler_decay_lr=2.5") for a in argv)
    assert not any(a.startswith("--peft.") for a in argv)
    assert req.as_dict()["policy"] == "pi05" and req.as_dict()["lora_targets"] is None


def test_a_full_pi05_tune_trains_every_weight_whatever_the_checkpoint_froze(tmp_path):
    # The summary says "every weight" (PI05Config's default); a checkpoint trained with its VLM
    # frozen carries both switches, which lerobot-train would keep from its config.json.
    model = policy_dir(tmp_path / "policy", train_expert_only=True, freeze_vision_encoder=True)
    req = vla_tune.VlaTuneRequest(
        data=split_file(tmp_path), output_dir=tmp_path / "T", model=str(model)
    )
    argv = vla_tune.train_argv(req, vla_tune.read_split(req.data), steps=10, device="cuda")
    assert "--policy.train_expert_only=false" in argv
    assert "--policy.freeze_vision_encoder=false" in argv


@pytest.mark.parametrize("device", ["mps", "cuda", "cpu", None])
@pytest.mark.parametrize("method", ["lora", "full"])
def test_a_pi05_tune_trains_without_torch_compile_on_every_device(tmp_path, device, method):
    # v044's config.json asks for torch.compile: on mps inductor's generated Metal kernel did not
    # compile, and on CUDA the compiled first backward ran out of an A100's 40 GB at batch 16
    # (`tune --method lora`, 2026-12-25). PI05Config's default is off.
    model = policy_dir(tmp_path / "policy", compile_model=True)
    req = vla_tune.VlaTuneRequest(
        data=split_file(tmp_path), output_dir=tmp_path / "T", model=str(model), method=method
    )
    argv = vla_tune.train_argv(req, vla_tune.read_split(req.data), steps=10, device=device)
    given = [a for a in argv if a.startswith("--policy.compile_model=")]
    assert given == ["--policy.compile_model=false"]


def test_a_pi05_lora_tune_leaves_the_checkpoints_freezing_to_peft(tmp_path):
    model = policy_dir(tmp_path / "policy")
    req = vla_tune.VlaTuneRequest(
        data=split_file(tmp_path), output_dir=tmp_path / "T", model=str(model), method="lora"
    )
    argv = vla_tune.train_argv(req, vla_tune.read_split(req.data), steps=10, device="cuda")
    assert not any(
        a.startswith(("--policy.train_expert_only=", "--policy.freeze_vision_encoder="))
        for a in argv
    )


def test_a_pi05_lora_tune_takes_lerobots_peft_defaults_for_pi05(tmp_path):
    model = policy_dir(tmp_path / "policy")
    req = vla_tune.VlaTuneRequest(
        data=split_file(tmp_path), output_dir=tmp_path / "T", model=str(model), method="lora"
    )
    assert (req.rank, req.alpha, req.rate) == (16, 8, 2.5e-5)
    argv = vla_tune.train_argv(req, vla_tune.read_split(req.data), steps=10, device="cuda")
    assert "--peft.r=16" in argv and "--peft.lora_alpha=8" in argv
    (target,) = [a for a in argv if a.startswith("--peft.target_modules=")]
    pattern = target.split("=", 1)[1]
    import re

    names = [
        "model.paligemma_with_expert.gemma_expert.model.layers.0.self_attn.q_proj",
        "model.paligemma_with_expert.gemma_expert.model.layers.17.self_attn.v_proj",
        "model.action_in_proj",
        "model.time_mlp_out",
    ]
    assert all(re.fullmatch(pattern, n) for n in names)
    for untouched in (
        "model.paligemma_with_expert.gemma_expert.model.layers.0.self_attn.k_proj",
        "model.paligemma_with_expert.paligemma.model.language_model.layers.0.self_attn.q_proj",
    ):
        assert not re.fullmatch(pattern, untouched)
    assert req.as_dict()["lora_targets"] == pattern


def test_the_train_script_runs_lerobot_train_through_the_strict_loader():
    script = vla_tune._VLA_TRAIN_SCRIPT
    assert '"--lerobot-train-pi05"' in script and 'lerobot_train("pi05")' in script
    assert "pi05_strict_from_pretrained()" in script


def _offline_run_to_the_tokenizer(monkeypatch, tokenizer: Any, interface: dict[str, Any]) -> Any:
    """The offline script's `run` with LeRobot faked up to the preprocessor, whose tokenizer step
    holds `tokenizer`; the processor JSON is the same whatever the tokenizer is. What it raises
    or returns."""
    import types

    step = type("TokenizerProcessorStep", (), {})()
    step.input_tokenizer = tokenizer
    pre = types.SimpleNamespace(steps=[step])
    reached: list[str] = []
    torch = types.ModuleType("torch")
    torch.set_num_threads = lambda n: None  # type: ignore[attr-defined]
    data = types.ModuleType("torch.utils.data")
    data.default_collate = lambda batch: batch  # type: ignore[attr-defined]
    policies = types.ModuleType("lerobot.policies")
    policies.make_pre_post_processors = lambda **kw: (pre, object())  # type: ignore[attr-defined]
    pi05 = types.ModuleType("lerobot.policies.pi05")
    pi05.modeling_pi05 = object()  # type: ignore[attr-defined]
    datasets = types.ModuleType("lerobot.datasets")
    for name in ("LeRobotDataset", "LeRobotDatasetMetadata", "resolve_delta_timestamps"):
        setattr(datasets, name, lambda *a, **kw: None)
    modules = {
        "torch": torch,
        "torch.utils": types.ModuleType("torch.utils"),
        "torch.utils.data": data,
        "lerobot": types.ModuleType("lerobot"),
        "lerobot.datasets": datasets,
        "lerobot.policies": policies,
        "lerobot.policies.pi05": pi05,
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    ns = _namespace(OFFLINE_SCRIPT)
    ns["check_metadata"] = lambda meta, ds: ({}, None)
    ns["pi05_load"] = lambda path: types.SimpleNamespace(config=object())

    def past_the_tokenizer(pre):
        reached.append("truncation")
        raise RuntimeError("past the tokenizer")

    ns["pi05_refuse_truncation"] = past_the_tokenizer
    spec = {
        "dataset": {"repo_id": "d", "root": "/d", "revision": "r"},
        "threads": 1,
        "policy": "/policy",
        "pi05": {"interface": interface},
    }
    try:
        ns["run"](spec)
    except Exception as exc:  # noqa: BLE001 - the test reads which one
        return exc, reached
    raise AssertionError("run returned")


def test_offline_verify_refuses_a_tokenizer_that_changed_since_the_convert(monkeypatch):
    fingerprint = _namespace(ps.LOADER_SOURCE)["tokenizer_fingerprint"]
    exported = fingerprint(_FingerprintedTokenizer(VOCAB))
    changed = _FingerprintedTokenizer({**VOCAB, "b": 2})
    raised, reached = _offline_run_to_the_tokenizer(
        monkeypatch, changed, {"tokenizer_fingerprint": exported}
    )
    assert type(raised).__name__ == "Refused" and reached == []
    assert raised.refusal == {
        "kind": "tokenizer",
        "loaded": fingerprint(changed),
        "exported": exported,
    }
    assert "the export was converted with" in str(raised)
    # The same tokenizer goes on; an interface with no fingerprint does not.
    raised, reached = _offline_run_to_the_tokenizer(
        monkeypatch,
        _FingerprintedTokenizer(VOCAB, {"Fixed": 200}),
        {"tokenizer_fingerprint": exported},
    )
    assert str(raised) == "past the tokenizer" and reached == ["truncation"]
    raised, reached = _offline_run_to_the_tokenizer(monkeypatch, _FingerprintedTokenizer(VOCAB), {})
    assert type(raised).__name__ == "Refused" and reached == []
    assert raised.refusal["exported"] is None


def test_a_changed_tokenizer_refused_offline_fails_the_tokenizer_check(tmp_path):
    tree = pi05_tree(tmp_path)
    refusal = {"kind": "tokenizer", "loaded": "cd" * 32, "exported": TOKENIZER_FINGERPRINT}
    offline = FakeEnv(
        "vla-pi05", lambda spec: (vla_verify.REFUSED_EXIT, {"error": "changed", "refusal": refusal})
    )
    result = vla_verify.run_vla_verify(request(tree, offline, platform="darwin"))
    assert outcomes(result.manifest)[vla_verify.TOKENIZER_CHECK] == "failed"
    assert result.manifest["offline"] == {"status": "refused", "refusal": refusal}
    assert offline.specs[0]["pi05"]["interface"]["tokenizer_fingerprint"] == TOKENIZER_FINGERPRINT


@pytest.mark.parametrize("quantizer", [None, "int4.json"], ids=["float", "quantized"])
def test_each_written_graph_gets_the_rank2_rewrite_after_it_is_quantized(tmp_path, quantizer):
    ns = _namespace(PI05_EXPORT_SCRIPT)
    calls: list[tuple[str, str]] = []

    def write(name):
        def go(src, dst, *rest):
            calls.append((name, Path(dst).name))
            Path(dst).write_bytes(b"tfl")

        return go

    class Graph:
        def signature(self):
            return [], []

    ns["link_or_copy"] = write("copy")
    ns["quantize"] = write("quantize")
    ns["quantizer_recipe"] = lambda q: []
    ns["vanishing_weights"] = lambda src, block: ([], [])
    ns["audit"] = lambda path: {}
    ns["weight_audit"] = lambda path, block, marked: []
    ns["open_graph"] = lambda *a: Graph()
    ns["graph_parity"] = lambda *a: {}
    ns["e2e"] = lambda *a: {}
    ns["rank2_fully_connected"] = lambda path: calls.append(("rank2", Path(path).name)) or 3
    spec = {"float_dir": str(tmp_path / "f"), "threads": 1}
    entry = {"out_dir": str(tmp_path / "o"), "quantizer": quantizer, "weight_block": 32}
    got = ns["recipe_answer"](
        spec, entry, np, None, {g: [] for g in ns["GRAPHS"]}, [], {}, None, {}
    )
    if quantizer is None:
        # A float file has no quantized weights: it is not read to find that out.
        assert calls == [("copy", f"{g}.tflite") for g in ns["GRAPHS"]]
        assert all(got["graphs"][g]["rank2_fully_connected"] == 0 for g in ns["GRAPHS"])
        return
    assert calls == [
        c for g in ns["GRAPHS"] for c in (("quantize", f"{g}.tflite"), ("rank2", f"{g}.tflite"))
    ]
    assert all(got["graphs"][g]["rank2_fully_connected"] == 3 for g in ns["GRAPHS"])


LAVAPIPE = (
    "I0000 environment.cc:571] Selected adapter: llvmpipe (LLVM 15.0.7, 256 bits), arch=, "
    "vendor=mesa, backend=Vulkan, adapterType=CPU"
)


@pytest.mark.parametrize(
    ("stderr", "said"),
    [(LAVAPIPE, "software adapter"), ("", "named no adapter")],
    ids=["software-adapter", "no-adapter-line"],
)
def test_a_linux_gpu_run_on_no_hardware_adapter_is_not_a_gpu_run(
    tmp_path, monkeypatch, stderr, said
):
    # A software rasterizer answers with success: lavapipe's fp32 embed returned zeros.
    result, sim, _ = _linux_gpu_run(tmp_path, monkeypatch, "int4", 64 * GB, offline_stderr=stderr)
    assert result.manifest["offline"]["status"] == "failed"
    assert said in result.manifest["offline"]["reason"]
    assert result.status == vla_verify.Status.FAILED_HARNESS and sim.specs == []


@pytest.mark.parametrize(
    ("answer", "status"),
    [
        ((vla_verify.REFUSED_EXIT, {"error": "refused", "refusal": {"kind": "width"}}), "refused"),
        ((1, None), "failed"),
    ],
    ids=["refusal", "crash"],
)
def test_a_linux_gpu_run_that_did_not_finish_keeps_its_own_failure(
    tmp_path, monkeypatch, answer, status
):
    # No adapter line from a run that stopped early says nothing about the adapter: the
    # refusal or the crash is what is reported.
    result, _, _ = _linux_gpu_run(
        tmp_path, monkeypatch, "int4", 64 * GB, offline_stderr="", offline_handler=lambda s: answer
    )
    offline = result.manifest["offline"]
    assert offline["status"] == status
    assert "adapter" not in json.dumps(offline)
    failed = [c["name"] for c in result.manifest["checks"] if c["outcome"] != "passed"]
    assert vla_verify.ACCELERATOR_CHECK not in failed


def test_a_software_adapter_is_said_even_when_the_run_was_refused(tmp_path, monkeypatch):
    refused = (vla_verify.REFUSED_EXIT, {"error": "refused", "refusal": {"kind": "width"}})
    result, _, _ = _linux_gpu_run(
        tmp_path,
        monkeypatch,
        "int4",
        64 * GB,
        offline_stderr=LAVAPIPE,
        offline_handler=lambda s: refused,
    )
    assert "software adapter" in result.manifest["offline"]["reason"]


def test_an_onnx_webgpu_run_is_not_held_to_an_adapter_line(tmp_path, monkeypatch):
    # ONNX Runtime's WebGPU provider writes no "Selected adapter" line; its profile is checked.
    served = {"runtime": "onnx", "provider": "webgpu", "accelerator": "gpu"}
    assert vla_verify.pi05_adapter_problem({"pi05": served}, [], "linux") is None
    litert = {"runtime": "litert", "accelerator": "gpu"}
    assert vla_verify.pi05_adapter_problem({"pi05": litert}, [], "linux") is not None
    assert vla_verify.pi05_adapter_problem({"pi05": litert}, [], "linux", finished=False) is None


def test_a_mac_gpu_run_names_no_adapter_line_and_runs(tmp_path):
    tree = pi05_tree(tmp_path)
    gpu = {**pi05_runtime(), "accelerator": "gpu"}
    offline = FakeEnv("vla-pi05", lambda spec: (0, offline_report(runtime=gpu)))
    sim = FakeEnv("vla-pi05-sim", sim_handler(*_closed_loop(0)))
    result = vla_verify.run_vla_verify(
        request(tree, offline, sim, backend="gpu", platform="darwin")
    )
    assert result.manifest["offline"]["status"] == "measured"


def _two_children(runtime, lines):
    def edit(report):
        report["child_runtimes"] = {"child-0": report["runtime"], "child-1": runtime}
        report["adapter_lines"] = {"child-0": [L4_ADAPTER], "child-1": lines}

    return edit


@pytest.mark.parametrize(
    ("second", "lines", "said"),
    [
        ({**pi05_runtime(), "accelerator": "cpu"}, [L4_ADAPTER], "different runtimes"),
        ({**pi05_runtime(), "accelerator": "gpu"}, [LAVAPIPE], "child child-1: "),
        ({**pi05_runtime(), "accelerator": "gpu"}, None, "child child-1: "),
    ],
    ids=["runtime", "software-adapter", "unread-log"],
)
def test_the_closed_loop_checks_every_childs_runtime_and_adapter(
    tmp_path, monkeypatch, second, lines, said
):
    result, sim, _ = _linux_gpu_run(
        tmp_path, monkeypatch, "int4", 64 * GB, candidate=_two_children(second, lines)
    )
    closed = result.manifest["closed_loop"]
    assert closed["status"] == "failed" and said in closed["reason"]


def test_the_merge_keeps_each_childs_runtime_and_adapter_lines(tmp_path, monkeypatch):
    ns = _namespace(vla_verify.PI05_CLOSED_LOOP_SCRIPT)
    seen = {}

    def base(spec, start, reports, seconds):
        seen["called"] = True
        return {"runtime": reports["child-0"]["runtime"]}

    monkeypatch.setitem(ns, "_smolvla_merge_reports", base)
    (tmp_path / "child-0.log").write_text(f"noise\n{L4_ADAPTER}\n", encoding="utf-8")
    gpu, cpu = {"accelerator": "gpu"}, {"accelerator": "cpu"}
    spec = {"output_dir": str(tmp_path)}
    merged = ns["merge_reports"](
        spec, {}, {"child-0": {"runtime": gpu}, "child-1": {"runtime": cpu}}, 1.0
    )
    assert seen["called"] and merged["runtime"] is None
    assert merged["child_runtimes"] == {"child-0": gpu, "child-1": cpu}
    # child-1 wrote no log: unread, which the host takes as no adapter named.
    assert merged["adapter_lines"] == {"child-0": [L4_ADAPTER], "child-1": None}
    same = ns["merge_reports"](spec, {}, {"child-0": {"runtime": gpu}}, 1.0)
    assert same["runtime"] == gpu


def test_the_host_gives_the_offline_run_its_own_work_directory_for_stages(tmp_path):
    tree = pi05_tree(tmp_path)
    offline = FakeEnv("vla-pi05", lambda spec: (0, offline_report(runtime=pi05_runtime())))
    sim = FakeEnv("vla-pi05-sim", sim_handler(*_closed_loop(0)))
    vla_verify.run_vla_verify(request(tree, offline, sim))
    spec = offline.specs[0]
    # Under litetune's cache root (LITETUNE_CACHE_DIR, conftest's), not the system temp.
    root = vla_verify.envs.litetune_cache_root() / vla_verify.PI05_STAGES_FOLDER
    assert Path(spec["stage_dir"]).parent == root
    assert Path(spec["report"]).parent != Path(spec["stage_dir"])
    # Removed with the run: nothing is left where the stages were kept.
    assert not Path(spec["stage_dir"]).exists() and list(root.iterdir()) == []


def test_an_int4_folder_is_judged_by_its_files_not_its_convert_json(tmp_path, monkeypatch):
    # A folder rewritten before convert.json recorded the rewrite (v044's int4 of 2026-12-27)
    # is not refused for the missing record: the candidate reads the graphs themselves.
    result, _, offline = _linux_gpu_run(tmp_path, monkeypatch, "int4", 64 * GB, rewritten=False)
    assert offline.specs and result.manifest["offline"]["status"] == "measured"


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_a_graph_with_an_int4_fc_linuxs_gpu_refuses_is_refused_before_any_opens(
    tmp_path, monkeypatch, platform
):
    seen = _pi05_litert_modules(monkeypatch)
    served = pi05_graphs(tmp_path, interface_block(RAW, SIGNATURES), "gpu")
    assert isinstance(served, dict)
    ns = _namespace(OFFLINE_SCRIPT)
    read: list[str] = []
    ns["pi05_rank3_int4_fc"] = lambda path: read.append(path) or (2 if "prefix" in path else 0)
    monkeypatch.setattr(sys, "platform", platform)
    if platform == "darwin":
        # The Metal delegate compiles such an op: nothing is read, nothing refused.
        ns["Pi05Candidate"](served, 3, opened=False)
        assert read == []
        return
    with pytest.raises(ns["Refused"]) as caught:
        ns["Pi05Candidate"](served, 3, opened=False)
    assert caught.value.refusal == {"kind": "rank2", "graph": "prefix", "ops": 2}
    assert "LiteRT#12496" in str(caught.value) and seen["alive"] == 0


def test_the_folder_report_records_each_graphs_rank2_count(tmp_path, run):
    result = export(tmp_path, recipes=("fp32", "int4"))
    assert result.outcome is Outcome.PASSED
    for recipe, count in (("fp32", 0), ("int4", 3)):
        record = json.loads(
            (tmp_path / "out" / recipe / CONVERT_RECORD_NAME).read_text(encoding="utf-8")
        )
        assert record["rank2_fully_connected"] == {g: count for g in GRAPHS}


@pytest.mark.parametrize(
    ("platform", "gpu", "table_ok", "want"),
    [
        ("linux", True, True, False),
        ("darwin", True, True, True),
        ("darwin", True, False, False),
        ("win32", True, True, True),
        ("darwin", False, True, False),
    ],
)
def test_one_sharing_rule_for_every_verify_script(monkeypatch, platform, gpu, table_ok, want):
    from litetune.vla_litert import EMBEDDING_TABLES_SOURCE

    ns: dict[str, Any] = {"__name__": "sharing_test"}
    exec(compile(EMBEDDING_TABLES_SOURCE, "<sharing>", "exec"), ns)
    ns["no_float_embedding_table"] = lambda path: table_ok
    monkeypatch.setattr(sys, "platform", platform)
    assert ns["gpu_sharing"]("x.tflite", gpu) is want
    # SmolVLA's, GR00T's, π0.5's and Whisper's scripts all carry it and call it.
    from litetune import stt_verify, vla_groot

    for source in (
        vla_verify.CANDIDATE_SOURCE,
        vla_groot.GROOT_CANDIDATE_SOURCE,
        vla_pi05_verify.PI05_CANDIDATE_SOURCE,
        stt_verify.LITERT_SCRIPT,
    ):
        assert "gpu_sharing(" in source


def test_an_edit_to_how_pi05s_graphs_are_served_leaves_the_reference_key(tmp_path, monkeypatch):
    monkeypatch.setattr(vla_verify, "__version__", KEYED_VERSION)
    key_script = vla_verify.PI05_REFERENCE_KEY_SCRIPT
    assert vla_pi05_verify._PI05_CANDIDATE not in key_script
    assert vla_pi05_verify._PI05_CANDIDATE in vla_verify.PI05_CLOSED_LOOP_SCRIPT
    # What the reference side runs of π0.5's own is keyed.
    assert vla_pi05_verify.PI05_REFERENCE_SOURCE in key_script
    for name in ("pi05_eval_loader", "pi05_refuse_truncation_everywhere", "pi05_tokenizer_held"):
        assert f"def {name}(" in vla_pi05_verify.PI05_REFERENCE_SOURCE
        assert f"def {name}(" not in vla_pi05_verify._PI05_CANDIDATE
    before = _closed_loop_run(tmp_path / "a")[0].manifest["closed_loop"]["reference_run"]
    assert before.get("cache_key") == PI05_REFERENCE_KEY
    monkeypatch.setattr(
        vla_verify,
        "PI05_CLOSED_LOOP_SCRIPT",
        vla_verify.PI05_CLOSED_LOOP_SCRIPT.replace(
            "class Pi05Candidate:", "class Pi05Candidate:\n    edited = True\n", 1
        ),
    )
    after = _closed_loop_run(tmp_path / "b")[0].manifest["closed_loop"]["reference_run"]
    assert after.get("cache_key") == PI05_REFERENCE_KEY


def test_a_folder_with_larger_graphs_than_v044s_is_planned_larger():
    sizes = dict(vla_pi05_verify.V044_GRAPH_FILES["int4"])
    same = vla_pi05_verify.linux_litert_gpu_plan("int4", V044_HELD, 64 * GB, sizes)
    assert same["graph_peaks"] == dict(vla_pi05_verify.LINUX_LITERT_GPU_PEAKS["int4"])
    bigger = vla_pi05_verify.linux_litert_gpu_plan(
        "int4", V044_HELD, 64 * GB, {**sizes, "prefix": sizes["prefix"] * 2}
    )
    assert bigger["file_scale"]["prefix"] == 2.0 and bigger["file_scale"]["head"] == 1.0
    want = 2 * vla_pi05_verify.LINUX_LITERT_GPU_PEAKS["int4"]["prefix"]
    assert bigger["graph_peaks"]["prefix"] == want
    assert bigger["gpu_graphs"] == 2 * same["gpu_graphs"]


# Offline verify's share of v044's policy (`OFFLINE_POLICY_OVERHEAD`): 28.2 GB.
V044_OFFLINE = int(4_143_404_816 * 4 * vla_pi05_verify.OFFLINE_POLICY_OVERHEAD)


@pytest.mark.parametrize(
    ("memory", "fits"), [(28 * GB, False), (29 * GB, True), (None, True)], ids=str
)
def test_offline_verify_is_planned_before_it_starts(tmp_path, monkeypatch, memory, fits):
    # Its peak is the policy's 28.2 GB while the references are computed (int4's largest graph
    # alone, 8.05 GB, and the process's own, are under it).
    result, _, offline = _linux_gpu_run(tmp_path, monkeypatch, "int4", memory)
    plan = result.manifest["offline_memory_plan"]
    assert plan["need"] == V044_OFFLINE and plan["memory"] == memory and plan["fits"] is fits
    assert bool(offline.specs) is fits
    if not fits:
        failed = [c for c in result.manifest["checks"] if c["outcome"] != "passed"]
        assert any("28.2 GB at its peak" in c["detail"] for c in failed)


@pytest.mark.parametrize(
    ("recipe", "peak"),
    # Offline verify's peak RSS of v044 on Linux's GPU accelerator (MEASUREMENTS.md, π0.5 on
    # Linux: LiteRT's GPU accelerator).
    [("fp32", 40.5e9), ("fp16", 39.9e9), ("int8", 30.2e9), ("int4", 26.2e9)],
)
def test_the_offline_plan_covers_linuxs_measured_peaks(tmp_path, recipe, peak):
    measured = vla_pi05_verify.linux_litert_gpu_plan(recipe, V044_OFFLINE, None)
    plan = vla_pi05_verify.offline_plan(V044_OFFLINE, tmp_path, measured, None)
    assert plan["need"] >= peak


def test_the_offline_policy_share_covers_the_measured_peaks():
    # 25.71 GB (ONNX fp32 and int8), 26.2 GB (LiteRT int4, Linux GPU),
    # 27.92 GB (LiteRT int8, CPU).
    assert V044_OFFLINE >= 27.92e9


def test_the_docs_sums_are_the_tables():
    peaks = vla_pi05_verify.LINUX_LITERT_GPU_PEAKS
    limitations = " ".join((ROOT / "docs" / "limitations.md").read_text(encoding="utf-8").split())
    measurements = (ROOT / "MEASUREMENTS.md").read_text(encoding="utf-8")
    assert f"the policy's {V044_HELD / GB:.1f} GB" in limitations
    totals = {r: sum(peaks[r].values()) / GB for r in ("int4", "int8", "fp32")}
    assert (
        f"needs {totals['int4']:.1f} GB for int4's graphs, {totals['int8']:.1f} for int8's and "
        f"{totals['fp32']:.1f} for fp32's" in limitations
    )
    for recipe in ("int4", "int8", "fp32"):
        row = " | ".join(f"{peaks[recipe][g] / GB:.2f}" for g in GRAPHS)
        assert f"| {recipe} | {row} | {sum(peaks[recipe].values()) / GB:.2f} |" in measurements


@pytest.mark.parametrize(
    ("kind", "check"),
    [
        ("novel", vla_verify.REFUSAL_CHECK),
        ("interface", vla_verify.MODEL_CHECK),
        ("rank2", vla_verify.MODEL_CHECK),
        ("width", vla_verify.WIDTH_CHECK),
        (None, vla_verify.REFUSAL_CHECK),
    ],
)
def test_each_kind_of_offline_refusal_fails_its_own_check(tmp_path, kind, check):
    tree = pi05_tree(tmp_path)
    said = {"error": "refused", "refusal": {"kind": kind} if kind else {}}
    offline = FakeEnv("vla-pi05", lambda spec: (vla_verify.REFUSED_EXIT, said))
    sim = FakeEnv("vla-pi05-sim", sim_handler(*_closed_loop(0)))
    result = vla_verify.run_vla_verify(request(tree, offline, sim))
    failed = [c["name"] for c in result.manifest["checks"] if c["outcome"] != "passed"]
    assert failed == [check]


def _merged_script(req: vla_tune.VlaTuneRequest, **adapter: Any) -> dict[str, Any]:
    """What the tune script reports for a clean π0.5 LoRA merge, `adapter` overriding."""
    return {
        "saved_config": {"type": "pi05", "use_peft": False},
        "reload": {"only_in_saved": [], "only_in_loaded": [], "lora_keys": 0, "max_abs_diff": 0.0},
        "adapter": {
            "r": req.rank,
            "alpha": req.alpha,
            "modules_to_save": None,
            "merge": {
                "compared": 900,
                "changed_tensors": 24,
                "nonfinite_tensors": 0,
                "expected_tensors": 24,
                "unmatched_tensors": 0,
                "lost_tensors": 0,
                "worst_relative_error": 0.0,
            },
        }
        | adapter,
    }


def test_a_pi05_adapter_that_trains_a_module_whole_is_refused(tmp_path):
    # `write_in_base_layout` writes the base's tensors with the adapted ones swapped in; a
    # module PEFT trains whole (modules_to_save) would be dropped from the policy written.
    model = policy_dir(tmp_path / "policy")
    req = vla_tune.VlaTuneRequest(
        data=split_file(tmp_path), output_dir=tmp_path / "T", model=str(model), method="lora"
    )
    assert vla_tune._policy_problem(req, _merged_script(req), model) is None
    problem = vla_tune._policy_problem(
        req, _merged_script(req, modules_to_save=["action_out_proj"]), model
    )
    assert problem is not None and "modules_to_save" in problem[0]


def test_a_pi05_merge_with_unmatched_adapted_tensors_is_refused(tmp_path):
    model = policy_dir(tmp_path / "policy")
    req = vla_tune.VlaTuneRequest(
        data=split_file(tmp_path), output_dir=tmp_path / "T", model=str(model), method="lora"
    )
    script = _merged_script(req)
    script["adapter"]["merge"]["unmatched_tensors"] = 2
    problem = vla_tune._policy_problem(req, script, model)
    assert problem is not None and "2 adapted tensor(s) could not be compared" in problem[0]


@pytest.mark.parametrize("reader", ["policy_held", "pi05_memory"])
def test_the_closed_loop_is_not_run_when_its_memory_plan_cannot_read_the_policy(
    tmp_path, monkeypatch, reader
):
    # The offline plan read the weights; the closed loop's own read of them fails (the file
    # changed between the two, say): the loop is not run, and the reason says what failed.
    calls: list[int] = []
    real = getattr(vla_verify, reader)

    def flaky(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        if reader == "pi05_memory" or len(calls) > 1:
            raise ValueError("its header claims 9 bytes of 4")
        return real(*args, **kwargs)

    monkeypatch.setattr(vla_verify, reader, flaky)
    result, sim, offline = _linux_gpu_run(tmp_path, monkeypatch, "int4", 64 * GB)
    closed = result.manifest["closed_loop"]
    assert offline.specs and sim.specs == []
    assert closed["status"] == "not_run"
    assert "reads the policy's parameter count, and its header claims" in closed["reason"]


def test_a_memory_plan_fits_at_exactly_its_need_and_not_a_byte_under(tmp_path):
    plan = vla_pi05_verify.linux_litert_gpu_plan("int4", V044_HELD, None)
    need = plan["need"]
    assert vla_pi05_verify.linux_litert_gpu_plan("int4", V044_HELD, need)["fits"] is True
    assert vla_pi05_verify.linux_litert_gpu_plan("int4", V044_HELD, need - 1)["fits"] is False
    assert vla_pi05_verify.offline_plan(V044_HELD, tmp_path, plan, V044_HELD)["fits"] is True
    assert vla_pi05_verify.offline_plan(V044_HELD, tmp_path, plan, V044_HELD - 1)["fits"] is False


def test_an_offline_plan_off_linuxs_gpu_says_its_graphs_are_estimated(tmp_path):
    (tmp_path / "head.tflite").write_bytes(b"x" * 1000)
    plan = vla_pi05_verify.offline_plan(10, tmp_path, None, 1)
    # The graphs outweigh the policy here: the peak is theirs.
    assert plan["graphs_estimated"] is True and plan["graphs"] == 2500
    assert plan["need"] == 2500 + vla_pi05_verify.OFFLINE_HOST
    assert not plan["fits"]
    measured = vla_pi05_verify.linux_litert_gpu_plan("int4", V044_HELD, None)
    assert vla_pi05_verify.offline_plan(10, tmp_path, measured, None)["graphs_estimated"] is False


def test_an_estimated_offline_plan_is_refused_as_an_estimate(tmp_path, monkeypatch):
    tree = pi05_tree(tmp_path)
    monkeypatch.setattr(vla_verify, "memory_bytes", lambda: 1)
    offline = FakeEnv("vla-pi05", lambda spec: (0, offline_report()))
    sim = FakeEnv("vla-pi05-sim", sim_handler(*_closed_loop(0)))
    result = vla_verify.run_vla_verify(request(tree, offline, sim, platform="darwin"))
    failed = [c for c in result.manifest["checks"] if c["outcome"] != "passed"]
    assert any("estimated from their files" in c["detail"] for c in failed)
    assert offline.specs == []


def test_a_stage_whose_disk_cannot_hold_the_rest_of_its_observations_stops(tmp_path, monkeypatch):
    import shutil
    import types as _types

    ns = _namespace(OFFLINE_SCRIPT)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: _types.SimpleNamespace(free=10))
    with pytest.raises(RuntimeError, match="prefix stage keeps 0.00 GB more") as caught:
        ns["stage_room"](tmp_path, 11, "prefix")
    assert "LITETUNE_CACHE_DIR" in str(caught.value)
    ns["stage_room"](tmp_path, 10, "prefix")


def test_each_stage_asks_room_for_the_rest_of_its_observations(tmp_path, monkeypatch):
    # The first observation's bytes times the ones after it: three observations ask twice what
    # two ask.
    _pi05_litert_modules(monkeypatch)
    monkeypatch.setattr(sys, "platform", "darwin")  # the GPU rules off Linux
    served = pi05_graphs(tmp_path, interface_block(RAW, SIGNATURES), "gpu")
    assert isinstance(served, dict)

    def asked(n: int) -> list[tuple[int, str]]:
        ns = _namespace(OFFLINE_SCRIPT)
        ns["no_float_embedding_table"] = lambda path: True
        rooms: list[tuple[int, str]] = []
        ns["stage_room"] = lambda at, need, stage: rooms.append((need, stage))
        work = tmp_path / f"work-{n}"
        work.mkdir()
        ns["Pi05Candidate"](served, 3, opened=False).run_all(_observations(n), work)
        return rooms

    two, three = asked(2), asked(3)
    assert [s for _, s in three] == [s for _, s in two] == ["embed", "vision", "prefix"]
    assert all(need > 0 for need, _ in two)
    assert [need for need, _ in three] == [2 * need for need, _ in two]


@pytest.mark.parametrize(
    ("recorded", "precision"),
    [
        ("fp32", "fp32"),
        ("none", "fp32"),
        ("int8", "int8"),
        (vla_litert.VLA_INT8, "int8"),
        (vla_litert.VLA_INT4, "int4"),
        (vla_litert.VLA_FP16, "fp16"),
        ("someone_elses_recipe", "someone_elses_recipe"),
        (None, ""),
    ],
)
def test_the_memory_tables_read_a_recipe_by_the_precision_it_stands_for(recorded, precision):
    # convert.json keeps the recipe as typed; the measured tables are keyed by precision.
    assert vla_pi05_verify.precision_of(recorded) == precision


def test_a_folder_converted_with_a_full_recipe_name_gets_its_precisions_linux_plan():
    by_alias = vla_pi05_verify.linux_litert_gpu_plan("int8", 10**9, 10**12)
    by_name = vla_pi05_verify.linux_litert_gpu_plan(vla_litert.VLA_INT8, 10**9, 10**12)
    assert by_name == by_alias and by_alias["graphs"] is not None
    assert vla_pi05_verify.linux_litert_gpu_plan("none", 10**9, 10**12) == (
        vla_pi05_verify.linux_litert_gpu_plan("fp32", 10**9, 10**12)
    )


def test_offline_verify_keeps_what_the_graphs_are_given_on_disk(tmp_path):
    # The references for every sample come first; their feeds wait on disk, not beside the policy.
    ns: dict[str, Any] = {"__name__": "pi05_offline_test"}
    exec(compile(vla_pi05_verify.OFFLINE_SCRIPT, "<pi05-offline>", "exec"), ns)
    feeds = ns["DiskFeeds"](tmp_path, np, 3)
    rng = np.random.default_rng(0)
    given = []
    for _ in range(3):
        one = (
            [rng.random((1, 3, 8, 8), dtype=np.float32) for _ in range(3)],
            [True, True, False],
            rng.integers(0, 9, (1, 5)),
            np.ones((1, 5), bool),
            rng.random((1, 4, 6), dtype=np.float32),
        )
        feeds.append(one)
        given.append(one)
    assert len(feeds) == 3 and len(list(tmp_path.iterdir())) == 3
    for want, got in zip(given, feeds, strict=False):
        assert got[1] == want[1]
        for a, b in zip(want[0], got[0], strict=False):
            assert np.array_equal(a, b) and a.dtype == b.dtype
        for k in (2, 3, 4):
            assert np.array_equal(want[k], got[k]) and want[k].dtype == got[k].dtype
    assert feeds[-1][4].shape == (1, 4, 6)
    with pytest.raises(IndexError):
        feeds[3]


def test_offline_verify_checks_the_disk_before_it_keeps_the_feeds(tmp_path, monkeypatch):
    import shutil

    ns: dict[str, Any] = {"__name__": "pi05_offline_test"}
    exec(compile(vla_pi05_verify.OFFLINE_SCRIPT, "<pi05-offline>", "exec"), ns)
    usage = types.SimpleNamespace(total=10**12, used=0, free=1000)
    monkeypatch.setattr(shutil, "disk_usage", lambda at: usage)
    feeds = ns["DiskFeeds"](tmp_path, np, 10**6)
    one = (
        [np.zeros((1, 3, 8, 8), np.float32)],
        [True],
        np.zeros((1, 5), np.int64),
        np.ones((1, 5), bool),
        np.zeros((1, 4, 6), np.float32),
    )
    with pytest.raises(RuntimeError, match="the reference stage keeps"):
        feeds.append(one)


def test_the_hosts_memory_reads_where_os_sysconf_is_missing(monkeypatch):
    # Windows has no os.sysconf: the host's copy of the script's memory_bytes still runs there.
    monkeypatch.delattr(os, "sysconf", raising=False)
    found = vla_verify.memory_bytes()
    assert found is None or found > 0


def test_policy_parameters_counts_the_lm_head_copy_under_openpis_names(tmp_path):
    head = "paligemma_with_expert.paligemma.lm_head.weight"
    for name, prefix in (("lerobot", "model."), ("openpi", "")):
        weights = tmp_path / f"{name}.safetensors"
        weights.write_bytes(safetensors_bytes({prefix + head: [5, 2], prefix + "x": [12]}))
        # 10 + 12 elements, and the lm_head's 10 again: LeRobot copies it under either name.
        assert vla_pi05_verify.policy_parameters(weights) == 32


@pytest.mark.parametrize("ends", ["timeout", "crashed"])
def test_a_script_that_ends_during_gptq_publishes_the_recipes_built_before_it(tmp_path, run, ends):
    run.ends = ends
    result = export(tmp_path, recipes=("fp16", "int4"))
    said = checks(result)
    assert said["vla litert publish fp16"] == "passed"
    assert (tmp_path / "out" / "fp16").is_dir() and not (tmp_path / "out" / "int4").exists()
    assert said["vla litert int4 weights int4"] == "could_not_check"
    why = detail(result, "vla litert int4 weights int4")
    assert "GPTQ or the int4 build did not end" in why
    assert ("no result within" if ends == "timeout" else "MemoryError") in why
    assert "vla litert export" not in said or said["vla litert export"] == "passed"
    (int4,) = [e for e in result.exports if e.recipe == "int4"]
    assert int4.int4 is not None and int4.int4["method"] == "gptq_unfinished"


@pytest.mark.parametrize("ends", ["killed_after", "timeout_after"])
def test_a_script_killed_after_its_final_answer_is_published_with_every_check(tmp_path, run, ends):
    # The final answer replaced the pending one, then the script was killed (or
    # timed out) before it exited. That answer is whole, so it is checked and published as usual.
    run.ends = ends
    result = export(tmp_path, recipes=("fp16", "int4"))
    said = checks(result)
    assert said["vla litert export"] == "passed"
    assert said["vla litert publish fp16"] == said["vla litert publish int4"] == "passed"
    assert said["vla litert int4 weights int4"] == "passed"
    assert (tmp_path / "out" / "fp16").is_dir() and (tmp_path / "out" / "int4").is_dir()
    assert "GPTQ or the int4 build did not end" not in detail(
        result, "vla litert int4 weights int4"
    )


def test_a_final_answer_missing_a_recipe_after_a_kill_publishes_nothing(tmp_path, run):
    run.ends = "partial_after"
    result = export(tmp_path, recipes=("fp16", "int4"))
    assert checks(result)["vla litert export"] == "could_not_check"
    assert not (tmp_path / "out" / "fp16").exists() and not (tmp_path / "out" / "int4").exists()


def test_a_script_that_ends_before_any_answer_publishes_nothing(tmp_path, run):
    run.ends = "before"
    result = export(tmp_path, recipes=("fp16", "int4"))
    assert checks(result)["vla litert export"] == "could_not_check"
    assert not (tmp_path / "out" / "fp16").exists()


@pytest.mark.parametrize(("killed_in", "before"), [("fp16", ["fp32"]), ("int8", ["fp32", "fp16"])])
def test_a_script_killed_during_a_recipe_publishes_only_the_recipes_answered_before_it(
    tmp_path, run, killed_in, before
):
    # The killed recipe wrote every graph before the kill: only the answer says what was built.
    run.kill_in = killed_in
    names = ("fp32", "fp16", "int8", "int4")
    result = export(tmp_path, recipes=names)
    said = checks(result)
    assert said["vla litert export"] == "passed"
    for name in names:
        published = said.get(f"vla litert publish {name}") == "passed"
        assert published is (name in before), name
        assert (tmp_path / "out" / name).is_dir() is (name in before), name
    for name in ("fp16", "int8"):
        if name not in before:
            assert said[f"vla litert build {name}"] == "could_not_check"
            assert "not built: the script ended" in detail(result, f"vla litert build {name}")
    assert said["vla litert int4 weights int4"] == "could_not_check"
    why = detail(result, "vla litert int4 weights int4")
    assert "before GPTQ started" in why and "GPTQ or the int4 build did not end" not in why
    (int4,) = [e for e in result.exports if e.recipe == "int4"]
    assert int4.int4 is not None and int4.int4["method"] == "gptq_unfinished"


def test_a_script_killed_during_gptq_publishes_every_other_recipe_as_before(tmp_path, run):
    run.kill_in = "gptq"
    names = ("fp32", "fp16", "int8", "int4")
    result = export(tmp_path, recipes=names)
    said = checks(result)
    for name in ("fp32", "fp16", "int8"):
        assert said[f"vla litert publish {name}"] == "passed"
        assert (tmp_path / "out" / name).is_dir()
    assert not (tmp_path / "out" / "int4").exists()
    assert said["vla litert int4 weights int4"] == "could_not_check"
    assert "GPTQ or the int4 build did not end" in detail(result, "vla litert int4 weights int4")


@pytest.mark.parametrize("text", ["null", "[1]", '"done"'])
def test_a_script_that_exits_0_with_an_answer_that_is_no_object_is_not_checked(tmp_path, run, text):
    # JSON null included: it is no answer the script wrote, and no recipe is published on it.
    run.answer_text = text
    result = export(tmp_path, recipes=("fp32",))
    assert checks(result)["vla litert export"] == "could_not_check"
    assert "the export script's answer is not an object" in detail(result, "vla litert export")
    assert not (tmp_path / "out" / "fp32").exists()


def test_what_an_export_script_said_is_quoted_with_its_credentials_masked(
    tmp_path, run, monkeypatch
):
    secret = "hf_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7"

    class Said:
        def __call__(self, args, timeout: int = 3600, env=None, **kwargs):
            run(args, timeout=timeout, env=env, **kwargs)
            return subprocess.CompletedProcess(
                args, 0, "", f"Traceback (most recent call last):\nOSError: token={secret} refused"
            )

    run.answer_text = "null"  # a check that quotes what the script said
    monkeypatch.setattr(envs.StageEnv, "run", Said())
    result = export(tmp_path, recipes=("fp32",))
    said = detail(result, "vla litert export")
    assert "token=***" in said, said
    assert secret not in said
