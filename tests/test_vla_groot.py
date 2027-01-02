"""GR00T N1.7 on the VLA path (`litetune.vla_groot`): `convert litertlm` of a `groot` policy into
four LiteRT graphs, driven against a stand-in for `StageEnv.run` (`FakeGrootRun`) that does what
the export script does inside `envs.VLA_GROOT`; the scripts' own host glue run on numpy with
stand-in graphs; `verify` and `tune` routing a GR00T folder and policy to their GR00T halves.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from conftest import buildable_here, mark_provisioned
from test_script_names import _undefined_globals
from test_vla_int4_gptq import BUNDLE_OK as _BUNDLE_OK
from test_vla_int4_gptq import SPLIT as _SPLIT
from test_vla_verify import (
    LIBERO_FEATURES,
    FakeEnv,
    _closed_loop,
    _sha,
    _write_json,
    listing,
    make_tree,
    offline_report,
    ok_offline,
    outcomes,
    request,
    sim_handler,
)

from litetune import cli, envs, vla_convert, vla_groot, vla_litert, vla_tune, vla_verify
from litetune.checks import Outcome
from litetune.vla_dataset import (
    CONVERT_RECORD_NAME,
    groot_graph_files,
    is_vla_litert_folder,
    is_vla_policy,
)
from litetune.vla_groot import (
    GRAPH_FILES,
    GRAPHS,
    GROOT_CANDIDATE_SOURCE,
    GROOT_EXPORT_SCRIPT,
    GROOT_LOADER_SOURCE,
    OFFLINE_SCRIPT,
    SCRIPT_NAME,
    WIDTH,
    config_refusal,
    e2e_verdict,
    graph_audit_verdict,
    graph_parity_verdict,
    groot_graphs,
    interface_block,
    is_groot_policy,
    run_groot_litert_export,
)
from litetune.vla_litert import VlaLitertExportRequest
from litetune.vla_verify import CameraNamesError, camera_rename_map

CAMERAS = ["observation.images.wrist_image", "observation.images.image"]
# The LIBERO checkpoint's config.json, the fields convert reads (nvidia/gr00t17-lerobot-
# libero_spatial-640).
CONFIG: dict[str, Any] = {
    "type": "groot",
    "input_features": {
        **{k: {"type": "VISUAL", "shape": [256, 256, 3]} for k in CAMERAS},
        "observation.state": {"type": "STATE", "shape": [8]},
    },
    "output_features": {"action": {"type": "ACTION", "shape": [7]}},
    "device": "cuda",
    "chunk_size": 16,
    "n_action_steps": 16,
    "max_state_dim": 132,
    "max_action_dim": 132,
    "base_model_path": "/cache/huggingface/models--nvidia--GR00T-N1.7-3B/snapshots/x",
    "embodiment_tag": "libero_sim",
    "use_relative_actions": False,
    "use_peft": False,
    "lora_rank": 0,
    "use_bf16": True,
}
PREPROCESSOR = {
    "name": "policy_preprocessor",
    "steps": [
        {"registry_name": "rename_observations_processor", "config": {"rename_map": {}}},
        {
            "registry_name": "groot_n1_7_pack_inputs_v1",
            "config": {"embodiment_tag": "libero_sim"},
            "state_file": "policy_preprocessor_step_2_groot_n1_7_pack_inputs_v1.safetensors",
        },
        {
            "registry_name": "groot_n1_7_vlm_encode_v1",
            "config": {"model_name": "nvidia/Cosmos-Reason2-2B"},
        },
    ],
}
POSTPROCESSOR = {
    "name": "policy_postprocessor",
    "steps": [
        {
            "registry_name": "groot_action_unpack_unnormalize_v2",
            "config": {},
            "state_file": "policy_postprocessor_step_0_groot_action_unpack_unnormalize_v2"
            ".safetensors",
        }
    ],
}
PROCESSORS = {
    "policy_preprocessor.json": json.dumps(PREPROCESSOR).encode(),
    "policy_preprocessor_step_2_groot_n1_7_pack_inputs_v1.safetensors": b"stats",
    "policy_postprocessor.json": json.dumps(POSTPROCESSOR).encode(),
    "policy_postprocessor_step_0_groot_action_unpack_unnormalize_v2.safetensors": b"stats",
}
RUNS = [[4, 68], [70, 134]]
POSITIONS = [p for a, b in RUNS for p in range(a, b)]
RAW: dict[str, Any] = {
    "camera_keys": list(CAMERAS),
    "camera_shapes": [[3, 256, 256], [3, 256, 256]],
    "state_dim": 8,
    "action_dim": 7,
    "max_state_dim": 132,
    "max_action_dim": 132,
    "action_horizon": 40,
    "chunk_size": 16,
    "n_action_steps": 16,
    "num_inference_timesteps": 4,
    "embodiment_tag": "libero_sim",
    "processor_model": "nvidia/Cosmos-Reason2-2B",
    "template": "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
    "<|vision_start|><|image_pad|><|vision_end|>{instruction}<|im_end|>\n",
    "pad_token_id": 151643,
    "width": WIDTH,
    "grid": [[1, 16, 16], [1, 16, 16]],
    "image_positions": POSITIONS,
    "image_runs": RUNS,
    "patches_per_image": [256, 256],
    "tokens_per_image": [64, 64],
    "embodiment_id": 2,
    "image_token_id": 151655,
}


def _entries(shapes: list[tuple[str, list[int]]], prefix: str) -> list[dict[str, Any]]:
    return [
        {"name": f"{prefix}_{i}", "dtype": dtype, "shape": shape}
        for i, (dtype, shape) in enumerate(shapes)
    ]


SIGNATURES: dict[str, Any] = {
    "embed": {
        "inputs": _entries([("int32", [1, WIDTH])], "args"),
        "outputs": _entries([("float32", [1, WIDTH, 2048])], "output"),
    },
    "vision": {
        "inputs": _entries([("float32", [1, 512, 1536])], "args"),
        "outputs": _entries([("float32", [1, 128, 2048])] * 4, "output"),
    },
    "llm": {
        "inputs": _entries(
            [("float32", [1, WIDTH, 2048]), ("float32", [3, 1, WIDTH])]
            + [("float32", [1, 128, 2048])] * 4,
            "args",
        ),
        "outputs": _entries([("float32", [1, WIDTH, 2048])], "output"),
    },
    "head": {
        "inputs": _entries(
            [
                ("float32", [1, WIDTH, 2048]),
                ("bool", [1, WIDTH]),
                ("float32", [1, 1, 132]),
                ("float32", [1, 40, 132]),
            ],
            "args",
        ),
        "outputs": _entries([("float32", [1, 40, 132])], "output"),
    },
}
# Each graph's constants as each precision writes them (the shape `audit` reports).
CONSTANTS: dict[str, dict[str, int]] = {
    "fp32": {"FLOAT32": 400},
    "fp16": {"FLOAT32": 100, "FLOAT16": 300},
    "int8": {"FLOAT32": 100, "INT8": 300},
    "int4": {"FLOAT32": 100, "INT4": 300},
}
QUANTIZED: dict[str, dict[str, int]] = {"int8": {"INT8": 300}, "int4": {"INT4": 300}}


# The weights `weight_audit` lists, as each precision writes them: [op, dtype, quantized,
# blockwise, unaligned, single_block, flattening, vanishing, count].
FC, LOOKUP = "FULLY_CONNECTED", "EMBEDDING_LOOKUP"
WEIGHTS: dict[str, list[list[Any]]] = {
    "fp32": [[FC, "FLOAT32", False, False, False, False, False, False, 10]],
    "fp16": [[FC, "FLOAT16", False, False, False, False, False, False, 10]],
    "int8": [
        [FC, "INT8", True, False, False, False, False, False, 8],
        [FC, "FLOAT16", False, False, False, False, True, False, 2],
    ],
    "int4": [
        [FC, "INT4", True, True, False, False, False, False, 6],
        [FC, "INT4", True, False, True, False, False, False, 1],
        [FC, "INT4", True, False, False, True, False, False, 2],
        [FC, "INT4", True, False, False, False, False, True, 1],
    ],
}
TABLE: dict[str, list[Any]] = {
    "fp32": [LOOKUP, "FLOAT32", False, False, False, False, False, False, 1],
    "fp16": [LOOKUP, "FLOAT32", False, False, False, False, False, False, 1],
    "int8": [LOOKUP, "INT8", True, False, False, False, False, False, 1],
    "int4": [LOOKUP, "INT8", True, False, False, False, False, False, 1],
}


def audit_of(
    constants: dict[str, int],
    quantized: dict[str, int],
    blocks: dict[str, int],
    weights: list[list[Any]] | None = None,
):
    return {
        "tensors_by_dtype": dict(constants),
        "constants_by_dtype": dict(constants),
        "constant_bytes_by_dtype": {k: v * 100 for k, v in constants.items()},
        "quantized_constants_by_dtype": dict(quantized),
        "blockwise_constants_by_dtype": dict(blocks),
        "ops": {"FULLY_CONNECTED": 10},
        "operators": 10,
        "subgraphs": 1,
        "file_bytes": 1000,
        "weights": [list(row) for row in weights or []],
    }


def graph_audit(recipe: str, graph: str) -> dict[str, Any]:
    table = [TABLE[recipe]]
    if graph == "embed" and recipe == "fp16":
        # weight_only_wf16_fc_afp32 has no EMBEDDING_LOOKUP rule: the table stays float32.
        return audit_of({"FLOAT32": 2}, {}, {}, table)
    if graph == "embed" and recipe == "int4":
        return audit_of({"FLOAT32": 1, "INT8": 1}, {"INT8": 1}, {}, table)
    if graph == "embed" and recipe in ("fp32", "int8"):
        return audit_of(CONSTANTS[recipe], QUANTIZED.get(recipe, {}), {}, table)
    blocks = {"INT4": 250} if recipe == "int4" else {}
    return audit_of(CONSTANTS[recipe], QUANTIZED.get(recipe, {}), blocks, WEIGHTS[recipe])


def parity_block(**over: Any) -> dict[str, Any]:
    block = {
        "max_abs": 1e-4,
        "mean_abs": 1e-6,
        "reference_mean_abs": 0.3,
        "per_input_max": [1e-4] * 4,
        "finite": True,
        "reference_finite": True,
        "seconds_median": 0.3,
        "probe_inputs": 4,
    }
    block.update(over)
    return block


@dataclass
class FakeGrootRun:
    """Stands in for `StageEnv.run` with the GR00T export script: writes each recipe's four
    graphs into the staging folder and answers as the script does."""

    calls: list[dict[str, Any]] = field(default_factory=list)
    answer: Any = None
    # The answer file's text as the script left it, in place of `answer` ("null", say).
    answer_text: str | None = None
    graph_over: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)
    e2e_over: dict[str, dict[str, Any]] = field(default_factory=dict)
    recipe_answer: dict[str, Any] = field(default_factory=dict)
    # How the script ends during GPTQ, if it does: "timeout", "crashed", or "before" it wrote an
    # answer (`_ended`).
    ends: str | None = None
    # The recipe the script is killed while building ("gptq" for GPTQ itself), run through the
    # script's own `recipes_then_int4` (`_killed`); None for none.
    kill_in: str | None = None
    signatures: dict[str, Any] = field(default_factory=lambda: json.loads(json.dumps(SIGNATURES)))

    def __call__(self, args, timeout: int = 3600, env=None, **kwargs):
        self.calls.append({"argv": list(args), "timeout": timeout})
        assert args[0] == "python" and Path(args[1]).name == SCRIPT_NAME, args
        assert Path(args[1]).read_text(encoding="utf-8") == GROOT_EXPORT_SCRIPT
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
        exec(compile(GROOT_EXPORT_SCRIPT, "export_script", "exec"), ns)  # noqa: S102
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
            graphs = {}
            for g in GRAPHS:
                graphs[g] = {
                    "generated": None,
                    "quantize_seconds": None,
                    "dtype_audit": graph_audit(name, g),
                    "litert_inputs": SIGNATURES[g]["inputs"],
                    "litert_outputs": SIGNATURES[g]["outputs"],
                    "parity": parity_block(),
                    **self.graph_over.get((name, g), {}),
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
                "threads": 4,
                "seconds": 100.0,
            }
        return {
            "ok": True,
            "versions": {"lerobot": "0.7.0", "torch": "2.14.1"},
            "interface": RAW,
            "signatures": self.signatures,
            "embed_ops": ["EMBEDDING_LOOKUP", "RESHAPE"],
            "probes": [{"task": "pick the bowl", "prompt_tokens": 141}],
            "patches": {"counts": {"embodiment_tables_sliced": 7}, "effect": {}},
            "export_seconds": {g: 10.0 for g in GRAPHS},
            "float_bytes": {g: 1000 for g in GRAPHS},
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
def run(monkeypatch, tmp_path) -> FakeGrootRun:
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))

    def provision(self, events=None, force: bool = False) -> Path:
        mark_provisioned(self)
        return self.path

    monkeypatch.setattr(envs.StageEnv, "provision", provision)
    buildable_here(monkeypatch)
    fake = FakeGrootRun()
    monkeypatch.setattr(envs.StageEnv, "run", fake)
    return fake


def policy_dir(folder: Path, **config: Any) -> Path:
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps({**CONFIG, **config}), encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"weights" * 64)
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
    return run_groot_litert_export(req)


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
            "llm": {"ops": [], "in_graph": [], "regex": None, "weights": 0, "not_multiple": 0}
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


def test_a_groot_policy_is_a_vla_policy_and_a_groot_one(tmp_path):
    folder = policy_dir(tmp_path / "p")
    assert is_vla_policy(folder) and is_groot_policy(folder)
    smol = tmp_path / "s"
    smol.mkdir()
    (smol / "config.json").write_text(json.dumps({"type": "smolvla"}), encoding="utf-8")
    assert is_vla_policy(smol) and not is_groot_policy(smol)
    tuned = tmp_path / "t"
    tuned.mkdir()
    (tuned / "litetune.json").write_text(
        json.dumps({"direction": "vla", "policy": "groot"}), encoding="utf-8"
    )
    assert is_groot_policy(tuned)
    (tuned / "litetune.json").write_text(
        json.dumps({"direction": "vla", "policy": "smolvla"}), encoding="utf-8"
    )
    assert not is_groot_policy(tuned)
    assert not is_groot_policy(tmp_path / "missing")


@pytest.mark.parametrize(
    ("over", "said"),
    [
        ({"type": "smolvla"}, "not 'groot'"),
        ({"input_features": {"observation.state": {"type": "STATE"}}}, "no VISUAL"),
        ({"use_relative_actions": True}, "use_relative_actions"),
        ({"use_peft": True}, "PEFT adapter"),
        ({"lora_rank": 16}, "PEFT adapter"),
    ],
)
def test_config_refusal_names_what_no_export_has_checked(over, said):
    assert said in (config_refusal({**CONFIG, **over}) or "")


def test_the_checkpoint_config_is_exported(tmp_path):
    assert config_refusal(CONFIG) is None
    assert vla_convert.config_refusal(CONFIG, "convert litertlm") is None


@pytest.mark.parametrize(
    "over",
    [{}, {"use_relative_actions": True}, {"use_peft": True}, {"input_features": {}}],
)
def test_convert_onnx_refuses_a_groot_policy_by_the_litert_paths_rules(over):
    config = {**CONFIG, **over}
    assert vla_convert.config_refusal(config, "convert onnx") == config_refusal(config)


# ---------------------------------------------------------------------------
# convert litertlm
# ---------------------------------------------------------------------------


def test_four_recipes_publish_four_graphs_each_with_the_interface(tmp_path, run):
    result = export(tmp_path, recipes=("fp32", "fp16", "int8", "int4"))
    assert result.outcome is Outcome.PASSED, [
        (n, v, detail(result, n)) for n, v in checks(result).items() if v != "passed"
    ]
    assert stage_name(run) == envs.VLA_GROOT.name
    spec = run.spec
    assert spec["width"] == WIDTH == 256
    # GPTQ and its calibration on every core, whatever the parity runs take.
    assert spec["gptq_threads"] == (os.cpu_count() or 1)
    assert spec["probe_inputs"] == 4 and spec["seed"] == 0
    assert [e["name"] for e in spec["recipes"]] == ["fp32", "fp16", "int8", "int4"]
    assert spec["recipes"][0]["quantizer"] is None
    assert [g["select"] for g in spec["recipes"][3]["generated"]] == [
        "unaligned_or_vanishing",
        "single_block",
    ]
    # Both write int4 channelwise: no linear weight of GR00T's int4 is int8.
    assert {
        g["rule"]["op_config"]["weight_tensor_config"]["num_bits"]
        for g in spec["recipes"][3]["generated"]
    } == {4}
    assert {
        g["rule"]["op_config"]["weight_tensor_config"]["granularity"]
        for g in spec["recipes"][3]["generated"]
    } == {"CHANNELWISE"}
    assert [g["select"] for g in spec["recipes"][2]["generated"]] == ["flattening"]
    assert spec["recipes"][1]["generated"] is None
    # int4 by GPTQ on the split given: a plain pass, like the others.
    caveats = {e.recipe: [c.caveat for c in e.checks.checks if c.caveat] for e in result.exports}
    assert caveats == {"fp32": [], "fp16": [], "int8": [], "int4": []}
    assert spec["calibration"] is not None and spec["recipes"][3]["gptq"] is not None
    assert all(e["weight_block"] == 32 for e in spec["recipes"])
    for recipe in ("fp32", "fp16", "int8", "int4"):
        folder = tmp_path / "out" / recipe
        assert is_vla_litert_folder(folder)
        record = json.loads((folder / CONVERT_RECORD_NAME).read_text(encoding="utf-8"))
        assert record["policy"] == "groot" and record["format"] == "litert"
        assert groot_graph_files(record) == [f"{g}.tflite" for g in GRAPHS]
        for name in (*GRAPH_FILES.values(), *PROCESSORS):
            assert name in record["files"], name
        iface = record["interface"]
        assert iface["width"] == 256 and iface["image_runs"] == RUNS
        assert iface["pad_token_id"] == 151643 and "{instruction}" in iface["template"]
        assert [e["role"] for e in iface["graphs"]["llm"]["inputs"]] == [
            "inputs_embeds",
            "position_ids",
            "image_features",
            "deepstack_0",
            "deepstack_1",
            "deepstack_2",
        ]
        assert set(record["parity"]["graphs"]) == set(GRAPHS) and record["parity"]["e2e"]
        assert set(record["dtype_audit"]) == set(GRAPHS)
        assert record["verified"] is False
        assert str(tmp_path) not in (folder / CONVERT_RECORD_NAME).read_text(encoding="utf-8")
    names = checks(result)
    assert names["vla litert parity int4 end to end"] == "passed"
    assert names["vla litert dtype audit fp16 embed"] == "passed"
    assert "left float32" in detail(result, "vla litert dtype audit fp16 embed")
    assert not any(p.name.startswith(".vla-litert") for p in (tmp_path / "out").iterdir())


def stage_name(run: FakeGrootRun) -> str:
    return Path(run.calls[-1]["argv"][1]).parent.parent.name and envs.VLA_GROOT.name


def test_the_default_environment_is_vla_groot_and_the_report_names_it(tmp_path, run):
    result = export(tmp_path)
    assert result.as_dict()["request"]["environment"]["name"] == "vla-groot"
    record = json.loads((tmp_path / "out" / "fp32" / CONVERT_RECORD_NAME).read_text("utf-8"))
    assert record["environment"]["name"] == "vla-groot"
    assert record["schema"] == vla_groot.SCHEMA


def test_a_graph_whose_signature_is_not_the_interface_is_not_published(tmp_path, run):
    wrong = [{**SIGNATURES["head"]["inputs"][0], "shape": [1, 192, 2048]}]
    run.graph_over[("int8", "head")] = {"litert_inputs": wrong}
    result = export(tmp_path, recipes=("fp32", "int8"))
    names = checks(result)
    assert names["vla litert parity int8 head"] == "failed"
    assert (tmp_path / "out" / "fp32").is_dir() and not (tmp_path / "out" / "int8").exists()


def test_non_finite_chained_actions_fail_the_recipe(tmp_path, run):
    run.e2e_over["fp32"] = {"finite": False}
    result = export(tmp_path)
    assert checks(result)["vla litert parity fp32 end to end"] == "failed"
    assert not (tmp_path / "out" / "fp32").exists()


def test_an_embed_table_left_float_by_a_recipe_that_quantizes_it_fails(tmp_path, run):
    run.graph_over[("int4", "embed")] = {"dtype_audit": audit_of({"FLOAT32": 2}, {}, {})}
    result = export(tmp_path, recipes=("int4",))
    assert checks(result)["vla litert dtype audit int4 embed"] == "failed"
    assert "holds no INT8 constant" in detail(result, "vla litert dtype audit int4 embed")


def test_a_stopped_recipe_is_a_failed_build_and_the_others_publish(tmp_path, run):
    run.recipe_answer["int4"] = {"ok": False, "phase": "quantize", "reason": "boom\ntrace"}
    result = export(tmp_path, recipes=("fp32", "int4"))
    names = checks(result)
    assert names["vla litert build int4"] == "failed"
    assert (tmp_path / "out" / "fp32").is_dir() and not (tmp_path / "out" / "int4").exists()


def test_a_float_graph_signature_set_that_is_not_the_four_stops_the_export(tmp_path, run):
    del run.signatures["embed"]
    result = export(tmp_path)
    assert checks(result)["vla litert export"] == "could_not_check"
    assert result.not_attempted == ("fp32",)


def test_an_export_that_stops_at_the_policy_is_a_failure_not_the_environment(tmp_path, run):
    run.answer = {"ok": False, "phase": "export", "reason": "Lowering not found", "versions": {}}
    result = export(tmp_path)
    assert checks(result)["vla litert export"] == "failed"
    run.answer = {"ok": False, "phase": "import", "reason": "no torch", "versions": {}}
    result = export(tmp_path / "again")
    assert checks(result)["vla litert export"] == "could_not_check"


def test_a_relative_action_policy_is_refused_before_anything_runs(tmp_path, run):
    result = export(tmp_path, use_relative_actions=True)
    assert checks(result) == {"vla litert request": "could_not_check"}
    assert run.calls == []


def test_an_existing_recipe_folder_is_not_written_over(tmp_path, run):
    (tmp_path / "out" / "fp32").mkdir(parents=True)
    result = export(tmp_path)
    assert "already exists" in detail(result, "vla litert request")
    assert run.calls == []


def test_the_cli_routes_a_groot_policy_to_its_own_export(tmp_path, run, capsys):
    model = policy_dir(tmp_path / "policy")
    code = cli.main(
        [
            "convert",
            "litertlm",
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
    assert run.calls and run.calls[-1]["timeout"] == vla_groot.DEFAULT_TIMEOUT_S
    printed = json.loads(capsys.readouterr().out)
    assert printed["schema"] == vla_groot.SCHEMA


def test_the_cli_hands_calibration_data_to_groots_export(tmp_path, run, capsys):
    """GR00T's int4 reads --calibration-data for GPTQ: a file that is not a split is refused
    before the script runs."""
    model = policy_dir(tmp_path / "policy")
    split = tmp_path / "split.json"
    split.write_text("{}", encoding="utf-8")
    code = cli.main(
        [
            "convert",
            "litertlm",
            "--model",
            str(model),
            "--output-dir",
            str(tmp_path / "out"),
            "--recipe",
            "int4",
            "--calibration-data",
            str(split),
        ]
    )
    assert code != 0 and not run.calls
    assert "is not a VLA split" in capsys.readouterr().err


def test_interface_block_gives_every_graph_input_its_role():
    block = interface_block(RAW, SIGNATURES)
    assert block["order"] == list(GRAPHS)
    assert [e["role"] for e in block["graphs"]["head"]["inputs"]] == [
        "features",
        "key_mask",
        "state",
        "noise",
    ]
    assert block["graphs"]["vision"]["outputs"][0]["role"] == "image_features"
    assert block["host"]["input_ids"].startswith("the prompt's ids, right-padded to 256")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("width", 0),
        ("image_runs", [[4, 300]]),
        ("embodiment_id", True),
        ("template", None),
        ("camera_keys", []),
    ],
)
def test_a_raw_interface_the_graphs_cannot_be_served_by_is_named(key, value):
    assert vla_groot.raw_interface_problem({**RAW, key: value})
    assert vla_groot.raw_interface_problem(RAW) is None


# ---------------------------------------------------------------------------
# Verdicts
# ---------------------------------------------------------------------------


def _iface() -> dict[str, Any]:
    return interface_block(RAW, SIGNATURES)


def _got(**over: Any) -> dict[str, Any]:
    return {
        "litert_inputs": SIGNATURES["llm"]["inputs"],
        "litert_outputs": SIGNATURES["llm"]["outputs"],
        "parity": parity_block(),
        **over,
    }


def test_graph_parity_is_recorded_with_no_threshold():
    check = graph_parity_verdict("fp32", "llm", _got(parity=parity_block(max_abs=7.8)), _iface())
    assert check.outcome is Outcome.PASSED and "max |Δ| 7.8" in check.detail


def test_graph_parity_fails_on_non_finite_and_cannot_check_without_numbers():
    nonfinite = graph_parity_verdict(
        "fp32", "llm", _got(parity=parity_block(finite=False)), _iface()
    )
    assert nonfinite.outcome is Outcome.FAILED
    nan = graph_parity_verdict(
        "fp32", "llm", _got(parity=parity_block(max_abs=float("nan"))), _iface()
    )
    assert nan.outcome is Outcome.FAILED
    missing = graph_parity_verdict("fp32", "llm", _got(parity={"max_abs": 1.0}), _iface())
    assert missing.outcome is Outcome.UNCHECKED
    broken = graph_parity_verdict(
        "fp32", "llm", _got(parity=parity_block(reference_finite=False)), _iface()
    )
    assert broken.outcome is Outcome.UNCHECKED
    assert graph_parity_verdict("fp32", "llm", None, _iface()).outcome is Outcome.UNCHECKED


def test_e2e_verdict():
    assert e2e_verdict("fp32", parity_block()).outcome is Outcome.PASSED
    assert e2e_verdict("fp32", parity_block(finite=False)).outcome is Outcome.FAILED
    assert e2e_verdict("fp32", {}).outcome is Outcome.UNCHECKED
    assert e2e_verdict("fp32", parity_block(reference_finite=False)).outcome is Outcome.UNCHECKED


def test_embed_audit_follows_the_recipe_rules_for_its_lookup():
    ops = ["EMBEDDING_LOOKUP", "RESHAPE"]
    table = [TABLE["fp32"]]
    floating = audit_of({"FLOAT32": 2}, {}, {}, table)
    assert graph_audit_verdict("fp16", "embed", floating, ops).outcome is Outcome.PASSED
    # int4's rules quantize the table (emb8): a float one contradicts the recipe.
    assert graph_audit_verdict("int4", "embed", floating, ops).outcome is Outcome.FAILED
    # A narrow constant in an embed graph the recipe does not quantize is not passed off.
    narrow = audit_of({"FLOAT32": 1, "FLOAT16": 1}, {}, {}, table)
    assert graph_audit_verdict("fp16", "embed", narrow, ops).outcome is Outcome.FAILED
    int8 = audit_of({"FLOAT32": 1, "INT8": 1}, {"INT8": 1}, {}, [TABLE["int4"]])
    assert graph_audit_verdict("int4", "embed", int8, ops).outcome is Outcome.PASSED
    assert graph_audit_verdict("fp32", "embed", narrow, ops).outcome is Outcome.FAILED
    # Any other graph is judged as vla_litert judges a whole file, weight by weight.
    assert graph_audit_verdict("fp16", "head", floating, ops).outcome is Outcome.FAILED
    half = audit_of(CONSTANTS["fp16"], {}, {}, WEIGHTS["fp16"])
    assert graph_audit_verdict("fp16", "head", half, ops).outcome is Outcome.PASSED
    one_float = [*WEIGHTS["fp16"], [FC, "FLOAT32", False, False, False, False, False, False, 1]]
    check = graph_audit_verdict("fp16", "head", {**half, "weights": one_float}, ops)
    assert check.outcome is Outcome.FAILED and "1 FULLY_CONNECTED weight(s) are FLOAT32" in (
        check.detail
    )


def test_a_vanishing_weight_must_be_int4_channelwise_in_int4_and_is_the_recipes_own_elsewhere():
    ops = ["EMBEDDING_LOOKUP"]
    four = audit_of(CONSTANTS["int4"], QUANTIZED["int4"], {"INT4": 250}, WEIGHTS["int4"])
    assert graph_audit_verdict("int4", "vision", four, ops).outcome is Outcome.PASSED
    # The vanishing weight left int4 in blocks (the zero scale XNNPACK refuses), int8 as the
    # earlier recipe wrote it, or float: each fails.
    for written in (["INT4", True, True], ["INT8", True, False], ["FLOAT32", False, False]):
        left = [row[:] for row in WEIGHTS["int4"]]
        left[3][1:4] = written
        check = graph_audit_verdict("int4", "vision", {**four, "weights": left}, ops)
        assert check.outcome is Outcome.FAILED
        assert "1 FULLY_CONNECTED weight(s) with a block whose int4 scale is 0" in check.detail
        assert "not INT4 quantized channelwise" in check.detail
    # An unaligned weight int8, as the earlier recipe wrote it, fails too.
    left = [row[:] for row in WEIGHTS["int4"]]
    left[1][1] = "INT8"
    check = graph_audit_verdict("int4", "vision", {**four, "weights": left}, ops)
    assert check.outcome is Outcome.FAILED and "(unaligned) are INT8" in check.detail
    # A vanishing weight is nothing special to another recipe: int8 writes it int8 as any other.
    eight = [*WEIGHTS["int8"], [FC, "INT8", True, False, False, False, False, True, 1]]
    audit = audit_of(CONSTANTS["int8"], QUANTIZED["int8"], {}, eight)
    assert graph_audit_verdict("int8", "vision", audit, ops).outcome is Outcome.PASSED
    odd = [*WEIGHTS["int8"], [FC, "INT4", True, True, False, False, False, True, 1]]
    check = graph_audit_verdict("int8", "vision", {**audit, "weights": odd}, ops)
    assert check.outcome is Outcome.FAILED
    # An audit whose rows do not say which weights vanish is not judged.
    short = [row[:7] + row[8:] for row in WEIGHTS["int4"]]
    check = graph_audit_verdict("int4", "vision", {**four, "weights": short}, ops)
    assert check.outcome is Outcome.UNCHECKED
    del four["weights"]
    assert graph_audit_verdict("int4", "vision", four, ops).outcome is Outcome.UNCHECKED


# ---------------------------------------------------------------------------
# The scripts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "source"),
    [
        ("vla_groot_litert_export.py", GROOT_EXPORT_SCRIPT),
        ("vla_groot_offline.py", OFFLINE_SCRIPT),
        ("vla_groot_closed_loop.py", vla_verify.GROOT_CLOSED_LOOP_SCRIPT),
        ("vla_train_script.py", vla_tune._VLA_TRAIN_SCRIPT),
    ],
    ids=lambda value: value if isinstance(value, str) and value.endswith(".py") else "",
)
def test_every_global_a_groot_script_reads_is_defined(name, source):
    compile(source, name, "exec")
    assert _undefined_globals(source, name) == set()


def test_the_export_script_answers_when_it_cannot_import_the_toolchain(tmp_path):
    script = tmp_path / SCRIPT_NAME
    script.write_text(GROOT_EXPORT_SCRIPT, encoding="utf-8")
    spec = {
        "policy": str(tmp_path),
        "float_dir": str(tmp_path / "f"),
        "recipes": [],
        "probe_inputs": 1,
        "seed": 0,
        "threads": 1,
        "width": WIDTH,
        "answer": str(tmp_path / "answer.json"),
    }
    (tmp_path / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    # Python on Windows needs SYSTEMROOT (random seeding, sockets) to start; keep the
    # variables Windows needs and nothing that could reach a toolchain.
    keep = ("SYSTEMROOT", "SystemRoot", "WINDIR", "TEMP", "TMP")
    env = {k: v for k, v in os.environ.items() if k in keep}
    env.update(PATH="", PYTHONPATH="")
    run = subprocess.run(
        # -S: no site-packages, so the toolchain is absent in any environment.
        [sys.executable, "-S", str(script), str(tmp_path / "spec.json")],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env=env,
    )
    code = run.returncode
    assert (tmp_path / "answer.json").is_file(), (code, run.stderr[-2000:])
    answer = json.loads((tmp_path / "answer.json").read_text(encoding="utf-8"))
    assert code == 0
    assert answer["ok"] is False and answer["phase"] == "import"
    assert set(answer["versions"]) >= {"lerobot", "torch", "litert-torch", "diffusers"}


def _namespace(source: str) -> dict[str, Any]:
    namespace: dict[str, Any] = {"__name__": "groot_test"}
    exec(compile(source, "<groot>", "exec"), namespace)
    return namespace


def test_runs_of_and_the_padded_inputs():
    ns = _namespace(GROOT_EXPORT_SCRIPT)
    assert ns["runs_of"]([4, 5, 6, 9, 10, 12]) == [(4, 7), (9, 11), (12, 13)]
    ids = ns["padded_ids"](np, _Tensor(np.array([[7, 8, 9]])), 6, 0)
    assert ids.tolist() == [[7, 8, 9, 0, 0, 0]] and ids.dtype == np.int32
    rows = np.array([[[0, 1, 2]], [[0, 1, 2]], [[0, 3, 4]], [[0, 5, 2]]])
    pos = ns["padded_positions"](np, _Tensor(rows), 5)
    assert pos.dtype == np.float32 and pos.shape == (3, 1, 5)
    assert pos[:, 0].tolist() == [[0, 1, 2, 6, 7], [0, 3, 4, 6, 7], [0, 5, 2, 6, 7]]
    assert ns["camera_shape"](_Feature([256, 256, 3])) == [3, 256, 256]
    assert ns["camera_shape"](_Feature([3, 224, 224])) == [3, 224, 224]
    assert ns["_index"]("args_10") == 10 and ns["_index"]("output") == 0


class _Tensor:
    def __init__(self, array: np.ndarray) -> None:
        self.array = array

    def numpy(self) -> np.ndarray:
        return self.array

    def __getitem__(self, item: Any) -> _Tensor:
        return _Tensor(self.array[item])


@dataclass
class _Feature:
    shape: list[int]


class FakeGraphs:
    """Stand-ins for the four compiled graphs: record what each was given, answer with zeros."""

    def __init__(self) -> None:
        self.given: dict[str, list[Any]] = {}

    def __call__(self, g: str, *arrays: Any) -> list[np.ndarray]:
        self.given[g] = [np.asarray(a) for a in arrays]
        width = WIDTH
        if g == "embed":
            return [np.zeros((1, width, 4), np.float32)]
        if g == "vision":
            return [np.zeros((1, 2, 4), np.float32) for _ in range(4)]
        if g == "llm":
            return [np.ones((1, width, 4), np.float32)]
        return [np.full((1, 40, 132), 0.5, np.float32)]


def candidate(graphs: FakeGraphs) -> Any:
    ns = _namespace(
        "class Refused(Exception):\n    def __init__(self, m, r):\n"
        "        super().__init__(m)\n        self.refusal = r\n" + GROOT_CANDIDATE_SOURCE
    )
    cand = object.__new__(ns["GrootCandidate"])
    cand.np = np
    cand.width = WIDTH
    cand.pad = RAW["pad_token_id"]
    cand.image_token_id = RAW["image_token_id"]
    cand.image_positions = list(POSITIONS)
    cand.embodiment_id = 2
    cand._run = graphs
    return cand, ns["Refused"]


def prompt(n: int) -> np.ndarray:
    ids = np.full((1, n), 100, np.int64)
    ids[0, POSITIONS] = RAW["image_token_id"]
    return ids


def test_the_candidate_pads_continues_positions_and_masks_as_convert_json_says():
    graphs = FakeGraphs()
    cand, _ = candidate(graphs)
    n = 150
    positions = np.stack([np.arange(n)] * 4)[:, None, :]
    positions[1:, 0, 4:134] = 7
    pred = cand.run(
        prompt(n),
        np.zeros((512, 1536), np.float32),
        positions,
        np.zeros((1, 1, 132), np.float32),
        np.array([2]),
        np.zeros((1, 40, 132), np.float32),
    )
    assert pred.shape == (1, 40, 132)
    (ids,) = graphs.given["embed"]
    assert ids.dtype == np.int32 and ids.shape == (1, WIDTH)
    assert ids[0, n:].tolist() == [RAW["pad_token_id"]] * (WIDTH - n)
    assert graphs.given["vision"][0].shape == (1, 512, 1536)
    pos = graphs.given["llm"][1]
    assert pos.shape == (3, 1, WIDTH) and pos.dtype == np.float32
    assert pos[0, 0, n:].tolist() == list(range(n, n + WIDTH - n))
    assert len(graphs.given["llm"]) == 6
    mask = graphs.given["head"][1]
    assert mask.dtype == bool and mask[0, :n].all() and not mask[0, n:].any()


def test_the_candidate_refuses_a_prompt_wider_than_the_export():
    cand, refused = candidate(FakeGraphs())
    n = WIDTH + 1
    with pytest.raises(refused) as caught:
        cand.run(
            prompt(n),
            np.zeros((512, 1536)),
            np.zeros((4, 1, n)),
            np.zeros((1, 1, 132)),
            np.array([2]),
            np.zeros((1, 40, 132)),
        )
    assert caught.value.refusal["kind"] == "width"


def test_the_candidate_refuses_moved_images_and_another_embodiment():
    cand, _ = candidate(FakeGraphs())
    moved = prompt(150)
    moved[0, 4] = 100
    args = (np.zeros((512, 1536)), np.zeros((4, 1, 150)), np.zeros((1, 1, 132)))
    with pytest.raises(RuntimeError, match="image tokens"):
        cand.run(moved, *args, np.array([2]), np.zeros((1, 40, 132)))
    with pytest.raises(RuntimeError, match="embodiment 3"):
        cand.run(prompt(150), *args, np.array([3]), np.zeros((1, 40, 132)))


def test_the_loader_source_is_shared_by_the_export_verify_and_tune_scripts():
    for source in (GROOT_EXPORT_SCRIPT, GROOT_CANDIDATE_SOURCE, vla_tune._VLA_TRAIN_SCRIPT):
        assert GROOT_LOADER_SOURCE in source
    ns = _namespace(GROOT_LOADER_SOURCE)
    assert "num_inference_timesteps" in ns["GROOT_OVERRIDES"]


# ---------------------------------------------------------------------------
# verify
# ---------------------------------------------------------------------------


def groot_tree(tmp_path: Path, **tree: Any) -> tuple[Path, Path, Path]:
    """`make_tree`'s split and tune output as GR00T: the policy of type groot, the folder with
    the four graphs and a GR00T convert.json."""
    folder, tune, split = make_tree(tmp_path, **tree)
    convert = json.loads((folder / "convert.json").read_text(encoding="utf-8"))
    (folder / "model.onnx").unlink()
    (folder / "model.onnx.data").unlink()
    config = tune / "policy" / "config.json"
    # The cameras as GR00T's LIBERO checkpoint declares them: height x width x channels.
    features = {key: {"type": "VISUAL", "shape": [256, 256, 3]} for key in CAMERAS}
    features["observation.state"] = {"type": "STATE", "shape": [8]}
    _write_json(config, {"type": "groot", "input_features": features})
    files = {
        name: entry for name, entry in convert["files"].items() if not name.startswith("model.")
    }
    for g in GRAPHS:
        (folder / GRAPH_FILES[g]).write_bytes(f"TFL3 {g}".encode())
        files[GRAPH_FILES[g]] = {"bytes": 1, "sha256": _sha(folder / GRAPH_FILES[g])}
    # The preprocessor names GR00T's processor model, as a GR00T checkpoint's does.
    for where in (tune / "policy", folder):
        pre = where / "policy_preprocessor.json"
        steps = json.loads(pre.read_text(encoding="utf-8"))
        steps["steps"] = [*steps["steps"], PREPROCESSOR["steps"][-1]]
        _write_json(pre, steps)
    files["policy_preprocessor.json"] = {
        "bytes": (folder / "policy_preprocessor.json").stat().st_size,
        "sha256": _sha(folder / "policy_preprocessor.json"),
    }
    convert["source"]["policy_config_sha256"] = _sha(config)
    convert.update(
        {
            "format": "litert",
            "kind": "litert",
            "policy": "groot",
            "recipe": "fp32",
            "interface": interface_block(RAW, SIGNATURES),
            "files": files,
        }
    )
    _write_json(folder / "convert.json", convert)
    return folder, tune, split


def groot_runtime(accelerator: str = "cpu", fully: bool = True) -> dict[str, Any]:
    return {
        "name": "ai-edge-litert",
        "api": "CompiledModel",
        "accelerator": accelerator,
        "threads": 1,
        "fully_accelerated": fully,
        "graphs": {g: fully for g in GRAPHS},
    }


def test_a_groot_folder_is_a_litert_folder_by_its_graphs(tmp_path):
    folder, _, _ = groot_tree(tmp_path)
    assert is_vla_litert_folder(folder)
    (folder / "head.tflite").unlink()
    assert not is_vla_litert_folder(folder)


@pytest.mark.parametrize("file", ["../head.tflite", "a/head.tflite", "", 3])
def test_groot_graph_files_take_only_plain_names(file):
    record = {"interface": {"order": ["head"], "graphs": {"head": {"file": file}}}}
    assert groot_graph_files(record) == []


def test_verify_serves_a_groot_folder_with_its_own_script_and_environment(tmp_path):
    tree = groot_tree(tmp_path)
    offline = FakeEnv("vla-groot", lambda spec: (0, offline_report(runtime=groot_runtime())))
    result = vla_verify.run_vla_verify(request(tree, offline, platform="darwin"))
    assert outcomes(result.manifest)["the export runs on the accelerator asked for"] == "passed"
    assert offline.scripts == [OFFLINE_SCRIPT]
    spec = offline.specs[0]
    groot = spec["groot"]
    assert set(groot["paths"]) == set(GRAPHS) and groot["accelerator"] == "cpu"
    assert groot["interface"]["width"] == WIDTH and groot["threads"] is not None
    assert result.manifest["model"]["kind"] == "vla-litert-groot"


def test_verify_on_the_gpu_needs_every_graph_on_it(tmp_path):
    tree = groot_tree(tmp_path)
    offline = FakeEnv(
        "vla-groot", lambda spec: (0, offline_report(runtime=groot_runtime("gpu", fully=False)))
    )
    result = vla_verify.run_vla_verify(request(tree, offline, platform="darwin", backend="gpu"))
    assert (
        outcomes(result.manifest)["the export runs on the accelerator asked for"]
        == "could_not_check"
    )
    assert offline.specs[0]["groot"]["accelerator"] == "gpu"


def test_verify_refuses_a_groot_folder_missing_a_graph_record(tmp_path):
    folder, tune, split = groot_tree(tmp_path)
    convert = json.loads((folder / "convert.json").read_text(encoding="utf-8"))
    del convert["files"]["vision.tflite"]
    _write_json(folder / "convert.json", convert)
    offline = FakeEnv("vla-groot", lambda spec: (0, offline_report()))
    result = vla_verify.run_vla_verify(request((folder, tune, split), offline))
    assert "does not list vision.tflite" in json.dumps(result.manifest["checks"])
    assert offline.specs == []


def test_the_closed_loop_runs_the_groot_script_with_the_wrist_camera_renamed(tmp_path):
    tree = groot_tree(tmp_path)
    offline = FakeEnv("vla-groot", lambda spec: (0, offline_report(runtime=groot_runtime())))
    inner = sim_handler(*_closed_loop(0))

    def handler(spec):
        code, report = inner(spec)
        if report is not None and spec.get("side") == "candidate":
            report["runtime"] = groot_runtime()
        return code, report

    sim = FakeEnv("vla-groot-sim", handler)
    vla_verify.run_vla_verify(request(tree, offline, sim))
    assert sim.scripts and all(s == vla_verify.GROOT_CLOSED_LOOP_SCRIPT for s in sim.scripts)
    rollouts = [s for s in sim.specs if s["mode"] == "rollouts"]
    assert rollouts and rollouts[0]["rename_map"] == {
        "observation.images.image2": "observation.images.wrist_image"
    }
    assert all("groot" in s for s in sim.specs)


def test_the_libero_checkpoint_s_cameras_are_mapped_by_name():
    assert camera_rename_map(CAMERAS) == {
        "observation.images.image2": "observation.images.wrist_image"
    }
    assert camera_rename_map(list(reversed(CAMERAS))) == {
        "observation.images.image2": "observation.images.wrist_image"
    }
    assert camera_rename_map(["observation.images.image", "observation.images.image2"]) == {}
    # Names that say nothing about which camera is which are refused, not taken in order.
    with pytest.raises(CameraNamesError):
        camera_rename_map(["a", "b"])
    with pytest.raises(ValueError):
        camera_rename_map(["a", "b", "c"])
    with pytest.raises(ValueError):
        camera_rename_map([])


def test_groot_graphs_reads_the_interface_and_refuses_a_foreign_file(tmp_path):
    iface = interface_block(RAW, SIGNATURES)
    got = groot_graphs(tmp_path, iface, "gpu")
    assert isinstance(got, dict)
    assert got["paths"]["head"] == str(tmp_path / "head.tflite") and got["accelerator"] == "gpu"
    assert got["interface"]["image_positions"] == POSITIONS
    bad = json.loads(json.dumps(iface))
    bad["graphs"]["head"]["file"] = "../x.tflite"
    assert isinstance(groot_graphs(tmp_path, bad, "cpu"), str)
    reordered = json.loads(json.dumps(iface))
    reordered["graphs"]["head"]["inputs"].reverse()
    assert isinstance(groot_graphs(tmp_path, reordered, "cpu"), str)


# ---------------------------------------------------------------------------
# tune
# ---------------------------------------------------------------------------


def split_file(tmp_path: Path) -> Path:
    _, _, split = make_tree(tmp_path / "tree")
    return split


def test_a_groot_tune_runs_in_vla_groot_with_its_own_defaults(tmp_path):
    model = policy_dir(tmp_path / "policy")
    req = vla_tune.VlaTuneRequest(
        data=split_file(tmp_path), output_dir=tmp_path / "T", model=str(model)
    )
    assert req.policy_type == "groot" and req.env is envs.VLA_GROOT
    assert req.batch == 32
    split = vla_tune.read_split(req.data)
    plan = vla_tune.plan_run(req, 1000)
    assert plan.steps == vla_tune.GROOT_DEFAULT_STEPS == 10_000
    argv = vla_tune.train_argv(req, split, steps=plan.steps, device="cuda")
    assert "--policy.max_steps=10000" in argv
    assert not any(a.startswith("--policy.scheduler_decay_lr") for a in argv)
    assert req.as_dict()["policy"] == "groot"


def test_a_groot_tune_defaults_to_its_own_learning_rate_for_lora_too(tmp_path):
    model = policy_dir(tmp_path / "policy")
    for method in ("full", "lora"):
        req = vla_tune.VlaTuneRequest(
            data=split_file(tmp_path / method),
            output_dir=tmp_path / "T",
            model=str(model),
            method=method,
        )
        assert req.rate == 1e-4 and req.rate_is_default
    smolvla = vla_tune.VlaTuneRequest(
        data=split_file(tmp_path / "s"), output_dir=tmp_path / "T", method="lora"
    )
    assert smolvla.rate == 1e-3


def test_a_groot_lora_tune_names_its_targets(tmp_path):
    import re

    model = policy_dir(tmp_path / "policy")
    req = vla_tune.VlaTuneRequest(
        data=split_file(tmp_path), output_dir=tmp_path / "T", model=str(model), method="lora"
    )
    argv = vla_tune.train_argv(req, vla_tune.read_split(req.data), steps=10, device=None)
    (given,) = [a for a in argv if a.startswith("--peft.target_modules=")]
    pattern = re.compile(given.split("=", 1)[1])
    for name in (
        "_groot_model.action_head.model.transformer_blocks.0.attn1.to_q",
        "_groot_model.action_head.model.transformer_blocks.7.attn1.to_k",
        "_groot_model.action_head.model.transformer_blocks.31.attn1.to_out.0",
        "_groot_model.action_head.vl_self_attention.transformer_blocks.3.attn1.to_v",
    ):
        assert pattern.fullmatch(name), name
    for name in (
        "_groot_model.action_head.model.transformer_blocks.0.ff.net.2",
        "_groot_model.action_head.state_encoder.layer1",
        "_groot_model.backbone.model.model.language_model.layers.0.self_attn.q_proj",
        "_groot_model.action_head.model.transformer_blocks.0.attn1.to_out.1",
    ):
        assert not pattern.fullmatch(name), name


def test_a_smolvla_tune_is_unchanged(tmp_path):
    req = vla_tune.VlaTuneRequest(data=split_file(tmp_path), output_dir=tmp_path / "T")
    assert req.policy_type == "smolvla" and req.env is envs.VLA and req.batch == 64
    assert "policy" not in req.as_dict()
    argv = vla_tune.train_argv(req, vla_tune.read_split(req.data), steps=5, device=None)
    assert any(a.startswith("--policy.scheduler_decay_lr") for a in argv)
    assert not any(a.startswith("--policy.max_steps") for a in argv)


def test_the_train_script_runs_lerobot_train_through_the_groot_loader():
    source = vla_tune._VLA_TRAIN_SCRIPT
    assert 'argv = [sys.executable, __file__, "--lerobot-train", *policy_args]' in source
    assert 'policy_args = base_argv(spec["train_argv"], sha, how, snapshot)' in source
    assert 'if len(sys.argv) > 1 and sys.argv[1] == "--lerobot-train":' in source


def test_the_embed_rule_is_the_last_naming_the_lookup_and_its_type_is_read():
    first = {
        "operation": "EMBEDDING_LOOKUP",
        "op_config": {"weight_tensor_config": {"num_bits": 8, "dtype": "INT"}},
    }
    last = {
        "operation": "*",
        "op_config": {"weight_tensor_config": {"num_bits": 4, "dtype": "INT"}},
    }
    other = {"operation": "FULLY_CONNECTED"}
    ops = ["EMBEDDING_LOOKUP"]
    assert vla_groot._embed_rule([first, last, other], ops) is last
    assert vla_groot._embed_rule([last, first], ops) is first
    assert vla_groot._embed_rule([other], ops) is None
    assert vla_groot._embed_rule([{"toolchain_recipe": "x"}], ops) == "toolchain"
    assert vla_groot._written_as(last) == "INT4"
    assert vla_groot._written_as(first) == "INT8"
    half = {"op_config": {"weight_tensor_config": {"num_bits": 16, "dtype": "FLOAT"}}}
    assert vla_groot._written_as(half) == "FLOAT16"
    assert vla_groot._written_as({"op_config": {}}) is None


def test_graph_parity_fails_on_an_output_signature_that_is_not_the_interface():
    outs = [{**SIGNATURES["llm"]["outputs"][0], "shape": [1, 192, 2048]}]
    check = graph_parity_verdict("fp32", "llm", _got(litert_outputs=outs), _iface())
    assert check.outcome is Outcome.FAILED


class _FbTensor:
    """A flatbuffer tensor as the script reads it."""

    def __init__(self, shape: list[int], name: str = "t", buffer: int = 0) -> None:
        self.shape, self.name, self.buffer = shape, name, buffer

    def ShapeAsNumpy(self) -> list[int]:  # noqa: N802 -- the flatbuffer's API
        return self.shape

    def ShapeLength(self) -> int:  # noqa: N802
        return len(self.shape)

    def Name(self) -> bytes:  # noqa: N802
        return self.name.encode()

    def Buffer(self) -> int:  # noqa: N802
        return self.buffer


class _FbOp:
    def __init__(self, inp: int, weight: int, out: int) -> None:
        self.io = (inp, weight, out)

    def OpcodeIndex(self) -> int:  # noqa: N802
        return 0

    def InputsLength(self) -> int:  # noqa: N802
        return 2

    def Inputs(self, i: int) -> int:  # noqa: N802
        return self.io[i]

    def OutputsLength(self) -> int:  # noqa: N802
        return 1

    def Outputs(self, i: int) -> int:  # noqa: N802
        return self.io[2]


def _fully_connected_file(uses: list[dict[str, Any]]) -> Any:
    """A stand-in for ai_edge_litert whose schema reads one float file whose FULLY_CONNECTED ops
    are `uses` (weight name, its shape, the op's scope); ops of one weight share its tensor."""
    import types

    tensors: list[_FbTensor] = []
    ops: list[_FbOp] = []
    weights: dict[str, int] = {}
    for u in uses:
        inp = len(tensors)
        tensors.append(_FbTensor([1, u["shape"][1]]))
        if u["weight"] not in weights:
            weights[u["weight"]] = len(tensors)
            tensors.append(_FbTensor(u["shape"], buffer=1))
        out = len(tensors)
        tensors.append(_FbTensor([1, u["shape"][0]], name=u["scope"]))
        ops.append(_FbOp(inp, weights[u["weight"]], out))
    sub = types.SimpleNamespace(
        OperatorsLength=lambda: len(ops), Operators=lambda o: ops[o], Tensors=lambda t: tensors[t]
    )
    code = types.SimpleNamespace(BuiltinCode=lambda: 9, DeprecatedBuiltinCode=lambda: 9)
    model = types.SimpleNamespace(
        OperatorCodesLength=lambda: 1,
        OperatorCodes=lambda i: code,
        SubgraphsLength=lambda: 1,
        Subgraphs=lambda g: sub,
    )
    litert = types.ModuleType("ai_edge_litert")
    litert.schema_py_generated = types.SimpleNamespace(  # type: ignore[attr-defined]
        Model=types.SimpleNamespace(GetRootAs=lambda buf, offset: model),
        BuiltinOperator=types.SimpleNamespace(FULLY_CONNECTED=9),
    )
    return litert


def test_groot_int4_gives_the_vanishing_weights_the_unaligned_rule_and_not_single_block(
    tmp_path, monkeypatch
):
    ns = _namespace(GROOT_EXPORT_SCRIPT)
    uses = [
        {"weight": "aligned", "shape": [64, 64], "scope": "a"},
        {"weight": "aligned", "shape": [64, 64], "scope": "a2"},
        {"weight": "odd", "shape": [64, 48], "scope": "b"},
        {"weight": "one", "shape": [64, 32], "scope": "c"},
        {"weight": "tiny", "shape": [64, 32], "scope": "d"},
    ]
    monkeypatch.setitem(sys.modules, "ai_edge_litert", _fully_connected_file(uses))
    path = tmp_path / "f.tflite"
    path.write_bytes(b"x")
    # "aligned" (two ops) and "tiny" each have a block whose int4 scale would be 0.
    vanishing = (["a", "a2", "d"], 2)
    got = ns["generated_rule"](str(path), "unaligned_or_vanishing", 32, vanishing)
    assert got["ops"] == ["a", "a2", "b", "d"] and got["weights"] == 3
    assert got["select"] == "unaligned_or_vanishing" and got["vanishing_weights"] == 2
    assert got["regex"] == "^(?:a|a2|b|d);$"
    single = ns["generated_rule"](str(path), "single_block", 32, vanishing)
    assert single["ops"] == ["c"] and single["weights"] == 1
    # No weight is given both rules.
    assert not set(got["ops"]) & set(single["ops"])
    plain = ns["generated_rule"](str(path), "single_block", 32, ([], 0))
    assert plain["ops"] == ["c", "d"]
    none = ns["generated_rule"](str(path), "unaligned_or_vanishing", 16, ([], 0))
    assert none["ops"] == [] and none["regex"] is None and none["vanishing_weights"] == 0


def test_a_groot_candidate_child_count_is_bounded_by_ram(monkeypatch):
    ns = _namespace(vla_verify.GROOT_CLOSED_LOOP_SCRIPT)
    ram = 256 * 2**30
    spec = {
        "groot": {"paths": {}},
        "side": "candidate",
        "groot_memory": {"gpu": 1, "ram": ram // 3 + 1},
    }
    assert ns["memory_children"](spec, ram) == 2
    assert ns["memory_children"]({**spec, "groot_memory": {"gpu": 1, "ram": ram * 2}}, ram) == 1
    assert ns["memory_children"]({"side": "candidate"}, ram) is None
    # Where the platform does not say how much memory there is, nothing bounds the candidate.
    assert ns["memory_children"](spec, None) is None
    spec.update(
        suites=["libero_spatial"],
        tasks_per_suite={"libero_spatial": 10},
        step_limits={"libero_spatial": 220},
    )
    assert len(ns["assignment"](spec, 64, ram)) == 2
    assert len(ns["assignment"]({**spec, "groot": None}, 64, ram)) == 10
    # The reference holds no graphs: in RAM it needs the policy's share, as on the GPU. On the
    # CPU (a CPU candidate's reference) the GPU's memory bounds nothing, though torch sees one.
    gpu = SimpleNamespace(total_memory=ram // 4 + 1)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: True, get_device_properties=lambda i: gpu)
        ),
    )
    need = {"gpu": ram // 4 + 1, "ram": ram}
    reference = {**spec, "side": "reference", "groot_memory": need, "reference_device": "cpu"}
    assert ns["memory_children"](reference, ram) == 3
    # On CUDA (a GPU candidate's reference), one per GPU's memory.
    assert ns["memory_children"]({**reference, "reference_device": "cuda"}, ram) == 1
    # The listing plans the reference's threads with the same bound (`side_children`).
    assert ns["side_children"](spec, 10, 64, ram) == 2
    assert ns["side_children"]({**spec, "groot": None}, 10, 64, ram) == 10


def test_a_groot_candidates_torch_half_is_expected_on_the_cpu(tmp_path):
    ran = {"reference": {"device": "cuda"}, "candidate": {"device": "cpu"}}
    gpu = {"reference": "cuda", "candidate": "cpu"}
    assert all(vla_verify.device_problem(gpu, ran[s], s) is None for s in ran)
    both = {"reference": "cuda", "candidate": "cuda"}
    assert "it is to run on 'cuda'" in (
        vla_verify.device_problem(both, ran["candidate"], "candidate") or ""
    )
    cpu = {"reference": "cpu", "candidate": "cpu"}
    said = vla_verify.device_problem(cpu, ran["reference"], "reference") or ""
    assert "the reference policy ran on 'cuda'" in said
    unread = vla_verify.device_problem(cpu, {"device": None, "child_devices": {}}, "reference")
    assert "did not run on one device it could read" in (unread or "")
    folder, tune, _ = groot_tree(tmp_path)
    need = vla_verify.groot_memory(tune / "policy", folder)
    weights = (tune / "policy" / "model.safetensors").stat().st_size
    assert need["gpu"] == int(weights * 1.3) and need["ram"] > need["gpu"]


IPEC_FEATURES = {
    "observation.state": {"shape": [8]},
    "action": {"shape": [7]},
    "observation.images.image": {"shape": [256, 256, 3]},
    "observation.images.wrist_image": {"shape": [256, 256, 3]},
}


def test_an_ipec_libero_dataset_converted_locally_reads_as_libero(tmp_path):
    _, _, split = make_tree(tmp_path, repo_id=None, features=IPEC_FEATURES)
    kind, why = vla_verify.is_libero(vla_verify.read_split(split))
    assert kind == "features" and "wrist_image" in why
    other = {**IPEC_FEATURES}
    del other["observation.images.wrist_image"]
    _, _, split = make_tree(tmp_path / "b", repo_id=None, features=other)
    assert vla_verify.is_libero(vla_verify.read_split(split))[0] is None
    _, _, split = make_tree(tmp_path / "c", repo_id=None, features=LIBERO_FEATURES)
    assert vla_verify.is_libero(vla_verify.read_split(split))[0] == "features"


def test_covered_suites_are_those_the_split_tasks_come_from():
    rows = {
        s: tuple((t, f"{s} task {t}", 10) for t in range(vla_verify.TASKS_PER_SUITE))
        for s in vla_verify.LIBERO_SUITES
    }
    listed = vla_verify.LiberoTasks(tasks=rows, width=256, max_length=256)
    assert vla_verify.covered_suites(["libero_spatial task 3"], listed) == ["libero_spatial"]
    assert vla_verify.covered_suites(["libero_10 task 0", "libero_spatial task 1"], listed) == [
        "libero_spatial",
        "libero_10",
    ]
    assert vla_verify.covered_suites(["not a task"], listed) == []
    only = listed.only(["libero_goal"])
    assert list(only.tasks) == ["libero_goal"]
    expected = only.expected_episodes(7)
    assert len(expected) == vla_verify.TASKS_PER_SUITE * vla_verify.EPISODES_PER_TASK
    report = {
        "episodes": [
            {"suite": s, "task_id": t, "episode_index": i, "seed": seed, "success": True}
            for s, t, i, seed in sorted(expected)
        ]
    }
    assert vla_verify.protocol_problem(report, "reference", expected) is None
    short = {k for k in expected if k[1] != 0}
    assert "not 100" in (vla_verify.protocol_problem(report, "reference", short) or "")
    foreign = {("libero_90", 0, i, 7 + i) for i in range(100)}
    assert "derived 100 episodes" in (
        vla_verify.protocol_problem(report, "reference", foreign) or ""
    )


def test_a_groot_closed_loop_on_libero_spatial_data_runs_that_suite_only(tmp_path):
    names = {"libero_spatial": "pick the bowl", "libero_goal": "open the drawer"}
    tree = groot_tree(tmp_path, repo_id=None, features=IPEC_FEATURES)
    split = json.loads(tree[2].read_text(encoding="utf-8"))
    split["tasks"] = {"pick the bowl": split["tasks"]["pick the bowl"]}
    split["heldout_episodes"], split["train_episodes"] = [2, 4], [0]
    _write_json(tree[2], split)
    record = tree[1] / "litetune.json"
    _write_json(
        record, {"direction": "vla", "split": {"path": str(tree[2]), "sha256": _sha(tree[2])}}
    )
    convert = json.loads((tree[0] / "convert.json").read_text(encoding="utf-8"))
    convert["source"]["litetune_json_sha256"] = _sha(record)
    _write_json(tree[0] / "convert.json", convert)
    offline = FakeEnv("vla-groot", lambda spec: (0, offline_report(runtime=groot_runtime())))
    ref, cand = ([e for e in side if e["suite"] == "libero_spatial"] for side in _closed_loop(0))
    # The listing plans the reference's threads for each number of tasks: 3 for all forty, 7 for
    # the one suite this split covers.
    tasks = {
        **listing(languages=names),
        "threads_per_child": 3,
        "threads_per_child_by_units": {"10": 7, "20": 5, "30": 4, "40": 3},
    }
    inner = sim_handler(ref, cand, tasks=tasks)

    def handler(spec):
        code, report = inner(spec)
        if report is not None and spec.get("side") == "candidate":
            report["runtime"] = groot_runtime()
        return code, report

    sim = FakeEnv("vla-groot-sim", handler)
    result = vla_verify.run_vla_verify(request(tree, offline, sim))
    closed = result.manifest["closed_loop"]
    assert closed["status"] == "measured", closed
    assert closed["protocol"]["suites"] == ["libero_spatial"]
    rollouts = [s for s in sim.specs if s["mode"] == "rollouts"]
    assert all(s["suites"] == ["libero_spatial"] for s in rollouts)
    # The reference ran on the CPU in processes planned for those ten tasks: the key says so.
    cached = json.loads(Path(closed["reference_run"]["cache_path"]).read_text("utf-8"))
    assert cached["fields"]["device"] == {"device": "cpu", "threads_per_child": 7}
    assert rollouts[0]["rename_map"] == {
        "observation.images.image2": "observation.images.wrist_image"
    }


def _fake_lerobot(monkeypatch):
    """lerobot.configs.types and lerobot.scripts.lerobot_eval as far as the camera check goes:
    validate_checkpoint compares a camera by its first dimension (lerobot 0.7.0
    envs/utils.py:209-211), which is what refused GR00T's [256, 256, 3] against the env's
    (3, 360, 360)."""
    import enum
    import types
    from dataclasses import dataclass as dc

    class FeatureType(enum.Enum):
        VISUAL = "VISUAL"
        STATE = "STATE"

    @dc
    class PolicyFeature:
        type: FeatureType
        shape: tuple

    def validate_checkpoint(descriptor, config, rename_map, **kwargs):
        for name, expected in config.input_features.items():
            actual = descriptor[rename_map.get(name, name)]
            if actual.type is FeatureType.VISUAL:
                ok = len(expected.shape) == 3 and expected.shape[0] == actual.shape[0]
            else:
                ok = tuple(expected.shape) == tuple(actual.shape)
            if not ok:
                raise ValueError(
                    f"Checkpoint feature shape mismatch for {name}: expected {expected.shape}, "
                    f"got {actual.shape}"
                )

    types_mod = types.ModuleType("lerobot.configs.types")
    types_mod.FeatureType, types_mod.PolicyFeature = FeatureType, PolicyFeature
    eval_mod = types.ModuleType("lerobot.scripts.lerobot_eval")
    eval_mod.validate_checkpoint = validate_checkpoint
    for name, module in {
        "lerobot": types.ModuleType("lerobot"),
        "lerobot.configs": types.ModuleType("lerobot.configs"),
        "lerobot.configs.types": types_mod,
        "lerobot.scripts": types.ModuleType("lerobot.scripts"),
        "lerobot.scripts.lerobot_eval": eval_mod,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    sys.modules["lerobot.scripts"].lerobot_eval = eval_mod
    return FeatureType, PolicyFeature, eval_mod


def test_the_libero_env_cameras_pass_a_checkpoint_declared_hwc(monkeypatch):
    FeatureType, PolicyFeature, eval_mod = _fake_lerobot(monkeypatch)
    visual, state = FeatureType.VISUAL, FeatureType.STATE
    config = SimpleNamespace(
        input_features={
            "observation.images.wrist_image": PolicyFeature(visual, (256, 256, 3)),
            "observation.state": PolicyFeature(state, (8,)),
        }
    )
    env = {
        "observation.images.image2": PolicyFeature(visual, (3, 360, 360)),
        "observation.state": PolicyFeature(state, (8,)),
    }
    rename = {"observation.images.image2": "observation.images.wrist_image"}
    descriptor = {rename.get(k, k): v for k, v in env.items()}
    with pytest.raises(ValueError, match="expected \\(256, 256, 3\\), got \\(3, 360, 360\\)"):
        eval_mod.validate_checkpoint(descriptor, config, {})
    ns = _namespace(GROOT_CANDIDATE_SOURCE)
    ns["groot_channels_first_check"]()
    eval_mod.validate_checkpoint(descriptor, config, {})
    assert config.input_features["observation.images.wrist_image"].shape == (256, 256, 3)
    wrong_state = {**descriptor, "observation.state": PolicyFeature(state, (9,))}
    with pytest.raises(ValueError, match="observation.state"):
        eval_mod.validate_checkpoint(wrong_state, config, {})
    gray = SimpleNamespace(
        input_features={"observation.images.wrist_image": PolicyFeature(visual, (3, 256, 256))}
    )
    with pytest.raises(ValueError):
        eval_mod.validate_checkpoint(
            {"observation.images.wrist_image": PolicyFeature(visual, (1, 256, 256))}, gray, {}
        )


def test_a_groot_closed_loop_renders_at_the_checkpoint_size_and_keys_on_it(tmp_path):
    tree = groot_tree(tmp_path)
    offline = FakeEnv("vla-groot", lambda spec: (0, offline_report(runtime=groot_runtime())))
    inner = sim_handler(*_closed_loop(0))

    def handler(spec):
        code, report = inner(spec)
        if report is not None and spec.get("side") == "candidate":
            report["runtime"] = groot_runtime()
        return code, report

    sim = FakeEnv("vla-groot-sim", handler)
    result = vla_verify.run_vla_verify(request(tree, offline, sim))
    rollouts = [s for s in sim.specs if s["mode"] == "rollouts"]
    assert rollouts and all(s["observation_hw"] == [256, 256] for s in rollouts)
    assert result.manifest["closed_loop"]["protocol"]["observation_hw"] == [256, 256]
    assert "--env.observation_height={hw[0]}" in vla_verify.GROOT_CLOSED_LOOP_SCRIPT
    # The reference cached under GR00T's own script, never under SmolVLA's.
    import hashlib

    cached = json.loads(
        Path(result.manifest["closed_loop"]["reference_run"]["cache_path"]).read_text("utf-8")
    )
    digest = cached["fields"]["code"]["closed_loop_script_sha256"]
    script = vla_verify.GROOT_CLOSED_LOOP_SCRIPT.encode("utf-8")
    assert digest == hashlib.sha256(script).hexdigest()
    # Both sides and the listing were told what a GR00T child holds.
    assert all("groot_memory" in s for s in sim.specs)


def test_a_smolvla_closed_loop_renders_at_its_declared_size_too(tmp_path):
    sim = FakeEnv("vla-sim", sim_handler(*_closed_loop(0)))
    vla_verify.run_vla_verify(request(make_tree(tmp_path), ok_offline(), sim))
    rollouts = [s for s in sim.specs if s["mode"] == "rollouts"]
    assert rollouts and all(s["observation_hw"] == [256, 256] for s in rollouts)
    assert all(not s.get("groot") for s in rollouts)


# ---------------------------------------------------------------------------
# Verify follows SmolVLA's rules: constant sharing on the GPU, per-episode noise
# ---------------------------------------------------------------------------


def _groot_litert_modules(monkeypatch) -> dict[str, Any]:
    """ai_edge_litert's CompiledModel and options faked: each graph's signature as the interface
    says; every compile's options recorded by path."""
    seen: dict[str, Any] = {"options": {}}

    class Model:
        def __init__(self, graph: str) -> None:
            self.graph = graph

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
            return True

    class CompiledModel:
        @staticmethod
        def from_file(path: str, options: Any = None) -> Model:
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


@pytest.mark.parametrize("table_int8", [False, True])
@pytest.mark.parametrize("accelerator", ["cpu", "gpu"])
def test_each_graph_shares_constants_on_the_gpu_unless_it_holds_a_float_table(
    tmp_path, monkeypatch, accelerator, table_int8
):
    seen = _groot_litert_modules(monkeypatch)
    monkeypatch.setattr(sys, "platform", "darwin")  # the GPU rules off Linux
    folder, _, _ = groot_tree(tmp_path)
    record = json.loads((folder / CONVERT_RECORD_NAME).read_text(encoding="utf-8"))
    served = groot_graphs(folder, record["interface"], accelerator)
    assert isinstance(served, dict)
    ns = _namespace(vla_verify.GROOT_CLOSED_LOOP_SCRIPT)
    asked: list[str] = []

    # Only the embed graph holds a table; vision, llm and head hold none (and, in int4, the
    # blockwise weights the Metal delegate builds correctly only with sharing).
    def no_float_table(path: str) -> bool:
        asked.append(Path(path).stem)
        return table_int8 if Path(path).stem == "embed" else True

    ns["no_float_embedding_table"] = no_float_table
    candidate = ns["GrootCandidate"](served, 4)
    gpu = accelerator == "gpu"
    expected = {g: gpu and (table_int8 if g == "embed" else True) for g in GRAPHS}
    assert {g: seen["options"][g].gpu.constant_tensor_sharing for g in GRAPHS} == expected
    assert all(seen["options"][g].gpu.enforce_f32 for g in GRAPHS)
    assert asked == (list(GRAPHS) if gpu else [])
    assert candidate.runtime["constant_tensor_sharing"] == (expected if gpu else None)
    # The offline script carries the rule too.
    assert "def no_float_embedding_table(path):" in OFFLINE_SCRIPT


def test_a_groot_child_draws_its_noise_per_episode_on_both_sides(monkeypatch):
    import types

    from test_vla_reference_cache import _fake_torch

    monkeypatch.setitem(sys.modules, "torch", _fake_torch())
    body = vla_verify.GROOT_CLOSED_LOOP_SCRIPT
    child = body[body.index("def run_child(spec):") :]
    child = child[: child.index("\ndef ")]
    assert "seed_groot_noise(lerobot_eval, groot_n1_7)" in child
    assert child.index("seed_groot_noise(") < child.index("watch_episodes(")

    def one_process(units: list[tuple[str, int]]) -> dict[tuple[str, int, int], Any]:
        ns = _namespace(vla_verify.GROOT_CLOSED_LOOP_SCRIPT)
        groot_n1_7 = types.SimpleNamespace(sample_noise=None)
        drawn: dict[tuple[str, int, int], Any] = {}
        current: dict[str, Any] = {}

        def run_one(task_group, task_id, env, **kwargs):
            for i in range(2):
                current["key"] = (task_group, task_id, i)
                lerobot_eval.rollout(env=env, seeds=[7 + i])

        def rollout(**kwargs):
            # As GR00TN17's action head draws it when no noise is given.
            drawn[current["key"]] = groot_n1_7.sample_noise((1, 40, 132), "cpu", dtype="float32")

        lerobot_eval = types.SimpleNamespace(run_one=run_one, rollout=rollout)
        counted = ns["seed_groot_noise"](lerobot_eval, groot_n1_7)
        for suite, task in units:
            lerobot_eval.run_one(suite, task, env=None)
        # Every draw went through the per-episode sampler, and the child reports how many.
        assert counted["draws"] == 2 * len(units)
        return drawn

    together = one_process([("libero_spatial", 0), ("libero_spatial", 4)])
    alone = one_process([("libero_spatial", 4)])
    for i in range(2):
        key = ("libero_spatial", 4, i)
        assert np.array_equal(together[key].values, alone[key].values)
    assert not np.array_equal(
        together[("libero_spatial", 4, 0)].values, together[("libero_spatial", 4, 1)].values
    )


def test_the_export_script_audits_every_weight_with_the_vanishing_ones_marked():
    body = GROOT_EXPORT_SCRIPT[GROOT_EXPORT_SCRIPT.index("def recipe_answer(") :]
    body = body[: body.index("\ndef ")]
    # The marks are read off the float graph, once per graph and block, and given to the audit
    # of the written one for every recipe.
    assert 'vanishing_of(g, src, entry["weight_block"])' in body
    assert 'weight_audit(str(dst), entry["weight_block"], set(marked))' in body
    builder = GROOT_EXPORT_SCRIPT[GROOT_EXPORT_SCRIPT.index("def build_graph(") :]
    assert 'for extra in entry["generated"]:' in builder[: builder.index("\ndef ")]


def test_a_groot_closed_loop_checks_the_candidates_accelerator(tmp_path):
    tree = groot_tree(tmp_path)
    offline = FakeEnv("vla-groot", lambda spec: (0, offline_report(runtime=groot_runtime())))
    inner = sim_handler(*_closed_loop(0))

    def handler(spec):
        code, report = inner(spec)
        if report is not None and spec.get("side") == "candidate":
            # The rollouts say their graphs ran on another accelerator than --backend cpu.
            report["runtime"] = groot_runtime("gpu")
        return code, report

    sim = FakeEnv("vla-groot-sim", handler)
    result = vla_verify.run_vla_verify(request(tree, offline, sim))
    said = [
        c
        for c in result.manifest["checks"]
        if c["name"] == vla_verify.ACCELERATOR_CHECK and c["detail"].startswith("closed loop:")
    ]
    assert said and said[0]["outcome"] != "passed"
    assert "'gpu' accelerator" in said[0]["detail"]
    assert result.manifest["closed_loop"]["status"] == "failed"


def test_the_embed_audit_reads_each_table_weight_by_weight():
    ops = ["EMBEDDING_LOOKUP", "RESHAPE"]
    # An int8 constant somewhere in the file is not enough: the table itself must be int8.
    left_float = audit_of(
        {"FLOAT32": 1, "INT8": 1},
        {"INT8": 1},
        {},
        [[LOOKUP, "FLOAT32", False, False, False, False, False, False, 1]],
    )
    check = graph_audit_verdict("int4", "embed", left_float, ops)
    assert check.outcome is Outcome.FAILED and "1 EMBEDDING_LOOKUP table(s) are FLOAT32" in (
        check.detail
    )
    # A table the converter lowered to GATHER is read too. No int4 rule names GATHER, so the
    # quantizer leaves that table float32, which is then what it must be.
    floating = [["GATHER", "FLOAT32", False, False, False, False, False, False, 1]]
    left = audit_of({"FLOAT32": 2}, {}, {}, floating)
    check = graph_audit_verdict("int4", "embed", left, ["GATHER"])
    assert check.outcome is Outcome.PASSED and "left float32" in check.detail
    eight = [["GATHER", "INT8", True, False, False, False, False, False, 1]]
    odd = audit_of({"FLOAT32": 2}, {}, {}, eight)
    check = graph_audit_verdict("int4", "embed", odd, ["GATHER"])
    assert check.outcome is Outcome.FAILED and "GATHER" in check.detail
    # An audit that lists no table weight is not judged.
    none = audit_of({"FLOAT32": 1, "INT8": 1}, {"INT8": 1}, {}, [])
    assert graph_audit_verdict("int4", "embed", none, ops).outcome is Outcome.UNCHECKED


def test_the_changelog_says_what_the_limitations_say_of_groot_tune():
    root = Path(__file__).resolve().parent.parent
    limitations = (root / "docs" / "limitations.md").read_text(encoding="utf-8")
    assert "**GR00T's `tune` has run once, LoRA, on the LIBERO checkpoint's own data.**" in (
        limitations
    )
    # The newest section that names GR00T N1.7: a later release need not mention it.
    sections = (root / "CHANGELOG.md").read_text(encoding="utf-8").split("\n## ")[1:]
    newest = next(s for s in sections if "GR00T N1.7" in s)
    (line,) = [ln for ln in newest.splitlines() if "GR00T N1.7" in ln]
    # The line may name `tune` only as not run yet.
    if "`tune`" in line:
        assert "has not been run" in line.split("`tune`", 1)[1].split(";")[0]


def test_both_sides_build_groots_processor_at_the_commit_the_listing_resolved(tmp_path):
    from test_vla_verify import PROCESSOR_COMMIT

    tree = groot_tree(tmp_path)
    offline = FakeEnv("vla-groot", lambda spec: (0, offline_report(runtime=groot_runtime())))
    inner = sim_handler(*_closed_loop(0))

    def handler(spec):
        code, report = inner(spec)
        if report is not None and spec.get("side") == "candidate":
            report["runtime"] = groot_runtime()
        return code, report

    sim = FakeEnv("vla-groot-sim", handler)
    result = vla_verify.run_vla_verify(request(tree, offline, sim))
    closed = result.manifest["closed_loop"]
    assert closed["status"] == "measured", closed
    pinned = {"model": "nvidia/Cosmos-Reason2-2B", "revision": PROCESSOR_COMMIT}
    (listing_spec,) = [s for s in sim.specs if s["mode"] == "tasks"]
    assert listing_spec["groot_processor_model"] == "nvidia/Cosmos-Reason2-2B"
    rollouts = [s for s in sim.specs if s["mode"] == "rollouts"]
    assert rollouts and all(s["groot_processor"] == pinned for s in rollouts)
    cached = json.loads(Path(closed["reference_run"]["cache_path"]).read_text("utf-8"))
    assert cached["fields"]["protocol"]["groot_processor"] == pinned


def test_a_listing_that_resolves_no_processor_commit_stops_the_closed_loop(tmp_path):
    tree = groot_tree(tmp_path)
    offline = FakeEnv("vla-groot", lambda spec: (0, offline_report(runtime=groot_runtime())))
    unresolved = {**listing(), "groot_processor": {"model": "nvidia/Cosmos-Reason2-2B"}}
    sim = FakeEnv("vla-groot-sim", sim_handler(*_closed_loop(0), tasks=unresolved))
    result = vla_verify.run_vla_verify(request(tree, offline, sim))
    assert result.manifest["closed_loop"]["status"] == "failed"
    assert "processor model" in result.manifest["closed_loop"]["reason"]
    assert not [s for s in sim.specs if s["mode"] == "rollouts"]


def test_the_processor_commit_is_in_the_reference_key(tmp_path):
    from test_vla_reference_cache import _fields, _policy

    policy = _policy(tmp_path)
    one = _fields(policy, protocol={"groot_processor": {"model": "m", "revision": "a" * 40}})
    other = _fields(policy, protocol={"groot_processor": {"model": "m", "revision": "b" * 40}})
    assert vla_verify.reference_key(one) != vla_verify.reference_key(other)


def test_the_scripts_pin_the_processor_before_lerobot_builds_it(monkeypatch, tmp_path):
    import types

    built: list[Any] = []
    processor_groot = types.SimpleNamespace(
        GROOT_N1_7_BACKBONE_MODEL="nvidia/Cosmos-Reason2-2B",
        # LeRobot 0.7.1's signature.
        _build_n1_7_processor=lambda model_name, trust_remote_code=False: (
            built.append((model_name, trust_remote_code)) or "processor"
        ),
    )
    fetched: list[dict[str, Any]] = []

    def snapshot_download(repo, revision=None, allow_patterns=None):
        fetched.append({"repo": repo, "revision": revision, "patterns": allow_patterns})
        return str(tmp_path / "snapshots" / revision)

    def hf_hub_download(repo, filename):
        return str(tmp_path / "snapshots" / ("c" * 40) / filename)

    hub = types.SimpleNamespace(
        snapshot_download=snapshot_download, hf_hub_download=hf_hub_download
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    groot_pkg = types.SimpleNamespace(processor_groot=processor_groot)
    monkeypatch.setitem(sys.modules, "lerobot.policies.groot", groot_pkg)
    monkeypatch.setitem(sys.modules, "lerobot.policies.groot.processor_groot", processor_groot)
    ns = _namespace(vla_verify.GROOT_CLOSED_LOOP_SCRIPT)
    assert ns["groot_processor_revision"]("nvidia/Cosmos-Reason2-2B") == "c" * 40
    ns["groot_pin_processor"]("nvidia/Cosmos-Reason2-2B", "c" * 40)
    # As its preprocessor step calls it (`processor_groot.py`, 0.7.1).
    step = {"trust_remote_code": True}
    assert processor_groot._build_n1_7_processor("nvidia/Cosmos-Reason2-2B", **step) == "processor"
    assert fetched[0]["revision"] == "c" * 40 and "*.json" in fetched[0]["patterns"]
    assert built == [(str(tmp_path / "snapshots" / ("c" * 40)), True)]
    with pytest.raises(RuntimeError, match="pinned"):
        processor_groot._build_n1_7_processor("someone/else")
    # Both the listing and every child pin it before LeRobot builds the processor.
    source = vla_verify.GROOT_CLOSED_LOOP_SCRIPT
    listing_body = source[source.index("def list_tasks(spec):") :]
    assert listing_body.index("groot_pin_processor(") < listing_body.index(
        "make_pre_post_processors("
    )
    child = source[source.index("def run_child(spec):") :]
    child = child[: child.index("\ndef ")]
    assert 'groot_pin_processor(spec["groot_processor"]["model"]' in child
    assert child.index("groot_pin_processor(") < child.index("lerobot_eval.main()")


@pytest.mark.parametrize("side", ["reference", "candidate"])
def test_a_side_that_drew_no_noise_per_episode_fails_the_closed_loop(tmp_path, side):
    tree = groot_tree(tmp_path)
    offline = FakeEnv("vla-groot", lambda spec: (0, offline_report(runtime=groot_runtime())))
    inner = sim_handler(*_closed_loop(0))

    def handler(spec):
        code, report = inner(spec)
        if report is not None and spec.get("side") == "candidate":
            report["runtime"] = groot_runtime()
        if report is not None and spec.get("side") == side:
            # Its policy drew through LeRobot's own sampler: no draw reached the episode's one.
            report["noise_draws"] = 0
        return code, report

    sim = FakeEnv("vla-groot-sim", handler)
    result = vla_verify.run_vla_verify(request(tree, offline, sim))
    assert result.manifest["closed_loop"]["status"] == "failed"
    (check,) = [c for c in result.manifest["checks"] if c["name"] == vla_verify.NOISE_CHECK]
    assert check["outcome"] != "passed" and f"the {side} side reports 0" in check["detail"]


def test_a_groot_gpu_candidate_has_a_cuda_reference_and_its_torch_half_on_the_cpu(tmp_path):
    tree = groot_tree(tmp_path)
    offline = FakeEnv(
        "vla-groot", lambda spec: (0, offline_report(runtime=groot_runtime("gpu", fully=True)))
    )
    inner = sim_handler(*_closed_loop(0), tasks=listing(cuda=True))

    def handler(spec):
        code, report = inner(spec)
        if report is not None and spec.get("side") == "candidate":
            report["runtime"] = groot_runtime("gpu", fully=True)
        return code, report

    sim = FakeEnv("vla-groot-sim", handler)
    result = vla_verify.run_vla_verify(request(tree, offline, sim, backend="gpu"))
    closed = result.manifest["closed_loop"]
    assert closed["status"] == "measured", closed
    rollouts = [s for s in sim.specs if s["mode"] == "rollouts"]
    assert {(s["reference_device"], s["candidate_device"]) for s in rollouts} == {("cuda", "cpu")}
    assert closed["devices"]["reference"]["device"] == "cuda"
    assert closed["devices"]["candidate"]["device"] == "cpu"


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
    tmp_path, run, capsys, base, name, revision
):
    # Every GR00T tune output: tune trains GR00T from a local directory, and records it as given
    # (the home folder, a needle, is /litetune-test-home here: `_home_elsewhere`).
    tuned = tmp_path / "tuned"
    policy_dir(tuned / "policy")
    (tuned / "litetune.json").write_text(
        json.dumps({"direction": "vla", "policy": "groot", "base_model": base}), encoding="utf-8"
    )
    code = cli.main(
        [
            "convert",
            "litertlm",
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


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="the stand-in docker runs its probe in sh",
)
def test_a_groot_closed_loop_is_not_put_in_a_container_even_on_an_x86_docker(tmp_path, monkeypatch):
    # An Intel Mac's Docker runs linux/amd64, where GR00T's simulator would build: the container
    # path has run SmolVLA's closed loop only.
    from test_container import FakeDocker

    monkeypatch.delenv("DOCKER_HOST", raising=False)
    fake = FakeDocker(arch="amd64")
    tree = groot_tree(tmp_path)
    offline = FakeEnv("vla-groot", lambda spec: (0, offline_report(runtime=groot_runtime())))
    req = request(tree, offline, platform="darwin", sim_env=None, docker=fake.docker)
    result = vla_verify.run_vla_verify(req)
    closed = result.manifest["closed_loop"]
    assert closed["status"] == "not_run"
    assert closed["reason"].endswith(vla_verify.SMOLVLA_CONTAINER)
    assert not [c for c in fake.calls if c[1] in ("create", "build")]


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
