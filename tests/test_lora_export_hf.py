"""`convert litertlm --lora-slots` for a family exported through `export_hf` (Qwen 3, Qwen 2.5,
MiniCPM5).

`export_lora_base` resolves the Hub snapshot, runs `export.run_export` with the
family's own plan -- through `HF_SLOTS_SCRIPT` when slots are asked for -- reads
the bundle's TFLite sections back and checks the slots on the decoder's. Here
`export.run_export` is replaced by a stand-in that records the plan it was
handed and writes a bundle, and the environment answers the scripts
`export_lora_base` runs itself: `resolve.py`, `signatures.py`, `section.py` and
`read.py`.

The last tests run `HF_SLOTS_SCRIPT` itself: its source check with the host
interpreter against a stand-in `litert_torch`, and its hooks in litetune's
provisioned export environment on a two-layer Qwen 3 (skipped without one).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from test_lora_paths import slot_inputs

from litetune import envs, export, lora, lora_export, models
from litetune.checks import Check, CheckSet, Outcome
from litetune.lora_export import (
    EXPORT_CHECK,
    HF_PATCHED_SOURCES,
    HF_SLOTS_SCRIPT,
    SECTION_CHECK,
    SLOTS_CHECK,
    LoraBaseRequest,
    LoraBaseResult,
    SlottedExportRequest,
    export_lora_base,
)

MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
CONFIG = {
    "model_type": "qwen3",
    "hidden_size": 16,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "num_hidden_layers": 2,
    "intermediate_size": 32,
}
GEOMETRY = lora.AttentionGeometry.from_config(CONFIG)
QWEN35 = "Qwen/Qwen3.5-0.8B"
QWEN35_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
# Qwen/Qwen3.5-0.8B's text_config at 2fc06364, shrunk: a linear-attention layer,
# then a full-attention one, twice; q twice as wide for the output gate.
QWEN35_TEXT: dict[str, Any] = {
    "model_type": "qwen3_5_text",
    "hidden_size": 16,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 8,
    "num_hidden_layers": 4,
    "intermediate_size": 32,
    "attn_output_gate": True,
    "layer_types": ["linear_attention", "full_attention"] * 2,
}
QWEN35_CONFIG: dict[str, Any] = {"model_type": "qwen3_5", "text_config": QWEN35_TEXT}
QWEN35_GEOMETRY = lora.AttentionGeometry.from_config(QWEN35_CONFIG)
DECODER_SHA = "d" * 64
Sections = list[dict[str, Any]]


def embedder_section(index: int = 4, lora_inputs: bool = False) -> dict[str, Any]:
    inputs = {"token_ids": {"shape": [1, 128], "dtype": "int32", "quantized": False}}
    if lora_inputs:
        inputs[lora.slot_name("q", "a", 0)] = {
            "shape": [16, 4],
            "dtype": "float32",
            "quantized": False,
        }
    return {
        "section": index,
        "sha256": "e" * 64,
        "bytes": 10,
        "signatures": {"prefill_embedder_128": inputs, "decode_embedder": dict(inputs)},
    }


def decoder_section(
    rank: int, index: int = 3, mlp: bool = False, geometry: lora.AttentionGeometry = GEOMETRY
) -> dict[str, Any]:
    shapes = lora.slot_shapes(geometry, rank, mlp) if rank else {}
    return {
        "section": index,
        "sha256": DECODER_SHA,
        "bytes": 20,
        "signatures": {"prefill_128": slot_inputs(shapes), "decode": slot_inputs(shapes)},
    }


class HfEnv:
    """The export environment as `export_lora_base` uses it beside `export.run_export`."""

    name = "export"

    def __init__(self, snapshot: Path, sections: Sections | None = None, fetch_fails: bool = False):
        self.snapshot = snapshot
        self.sections = sections
        self.fetch_fails = fetch_fails
        self.calls: list[str] = []
        self.argv: dict[str, list[str]] = {}
        self.payloads: dict[str, str] = {}

    def provision(self, events=None, force: bool = False):
        raise AssertionError("auto_provision=False must not provision")

    def run(self, argv, timeout=None, env=None):
        script = Path(argv[1]).name
        self.calls.append(script)
        self.argv[script] = list(argv)
        if script == "resolve.py":
            if self.fetch_fails:
                return subprocess.CompletedProcess(argv, 1, "", "RepositoryNotFoundError: 404")
            out = json.dumps({"path": str(self.snapshot)}) + "\n"
            return subprocess.CompletedProcess(argv, 0, out, "")
        if script == "signatures.py":
            assert self.sections is not None
            return subprocess.CompletedProcess(argv, 0, json.dumps(self.sections) + "\n", "")
        if script == "read.py":
            found = [self.payloads[argv[2]]] if argv[2] in self.payloads else []
            return subprocess.CompletedProcess(argv, 0, json.dumps(found) + "\n", "")
        if script == "section.py":
            spec = json.loads(Path(argv[2]).read_text(encoding="utf-8"))
            data = Path(spec["payload"]).read_bytes()
            self.payloads[spec["artifact"]] = data.decode("utf-8")
            report = {"written": True, "payload_sha256": hashlib.sha256(data).hexdigest()}
            Path(argv[3]).write_text(json.dumps(report), encoding="utf-8")
            return subprocess.CompletedProcess(argv, 0, "", "")
        raise AssertionError(f"unexpected script {script}")


class FakeRunExport:
    """`export.run_export`: keeps the plan, writes a bundle unless told the export failed."""

    def __init__(
        self,
        failed: str | None = None,
        unchecked: str | None = None,
        refused: bool = False,
        limitations: tuple[str, ...] = (),
        vision: dict[str, Any] | None = None,
        template: str | None = "{{ messages }}",
        audio: dict[str, Any] | None = None,
        int4: dict[str, Any] | None = None,
    ):
        self.int4 = int4
        self.vision = vision
        self.audio = audio
        self.template = template
        self.failed = failed
        self.unchecked = unchecked
        self.refused = refused
        self.limitations = list(limitations)
        self.plans: list[export.ExportRequest] = []
        self.written: list[Path] = []

    def __call__(self, request: export.ExportRequest, events=None):
        self.plans.append(request)
        (recipe,) = request.recipes
        checks = CheckSet(name="export")
        out = request.dir_for(recipe)
        out.mkdir(parents=True, exist_ok=True)
        artifact = out / "model.litertlm"
        artifact.write_bytes(b"a bundle from export_hf")
        self.written.append(artifact)
        produced: Path | None = artifact
        if self.unchecked:
            checks.add(Check.unchecked(f"export {recipe}", self.unchecked))
            artifact.unlink()
            produced = None
        elif self.failed:
            checks.add(Check.failed(f"export {recipe}", self.failed))
            if self.refused:
                artifact.rename(artifact.with_name(artifact.name + ".refused"))
                produced = None
        else:
            checks.add(Check.passed(f"export {recipe}", "model.litertlm"))
        one = SimpleNamespace(
            artifact=produced,
            gpu_activation="fp32",
            gpu_activation_note=None,
            int4=self.int4,
            bundle_template=(
                None
                if self.template is None
                else SimpleNamespace(
                    text=self.template, vision=self.vision, audio=self.audio, unread=None
                )
            ),
        )
        work_path = str(artifact)
        return SimpleNamespace(
            checks=checks,
            exports=[one],
            limitations=list(self.limitations),
            recommendations=[],
            chat_template=SimpleNamespace(composed_sha256="c" * 64),
            as_dict=lambda: {
                "argv": request.argv(recipe, Path("template.jinja")),
                "exports": [
                    {
                        "recipe": recipe,
                        "artifact": work_path,
                        "sha256": "f" * 64,
                        "companions": [],
                        "check": {"observed": {"artifact": work_path, "sha256": "f" * 64}},
                    }
                ],
                "chat_template": {"path": work_path + ".jinja", "composed_sha256": "c" * 64},
                "checks": {"checks": [{"observed": {"artifact": work_path, "sha256": "f" * 64}}]},
            },
        )


def snapshot_dir(
    tmp_path: Path, repo: str = "Qwen--Qwen3-0.6B", revision: str = REVISION, config=None
) -> Path:
    snap = tmp_path / "hub" / f"models--{repo}" / "snapshots" / revision
    snap.mkdir(parents=True)
    (snap / "config.json").write_text(json.dumps(config or CONFIG), encoding="utf-8")
    return snap


def tuned_checkpoint(tmp_path: Path) -> Path:
    checkpoint = tmp_path / "tuned" / "model"
    checkpoint.mkdir(parents=True)
    record = {"base_model": MODEL, "base_model_revision": REVISION, "delivery": "adapter"}
    (checkpoint / "litetune.json").write_text(json.dumps(record), encoding="utf-8")
    (checkpoint / "config.json").write_text(json.dumps(CONFIG), encoding="utf-8")
    return checkpoint


@pytest.fixture
def run_export(monkeypatch) -> FakeRunExport:
    fake = FakeRunExport()
    monkeypatch.setattr(export, "run_export", fake)
    return fake


def export_base(
    tmp_path: Path,
    env: HfEnv,
    *,
    model: str = MODEL,
    rank: int = 4,
    recipe: str = "none",
    mlp: bool | None = False,
) -> LoraBaseResult:
    request = LoraBaseRequest(
        model=model,
        output_dir=tmp_path / "bases",
        recipe=recipe,
        rank=rank,
        mlp=mlp,
        env=env,  # type: ignore[arg-type]
        auto_provision=False,
    )
    return export_lora_base(request)


def outcome_of(result: LoraBaseResult, name: str) -> tuple[Outcome, str]:
    check = next(c for c in result.checks.checks if c.name == name)
    return check.outcome, check.detail


def test_a_passing_base_is_exported_through_export_hf_and_carries_its_section(tmp_path, run_export):
    env = HfEnv(snapshot_dir(tmp_path), [decoder_section(4), embedder_section()])

    result = export_base(tmp_path, env)

    assert result.checks.outcome is Outcome.PASSED, result.checks.as_dict()
    assert env.calls == ["resolve.py", "signatures.py", "section.py", "read.py"]
    assert env.argv["resolve.py"][2:] == [MODEL, ""]
    expected = lora.base_payload(
        base_model=MODEL,
        revision=REVISION,
        family="qwen-3",
        recipe="none",
        rank=4,
        geometry=GEOMETRY,
        weights_digest="sha256:" + DECODER_SHA,
        exporter={
            "converter": "litert_torch.generative.export_hf",
            "quantize": "none",
            "slots": "litetune HF_SLOTS_SCRIPT",
        },
    )
    assert result.payload == expected
    assert result.artifact == tmp_path / "bases" / "none" / "Qwen3-0.6B.lora4.litertlm"
    assert result.artifact.read_bytes() == b"a bundle from export_hf"
    record = json.loads(result.artifact.with_suffix(".json").read_text(encoding="utf-8"))
    assert record["exporter"] == "export_hf"
    assert record["base_model_revision"] == REVISION
    assert record["gpu_activation"] == {"declared": "fp32", "note": None}
    assert record["template_sha256"] == hashlib.sha256(b"{{ messages }}").hexdigest()
    # run_export's own record keeps no path or digest of the removed working directory.
    (entry,) = record["export"]["exports"]
    assert "artifact" not in entry and "sha256" not in entry and "companions" not in entry
    assert entry["check"]["observed"] == {}
    assert "path" not in record["export"]["chat_template"]
    for check in record["export"]["checks"]["checks"]:
        assert "artifact" not in check["observed"] and "sha256" not in check["observed"]
    assert record["lora_base"] == expected
    # Nothing is left of the export's own working directory.
    assert sorted(p.name for p in (tmp_path / "bases" / "none").iterdir()) == [
        "Qwen3-0.6B.lora4.json",
        "Qwen3-0.6B.lora4.litertlm",
    ]


def test_the_slotted_plan_is_convert_s_own_run_through_the_slots_script(tmp_path, run_export):
    snap = snapshot_dir(tmp_path)
    env = HfEnv(snap, [decoder_section(16), embedder_section()])

    export_base(tmp_path, env, rank=16, recipe="dynamic_wi8_afp32")

    (plan,) = run_export.plans
    assert isinstance(plan, SlottedExportRequest)
    assert plan.slot_rank == 16
    assert plan.model == str(snap) and plan.base_model == MODEL
    assert plan.recipes == ("dynamic_wi8_afp32",)
    assert plan.auto_provision is False
    argv = plan.argv("dynamic_wi8_afp32", Path("template.jinja"))
    assert argv[:2] == ["python", str(plan.slots_script)]
    assert argv[2:7] == ["16", "attention", "--", "litert-torch", "export_hf"]
    # What follows the separator is exactly what `convert` would run.
    plain = export.ExportRequest(
        model=plan.model,
        base_model=MODEL,
        output_dir=plan.output_dir,
        recipes=plan.recipes,
        extra_flags=plan.extra_flags,
    )
    assert argv[5:] == plain.argv("dynamic_wi8_afp32", Path("template.jinja"))
    assert "--prefill_lengths=128" in argv and "--cache_length=2048" in argv
    assert any(a.startswith(export.EXTERNALIZE_FLAG) for a in argv)


def test_the_slots_script_the_plan_runs_is_hf_slots_script(tmp_path, monkeypatch):
    seen: list[str] = []

    def keep(request, events=None):
        seen.append(Path(request.slots_script).read_text(encoding="utf-8"))
        return FakeRunExport()(request, events)

    monkeypatch.setattr(export, "run_export", keep)
    env = HfEnv(snapshot_dir(tmp_path), [decoder_section(4), embedder_section()])

    export_base(tmp_path, env)

    assert seen == [HF_SLOTS_SCRIPT]


def test_a_tuned_checkpoint_exports_as_convert_s_merged_twin_at_rank_zero(tmp_path, run_export):
    checkpoint = tuned_checkpoint(tmp_path)
    env = HfEnv(tmp_path / "unused", [decoder_section(0), embedder_section()])

    result = export_base(tmp_path, env, model=str(checkpoint), rank=0)

    assert result.checks.outcome is Outcome.PASSED, result.checks.as_dict()
    (plan,) = run_export.plans
    assert type(plan) is export.ExportRequest
    assert plan.model == str(checkpoint) and plan.base_model is None
    assert env.calls == ["signatures.py"]
    assert result.payload is None
    assert result.artifact is not None and result.artifact.name == "Qwen3-0.6B.merged.litertlm"


def test_lora_inputs_on_the_embedder_section_fail_the_slot_check(tmp_path, run_export):
    env = HfEnv(snapshot_dir(tmp_path), [decoder_section(4), embedder_section(lora_inputs=True)])

    result = export_base(tmp_path, env)

    outcome, detail = outcome_of(result, SLOTS_CHECK)
    assert outcome is Outcome.FAILED
    assert "section 4: signature decode_embedder has 1 LoRA inputs, expected none" in detail
    assert result.artifact is None and result.payload is None
    assert not list((tmp_path / "bases" / "none").glob("*.litertlm"))


def test_a_slot_missing_on_the_decoder_fails_the_slot_check(tmp_path, run_export):
    section = decoder_section(4)
    del section["signatures"]["decode"][lora.slot_name("o", "b", 1)]
    env = HfEnv(snapshot_dir(tmp_path), [section, embedder_section()])

    result = export_base(tmp_path, env)

    outcome, detail = outcome_of(result, SLOTS_CHECK)
    assert outcome is Outcome.FAILED
    assert "decode" in detail and "lora_atten_o_b_prime_weight_1" in detail
    assert not list((tmp_path / "bases" / "none").glob("*.litertlm"))


@pytest.mark.parametrize("decoders", [0, 2])
def test_anything_but_one_decode_section_fails_the_slot_check(tmp_path, run_export, decoders):
    sections = [decoder_section(4, index=3 + i) for i in range(decoders)] + [embedder_section(9)]
    env = HfEnv(snapshot_dir(tmp_path), sections)

    result = export_base(tmp_path, env)

    outcome, detail = outcome_of(result, SLOTS_CHECK)
    assert outcome is Outcome.FAILED
    assert f"{decoders} TFLite sections" in detail
    assert result.artifact is None
    assert not list((tmp_path / "bases" / "none").glob("*.litertlm"))


def test_a_failed_export_is_carried_and_leaves_no_bundle(tmp_path, monkeypatch):
    fake = FakeRunExport(failed="litert-torch exited 1: the installed litert-torch is not ...")
    monkeypatch.setattr(export, "run_export", fake)
    env = HfEnv(snapshot_dir(tmp_path), [decoder_section(4)])

    result = export_base(tmp_path, env)

    outcome, detail = outcome_of(result, EXPORT_CHECK)
    assert outcome is Outcome.FAILED
    assert "the installed litert-torch is not" in detail
    assert outcome_of(result, "export none")[0] is Outcome.FAILED
    assert env.calls == ["resolve.py"]
    assert result.artifact is None
    assert not fake.written[0].exists()
    assert not list((tmp_path / "bases").rglob("*.litertlm"))


def test_a_snapshot_that_cannot_be_fetched_fails_before_any_export(tmp_path, run_export):
    env = HfEnv(snapshot_dir(tmp_path), fetch_fails=True)

    result = export_base(tmp_path, env)

    outcome, detail = outcome_of(result, EXPORT_CHECK)
    assert outcome is Outcome.FAILED
    assert "could not fetch Qwen/Qwen3-0.6B@main" in detail and "404" in detail
    assert run_export.plans == []


def test_mlp_slots_for_an_export_hf_family_run_the_script_with_every_projection(
    tmp_path, run_export
):
    env = HfEnv(snapshot_dir(tmp_path), [decoder_section(4, mlp=True), embedder_section()])

    result = export_base(tmp_path, env, mlp=True)

    (plan,) = run_export.plans
    assert plan.argv("none", Path("t.jinja"))[2:5] == ["4", "all", "--"]
    assert outcome_of(result, SLOTS_CHECK)[0] is Outcome.PASSED
    assert result.payload is not None and result.payload["targets"] == list(lora.ALL_TARGETS)


def test_an_export_hf_base_gets_mlp_slots_when_none_are_asked_for(tmp_path, run_export):
    env = HfEnv(snapshot_dir(tmp_path), [decoder_section(4, mlp=True), embedder_section()])

    result = export_base(tmp_path, env, mlp=None)

    (plan,) = run_export.plans
    assert plan.argv("none", Path("t.jinja"))[2:5] == ["4", "all", "--"]
    assert result.request.mlp is True
    assert outcome_of(result, SLOTS_CHECK)[0] is Outcome.PASSED
    assert result.payload is not None and result.payload["targets"] == list(lora.ALL_TARGETS)


def test_attention_only_slots_on_an_mlp_request_fail_the_slot_check(tmp_path, run_export):
    """The script was asked for the MLP and the bundle has none: refused, not shipped."""
    env = HfEnv(snapshot_dir(tmp_path), [decoder_section(4), embedder_section()])

    result = export_base(tmp_path, env, mlp=True)

    outcome, detail = outcome_of(result, SLOTS_CHECK)
    assert outcome is Outcome.FAILED
    assert "slots missing" in detail


@pytest.mark.parametrize("mlp", [False, True])
def test_a_qwen_3_5_base_has_slots_on_its_full_attention_layers(tmp_path, run_export, mlp):
    snap = snapshot_dir(tmp_path, "Qwen--Qwen3.5-0.8B", QWEN35_REVISION, QWEN35_CONFIG)
    section = decoder_section(4, mlp=mlp, geometry=QWEN35_GEOMETRY)
    env = HfEnv(snap, [section, embedder_section()])

    result = export_base(tmp_path, env, model=QWEN35, mlp=mlp)

    assert outcome_of(result, SLOTS_CHECK)[0] is Outcome.PASSED, result.checks.checks
    assert result.payload is not None
    assert result.payload["geometry"]["attention_layers"] == [1, 3]
    assert result.payload["geometry"]["query_gate"] is True
    assert result.payload["family"] == "qwen-3.5"


MYSTERY_CONFIG: dict[str, Any] = {
    **QWEN35_CONFIG,
    "text_config": {
        **QWEN35_TEXT,
        "layer_types": ["mystery_attention", "full_attention"] * 2,
    },
}


def test_a_geometry_litetune_cannot_read_fails_the_slot_check_and_leaves_no_bundle(
    tmp_path, run_export
):
    snap = snapshot_dir(tmp_path, "Qwen--Qwen3.5-0.8B", QWEN35_REVISION, MYSTERY_CONFIG)
    env = HfEnv(snap, [decoder_section(4, geometry=QWEN35_GEOMETRY), embedder_section()])

    result = export_base(tmp_path, env, model=QWEN35)

    outcome, detail = outcome_of(result, SLOTS_CHECK)
    assert outcome is Outcome.FAILED
    assert "mystery_attention" in detail
    assert result.artifact is None and result.payload is None
    assert sorted(p.name for p in (tmp_path / "bases").rglob("*.litertlm")) == []


def test_a_merged_twin_is_exported_whatever_the_geometry(tmp_path, run_export):
    """Rank 0 has no slots: a layer type litetune has not read does not refuse the twin."""
    checkpoint = tuned_checkpoint(tmp_path)
    (checkpoint / "config.json").write_text(json.dumps(MYSTERY_CONFIG), encoding="utf-8")
    env = HfEnv(tmp_path / "unused", [decoder_section(0), embedder_section()])

    result = export_base(tmp_path, env, model=str(checkpoint), rank=0)

    assert result.checks.outcome is Outcome.PASSED, result.checks.as_dict()
    assert result.artifact is not None


def test_a_qwen_3_5_base_with_slots_on_every_layer_is_refused(tmp_path, run_export):
    """Slots named for a linear-attention layer: the export did not follow the layer types."""
    snap = snapshot_dir(tmp_path, "Qwen--Qwen3.5-0.8B", QWEN35_REVISION, QWEN35_CONFIG)
    every = lora.AttentionGeometry(**{**QWEN35_GEOMETRY.as_dict(), "attention_layers": None})
    env = HfEnv(snap, [decoder_section(4, geometry=every), embedder_section()])

    result = export_base(tmp_path, env, model=QWEN35)

    outcome, detail = outcome_of(result, SLOTS_CHECK)
    assert outcome is Outcome.FAILED
    assert "unexpected slots" in detail


def test_a_section_that_does_not_read_back_fails_and_leaves_no_base(tmp_path, run_export):
    class Forgetful(HfEnv):
        def run(self, argv, timeout=None, env=None):
            done = super().run(argv, timeout, env)
            self.payloads.clear()
            return done

    env = Forgetful(snapshot_dir(tmp_path), [decoder_section(4), embedder_section()])

    result = export_base(tmp_path, env)

    assert outcome_of(result, SECTION_CHECK)[0] is Outcome.FAILED
    assert not list((tmp_path / "bases" / "none").glob("*.litertlm"))


# ---------------------------------------------------------------------------
# HF_SLOTS_SCRIPT itself
# ---------------------------------------------------------------------------


def test_the_script_checks_the_sources_named_in_hf_patched_sources():
    embedded = HF_SLOTS_SCRIPT.split("EXPECTED = ", 1)[1].split("\n\n\n", 1)[0]
    assert json.loads(embedded) == HF_PATCHED_SOURCES


def test_the_script_refuses_a_litert_torch_whose_sources_differ(tmp_path):
    package = tmp_path / "site"
    for rel in HF_PATCHED_SOURCES:
        path = package / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# not the pinned source\n", encoding="utf-8")
    (package / "litert_torch" / "__init__.py").write_text("", encoding="utf-8")
    script = tmp_path / "slots.py"
    script.write_text(HF_SLOTS_SCRIPT, encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, str(script), "16", "--", "litert-torch", "export_hf"],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(package)},
        timeout=60,
    )

    assert proc.returncode == 1
    assert "not the one litetune's LoRA slot patch was written against" in proc.stderr
    for rel in HF_PATCHED_SOURCES:
        assert f"{rel}: sha256 " in proc.stderr


def test_the_script_refuses_a_litert_torch_missing_a_pinned_file(tmp_path):
    package = tmp_path / "site"
    missing = sorted(HF_PATCHED_SOURCES)[0]
    for rel in HF_PATCHED_SOURCES:
        path = package / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if rel != missing:
            path.write_text("# not the pinned source\n", encoding="utf-8")
    (package / "litert_torch" / "__init__.py").write_text("", encoding="utf-8")
    script = tmp_path / "slots.py"
    script.write_text(HF_SLOTS_SCRIPT, encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, str(script), "16", "--", "litert-torch", "export_hf"],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(package)},
        timeout=60,
    )

    assert proc.returncode == 1
    assert f"{missing}: [Errno 2]" in proc.stderr


def test_the_script_passes_its_source_check_on_matching_files(tmp_path):
    """The check alone: files whose digests are the ones expected get past it, to the imports."""
    package = tmp_path / "site"
    digests = {}
    for i, rel in enumerate(HF_PATCHED_SOURCES):
        path = package / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# source {i}\n", encoding="utf-8")
        digests[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    (package / "litert_torch" / "__init__.py").write_text("", encoding="utf-8")
    script = tmp_path / "slots.py"
    script.write_text(
        lora_export._HF_SLOTS_TEMPLATE.replace("__EXPECTED_SOURCES__", json.dumps(digests)),
        encoding="utf-8",
    )

    proc = subprocess.run(
        [sys.executable, str(script), "16", "--", "litert-torch", "export_hf"],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(package)},
        timeout=60,
    )

    # Past the check, the script fails on its next import, which the host lacks.
    assert proc.returncode != 0
    assert "not the one litetune's LoRA slot patch" not in proc.stderr


HOOK_DRIVER = textwrap.dedent(
    r"""
    import importlib.util, json, sys
    import torch

    spec = importlib.util.spec_from_file_location("slots", sys.argv[1])
    slots = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(slots)
    family, targets = sys.argv[2], sys.argv[3]
    torch.manual_seed(0)
    if family == "qwen3":
        from transformers import Qwen3Config, Qwen3ForCausalLM
        config = Qwen3Config(vocab_size=64, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=2, num_attention_heads=4,
                             num_key_value_heads=2, head_dim=8)
        model = Qwen3ForCausalLM(config).eval()
        traced = model
    elif family in ("gemma4", "gemma4_stray"):
        # Layers under model.model.language_model; layers 3 and 4 share the keys and
        # values of earlier ones and have no k_proj or v_proj; 2 and 4 are full layers
        # with their own head size.
        from transformers import Gemma4Config, Gemma4ForConditionalGeneration, Gemma4TextConfig
        text = Gemma4TextConfig(
            vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=5,
            layer_types=["sliding_attention", "sliding_attention", "full_attention",
                         "sliding_attention", "full_attention"],
            num_attention_heads=2, num_key_value_heads=1, head_dim=8, global_head_dim=16,
            num_kv_shared_layers=2, hidden_size_per_layer_input=4,
            vocab_size_per_layer_input=64, sliding_window=8)
        config = Gemma4Config(text_config=text.to_dict(), vision_config=None, audio_config=None)
        model = Gemma4ForConditionalGeneration(config).eval()
        traced = model
        if family == "gemma4_stray":
            # A layer flagged as sharing keys and values that still has a k_proj.
            model.model.language_model.layers[3].self_attn.k_proj = torch.nn.Linear(16, 8)
    elif family == "lfm2":
        # Short-convolution layers between two attention layers, whose output
        # projection is out_proj, as LFM2.5's are.
        from transformers import Lfm2Config, Lfm2ForCausalLM
        config = Lfm2Config(
            vocab_size=64, hidden_size=16, intermediate_size=48, num_hidden_layers=4,
            layer_types=["conv", "full_attention", "conv", "full_attention"],
            num_attention_heads=2, num_key_value_heads=1, conv_L_cache=3)
        model = Lfm2ForCausalLM(config).eval()
        traced = model
    else:
        # Qwen 3.5's exportable traces a static copy of the checkpoint, not the checkpoint.
        from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
        from litert_torch.generative.export_hf.model_ext.qwen3_5 import exportable_module as q35
        config = Qwen3_5TextConfig(
            vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=4,
            layer_types=["linear_attention", "full_attention"] * 2,
            num_attention_heads=2, num_key_value_heads=1, head_dim=8,
            linear_num_key_heads=2, linear_num_value_heads=2,
            linear_key_head_dim=8, linear_value_head_dim=8)
        model = q35.Qwen3_5StaticModelHFWrapper(Qwen3_5ForCausalLM(config).eval()).eval()
        traced = model.static_model
    ids = torch.tensor([[1, 5, 9, 3]])


    class Module(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, tokens):
            return self.model(input_ids=tokens).logits

        def get_sample_inputs(self, model_config, **kwargs):
            return {"prefill_4": ({"tokens": ids}, None)}


    out = {}
    plain = Module(model)(ids)
    wrapped = slots.with_lora(Module, 4, targets)(model)
    zero = wrapped._lora_zero
    out["names"] = sorted(zero)
    out["shapes"] = {"lora_" + k: list(v.shape) for k, v in zero.items()}
    out["zero"] = float((wrapped(ids, lora=zero) - plain).abs().max())
    (name, (inputs, dynamic)), = wrapped.get_sample_inputs(config).items()
    out["sample"] = [name, sorted(inputs), inputs["lora"] is zero, dynamic]
    out["hooked_traced"] = all(
        any(lin is m for m in traced.modules()) for _, _, lin in wrapped._lora_bound
    )

    adapter = {k: torch.randn(*v.shape) * 0.05 for k, v in zero.items()}
    kept = [lin.weight.detach().clone() for _, _, lin in wrapped._lora_bound]
    with torch.no_grad():
        for a, b, lin in wrapped._lora_bound:
            lin.weight += (adapter[a] @ adapter[b]).T
        merged = Module(model)(ids)
        for (_, _, lin), weight in zip(wrapped._lora_bound, kept):
            lin.weight.copy_(weight)
    out["vs_merged"] = float((wrapped(ids, lora=adapter) - merged).abs().max())
    out["effect"] = float((wrapped(ids, lora=adapter) - plain).abs().max())
    out["unbound_after"] = float((Module(model)(ids) - plain).abs().max())

    # A projection reached without calling the module leaves its hook silent:
    # simulated by taking the hook away.
    bypass = wrapped._lora_bound[-1][2]
    hooks = bypass._forward_hooks.copy()
    bypass._forward_hooks.clear()
    try:
        wrapped(ids, lora=adapter)
        out["bypassed"] = "no error"
    except SystemExit as exc:
        out["bypassed"] = str(exc)
    bypass._forward_hooks.update(hooks)
    try:
        wrapped(ids)
        out["without"] = "no error"
    except SystemExit as exc:
        out["without"] = str(exc)
    print(json.dumps(out))
    """
)


def _export_python() -> str | None:
    named = os.environ.get("LITETUNE_TEST_EXPORT_PYTHON")
    if named:
        return named
    return str(envs.EXPORT.python) if envs.EXPORT.ready else None


_EXPORT_PYTHON = _export_python()


def _hooks(tmp_path: Path, family: str, targets: str) -> dict[str, Any]:
    if _EXPORT_PYTHON is None:
        pytest.skip("the export environment is not provisioned")
    script = tmp_path / "slots.py"
    script.write_text(HF_SLOTS_SCRIPT, encoding="utf-8")
    driver = tmp_path / "driver.py"
    driver.write_text(HOOK_DRIVER, encoding="utf-8")
    proc = subprocess.run(
        [_EXPORT_PYTHON, str(driver), str(script), family, targets],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    out: dict[str, Any] = json.loads(proc.stdout.strip().splitlines()[-1])
    return out


# The HOOK_DRIVER models' geometry, as litetune reads it from their configs.
HOOK_GEOMETRY = {
    "qwen3": lora.AttentionGeometry(2, 16, 4, 2, 8, 32),
    "qwen3_5": lora.AttentionGeometry(4, 16, 2, 1, 8, 32, attention_layers=(1, 3), query_gate=True),
    "gemma4": lora.AttentionGeometry(
        5, 16, 2, 1, 8, 32, full_layers=(2, 4), global_head_dim=16, kv_shared_from=3
    ),
    "lfm2": lora.AttentionGeometry(4, 16, 2, 1, 8, 48, attention_layers=(1, 3)),
}


def _indices(names: list[str]) -> list[int]:
    return sorted({int(n.rsplit("_", 1)[1]) for n in names})


@pytest.mark.parametrize(
    ("family", "targets", "slots", "indices"),
    [
        ("qwen3", "attention", 2 * 4 * 2, [0, 1]),
        ("qwen3", "all", 2 * 7 * 2, [0, 1, 1000, 1001, 2000, 2001, 3000, 3001]),
        # Attention on the two full-attention layers only, under their own index.
        ("qwen3_5", "attention", 2 * 4 * 2, [1, 3]),
        (
            "qwen3_5",
            "all",
            2 * 4 * 2 + 4 * 3 * 2,
            [1, 3] + [o + i for o in (1000, 2000, 3000) for i in range(4)],
        ),
        # q and o on all five layers, k and v on the three that compute keys and values.
        ("gemma4", "attention", 2 * (5 * 2 + 3 * 2), [0, 1, 2, 3, 4]),
        # q, k, v and out_proj on the two attention layers; the conv layers get none.
        ("lfm2", "attention", 2 * 4 * 2, [1, 3]),
    ],
)
def test_the_hooks_add_the_bound_adapter_as_merged_weights_would(
    tmp_path, family, targets, slots, indices
):
    """In the real export environment, on tiny Qwen 3 and Qwen 3.5 models with random weights."""
    out = _hooks(tmp_path, family, targets)

    # The script's names and widths are litetune's: offsets, q's gate, every layer's MLP.
    expected = lora.slot_shapes(HOOK_GEOMETRY[family], 4, mlp=targets == "all")
    assert out["shapes"] == {k: list(v) for k, v in expected.items()}
    assert len(out["names"]) == slots
    assert _indices(out["names"]) == indices
    assert out["hooked_traced"] is True
    assert out["zero"] == 0.0
    assert out["sample"] == ["prefill_4", ["lora", "tokens"], True, None]
    assert out["effect"] > 1e-3
    assert out["vs_merged"] < 1e-5
    assert out["unbound_after"] == 0.0
    assert (
        f"1 of {slots // 2} hooked projections never received the bound LoRA weights"
        in (out["bypassed"])
    )
    assert "was traced without its LoRA inputs" in out["without"]


def test_an_export_that_did_not_run_to_an_answer_is_unchecked_not_failed(tmp_path, monkeypatch):
    fake = FakeRunExport(unchecked="litert-torch was killed by signal 9")
    monkeypatch.setattr(export, "run_export", fake)
    env = HfEnv(snapshot_dir(tmp_path), [decoder_section(4)])

    result = export_base(tmp_path, env)

    outcome, detail = outcome_of(result, EXPORT_CHECK)
    assert outcome is Outcome.UNCHECKED
    assert "killed by signal 9" in detail
    assert result.checks.outcome is Outcome.UNCHECKED
    assert result.artifact is None


def test_a_refused_bundle_is_kept_beside_where_the_base_would_be(tmp_path, monkeypatch):
    fake = FakeRunExport(failed="the bundle's template answers one message only", refused=True)
    monkeypatch.setattr(export, "run_export", fake)
    env = HfEnv(snapshot_dir(tmp_path), [decoder_section(4)])

    result = export_base(tmp_path, env)

    kept = tmp_path / "bases" / "none" / "Qwen3-0.6B.lora4.litertlm.refused"
    outcome, detail = outcome_of(result, EXPORT_CHECK)
    assert outcome is Outcome.FAILED
    assert f"the refused bundle is kept at {kept}" in detail
    assert kept.read_bytes() == b"a bundle from export_hf"


def test_the_export_s_limitations_reach_the_result_and_its_record(tmp_path, monkeypatch):
    fake = FakeRunExport(limitations=("llm_activation_type could not be written",))
    monkeypatch.setattr(export, "run_export", fake)
    env = HfEnv(snapshot_dir(tmp_path), [decoder_section(4), embedder_section()])

    result = export_base(tmp_path, env)

    assert result.limitations == ["llm_activation_type could not be written"]
    assert result.record["limitations"] == ["llm_activation_type could not be written"]


@pytest.mark.parametrize("fails", ["export", "slots"])
def test_a_failed_run_leaves_no_earlier_base_in_place(tmp_path, monkeypatch, fails):
    out = tmp_path / "bases" / "none"
    out.mkdir(parents=True)
    (out / "Qwen3-0.6B.lora4.litertlm").write_bytes(b"an earlier run's base")
    (out / "Qwen3-0.6B.lora4.json").write_text("{}", encoding="utf-8")
    _record_as_converts(
        tmp_path / "bases", "none/Qwen3-0.6B.lora4.litertlm", "none/Qwen3-0.6B.lora4.json"
    )
    fake = FakeRunExport(failed="exited 1" if fails == "export" else None)
    monkeypatch.setattr(export, "run_export", fake)
    section = decoder_section(4)
    if fails == "slots":
        del section["signatures"]["decode"][lora.slot_name("q", "a", 0)]
    env = HfEnv(snapshot_dir(tmp_path), [section, embedder_section()])

    result = export_base(tmp_path, env)

    assert result.artifact is None
    assert not (out / "Qwen3-0.6B.lora4.litertlm").exists()
    assert not (out / "Qwen3-0.6B.lora4.json").exists()


def _record_as_converts(root: Path, *names: str) -> None:
    """What an earlier convert run's record says: these files, with their bytes, are its own."""
    from litetune.owned import OwnedRecord, sha256_of

    OwnedRecord.read(root, export.CONVERT_MARKER).settle(
        {name: sha256_of(root / name) for name in names}, replace_all=False
    )


@pytest.mark.parametrize("name", ["Qwen3-0.6B.lora4.litertlm", "Qwen3-0.6B.lora4.json"])
@pytest.mark.parametrize("kind", ["file", "folder", "link"])
def test_what_convert_did_not_record_at_a_base_name_is_kept_and_refuses(
    tmp_path, monkeypatch, name, kind
):
    """Audit 2: an earlier base and its record were removed whatever they were."""
    out = tmp_path / "bases" / "none"
    out.mkdir(parents=True)
    victim = tmp_path / "victim.bin"
    victim.write_bytes(b"theirs")
    if kind == "file":
        (out / name).write_bytes(b"theirs")
    elif kind == "folder":
        (out / name).mkdir()
    else:
        (out / name).symlink_to(victim)
    monkeypatch.setattr(export, "run_export", FakeRunExport())
    env = HfEnv(snapshot_dir(tmp_path), [decoder_section(4), embedder_section()])

    result = export_base(tmp_path, env)

    assert result.artifact is None
    detail = result.checks.checks[-1].detail
    assert ("is a link" if kind == "link" else "does not record it as this stage's own") in detail
    assert os.path.lexists(out / name) and victim.read_bytes() == b"theirs"


def test_a_link_at_the_recipe_folder_is_refused_and_not_written_through(tmp_path, monkeypatch):
    (tmp_path / "bases").mkdir()
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "bases" / "none").symlink_to(tmp_path / "elsewhere")
    monkeypatch.setattr(export, "run_export", FakeRunExport())
    env = HfEnv(snapshot_dir(tmp_path), [decoder_section(4), embedder_section()])

    result = export_base(tmp_path, env)

    assert result.artifact is None and "is a link" in result.checks.checks[-1].detail
    assert list((tmp_path / "elsewhere").iterdir()) == []


def test_a_base_is_recorded_and_a_second_run_replaces_it(tmp_path, monkeypatch):
    from litetune.owned import OwnedRecord

    monkeypatch.setattr(export, "run_export", FakeRunExport())
    snapshot = snapshot_dir(tmp_path)
    first = export_base(tmp_path, HfEnv(snapshot, [decoder_section(4), embedder_section()]))
    assert first.artifact is not None
    record = OwnedRecord.read(tmp_path / "bases", export.CONVERT_MARKER)
    for name in ("none/Qwen3-0.6B.lora4.litertlm", "none/Qwen3-0.6B.lora4.json"):
        assert record.owns(name), name
    again = export_base(tmp_path, HfEnv(snapshot, [decoder_section(4), embedder_section()]))
    assert again.artifact is not None


class SilentEnv(HfEnv):
    def __init__(self, snapshot: Path, error: BaseException):
        super().__init__(snapshot)
        self.error = error

    def run(self, argv, timeout=None, env=None):
        self.calls.append(Path(argv[1]).name)
        self.argv[Path(argv[1]).name] = list(argv)
        self.timeout = timeout
        raise self.error


@pytest.mark.parametrize(
    ("error", "said"),
    [
        (subprocess.TimeoutExpired(["python"], 30), "gave no answer after 30 s"),
        (FileNotFoundError("no python in the environment"), "could not run the fetch"),
    ],
    ids=["timeout", "no-environment"],
)
def test_a_fetch_that_did_not_run_is_unchecked_within_the_request_s_timeout(
    tmp_path, run_export, error, said
):
    env = SilentEnv(snapshot_dir(tmp_path), error)
    request = LoraBaseRequest(
        model=MODEL,
        output_dir=tmp_path / "bases",
        recipe="none",
        rank=4,
        env=env,
        auto_provision=False,
        timeout_s=30,
    )

    result = export_lora_base(request)

    outcome, detail = outcome_of(result, EXPORT_CHECK)
    assert outcome is Outcome.UNCHECKED
    assert said in detail
    assert env.timeout == 30
    assert run_export.plans == []


def test_a_tuned_checkpoint_whose_record_cannot_be_read_is_refused_by_name(tmp_path):
    checkpoint = tuned_checkpoint(tmp_path)
    (checkpoint / "litetune.json").write_text("{not json", encoding="utf-8")

    with pytest.raises(lora.LoraError, match="litetune.json cannot be read"):
        export_lora_base(
            LoraBaseRequest(
                model=str(checkpoint), output_dir=tmp_path / "bases", recipe="none", rank=0
            )
        )


def test_a_signature_read_that_fails_leaves_no_unchecked_base(tmp_path, run_export):
    class Unreadable(HfEnv):
        def run(self, argv, timeout=None, env=None):
            if Path(argv[1]).name == "signatures.py":
                self.calls.append("signatures.py")
                return subprocess.CompletedProcess(argv, 1, "", "Traceback: flatbuffer")
            return super().run(argv, timeout, env)

    env = Unreadable(snapshot_dir(tmp_path))

    result = export_base(tmp_path, env)

    outcome, detail = outcome_of(result, SLOTS_CHECK)
    assert outcome is Outcome.FAILED
    assert "could not read" in detail and "flatbuffer" in detail
    assert not list((tmp_path / "bases" / "none").glob("*.litertlm"))


def test_limitations_of_an_export_that_stopped_early_reach_the_cli(tmp_path, monkeypatch, capsys):
    from litetune.cli import main

    fake = FakeRunExport(unchecked="killed by signal 9", limitations=("toolchain unresolved",))
    monkeypatch.setattr(export, "run_export", fake)
    env = HfEnv(snapshot_dir(tmp_path), [decoder_section(4)])
    monkeypatch.setattr(lora_export.LoraBaseRequest, "__post_init__", _with_env(env))

    main(
        [
            "convert",
            "litertlm",
            "--model",
            MODEL,
            "--lora-slots",
            "4",
            "--recipe",
            "none",
            "--output-dir",
            str(tmp_path / "bases"),
            "--no-provision",
        ]
    )

    out = capsys.readouterr().out
    assert "limitation: toolchain unresolved" in out
    assert "could_not_check: base exported — export_hf gave no bundle: killed by signal 9" in out


def _with_env(env):
    original = lora_export.LoraBaseRequest.__post_init__

    def post_init(self):
        original(self)
        object.__setattr__(self, "env", env)

    return post_init


# ---------------------------------------------------------------------------
# Gemma 4 E2B: slots sized per layer, the base keeps its vision encoder
# ---------------------------------------------------------------------------

GEMMA4 = "google/gemma-4-E2B-it"
GEMMA4_REVISION = "3e22461f65e89153144f8adb70e3b8c2cc9845a7"
# google/gemma-4-E2B-it's config at 3e22461f, shrunk: five layers, the third and
# fifth full attention with their own head size, the last two sharing keys and values.
GEMMA4_TEXT: dict[str, Any] = {
    "model_type": "gemma4_text",
    "hidden_size": 16,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 8,
    "global_head_dim": 16,
    "num_hidden_layers": 5,
    "intermediate_size": 32,
    "num_kv_shared_layers": 2,
    "use_double_wide_mlp": True,
    "attention_k_eq_v": False,
    "layer_types": ["sliding_attention", "sliding_attention", "full_attention"]
    + [
        "sliding_attention",
        "full_attention",
    ],
}
GEMMA4_CONFIG: dict[str, Any] = {"model_type": "gemma4", "text_config": GEMMA4_TEXT}
GEMMA4_GEOMETRY = lora.AttentionGeometry.from_config(GEMMA4_CONFIG)


class VisionEnv(HfEnv):
    name = "export-vision"


def carried_vision(sections=("vision_encoder", "vision_adapter", "end_of_vision")):
    """What the repack reads back from a bundle exported with the vision encoder."""
    from litetune import llm_images

    return {
        "section_types": ["prefill_decode", "embedder", *sections],
        "gemma4": {
            "max_num_patches": llm_images.MAX_NUM_PATCHES,
            "start_of_image_token": llm_images.START_OF_IMAGE,
            "end_of_image_token": llm_images.END_OF_IMAGE,
        },
        "sampler": None,
        "constraints": {},
    }


def carried_audio(sections=("audio_encoder_hw", "audio_adapter", "end_of_audio")):
    """What the repack reads back from a bundle exported with the audio encoder."""
    from litetune import llm_audio

    return {
        "section_types": ["prefill_decode", "embedder", *sections],
        "gemma4": {
            "start_of_audio_token": llm_audio.START_OF_AUDIO,
            "end_of_audio_token": llm_audio.END_OF_AUDIO,
        },
        "sampler": None,
    }


def gemma4_base(
    tmp_path,
    run_export,
    monkeypatch,
    *,
    template_matches=True,
    mlp=False,
    vision=None,
    audio=None,
    events=None,
):
    from litetune import llm_images

    run_export.vision = carried_vision() if vision is None else vision
    run_export.audio = carried_audio() if audio is None else audio

    if template_matches:
        # FakeRunExport's bundle carries this text as its template.
        pinned = hashlib.sha256(b"{{ messages }}").hexdigest()
        monkeypatch.setattr(llm_images, "TEMPLATE_SHA256", pinned)
    snap = snapshot_dir(tmp_path, "google--gemma-4-E2B-it", GEMMA4_REVISION, GEMMA4_CONFIG)
    sections = [decoder_section(4, geometry=GEMMA4_GEOMETRY), embedder_section()]
    env = HfEnv(snap, sections)
    vision = VisionEnv(snap, sections)
    request = LoraBaseRequest(
        model=GEMMA4,
        output_dir=tmp_path / "bases",
        recipe="none",
        rank=4,
        mlp=mlp,
        env=env,
        vision_env=vision,
        auto_provision=False,
    )
    return export_lora_base(request, events=events), vision


def test_a_gemma4_base_exports_its_vision_encoder_beside_its_slots(
    tmp_path, run_export, monkeypatch
):
    from litetune import llm_images

    result, vision = gemma4_base(tmp_path, run_export, monkeypatch)

    assert outcome_of(result, SLOTS_CHECK)[0] is Outcome.PASSED, result.checks.checks
    (plan,) = run_export.plans
    assert plan.env is vision
    # Both encoders: the audio task, with the vision encoder asked for and its budget kept.
    for flag in (
        "--task=multimodal_lm",
        "--export_audio_encoder=True",
        "--export_vision_encoder=True",
        f"--gemma4_vision_max_soft_tokens={llm_images.VISION_TOKENS}",
    ):
        assert flag in plan.extra_flags
    assert "--task=image_text_to_text" not in plan.extra_flags
    assert result.payload is not None
    geometry = result.payload["geometry"]
    assert geometry["kv_shared_from"] == 3
    assert geometry["full_layers"] == [2, 4]
    assert geometry["global_head_dim"] == 16
    assert result.payload["family"] == "gemma-4-e2b"
    assert result.artifact is not None and result.artifact.exists()


def test_the_sampler_a_gemma4_base_declares_is_said(tmp_path, run_export, monkeypatch):
    vision = carried_vision()
    vision["sampler"] = {"type": "TOP_P", "k": 64, "p": 0.95, "temperature": 1.0}

    result, _ = gemma4_base(tmp_path, run_export, monkeypatch, vision=vision)

    assert result.artifact is not None
    assert any("TOP_P" in note and "samples" in note for note in result.limitations)


def test_a_gemma4_base_whose_template_is_not_the_pinned_one_is_refused(
    tmp_path, run_export, monkeypatch
):
    result, _ = gemma4_base(tmp_path, run_export, monkeypatch, template_matches=False)

    outcome, detail = outcome_of(result, EXPORT_CHECK)
    assert outcome is Outcome.FAILED
    assert "template" in detail
    assert result.artifact is None
    assert not any((tmp_path / "bases").rglob("*.litertlm"))


def test_a_gemma4_base_without_its_vision_sections_is_refused(tmp_path, run_export, monkeypatch):
    """export_hf handed --export_vision_encoder may still write a text-only bundle."""
    result, _ = gemma4_base(
        tmp_path, run_export, monkeypatch, vision=carried_vision(sections=("vision_adapter",))
    )

    outcome, detail = outcome_of(result, EXPORT_CHECK)
    assert outcome is Outcome.FAILED
    assert "vision_encoder" in detail
    assert result.artifact is None
    assert not any((tmp_path / "bases").rglob("*.litertlm"))


def test_a_gemma4_base_without_its_audio_sections_is_refused(tmp_path, run_export, monkeypatch):
    """export_hf handed --export_audio_encoder may still write a bundle without the tower."""
    result, _ = gemma4_base(
        tmp_path, run_export, monkeypatch, audio=carried_audio(sections=("audio_adapter",))
    )

    outcome, detail = outcome_of(result, EXPORT_CHECK)
    assert outcome is Outcome.FAILED
    assert "audio_encoder_hw" in detail
    assert result.artifact is None
    assert not any((tmp_path / "bases").rglob("*.litertlm"))


def test_the_pictures_only_flags_stay_convert_s_picture_flags():
    from litetune import llm_images
    from litetune.lora_export import base_media_flags

    assert base_media_flags(False) == llm_images.EXPORT_FLAGS


def test_mlp_slots_on_gemma4_are_refused_before_anything_is_exported(
    tmp_path, run_export, monkeypatch
):
    result, _ = gemma4_base(tmp_path, run_export, monkeypatch, mlp=True)

    outcome, detail = outcome_of(result, EXPORT_CHECK)
    assert outcome is Outcome.FAILED
    assert "MLP" in detail
    assert "--lora-slot-targets attention" in detail
    assert run_export.plans == []


def test_a_gemma4_base_gets_attention_slots_by_default_without_a_refusal(
    tmp_path, run_export, monkeypatch
):
    """Its base takes attention slots only, so that is its default; only an explicit
    --lora-slot-targets all is refused."""
    from litetune.events import EventStream

    seen: list = []
    events = EventStream(echo_json=False)
    events.subscribe(seen.append)
    result, _ = gemma4_base(tmp_path, run_export, monkeypatch, mlp=None, events=events)

    assert result.request.mlp is False
    notes = [e.data for e in seen if e.kind == "note" and "mlp" in e.data]
    assert len(notes) == 1
    assert notes[0]["mlp"] is False
    assert notes[0]["message"].startswith("attention slots only, the default for this family")
    assert result.record["lora_slot_targets_declared"] is None
    assert outcome_of(result, EXPORT_CHECK)[0] is not Outcome.FAILED, result.checks.checks
    (plan,) = run_export.plans
    assert plan.argv("none", Path("t.jinja"))[2:5] == ["4", "attention", "--"]
    assert result.payload is not None and result.payload["targets"] == list(lora.PROJECTIONS)


def test_a_flag_the_plan_refuses_fails_the_export_instead_of_raising(
    tmp_path, run_export, monkeypatch
):
    def refuse(*args, **kwargs):
        raise models.FlagRefused("litetune refuses --task=image_text_to_text: it sets it itself")

    monkeypatch.setattr(lora_export, "SlottedExportRequest", refuse)

    result, _ = gemma4_base(tmp_path, run_export, monkeypatch)

    outcome, detail = outcome_of(result, EXPORT_CHECK)
    assert outcome is Outcome.FAILED
    assert "refuses --task" in detail
    assert run_export.plans == []


def test_a_gemma4_merged_twin_exports_as_convert_does(tmp_path, run_export, monkeypatch):
    """Rank 0 is the twin's export: no vision flags added, the plan's own environment."""
    snap = snapshot_dir(tmp_path, "google--gemma-4-E2B-it", GEMMA4_REVISION, GEMMA4_CONFIG)
    env = HfEnv(snap, [decoder_section(0), embedder_section()])
    vision = VisionEnv(snap, [])
    request = LoraBaseRequest(
        model=GEMMA4,
        output_dir=tmp_path / "bases",
        recipe="none",
        rank=0,
        env=env,
        vision_env=vision,
        auto_provision=False,
    )

    result = export_lora_base(request)

    (plan,) = run_export.plans
    assert plan.env is env
    assert not any(f.startswith("--export_vision_encoder") for f in plan.extra_flags)
    assert outcome_of(result, SLOTS_CHECK)[0] is Outcome.PASSED


def test_a_kv_shared_layer_that_still_has_k_proj_stops_the_script(tmp_path):
    if _EXPORT_PYTHON is None:
        pytest.skip("the export environment is not provisioned")
    script = tmp_path / "slots.py"
    script.write_text(HF_SLOTS_SCRIPT, encoding="utf-8")
    driver = tmp_path / "driver.py"
    driver.write_text(HOOK_DRIVER, encoding="utf-8")

    proc = subprocess.run(
        [_EXPORT_PYTHON, str(driver), str(script), "gemma4_stray", "attention"],
        capture_output=True,
        text=True,
        timeout=600,
    )

    assert proc.returncode != 0
    assert "layer 3 shares an earlier layer's keys and values but has k_proj" in proc.stderr


def test_a_gemma4_base_whose_template_could_not_be_read_is_not_kept(
    tmp_path, run_export, monkeypatch
):
    run_export.template = None

    result, _ = gemma4_base(tmp_path, run_export, monkeypatch)

    outcome, detail = outcome_of(result, EXPORT_CHECK)
    assert outcome is not Outcome.PASSED
    assert "pictures" in detail
    assert result.artifact is None
    assert not any((tmp_path / "bases").rglob("*.litertlm"))


class CountingEnv(HfEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.provisioned = 0

    def provision(self, events=None, force: bool = False):
        self.provisioned += 1


@pytest.mark.parametrize("rank", [0, 4])
def test_the_vision_environment_is_provisioned_for_a_gemma4_base_only(
    tmp_path, run_export, monkeypatch, rank
):
    from litetune import llm_images

    monkeypatch.setattr(
        llm_images, "TEMPLATE_SHA256", hashlib.sha256(b"{{ messages }}").hexdigest()
    )
    run_export.vision = carried_vision()
    snap = snapshot_dir(tmp_path, "google--gemma-4-E2B-it", GEMMA4_REVISION, GEMMA4_CONFIG)
    sections = [decoder_section(rank, geometry=GEMMA4_GEOMETRY), embedder_section()]
    env, vision = CountingEnv(snap, sections), CountingEnv(snap, sections)
    request = LoraBaseRequest(
        model=GEMMA4,
        output_dir=tmp_path / "bases",
        recipe="none",
        rank=rank,
        env=env,
        vision_env=vision,
        auto_provision=True,
    )

    export_lora_base(request)

    assert env.provisioned == 1
    assert vision.provisioned == (1 if rank else 0)


def test_a_cache_snapshot_directory_is_exported_as_its_hub_id_at_its_commit(tmp_path, run_export):
    """No revision flag on `convert`: the snapshot directory pins one, and nothing is fetched."""
    snap = snapshot_dir(tmp_path)
    env = HfEnv(snap, [decoder_section(4), embedder_section()])

    result = export_base(tmp_path, env, model=str(snap))

    assert result.checks.outcome is Outcome.PASSED, result.checks.as_dict()
    assert "resolve.py" not in env.calls
    (plan,) = run_export.plans
    assert plan.model == str(snap) and plan.base_model == MODEL
    assert result.record["base_model"] == MODEL
    assert result.record["base_model_revision"] == REVISION
    assert result.payload is not None and result.payload["base_model_revision"] == REVISION
