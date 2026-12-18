"""`convert litertlm --for-base` and `convert litertlm --lora-slots`, driven end to end against
fake environments.

`convert_adapter` runs the real `ADAPTER_SCRIPT` with the host interpreter, as
`test_lora.HostEnv` does, and has `READ_SECTION_SCRIPT` answered from a dict of
payloads. `export_lora_base` gets an environment that answers the four scripts
it runs -- the converter's `base.py`, the GPU-key `repack.py`, the section
writer's `section.py` and the section reader's `read.py` -- with the reports
each one writes, and without litert-torch or the LiteRT-LM builder.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from test_lora import (
    GATED,
    MHA1,
    PLAIN_CONFIG,
    HostEnv,
    make_base,
    peft_weights,
    write_safetensors,
)
from test_lora_bundle import _staged_then
from test_lora_mlp import MLP1
from test_lora_paths import slot_inputs

from litetune import lora
from litetune.checks import Outcome
from litetune.lora_export import (
    ADAPTER_CHECK,
    ADAPTER_RECORD,
    READ_SECTION_SCRIPT,
    SECTION_CHECK,
    SLOTS_CHECK,
    AdapterResult,
    LoraBaseRequest,
    LoraBaseResult,
    convert_adapter,
    export_lora_base,
)
from litetune.storage import hash_file

# ---------------------------------------------------------------------------
# convert_adapter
# ---------------------------------------------------------------------------


class ConvertEnv(HostEnv):
    """`HostEnv`, with `READ_SECTION_SCRIPT` answered from payloads by the artifact's path."""

    def __init__(self, sections: dict[Path, list[dict[str, Any]]]) -> None:
        super().__init__()
        self.sections = {str(Path(k).absolute()): v for k, v in sections.items()}
        self.reads = 0

    def run(self, argv, timeout=None, env=None):
        if Path(argv[1]).read_text(encoding="utf-8") == READ_SECTION_SCRIPT:
            self.reads += 1
            found = [json.dumps(p) for p in self.sections.get(argv[2], [])]
            return subprocess.CompletedProcess(argv, 0, json.dumps(found) + "\n", "")
        return super().run(argv, timeout, env)


def tuned(
    tmp_path: Path,
    *,
    config: dict[str, Any] | None = None,
    record: dict[str, Any] | None = None,
    with_record: bool = True,
    geometry: lora.AttentionGeometry = MHA1,
) -> Path:
    """`<tmp>/tuned/adapter` as `tune --delivery adapter` leaves it, and `model/litetune.json`."""
    adapter_dir = tmp_path / "tuned" / "adapter"
    adapter_dir.mkdir(parents=True)
    weights = adapter_dir / "adapter_model.safetensors"
    write_safetensors(weights, peft_weights(geometry, 2), "F32")
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({**PLAIN_CONFIG, "r": 2, **(config or {})}), encoding="utf-8"
    )
    if with_record:
        model_dir = adapter_dir.parent / "model"
        model_dir.mkdir()
        full = {
            "base_model": "google/gemma-3-270m",
            "base_model_revision": "abc123",
            "delivery": "adapter",
            "adapter_sha256": hash_file(weights),
            **(record or {}),
        }
        (model_dir / "litetune.json").write_text(json.dumps(full), encoding="utf-8")
    return adapter_dir


def convert(
    tmp_path: Path,
    adapter_dir: Path,
    sections: list[dict[str, Any]] | None = None,
    task: str | None = None,
) -> tuple[AdapterResult, Path, ConvertEnv]:
    base_artifact = tmp_path / "base.litertlm"
    base_artifact.write_bytes(b"a slotted base")
    env = ConvertEnv({base_artifact: [make_base()] if sections is None else sections})
    out = tmp_path / "adapters"
    try:
        result: Any = convert_adapter(
            adapter_dir,
            base_artifact,
            out,
            task=task,
            env=env,  # type: ignore[arg-type]
            auto_provision=False,
        )
    except lora.LoraError as exc:
        # A refusal: `convert` exits 4 on it, before anything is written.
        result = exc
    return result, out, env


def refused(result: AdapterResult | lora.LoraError, out: Path) -> str:
    """A refusal of the input (`LoraError`, exit 4), once nothing is left in `out`."""
    assert isinstance(result, lora.LoraError), result
    assert not out.exists() or sorted(p.name for p in out.iterdir()) == []
    return str(result)


def refusal(result: AdapterResult, out: Path) -> str:
    """The one failed check's detail, once nothing is left in `out`."""
    assert result.checks.outcome is Outcome.FAILED
    assert result.artifact is None
    assert not out.exists() or sorted(p.name for p in out.iterdir()) == []
    (check,) = result.checks.checks
    assert check.name == ADAPTER_CHECK
    return check.detail


@pytest.mark.parametrize(("task", "stem"), [(None, "tuned"), ("intent", "intent")])
def test_an_adapter_for_its_base_is_written_under_its_content_name(tmp_path, task, stem):
    adapter_dir = tuned(tmp_path)

    result, out, env = convert(tmp_path, adapter_dir, task=task)

    assert result.checks.outcome is Outcome.PASSED, result.checks.as_dict()
    final = result.artifact
    assert final is not None
    file_hex = hash_file(final).split(":", 1)[1]
    assert re.fullmatch(rf"{stem}\.[0-9a-f]{{8}}\.lora\.tflite", final.name)
    assert final.name == f"{stem}.{file_hex[:8]}.lora.tflite"
    sidecar = final.with_suffix(".json")
    assert json.loads(sidecar.read_text(encoding="utf-8")) == result.record
    # No staging file, no partial write, no work directory.
    assert sorted(p.name for p in out.iterdir()) == sorted(
        [final.name, sidecar.name, ".litetune-convert-run"]
    )
    written = lora.read_adapter(final)
    assert lora.check_adapter_file(written, make_base()) == []
    assert written.metadata is not None
    assert written.metadata["source_sha256"] == hash_file(adapter_dir / "adapter_model.safetensors")
    assert written.metadata["task"] == stem
    assert env.reads == 1


def test_a_seven_projection_adapter_for_an_attention_only_base_says_what_to_do(tmp_path):
    """tune's default adapter, written for a base exported before MLP slots were the default."""
    seven = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    adapter_dir = tuned(tmp_path, config={"target_modules": seven})

    result, out, _ = convert(tmp_path, adapter_dir)

    detail = refused(result, out)
    assert "the base has attention slots only" in detail
    assert "convert litertlm --lora-slots" in detail
    assert "--adapter-targets attention" in detail


def test_a_seven_projection_adapter_for_a_gemma_4_base_is_told_to_train_attention(tmp_path):
    """Gemma 4 E2B's base takes no MLP slots, so exporting it again would not help."""
    seven = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    adapter_dir = tuned(tmp_path, config={"target_modules": seven})
    base = {**make_base(), "base_model": "google/gemma-4-E2B-it", "family": "gemma-4-e2b"}

    result, out, _ = convert(tmp_path, adapter_dir, sections=[base])

    detail = refused(result, out)
    assert "this family's base takes attention slots only" in detail
    assert "Export the base again" not in detail


def test_the_family_comes_from_the_base_section_before_the_model_id(tmp_path):
    """A section whose base model id is a local path still names its family."""
    seven = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    adapter_dir = tuned(tmp_path, config={"target_modules": seven})
    base = {**make_base(), "base_model": "/models/e2b-copy", "family": "gemma-4-e2b"}

    result, out, _ = convert(tmp_path, adapter_dir, sections=[base])

    detail = refused(result, out)
    assert "this family's base takes attention slots only" in detail


def test_mlp_slots_that_cannot_be_sized_fail_the_slot_check(tmp_path, monkeypatch):
    real = lora.slot_shapes

    def unsizable(geometry, rank, mlp=False):
        # Only litetune's own sizing of the expected slots fails; the fake
        # exporter above sizes the slots it writes with the real function.
        import inspect

        if mlp and inspect.stack()[1].filename.endswith("lora_export.py"):
            raise lora.LoraError("no intermediate_size")
        return real(geometry, rank, mlp)

    monkeypatch.setattr(lora, "slot_shapes", unsizable)

    result = export(tmp_path, BaseEnv(), mlp=None)

    outcome, detail = outcome_of(result, SLOTS_CHECK)
    assert outcome is Outcome.FAILED
    assert "cannot be sized" in detail and "--lora-slot-targets attention" in detail
    assert result.artifact is None
    assert not any((tmp_path / "bases").rglob("*.litertlm"))


def test_an_adapter_for_a_base_with_attention_on_some_layers_is_written(tmp_path):
    """Qwen 3.5's shape: q, k, v and o on the full-attention layers alone, q gated."""
    adapter_dir = tuned(tmp_path, geometry=GATED)

    result, _, _ = convert(tmp_path, adapter_dir, sections=[make_base(GATED)])

    assert result.checks.outcome is Outcome.PASSED, result.checks.as_dict()
    assert result.artifact is not None
    written = lora.read_adapter(result.artifact)
    assert lora.check_adapter_file(written, make_base(GATED)) == []
    assert sorted({int(n.rsplit("_", 1)[1]) for n in written.tensors}) == [1, 2]


# Gemma 4's shape, shrunk: layers 2 and 4 full attention with their own head size,
# layers 3 and 4 sharing the keys and values of earlier layers.
G4 = lora.AttentionGeometry(5, 8, 2, 1, 4, full_layers=(2, 4), global_head_dim=8, kv_shared_from=3)


def test_an_adapter_for_a_gemma4_base_carries_k_and_v_only_where_keys_are_computed(tmp_path):
    adapter_dir = tuned(tmp_path, geometry=G4)

    result, _, _ = convert(tmp_path, adapter_dir, sections=[make_base(G4)])

    assert result.checks.outcome is Outcome.PASSED, result.checks.as_dict()
    assert result.artifact is not None
    written = lora.read_adapter(result.artifact)
    assert lora.check_adapter_file(written, make_base(G4)) == []
    kv_layers = {
        int(n.rsplit("_", 1)[1])
        for n in written.tensors
        if n.startswith(("lora_atten_k", "lora_atten_v"))
    }
    assert kv_layers == {0, 1, 2}
    assert written.tensors["lora_atten_q_b_prime_weight_2"].shape == (4, 2 * 8)


@pytest.mark.parametrize(
    "trained_on",
    # The first ends with the base's name and was accepted by a suffix match.
    ["someone/gemma-3-270m", "google/gemma-3-270m-it", "google/gemma-3-1b-it"],
)
def test_an_adapter_trained_on_another_model_is_refused(tmp_path, trained_on):
    adapter_dir = tuned(tmp_path, config={"base_model_name_or_path": trained_on})

    result, out, env = convert(tmp_path, adapter_dir)

    detail = refused(result, out)
    assert f"the adapter was trained on {trained_on}" in detail
    assert "exported from google/gemma-3-270m" in detail
    assert len(env.calls) == 0  # the adapter script never ran


def test_an_adapter_that_names_no_base_model_is_refused(tmp_path):
    adapter_dir = tuned(tmp_path, config={"base_model_name_or_path": None})

    result, out, _ = convert(tmp_path, adapter_dir)

    assert "names no base_model_name_or_path" in refused(result, out)


def test_an_adapter_of_a_merged_delivery_run_is_refused(tmp_path):
    adapter_dir = tuned(tmp_path, record={"delivery": "merged"})

    result, out, _ = convert(tmp_path, adapter_dir)

    assert "records delivery 'merged'" in refused(result, out)


@pytest.mark.parametrize(
    ("revision", "said"),
    [
        ("def456", "the tune run trained on revision def456, the base was exported from abc123"),
        (None, "the revision is unknown on one side (tune run None, base abc123)"),
    ],
)
def test_an_adapter_trained_on_another_revision_is_refused(tmp_path, revision, said):
    adapter_dir = tuned(tmp_path, record={"base_model_revision": revision})

    result, out, _ = convert(tmp_path, adapter_dir)

    assert said in refused(result, out)


def test_an_adapter_the_tune_run_did_not_merge_is_refused(tmp_path):
    adapter_dir = tuned(tmp_path, record={"adapter_sha256": "sha256:" + "0" * 64})

    result, out, _ = convert(tmp_path, adapter_dir)

    assert "merged sha256:" + "0" * 64 in refused(result, out)


def test_a_tune_record_that_names_no_adapter_digest_is_refused(tmp_path):
    adapter_dir = tuned(tmp_path, record={"adapter_sha256": None})

    result, out, _ = convert(tmp_path, adapter_dir)

    assert "names no adapter_sha256" in refused(result, out)


def test_an_adapter_without_any_tune_record_is_refused(tmp_path):
    """Moved away from `model/` and carrying no record of its own: the revision and the
    delivery cannot be checked, and an adapter of another revision would be written."""
    adapter_dir = tuned(tmp_path, with_record=False)

    result, out, env = convert(tmp_path, adapter_dir)

    detail = refused(result, out)
    assert "no record of the tune run" in detail
    assert env.calls == []


def _carry_record(adapter_dir: Path, **record: Any) -> None:
    """The record `tune` writes into the adapter directory itself."""
    full = {
        "base_model": "google/gemma-3-270m",
        "base_model_revision": "abc123",
        "delivery": "adapter",
        "adapter_sha256": hash_file(adapter_dir / "adapter_model.safetensors"),
        **record,
    }
    (adapter_dir / ADAPTER_RECORD).write_text(json.dumps(full), encoding="utf-8")


def test_a_moved_adapter_is_checked_on_the_record_it_carries(tmp_path):
    adapter_dir = tuned(tmp_path, with_record=False)
    _carry_record(adapter_dir)
    moved = tmp_path / "elsewhere" / "intent"
    moved.parent.mkdir()
    adapter_dir.rename(moved)

    result, _, _ = convert(tmp_path, moved)

    assert not isinstance(result, lora.LoraError), result
    assert result.checks.outcome is Outcome.PASSED, result.checks.as_dict()


@pytest.mark.parametrize(
    ("record", "said"),
    [
        ({"base_model_revision": "def456"}, "trained on revision def456"),
        ({"delivery": "merged"}, "records delivery 'merged'"),
        ({"adapter_sha256": "sha256:" + "0" * 64}, "merged sha256:" + "0" * 64),
    ],
)
def test_the_record_an_adapter_carries_is_held_to_the_base(tmp_path, record, said):
    adapter_dir = tuned(tmp_path, with_record=False)
    _carry_record(adapter_dir, **record)

    result, out, _ = convert(tmp_path, adapter_dir)

    assert said in refused(result, out)


def test_the_record_an_adapter_carries_comes_before_the_one_beside_it(tmp_path):
    adapter_dir = tuned(tmp_path, record={"base_model_revision": "def456"})
    _carry_record(adapter_dir)

    result, _, _ = convert(tmp_path, adapter_dir)

    assert not isinstance(result, lora.LoraError), result
    assert result.checks.outcome is Outcome.PASSED, result.checks.as_dict()


def test_a_tune_run_s_directory_is_refused_naming_its_adapter(tmp_path):
    adapter_dir = tuned(tmp_path)

    result, out, env = convert(tmp_path, adapter_dir.parent)

    detail = refused(result, out)
    assert f"--model {adapter_dir}" in detail
    assert env.calls == []


def test_a_tune_run_s_merged_model_is_refused_naming_its_adapter(tmp_path):
    adapter_dir = tuned(tmp_path)

    result, out, _ = convert(tmp_path, adapter_dir.parent / "model")

    assert f"--model {adapter_dir}" in refused(result, out)


def test_an_adapter_trained_from_a_cache_snapshot_matches_a_base_of_its_hub_id(tmp_path):
    sha = "3" * 40
    snapshot = f"/cache/hub/models--google--gemma-3-270m/snapshots/{sha}"
    adapter_dir = tuned(
        tmp_path,
        config={"base_model_name_or_path": snapshot},
        record={"base_model": snapshot, "base_model_revision": sha},
    )

    result, _, _ = convert(tmp_path, adapter_dir, sections=[make_base(revision=sha)])

    assert not isinstance(result, lora.LoraError), result
    assert result.checks.outcome is Outcome.PASSED, result.checks.as_dict()


def test_a_revision_mismatch_says_to_export_from_the_adapter_s_snapshot(tmp_path):
    adapter_dir = tuned(tmp_path, record={"base_model_revision": "def456"})

    result, out, _ = convert(tmp_path, adapter_dir)

    detail = refused(result, out)
    assert str(Path("models--google--gemma-3-270m", "snapshots", "def456")) in detail
    assert "convert litertlm --lora-slots" in detail


def test_a_base_without_the_section_is_refused_before_anything_is_written(tmp_path):
    adapter_dir = tuned(tmp_path)

    result, out, env = convert(tmp_path, adapter_dir, sections=[])

    assert "carries no litetune.lora_base section" in refused(result, out)
    assert env.calls == []


def test_a_file_that_fails_its_read_back_is_not_renamed_or_left(tmp_path, monkeypatch):
    adapter_dir = tuned(tmp_path)
    monkeypatch.setattr(lora, "check_adapter_file", lambda adapter, base: ["forced problem"])

    result, out, env = convert(tmp_path, adapter_dir)

    assert refusal(result, out) == "forced problem"
    assert len(env.calls) == 1  # the adapter script ran; its file was removed


@pytest.mark.parametrize(
    ("outcome", "said"), [("failed", "exited 1: boom"), ("unreadable", "TFL3")]
)
def test_a_failed_write_leaves_no_staging_behind(tmp_path, monkeypatch, outcome, said):
    adapter_dir = tuned(tmp_path)
    monkeypatch.setattr("litetune.lora_adapter.write_adapter", _staged_then(outcome))

    result, out, _ = convert(tmp_path, adapter_dir)

    assert said in refusal(result, out)


# ---------------------------------------------------------------------------
# export_lora_base
# ---------------------------------------------------------------------------

MODEL = "google/gemma-3-270m-it"
CONFIG = {
    "hidden_size": MLP1.hidden_size,
    "num_attention_heads": MLP1.num_heads,
    "num_hidden_layers": MLP1.layers,
    "num_key_value_heads": MLP1.num_kv_heads,
    "head_dim": MLP1.head_dim,
    "intermediate_size": MLP1.intermediate_size,
}
WEIGHTS = "sha256:" + "7" * 64
Signatures = dict[str, dict[str, dict[str, Any]]]


class BaseEnv:
    """An export environment that answers the four scripts `export_lora_base` runs.

    `base.py` writes a few bytes where the bundle goes and reports `slot_inputs`
    of the slots asked for on prefill_128 and decode, after `mutate`;
    `repack.py` reports the GPU key declared; `section.py` keeps the payload
    it was handed; `read.py` prints it back, or `read_back` when that is set.
    """

    name = "export"

    def __init__(
        self,
        *,
        mutate: Callable[[Signatures], None] | None = None,
        read_back: str | None = None,
    ) -> None:
        self.mutate = mutate
        self.read_back = read_back
        self.calls: list[str] = []
        self.specs: dict[str, dict[str, Any]] = {}
        self.sections: dict[str, str] = {}

    def provision(self, events=None, force: bool = False):
        raise AssertionError("auto_provision=False must not provision")

    def run(self, argv, timeout=None, env=None):
        script = Path(argv[1]).name
        self.calls.append(script)
        if script == "read.py":
            if self.read_back is not None:
                return subprocess.CompletedProcess(argv, 0, self.read_back, "")
            found = [self.sections[argv[2]]] if argv[2] in self.sections else []
            return subprocess.CompletedProcess(argv, 0, json.dumps(found) + "\n", "")
        spec = json.loads(Path(argv[2]).read_text(encoding="utf-8"))
        self.specs[script] = spec
        if script == "base.py":
            report = self._export(spec)
        elif script == "repack.py":
            report = {"declared": "f32", "written": True}
        elif script == "section.py":
            data = Path(spec["payload"]).read_bytes()
            self.sections[spec["artifact"]] = data.decode("utf-8")
            report = {"written": True, "payload_sha256": hashlib.sha256(data).hexdigest()}
        else:
            raise AssertionError(f"unexpected script {script}")
        Path(argv[3]).write_text(json.dumps(report), encoding="utf-8")
        return subprocess.CompletedProcess(argv, 0, "", "")

    def _export(self, spec: dict[str, Any]) -> dict[str, Any]:
        Path(spec["output"]).write_bytes(b"a bundle from the converter")
        geometry = lora.AttentionGeometry.from_config(CONFIG)
        shapes = lora.slot_shapes(geometry, spec["rank"], spec["mlp"]) if spec["rank"] else {}
        signatures = {"prefill_128": slot_inputs(shapes), "decode": slot_inputs(shapes)}
        if self.mutate is not None:
            self.mutate(signatures)
        return {
            "written": True,
            "checkpoint": spec["checkpoint"],
            "resolved_revision": "abc123",
            "config": CONFIG,
            "start_token_id": 2,
            "stop_token_ids": [1, 106],
            "template_sha256": None,
            "signatures": signatures,
            "weights_digest": WEIGHTS,
            "tflite_bytes": 27,
        }


def export(
    tmp_path: Path, env: BaseEnv, *, model: str = MODEL, rank: int = 4, mlp: bool | None = False
) -> LoraBaseResult:
    request = LoraBaseRequest(
        model=model,
        output_dir=tmp_path / "bases",
        recipe="none",
        rank=rank,
        mlp=mlp,
        env=env,  # type: ignore[arg-type]
        auto_provision=False,
    )
    return export_lora_base(request)


def expected_payload(mlp: bool) -> dict[str, Any]:
    return lora.base_payload(
        base_model=MODEL,
        revision="abc123",
        family="gemma-3-text",
        recipe="none",
        rank=4,
        geometry=lora.AttentionGeometry.from_config(CONFIG),
        weights_digest=WEIGHTS,
        exporter={"converter": "litert_torch.generative.utilities.converter", "quantize": "none"},
        mlp=mlp,
    )


def outcome_of(result: LoraBaseResult, name: str) -> tuple[Outcome, str]:
    check = next(c for c in result.checks.checks if c.name == name)
    return check.outcome, check.detail


@pytest.mark.parametrize("mlp", [False, True], ids=["attention", "mlp"])
def test_a_passing_export_carries_the_section_base_payload_describes(tmp_path, mlp):
    env = BaseEnv()

    result = export(tmp_path, env, mlp=mlp)

    assert result.checks.outcome is Outcome.PASSED, result.checks.as_dict()
    assert result.payload == expected_payload(mlp)
    assert env.calls == ["base.py", "repack.py", "section.py", "read.py"]
    assert env.specs["base.py"]["mlp"] is mlp and env.specs["base.py"]["rank"] == 4
    assert result.payload is not None
    assert result.payload["targets"] == list(lora.ALL_TARGETS if mlp else lora.PROJECTIONS)
    assert result.artifact is not None and result.artifact.is_file()
    stem = "gemma-3-270m-it.lora4" + ("-mlp" if mlp else "")
    assert result.artifact.name == f"{stem}.litertlm"
    record = json.loads((result.artifact.parent / f"{stem}.json").read_text(encoding="utf-8"))
    assert record["lora_base"] == result.payload
    assert record["base_model_revision"] == "abc123"


def _reshape_one_k_slot(signatures: Signatures) -> None:
    name = lora.slot_name("k", "b", 1)
    signatures["prefill_128"][name]["shape"] = [4, 8]


def test_a_slot_of_the_wrong_shape_fails_the_slot_check_and_leaves_no_base(tmp_path):
    env = BaseEnv(mutate=_reshape_one_k_slot)

    result = export(tmp_path, env)

    outcome, detail = outcome_of(result, SLOTS_CHECK)
    assert outcome is Outcome.FAILED
    assert "prefill_128: lora_atten_k_b_prime_weight_1 is [4, 8], expected [4, 4]" in detail
    assert result.artifact is None and result.payload is None
    assert env.calls == ["base.py"]
    assert not list((tmp_path / "bases" / "none").glob("*.litertlm"))


@pytest.mark.parametrize(
    ("read_back", "said"),
    [
        (json.dumps([json.dumps({"format": "another"})]) + "\n", "not the one written"),
        ("", "printed nothing"),
    ],
    ids=["other-payload", "no-answer"],
)
def test_a_section_that_does_not_read_back_fails_the_section_check(tmp_path, read_back, said):
    env = BaseEnv(read_back=read_back)

    result = export(tmp_path, env)

    outcome, detail = outcome_of(result, SECTION_CHECK)
    assert outcome is Outcome.FAILED
    assert said in detail
    assert result.artifact is None
    assert not list((tmp_path / "bases" / "none").glob("*.litertlm"))


def tune_output(tmp_path: Path) -> Path:
    checkpoint = tmp_path / "tuned" / "model"
    checkpoint.mkdir(parents=True)
    record = {"base_model": MODEL, "base_model_revision": "abc123", "delivery": "adapter"}
    (checkpoint / "litetune.json").write_text(json.dumps(record), encoding="utf-8")
    return checkpoint


def test_slots_on_a_tuned_checkpoint_are_refused(tmp_path):
    """A user's mistake, refused before anything runs (`convert` exits 4 on it)."""
    env = BaseEnv()

    with pytest.raises(lora.LoraError) as refused_:
        export(tmp_path, env, model=str(tune_output(tmp_path)))

    detail = str(refused_.value)
    assert "is a checkpoint `tune` wrote" in detail
    assert f"export it from {MODEL}" in detail
    assert f"models--google--gemma-3-270m-it{os.sep}snapshots{os.sep}abc123" in detail
    assert env.calls == []


def test_a_tuned_checkpoint_of_a_local_base_is_refused_without_a_snapshot_path(tmp_path):
    checkpoint = tmp_path / "tuned" / "model"
    checkpoint.mkdir(parents=True)
    record = {"base_model": str(tmp_path / "my-gemma"), "base_model_revision": "abc123"}
    (checkpoint / "litetune.json").write_text(json.dumps(record), encoding="utf-8")

    with pytest.raises(lora.LoraError) as refused_:
        export(tmp_path, BaseEnv(), model=str(checkpoint))

    assert "snapshots" not in str(refused_.value)


def test_a_twin_of_a_run_trained_from_a_snapshot_is_named_by_its_hub_id(tmp_path):
    checkpoint = tmp_path / "tuned" / "model"
    checkpoint.mkdir(parents=True)
    snapshot = f"/cache/hub/models--google--gemma-3-270m-it/snapshots/{'c' * 40}"
    record = {"base_model": snapshot, "base_model_revision": "c" * 40}
    (checkpoint / "litetune.json").write_text(json.dumps(record), encoding="utf-8")

    result = export(tmp_path, BaseEnv(), model=str(checkpoint), rank=0)

    assert result.record["base_model"] == MODEL
    assert result.artifact is not None and result.artifact.name.startswith("gemma-3-270m-it")


def test_a_for_base_that_is_not_a_file_is_refused(tmp_path):
    adapter_dir = tuned(tmp_path)
    out = tmp_path / "adapters"

    with pytest.raises(lora.LoraError, match="is not a file"):
        convert_adapter(adapter_dir, tmp_path / "missing.litertlm", out, auto_provision=False)
    assert not out.exists()


def _hub_snapshot(tmp_path: Path, repo: str = MODEL, commit: str = "c" * 40) -> Path:
    path = tmp_path / "hub" / ("models--" + repo.replace("/", "--")) / "snapshots" / commit
    path.mkdir(parents=True)
    return path


def test_a_cache_snapshot_directory_exports_its_hub_id_at_its_commit(tmp_path):
    """`convert` has no revision flag: a snapshot directory pins one."""
    env = BaseEnv()
    snapshot = _hub_snapshot(tmp_path)

    result = export(tmp_path, env, model=str(snapshot), mlp=False)

    assert result.checks.outcome is Outcome.PASSED, result.checks.as_dict()
    assert env.specs["base.py"]["checkpoint"] == str(snapshot)
    assert env.specs["base.py"]["revision"] == "c" * 40
    assert result.record["base_model"] == MODEL
    # The commit the base was exported from, not the one the fake's report names.
    assert result.record["base_model_revision"] == "c" * 40
    assert result.payload is not None and result.payload["base_model_revision"] == "c" * 40


@pytest.mark.parametrize(
    "parts",
    [
        ("models--google--gemma-3-270m-it", "snapshots", "abc123"),  # not a commit
        ("google--gemma-3-270m-it", "snapshots", "c" * 40),  # not the cache's folder
        ("models--google--gemma-3-270m-it", "refs", "c" * 40),
    ],
)
def test_a_directory_that_is_no_snapshot_and_no_checkpoint_is_refused(tmp_path, parts):
    model = tmp_path.joinpath(*parts)
    model.mkdir(parents=True)

    with pytest.raises(lora.LoraError, match="not a Hugging Face cache snapshot"):
        export(tmp_path, BaseEnv(), model=str(model))


def test_a_base_gets_mlp_slots_when_none_are_asked_for(tmp_path):
    """MLP slots are the default for a family that takes them: tune's default adapter
    trains the seven projections."""
    env = BaseEnv()

    result = export(tmp_path, env, mlp=None)

    assert result.checks.outcome is Outcome.PASSED, result.checks.as_dict()
    assert result.request.mlp is True
    assert result.payload == expected_payload(True)


@pytest.mark.parametrize(
    ("mlp", "declared", "noted"),
    [(None, None, True), (True, "all", False), (False, "attention", False)],
)
def test_the_record_says_whether_the_slot_targets_were_asked(tmp_path, mlp, declared, noted):
    from litetune.events import EventStream

    seen: list = []
    events = EventStream(echo_json=False)
    events.subscribe(seen.append)
    request = LoraBaseRequest(
        model=MODEL,
        output_dir=tmp_path / "bases",
        recipe="none",
        rank=4,
        mlp=mlp,
        env=BaseEnv(),
        auto_provision=False,
    )

    result = export_lora_base(request, events=events)

    assert result.checks.outcome is Outcome.PASSED, result.checks.as_dict()
    assert result.record["lora_slot_targets_declared"] == declared
    notes = [e.data for e in seen if e.kind == "note" and "mlp" in e.data]
    assert len(notes) == (1 if noted else 0)
    if noted:
        assert notes[0]["mlp"] is True
        assert "--float-twin" in notes[0]["message"]


def test_a_merged_twin_gets_no_mlp_slots_by_default(tmp_path):
    env = BaseEnv()
    checkpoint = tune_output(tmp_path)

    from litetune.events import EventStream

    seen: list = []
    events = EventStream(echo_json=False)
    events.subscribe(seen.append)
    request = LoraBaseRequest(
        model=str(checkpoint),
        output_dir=tmp_path / "bases",
        recipe="none",
        rank=0,
        env=env,
        auto_provision=False,
    )

    result = export_lora_base(request, events=events)

    assert result.checks.outcome is Outcome.PASSED, result.checks.as_dict()
    assert result.request.mlp is False
    assert result.payload is None
    # A merged twin has no slots, so it is told nothing about which.
    assert not [e for e in seen if e.kind == "note" and "mlp" in e.data]


def test_a_tuned_checkpoint_exports_as_the_merged_twin_at_rank_zero(tmp_path):
    env = BaseEnv()
    checkpoint = tune_output(tmp_path)

    result = export(tmp_path, env, model=str(checkpoint), rank=0)

    assert result.checks.outcome is Outcome.PASSED, result.checks.as_dict()
    assert env.specs["base.py"]["checkpoint"] == str(checkpoint)
    assert result.payload is None
    assert env.calls == ["base.py", "repack.py"]


def _plant(path: Path, kind: str, victim: Path) -> None:
    if kind == "file":
        path.write_bytes(b"theirs")
    elif kind == "folder":
        path.mkdir()
    else:
        path.symlink_to(victim)


@pytest.mark.parametrize("which", ["adapter", "json"])
@pytest.mark.parametrize("kind", ["file", "folder", "link"])
def test_what_is_at_an_adapter_name_and_not_recorded_is_kept(tmp_path, which, kind):
    """Audit 2: the adapter and its .json were written over whatever was at their names."""
    adapter_dir = tuned(tmp_path)
    first, out, _ = convert(tmp_path, adapter_dir)
    assert first.artifact is not None
    final = first.artifact
    target = final if which == "adapter" else final.with_suffix(".json")
    for path in (final, final.with_suffix(".json"), out / ".litetune-convert-run"):
        path.unlink()
    victim = tmp_path / "victim.bin"
    victim.write_bytes(b"theirs")
    _plant(target, kind, victim)
    (tmp_path / "base.litertlm").unlink()

    again, _, _ = convert(tmp_path, adapter_dir)

    assert again.artifact is None
    assert os.path.lexists(target) and victim.read_bytes() == b"theirs"
    assert not any(p.name.startswith(".litetune-adapter-") for p in out.iterdir())


def test_its_own_earlier_adapter_is_replaced(tmp_path):
    adapter_dir = tuned(tmp_path)
    first, out, _ = convert(tmp_path, adapter_dir)
    (tmp_path / "base.litertlm").unlink()
    again, _, _ = convert(tmp_path, adapter_dir)
    assert again.artifact == first.artifact and again.checks.outcome is Outcome.PASSED


def test_a_linked_output_root_takes_the_adapter(tmp_path):
    adapter_dir = tuned(tmp_path)
    (tmp_path / "disk").mkdir()
    (tmp_path / "adapters").symlink_to(tmp_path / "disk")
    result, _, _ = convert(tmp_path, adapter_dir)
    assert result.artifact is not None
    assert result.artifact.parent == (tmp_path / "disk").resolve()
