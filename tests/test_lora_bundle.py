"""`bundle --lora-file`: the adapter verify measured, rewritten to carry its decision.

The adapter files are real: `lora_adapter.ADAPTER_SCRIPT` run by the host
interpreter, as `test_lora.py` does, both to write the measured file and to
rewrite its metadata (`from_lora`). The verify manifest is a dict holding
only what `bundle_adapter` reads; the base `.litertlm` is a few bytes whose
digest the manifest records.
"""

from __future__ import annotations

import contextlib
import functools
import json
import os
from pathlib import Path
from typing import Any

import pytest
from test_lora import ALIGNMENT, HostEnv, build_adapter, make_base
from test_lora_mlp import build_mlp_adapter

from litetune import lora, lora_export
from litetune.checks import Check, CheckSet, Outcome
from litetune.cli import main
from litetune.decision_verify import decision_of_section
from litetune.decisions import DecisionError, decision_from
from litetune.lora_adapter import AdapterWrite, write_adapter
from litetune.lora_export import (
    BUNDLE_CHECK,
    DECISION_BUNDLE_CHECK,
    GENERATION_BUNDLE_CHECK,
    AdapterResult,
    bundle_adapter,
    tensors_sha256,
)
from litetune.storage import hash_file

# A section payload as `verify` writes one: the decision's own keys, then what
# it measured (`decision_verify.section_payload`).
DECISION: dict[str, Any] = decision_from(
    {"question": "Which emotion?", "options": [{"id": "joy"}, {"id": "fear"}]}, "q"
).as_dict()
DECISION_PAYLOAD: dict[str, Any] = {
    **DECISION,
    "calibration": {"threshold": 0.42, "k": 2},
}


class ProvisionedHostEnv(HostEnv):
    """`HostEnv`, already provisioned: `bundle` has no `--no-provision`, so it always asks."""

    def __init__(self) -> None:
        super().__init__()
        self.provisioned = 0

    def provision(self, events=None, force: bool = False):
        self.provisioned += 1
        return Path("/nonexistent")


def raw_tensors(path: Path, adapter: lora.AdapterFile) -> dict[str, bytes]:
    with path.open("rb") as fh:
        out = {}
        for tensor in adapter.tensors.values():
            fh.seek(tensor.offset)
            out[tensor.name] = fh.read(tensor.size)
    return out


def from_lora_spec(source: Path, metadata: dict[str, Any], output: Path) -> dict[str, Any]:
    adapter = lora.read_adapter(source)
    ordered = sorted(adapter.tensors.values(), key=lambda t: t.offset)
    return {
        "from_lora": str(source),
        "tensors": [
            {"name": t.name, "offset": t.offset, "size": t.size, "shape": list(t.shape)}
            for t in ordered
        ],
        "rank_slots": adapter.rank,
        "metadata": json.dumps(metadata, separators=(",", ":")),
        "output": str(output),
    }


# ---------------------------------------------------------------------------
# ADAPTER_SCRIPT's from_lora mode, and tensors_sha256
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "extra", [{}, {"padding": "x" * (100 * 1024)}], ids=["same-block", "next-block"]
)
def test_from_lora_keeps_every_tensor_s_bytes_under_new_metadata(tmp_path, extra):
    source, _, base, _, _ = build_adapter(tmp_path)
    original = lora.read_adapter(source)
    assert original.metadata is not None
    metadata = {**original.metadata, "task": "rewritten", **extra}
    output = tmp_path / "rewritten.lora"

    written = write_adapter(
        from_lora_spec(source, metadata, output),
        env=HostEnv(),
        auto_provision=False,
    )

    assert written.written, written.reason
    copy = lora.read_adapter(output)
    assert copy.metadata == metadata
    assert copy.metadata != original.metadata
    assert copy.rank == original.rank
    assert copy.shapes() == original.shapes()
    assert raw_tensors(output, copy) == raw_tensors(source, original)
    assert tensors_sha256(output, copy) == tensors_sha256(source, original)
    assert output.stat().st_size % ALIGNMENT == 0
    assert copy.size == output.stat().st_size
    assert lora.check_adapter_file(copy, base) == []
    if extra:
        # Metadata over one block moves the tensors, and they still read back the same.
        assert min(t.offset for t in copy.tensors.values()) == 2 * ALIGNMENT


def test_tensors_sha256_is_the_digest_the_script_reports(tmp_path):
    source, written, _, _, _ = build_adapter(tmp_path)

    assert tensors_sha256(source, lora.read_adapter(source)) == written.report["tensors_sha256"]


def test_tensors_sha256_changes_with_one_tensor_byte(tmp_path):
    source, _, _, _, _ = build_adapter(tmp_path)
    adapter = lora.read_adapter(source)
    before = tensors_sha256(source, adapter)
    tensor = adapter.tensors["lora_atten_q_a_prime_weight_0"]
    data = bytearray(source.read_bytes())
    data[tensor.offset] ^= 0xFF
    source.write_bytes(bytes(data))

    assert tensors_sha256(source, adapter) != before


# ---------------------------------------------------------------------------
# bundle_adapter
# ---------------------------------------------------------------------------


def measured(
    tmp_path: Path, status: str = "passed", *, payload: dict[str, Any] | None = DECISION_PAYLOAD
) -> tuple[Path, Path, dict[str, Any]]:
    """A real adapter, a base file, and the manifest verify would have written for them."""
    where = tmp_path / "measured"
    where.mkdir()
    lora_file, _, base, _, _ = build_adapter(where)
    return lora_file, *manifest_for(tmp_path, lora_file, base, status, payload)


def manifest_for(
    tmp_path: Path,
    lora_file: Path,
    base: dict[str, Any],
    status: str | None = "passed",
    payload: dict[str, Any] | None = DECISION_PAYLOAD,
) -> tuple[Path, dict[str, Any]]:
    """A base file, and the manifest verify would have written for it and `lora_file`."""
    base_artifact = tmp_path / "base.litertlm"
    base_artifact.write_bytes(b"the base, as exported")
    manifest: dict[str, Any] = {
        "status": status,
        "model": {"path": str(base_artifact), "sha256": hash_file(base_artifact)},
        "lora": {"file": str(lora_file), "sha256": hash_file(lora_file), "base": base},
        "decision": {"section": {"payload": payload}} if payload is not None else {},
    }
    if payload:
        with contextlib.suppress(DecisionError):
            manifest["decision"]["decision_sha256"] = decision_of_section(payload).digest()
    return base_artifact, manifest


def bundle(base_artifact, lora_file, manifest, output_dir, env=None):
    return bundle_adapter(
        base_artifact,
        lora_file,
        manifest,
        output_dir,
        env=env or HostEnv(),
        auto_provision=False,
    )


@pytest.mark.parametrize("status", ["passed", "inconclusive"])
def test_a_passed_or_inconclusive_verify_writes_the_decision(tmp_path, status):
    lora_file, base_artifact, manifest = measured(tmp_path, status)
    base = manifest["lora"]["base"]
    out = tmp_path / "out"

    result, returned = bundle(base_artifact, lora_file, manifest, out)

    assert returned == status
    assert result.checks.outcome is (
        Outcome.PASSED if status == "passed" else Outcome.UNCHECKED
    ), result.checks.as_dict()
    assert result.artifact is not None
    final = result.artifact
    # Content-addressed: the task, then the copy's own digest.
    file_hex = hash_file(final).split(":", 1)[1]
    assert final.name == f"intent.{file_hex[:8]}.lora.tflite"
    assert final.parent == out
    copy = lora.read_adapter(final)
    assert copy.metadata is not None
    assert copy.metadata["decision"] == DECISION_PAYLOAD
    assert copy.metadata["task"] == "intent"
    assert copy.metadata["verified_against"] == {
        "weights_digest": base["weights_digest"],
        "base_sha256": manifest["model"]["sha256"],
        "recipe": base["recipe"],
        "status": status,
    }
    assert lora.check_adapter_file(copy, base) == []
    original = lora.read_adapter(lora_file)
    assert raw_tensors(final, copy) == raw_tensors(lora_file, original)
    # The measured file is untouched.
    assert hash_file(lora_file) == manifest["lora"]["sha256"]

    sidecar = json.loads(final.with_suffix(".json").read_text(encoding="utf-8"))
    assert sidecar == result.record
    assert sidecar["artifact"] == str(final)
    assert sidecar["sha256"] == file_hex
    assert sidecar["tensors_sha256"] == tensors_sha256(lora_file, original)
    assert sidecar["verify_status"] == status
    assert sidecar["decision_written"] is True
    assert sidecar["metadata"] == copy.metadata
    # Nothing else is left beside it: no staging file, no work directory; the bundle record
    # lists both as this stage's.
    assert sorted(p.name for p in out.iterdir()) == sorted(
        [final.name, f"{final.stem}.json", ".litetune-bundle-run"]
    )


def test_a_failed_gate_writes_the_copy_without_the_decision(tmp_path):
    lora_file, base_artifact, manifest = measured(tmp_path, "failed_gate")

    result, returned = bundle(base_artifact, lora_file, manifest, tmp_path / "out")

    assert returned == "failed_gate"
    # Written, and the check reads as verify did: a failed gate.
    assert result.checks.outcome is Outcome.FAILED, result.checks.as_dict()
    assert result.artifact is not None
    copy = lora.read_adapter(result.artifact)
    assert copy.metadata is not None
    assert copy.metadata["decision"] is None
    assert copy.metadata["verified_against"]["status"] == "failed_gate"
    assert lora.check_adapter_file(copy, manifest["lora"]["base"]) == []
    assert result.record["decision_written"] is False
    assert "without a decision; verify's status is failed_gate" in (result.checks.checks[0].detail)


@pytest.mark.parametrize("payload", [None, {}])
@pytest.mark.parametrize("status", ["passed", "inconclusive"])
def test_a_verified_manifest_without_a_decision_section_is_refused(tmp_path, status, payload):
    """A copy marked verified must carry what verify measured, not ship without it."""
    lora_file, base_artifact, manifest = measured(tmp_path, status, payload=payload)
    env = HostEnv()
    out = tmp_path / "out"

    result, _ = bundle(base_artifact, lora_file, manifest, out, env)

    assert "carries no decision section" in refused(result, out)
    assert env.calls == []


def test_a_decision_section_holding_control_text_is_refused(tmp_path):
    held = {**DECISION_PAYLOAD, "question": "Which emotion? <img>"}
    lora_file, base_artifact, manifest = measured(tmp_path, payload=held)
    manifest["decision"]["decision_sha256"] = "sha256:" + "0" * 64
    env = HostEnv()
    out = tmp_path / "out"

    result, _ = bundle(base_artifact, lora_file, manifest, out, env)

    assert "is not a decision" in refused(result, out)
    assert "contains '<img>'" in refused(result, out)
    assert env.calls == []


def test_a_decision_section_that_is_not_the_recorded_decision_is_refused(tmp_path):
    lora_file, base_artifact, manifest = measured(tmp_path)
    manifest["decision"]["decision_sha256"] = "sha256:" + "0" * 64
    out = tmp_path / "out"

    result, _ = bundle(base_artifact, lora_file, manifest, out)

    assert "records the decision as sha256:" in refused(result, out)


@pytest.mark.parametrize("section", [["invalid"], "invalid", {"payload": ["invalid"]}])
def test_a_decision_section_of_another_shape_is_refused(tmp_path, section):
    lora_file, base_artifact, manifest = measured(tmp_path)
    manifest["decision"]["section"] = section
    out = tmp_path / "out"

    result, _ = bundle(base_artifact, lora_file, manifest, out)

    assert "carries no decision section" in refused(result, out)


@pytest.mark.parametrize("status", [None, "", "done"])
def test_a_manifest_without_a_status_verify_writes_is_refused(tmp_path, status):
    lora_file, base_artifact, manifest = measured(tmp_path)
    if status is None:
        del manifest["status"]
    else:
        manifest["status"] = status
    env = HostEnv()
    out = tmp_path / "out"

    result, _ = bundle(base_artifact, lora_file, manifest, out, env)

    assert f"the verify manifest's status is {status!r}" in refused(result, out)
    assert env.calls == []


def test_a_seven_projection_adapter_keeps_its_targets_rank_and_alpha(tmp_path):
    """Regression: the copy's metadata was rebuilt with q, k, v, o as the targets."""
    where = tmp_path / "measured"
    where.mkdir()
    lora_file, base, _, _ = build_mlp_adapter(where, seven=True, r=2)
    base_artifact, manifest = manifest_for(tmp_path, lora_file, base)

    result, _ = bundle(base_artifact, lora_file, manifest, tmp_path / "out")

    assert result.checks.outcome is Outcome.PASSED, result.checks.as_dict()
    assert result.artifact is not None
    copy = lora.read_adapter(result.artifact).metadata
    original = lora.read_adapter(lora_file).metadata
    assert copy is not None and original is not None
    assert copy["targets"] == list(lora.ALL_TARGETS)
    for key in ("targets", "rank_trained", "alpha", "source_sha256"):
        assert copy[key] == original[key], key


def test_a_measured_file_without_its_training_record_is_refused(tmp_path, monkeypatch):
    lora_file, base_artifact, manifest = measured(tmp_path)
    real_read = lora.read_adapter

    def without_targets(path, header_bytes=None):
        read = real_read(path, header_bytes)
        assert read.metadata is not None
        meta = {k: v for k, v in read.metadata.items() if k != "targets"}
        return lora.AdapterFile(read.tensors, read.rank, meta, read.size)

    monkeypatch.setattr(lora, "read_adapter", without_targets)
    out = tmp_path / "out"

    result, _ = bundle(base_artifact, lora_file, manifest, out)

    assert "records no targets" in refused(result, out)


def test_metadata_over_the_cap_is_refused_before_anything_is_written(tmp_path):
    big = {**DECISION_PAYLOAD, "padding": "x" * lora.ADAPTER_METADATA_MAX}
    lora_file, base_artifact, manifest = measured(tmp_path, payload=big)
    env = HostEnv()
    out = tmp_path / "out"

    result, _ = bundle(base_artifact, lora_file, manifest, out, env)

    assert f"over {lora.ADAPTER_METADATA_MAX}" in refused(result, out)
    assert env.calls == []


def _staged_then(outcome: str):
    """A `write_adapter` that leaves a staged file and a partial write, then ends as told."""

    def write(spec, env=None, auto_provision=True, events=None, timeout=0):
        output = Path(spec["output"])
        output.write_bytes(b"not a flatbuffer")
        Path(f"{output}.partial").write_bytes(b"half")
        if outcome == "failed":
            return AdapterWrite(output, False, "the adapter script exited 1: boom", {})
        return AdapterWrite(output, True, None, {"sha256": "0" * 64})

    return write


@pytest.mark.parametrize(
    ("outcome", "said"), [("failed", "exited 1: boom"), ("unreadable", "TFL3")]
)
def test_a_failed_copy_leaves_no_staging_behind(tmp_path, monkeypatch, outcome, said):
    lora_file, base_artifact, manifest = measured(tmp_path)
    monkeypatch.setattr("litetune.lora_adapter.write_adapter", _staged_then(outcome))
    out = tmp_path / "out"

    result, _ = bundle(base_artifact, lora_file, manifest, out)

    assert said in refused(result, out)


def test_bundling_provisions_the_env_when_asked(tmp_path):
    lora_file, base_artifact, manifest = measured(tmp_path)
    env = ProvisionedHostEnv()

    result, _ = bundle_adapter(base_artifact, lora_file, manifest, tmp_path / "out", env=env)

    assert result.checks.outcome is Outcome.PASSED
    assert env.provisioned == 1


def refused(result: AdapterResult, tmp_out: Path) -> str:
    assert result.checks.outcome is Outcome.FAILED
    assert result.artifact is None
    assert not tmp_out.exists() or list(tmp_out.iterdir()) == []
    (check,) = result.checks.checks
    assert check.name in (BUNDLE_CHECK, DECISION_BUNDLE_CHECK, GENERATION_BUNDLE_CHECK)
    return check.detail


def test_a_manifest_that_measured_no_lora_file_is_refused(tmp_path):
    lora_file, base_artifact, manifest = measured(tmp_path)
    del manifest["lora"]
    env = HostEnv()

    result, status = bundle(base_artifact, lora_file, manifest, tmp_path / "out", env)

    assert "measured no LoRA file" in refused(result, tmp_path / "out")
    assert status == "passed"
    assert env.calls == []


@pytest.mark.parametrize("kind", ["decision", "generation"])
def test_another_lora_file_than_the_one_measured_is_refused(tmp_path, kind):
    lora_file, base_artifact, manifest = measured(tmp_path)
    if kind == "generation":
        manifest = generative(manifest)
    manifest["lora"]["sha256"] = "sha256:" + "0" * 64
    env = HostEnv()

    result, _ = bundle(base_artifact, lora_file, manifest, tmp_path / "out", env)

    assert "is not the LoRA file verify measured" in refused(result, tmp_path / "out")
    assert env.calls == []


@pytest.mark.parametrize("kind", ["decision", "generation"])
@pytest.mark.parametrize("prefixed", [True, False])
def test_another_base_than_the_one_measured_is_refused(tmp_path, prefixed, kind):
    lora_file, base_artifact, manifest = measured(tmp_path)
    if kind == "generation":
        manifest = generative(manifest)
    manifest["model"]["sha256"] = ("sha256:" if prefixed else "") + "0" * 64
    env = HostEnv()

    result, _ = bundle(base_artifact, lora_file, manifest, tmp_path / "out", env)

    assert "is not the base verify measured" in refused(result, tmp_path / "out")
    assert env.calls == []


def test_a_bare_base_digest_in_the_manifest_is_the_same_base(tmp_path):
    lora_file, base_artifact, manifest = measured(tmp_path)
    manifest["model"]["sha256"] = manifest["model"]["sha256"].split(":", 1)[1]

    result, _ = bundle(base_artifact, lora_file, manifest, tmp_path / "out")

    assert result.checks.outcome is Outcome.PASSED, result.checks.as_dict()


@pytest.mark.parametrize("kind", ["decision", "generation"])
def test_both_mismatches_are_named_at_once(tmp_path, kind):
    lora_file, base_artifact, manifest = measured(tmp_path)
    if kind == "generation":
        manifest = generative(manifest)
    manifest["lora"]["sha256"] = "sha256:" + "0" * 64
    manifest["model"]["sha256"] = "sha256:" + "0" * 64

    result, _ = bundle(base_artifact, lora_file, manifest, tmp_path / "out")

    detail = refused(result, tmp_path / "out")
    assert "not the LoRA file" in detail and "not the base" in detail


def test_a_measured_file_of_another_lineage_than_the_base_is_refused(tmp_path):
    """Regression: the copy's metadata is rebuilt from the manifest's base section.

    Checking only the copy could never fail on lineage or slots digest, so an
    adapter keyed to another base was re-keyed to this one without a word.
    """
    lora_file, base_artifact, manifest = measured(tmp_path)
    manifest["lora"]["base"] = make_base(revision="other")
    env = HostEnv()
    out = tmp_path / "out"

    result, _ = bundle(base_artifact, lora_file, manifest, out, env)

    assert "lineage_id" in refused(result, out)
    assert env.calls == []


def test_a_copy_whose_tensors_differ_is_refused_and_not_left(tmp_path, monkeypatch):
    lora_file, base_artifact, manifest = measured(tmp_path)
    digests = iter(["sha256:before", "sha256:after"])
    monkeypatch.setattr(lora_export, "tensors_sha256", lambda path, adapter: next(digests))
    out = tmp_path / "out"

    result, _ = bundle(base_artifact, lora_file, manifest, out)

    assert "tensors are not the measured file's" in refused(result, out)


# ---------------------------------------------------------------------------
# The CLI
# ---------------------------------------------------------------------------


def bundle_argv(
    tmp_path: Path,
    *extra: str,
    manifest: Path | None = None,
    base_model: str = "google/gemma-3-270m",
    revision: str = "abc123",
) -> list[str]:
    argv = [
        "bundle",
        "--lora-file",
        str(tmp_path / "task.lora"),
        "--model",
        str(tmp_path / "base.litertlm"),
        "--output-dir",
        str(tmp_path / "out"),
        "--base-model",
        base_model,
        "--base-model-revision",
        revision,
        "--json",
        *extra,
    ]
    if manifest is not None:
        argv += ["--verify-manifest", str(manifest)]
    return argv


def write_manifest(tmp_path: Path, manifest: dict[str, Any]) -> Path:
    path = tmp_path / "verify.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("status", "code"),
    [("passed", 0), ("inconclusive", 2), ("failed_gate", 1), ("unmeasured", 3)],
)
def test_the_exit_code_is_verify_s_status_once_the_copy_is_written(
    tmp_path, monkeypatch, capsys, status, code
):
    lora_file, base_artifact, manifest = measured(tmp_path, status)
    env = ProvisionedHostEnv()
    monkeypatch.setattr(
        "litetune.cli.bundle_adapter", functools.partial(lora_export.bundle_adapter, env=env)
    )
    argv = bundle_argv(tmp_path, manifest=write_manifest(tmp_path, manifest))
    argv[argv.index("--lora-file") + 1] = str(lora_file)
    argv[argv.index("--model") + 1] = str(base_artifact)

    assert main(argv) == code, capsys.readouterr().err

    report = json.loads(capsys.readouterr().out)
    assert report["adapter"]["verify_status"] == status
    assert report["adapter"]["decision_written"] is (status in ("passed", "inconclusive"))
    assert Path(report["adapter"]["artifact"]).is_file()
    assert env.provisioned == 1


def test_a_refused_bundle_exits_on_the_check_not_verify_s_status(tmp_path, monkeypatch, capsys):
    seen: dict[str, Any] = {}

    def fake_bundle(base_artifact, lora_file, manifest, output_dir, **kwargs):
        seen.update(kwargs, manifest=manifest)
        checks = CheckSet(name="lora-bundle")
        checks.add(Check.failed(BUNDLE_CHECK, "not the base verify measured"))
        return AdapterResult(checks=checks), "passed"

    monkeypatch.setattr("litetune.cli.bundle_adapter", fake_bundle)
    manifest = write_manifest(tmp_path, {"status": "passed", "lora": {"base": make_base()}})

    code = main(bundle_argv(tmp_path, manifest=manifest))

    assert code == 1
    assert seen["manifest"]["status"] == "passed"
    assert seen["auto_provision"] is True
    assert json.loads(capsys.readouterr().out)["checks"]["outcome"] == "failed"


@pytest.mark.parametrize(
    ("extra", "said"),
    [
        (["--declarations", "d.json"], "--declarations do(es) not apply with --lora-file"),
        (["--adapter", "adapter"], "--adapter do(es) not apply with --lora-file"),
        (
            ["--declarations", "d.json", "--adapter", "adapter"],
            "--declarations, --adapter do(es) not apply",
        ),
    ],
)
def test_flags_of_a_merged_bundle_are_refused_with_lora_file(
    tmp_path, monkeypatch, capsys, extra, said
):
    monkeypatch.setattr("litetune.cli.bundle_adapter", _must_not_run)
    manifest = write_manifest(tmp_path, {"status": "passed"})

    code = main(bundle_argv(tmp_path, *extra, manifest=manifest))

    assert code == 4
    assert said in capsys.readouterr().err


@pytest.mark.parametrize(
    ("extra", "flag"),
    [
        (["--train-metrics", "metrics.json"], "--train-metrics"),
        (["--prompt-mode", "prerendered"], "--prompt-mode"),
        (["--status", "passed"], "--status"),
        (["--stop-token", "<end_of_turn>"], "--stop-token"),
        (["--note", "a note"], "--note"),
        (["--context-length", "2048"], "--context-length"),
        (["--wire-convention", "declaration_order"], "--wire-convention"),
    ],
)
def test_flags_the_lora_bundle_does_not_read_are_refused_by_name(
    tmp_path, monkeypatch, capsys, extra, flag
):
    monkeypatch.setattr("litetune.cli.bundle_adapter", _must_not_run)
    manifest = write_manifest(tmp_path, {"status": "passed", "lora": {"base": make_base()}})

    code = main(bundle_argv(tmp_path, *extra, manifest=manifest))

    assert code == 4
    assert f"{flag} do(es) not apply with --lora-file" in capsys.readouterr().err


def test_a_manifest_without_a_status_exits_on_the_refusal_not_a_traceback(
    tmp_path, monkeypatch, capsys
):
    lora_file, base_artifact, manifest = measured(tmp_path)
    del manifest["status"]
    monkeypatch.setattr(
        "litetune.cli.bundle_adapter",
        functools.partial(lora_export.bundle_adapter, env=ProvisionedHostEnv()),
    )
    argv = bundle_argv(tmp_path, manifest=write_manifest(tmp_path, manifest))
    argv[argv.index("--lora-file") + 1] = str(lora_file)
    argv[argv.index("--model") + 1] = str(base_artifact)

    assert main(argv) == 1

    report = json.loads(capsys.readouterr().out)
    assert "the verify manifest's status is None" in report["checks"]["checks"][0]["detail"]
    assert not (tmp_path / "out").exists() or list((tmp_path / "out").iterdir()) == []


def test_lora_file_without_a_verify_manifest_is_refused(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("litetune.cli.bundle_adapter", _must_not_run)

    code = main(bundle_argv(tmp_path))

    assert code == 4
    assert "--lora-file needs --verify-manifest" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("base_model", "revision"),
    [("google/gemma-3-1b-it", "abc123"), ("google/gemma-3-270m", "other")],
)
def test_a_base_model_other_than_the_one_measured_is_refused(
    tmp_path, monkeypatch, capsys, base_model, revision
):
    monkeypatch.setattr("litetune.cli.bundle_adapter", _must_not_run)
    manifest = write_manifest(tmp_path, {"status": "passed", "lora": {"base": make_base()}})

    code = main(bundle_argv(tmp_path, manifest=manifest, base_model=base_model, revision=revision))

    assert code == 4
    err = capsys.readouterr().err
    assert f"--base-model {base_model} --base-model-revision {revision}" in err
    assert "exported from google/gemma-3-270m at abc123" in err


def _must_not_run(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("bundle_adapter must not run for a refused request")


@pytest.mark.parametrize(
    "task, stem",
    [
        ("intent", "intent"),
        ("../../etc/passwd", "etc_passwd"),
        ("/abs/path", "abs_path"),
        ("..", "adapter"),
        (None, "adapter"),
        ("a b\\c", "a_b_c"),
    ],
)
def test_a_task_name_from_a_file_never_becomes_a_path(task, stem):
    """The task comes from the adapter's own metadata, which is data, not a path."""
    from litetune.lora_export import file_stem

    assert file_stem(task) == stem


# ---------------------------------------------------------------------------
# a generative manifest: text, tool calls, pictures, audio
# ---------------------------------------------------------------------------


def generative(manifest: dict[str, Any], declarations: str | None = None) -> dict[str, Any]:
    """`manifest` as a generative verify writes it: no `decision`, the scorer and the mode."""
    out = {k: v for k, v in manifest.items() if k != "decision"}
    out["scorer"] = {"name": "exact-text", "means": "..."}
    # The keys verify writes: `harness.prompt_mode` and `harness.prompt_mode_decision`
    # (verify.py, `run_verify`), `scorer` (`_Run`).
    out["lora"] = {**out["lora"], "twin": {"max_abs_token": 3.7e-4, "rows": 4}}
    out["gates"] = [{"name": "conversion_cost", "outcome": "could_not_check", "detail": "x"}]
    out["harness"] = {
        "prompt_mode": "runtime_rendered",
        "prompt_mode_decision": {"prompt_mode": "runtime_rendered", "source": "checkpoint"},
        **({"declarations_sha256": declarations} if declarations else {}),
    }
    return out


@pytest.mark.parametrize("entry", [["invalid"], "invalid", 0])
@pytest.mark.parametrize("as_generation", [False, True])
def test_a_decision_entry_that_is_not_an_object_is_refused(tmp_path, entry, as_generation):
    lora_file, base_artifact, manifest = measured(tmp_path)
    if as_generation:
        manifest = generative(manifest)
    manifest["decision"] = entry
    out = tmp_path / "out"

    result, _ = bundle(base_artifact, lora_file, manifest, out)

    assert "the verify manifest's decision is a" in refused(result, out)


@pytest.mark.parametrize("status", ["passed", "inconclusive", "failed_gate"])
def test_a_generative_manifest_writes_how_verify_generated(tmp_path, status):
    lora_file, base_artifact, manifest = measured(tmp_path, status)
    manifest = generative(manifest, declarations="sha256:abc")

    result, returned = bundle(base_artifact, lora_file, manifest, tmp_path / "out")

    assert returned == status
    assert result.checks.checks[0].name == GENERATION_BUNDLE_CHECK
    assert result.artifact is not None
    copy = lora.read_adapter(result.artifact)
    assert copy.metadata is not None
    assert copy.metadata["decision"] is None
    assert copy.metadata["generation"] == {
        "prompt_mode": "runtime_rendered",
        "declarations_sha256": "sha256:abc",
        "scorer": "exact-text",
        "twin": {"max_abs_token": 3.7e-4, "rows": 4},
        "gates": [{"name": "conversion_cost", "outcome": "could_not_check"}],
    }
    assert copy.metadata["verified_against"]["status"] == status
    assert lora.check_adapter_file(copy, manifest["lora"]["base"]) == []
    assert result.record["decision_written"] is False
    assert result.record["generation_written"] is True
    assert f"with how verify generated and what it found; verify's status is {status}" in (
        result.checks.checks[0].detail
    )


def test_a_decision_copy_carries_no_generation_field(tmp_path):
    lora_file, base_artifact, manifest = measured(tmp_path)

    result, _ = bundle(base_artifact, lora_file, manifest, tmp_path / "out")

    assert result.artifact is not None
    copy = lora.read_adapter(result.artifact)
    assert copy.metadata is not None and "generation" not in copy.metadata
    assert result.record["generation_written"] is False


@pytest.mark.parametrize("status", ["passed", "inconclusive"])
def test_a_verified_manifest_with_neither_a_decision_nor_answers_is_refused(tmp_path, status):
    """A decision run that stopped before reading its decision writes no `decision`, and no
    generative run wrote `harness.prompt_mode`: shipped as verified, it would carry nothing."""
    lora_file, base_artifact, manifest = measured(tmp_path, status)
    manifest = {k: v for k, v in manifest.items() if k != "decision"}
    env = HostEnv()
    out = tmp_path / "out"

    result, _ = bundle(base_artifact, lora_file, manifest, out, env)

    assert "no decision section and no generated answers" in refused(result, out)
    assert env.calls == []


def test_a_failed_run_that_measured_nothing_writes_the_copy_bare(tmp_path):
    lora_file, base_artifact, manifest = measured(tmp_path, "failed_harness")
    manifest = {k: v for k, v in manifest.items() if k != "decision"}

    result, _ = bundle(base_artifact, lora_file, manifest, tmp_path / "out")

    assert result.metadata is not None
    assert result.metadata["decision"] is None and "generation" not in result.metadata
    assert result.record["generation_written"] is False


def test_a_manifest_whose_file_was_never_measured_says_so(tmp_path):
    lora_file, base_artifact, manifest = measured(tmp_path, "failed_harness")
    manifest["lora"] = {}
    out = tmp_path / "out"

    result, _ = bundle(base_artifact, lora_file, manifest, out)

    assert "verify did not get as far as measuring the LoRA file" in refused(result, out)


@pytest.mark.parametrize(("status", "verified"), [("passed", False), ("failed_gate", False)])
def test_a_generative_copy_is_announced_unverified_as_a_merged_bundle_is(
    tmp_path, status, verified
):
    from litetune.events import EventStream

    lora_file, base_artifact, manifest = measured(tmp_path, status)
    manifest = generative(manifest)
    events = EventStream(echo_json=False)
    announced: list[dict[str, Any]] = []
    events.artifact = lambda path, **kw: announced.append(kw)

    bundle_adapter(
        base_artifact,
        lora_file,
        manifest,
        tmp_path / "out",
        env=HostEnv(),
        auto_provision=False,
        events=events,
    )

    assert [a["verified"] for a in announced] == [verified]


@pytest.mark.parametrize("which", ["adapter", "json"])
@pytest.mark.parametrize("kind", ["file", "folder", "link"])
def test_what_is_at_a_bundled_adapter_name_and_not_recorded_is_kept(tmp_path, which, kind):
    """Audit 2: bundle --lora-file wrote over whatever was at the copy's names."""
    lora_file, base_artifact, manifest = measured(tmp_path, "passed")
    out = tmp_path / "out"
    first, _ = bundle(base_artifact, lora_file, manifest, out)
    assert first.artifact is not None
    final = first.artifact
    target = final if which == "adapter" else final.with_suffix(".json")
    for path in (final, final.with_suffix(".json"), out / ".litetune-bundle-run"):
        path.unlink()
    victim = tmp_path / "victim.bin"
    victim.write_bytes(b"theirs")
    if kind == "file":
        target.write_bytes(b"theirs")
    elif kind == "folder":
        target.mkdir()
    else:
        target.symlink_to(victim)

    again, _ = bundle(base_artifact, lora_file, manifest, out)

    assert again.artifact is None
    assert os.path.lexists(target) and victim.read_bytes() == b"theirs"
    assert not any(p.name.startswith(".litetune-adapter-") for p in out.iterdir())


# ---------------------------------------------------------------------------
# audit 2: what the check says, and a manifest that is not an object
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("content", ["[]", "3", '"passed"', "null"])
def test_a_manifest_that_is_not_an_object_is_refused_not_a_crash(
    tmp_path, monkeypatch, capsys, content
):
    monkeypatch.setattr("litetune.cli.bundle_adapter", _must_not_run)
    manifest = tmp_path / "verify.json"
    manifest.write_text(content, encoding="utf-8")

    code = main(bundle_argv(tmp_path, manifest=manifest))

    assert code == 4
    err = capsys.readouterr().err
    assert "litetune bundle did not run" in err
    assert "not a manifest object" in err
    assert "could not complete the run" not in err


@pytest.mark.parametrize(
    ("status", "outcome"),
    [
        ("passed", Outcome.PASSED),
        ("failed_gate", Outcome.FAILED),
        ("failed_smoke", Outcome.FAILED),
        ("inconclusive", Outcome.UNCHECKED),
        ("unmeasured", Outcome.UNCHECKED),
        ("failed_harness", Outcome.UNCHECKED),
    ],
)
def test_the_bundle_check_follows_the_manifest_s_status(tmp_path, status, outcome):
    lora_file, base_artifact, manifest = measured(tmp_path, status)

    result, _ = bundle(base_artifact, lora_file, manifest, tmp_path / "out")

    assert result.artifact is not None
    (check,) = result.checks.checks
    assert check.outcome is outcome, check
    assert f"verify's status is {status}" in check.detail


def test_a_generative_copy_is_not_named_a_verified_decision(tmp_path):
    lora_file, base_artifact, manifest = measured(tmp_path, "failed_harness")
    manifest = generative(manifest)

    result, _ = bundle(base_artifact, lora_file, manifest, tmp_path / "out")

    (check,) = result.checks.checks
    assert "decision" not in check.name
    assert check.outcome is Outcome.UNCHECKED
    assert not check.detail.startswith("passed")


@pytest.mark.parametrize(
    ("status", "code"),
    [("failed_harness", 4), ("failed_gate", 1), ("inconclusive", 2)],
)
def test_a_copy_of_a_non_passing_manifest_never_prints_passed(
    tmp_path, monkeypatch, capsys, status, code
):
    lora_file, base_artifact, manifest = measured(tmp_path, status)
    monkeypatch.setattr(
        "litetune.cli.bundle_adapter",
        functools.partial(lora_export.bundle_adapter, env=ProvisionedHostEnv()),
    )
    argv = bundle_argv(tmp_path, manifest=write_manifest(tmp_path, manifest))
    argv.remove("--json")
    argv[argv.index("--lora-file") + 1] = str(lora_file)
    argv[argv.index("--model") + 1] = str(base_artifact)

    assert main(argv) == code
    out = capsys.readouterr().out
    assert "passed:" not in out
