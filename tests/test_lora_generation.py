# ruff: noqa: F811 -- `split`, imported from test_decision_verify, is a fixture parameter here
"""A LoRA file on a generative checkpoint: verify's probe, the generation scripts, the bundle copy.

The probe (`decision_verify.verify_lora_generation`) scores a few held-out rows'
own completions with the scoring scripts the decision path uses, answered here
by `test_decision_verify`'s fake environments; the generation scripts run their
own source against a stand-in `litert_lm` that logs what each call was handed.
"""

from __future__ import annotations

import json
import sys
import types
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from test_decision_verify import FakeScoringEnv, job_for, split  # noqa: F401
from test_lora_paths import SectionEnv, adapter, adapter_record, bound  # noqa: F401

from litetune import evaluate, toolpath
from litetune import verify as verify_module
from litetune.checks import Outcome
from litetune.decision_verify import (
    GENERATION_PROBE_CHARS,
    GENERATION_PROBE_ROWS,
    LORA_CHECK,
    LORA_FUNCTION_CHECK,
    generation_probe_targets,
    verify_lora_generation,
)
from litetune.events import EventStream
from litetune.verify import VerifyRequest

PROMPTS = ["text 1 about joy", "text 2 about fear", "weather 3", "text 4", "text 5", "text 6"]
TARGETS = ["joy", "fear", "neutral", "joy", "sadness", "joy"]


def probe(job, record, prompts=PROMPTS, targets=TARGETS):
    return verify_lora_generation(job, record, prompts, targets, EventStream(echo_json=False))


def generation_job(s, tmp_path, lora_file, base, **kwargs):
    model = tmp_path / "model.litertlm"
    params: dict[str, Any] = {
        "lora_file": lora_file,
        "calibration": None,
        "export_env": SectionEnv({model: [base], tmp_path / "twin.litertlm": [twin_of(base)]}),
        "runtime_env": FakeScoringEnv("runtime", report_extra=bound()),
    }
    params.update(kwargs)
    return job_for(s, tmp_path, **params)


def twin_of(base: dict[str, Any]) -> dict[str, Any]:
    return {**base, "recipe": "none"}


# ---------------------------------------------------------------------------
# which rows the probe scores
# ---------------------------------------------------------------------------


def test_the_probe_takes_the_first_rows_with_a_target_and_each_target_once():
    rows, options = generation_probe_targets(
        ["a", "b", "c", "d", "e", "f"], [None, "x", " ", "x", "y", "z"]
    )

    assert rows == ["b", "d", "e", "f"][:GENERATION_PROBE_ROWS]
    assert options == ["x", "y", "z"]


def test_a_long_target_is_cut():
    _, options = generation_probe_targets(["a"], ["w" * (GENERATION_PROBE_CHARS + 50)])

    assert options == ["w" * GENERATION_PROBE_CHARS]


# ---------------------------------------------------------------------------
# the probe
# ---------------------------------------------------------------------------


def test_a_bound_file_passes_and_only_the_runtime_sees_it(split, tmp_path, adapter):
    lora_file, base = adapter
    s = split()
    job = generation_job(s, tmp_path, lora_file, base)

    checks, fields, rank, limitations = probe(job, {**s["record"], **adapter_record(lora_file)})

    assert [c.outcome for c in checks] == [Outcome.PASSED], [c.detail for c in checks]
    assert checks[0].name == LORA_CHECK
    assert rank == 4 and job.lora_rank == 4
    assert fields["rank_slots"] == 4 and fields["probe"]["effect_nats"] == 0.25
    assert any("no --float-twin" in said for said in limitations)
    (spec,) = job.runtime_env.specs
    assert spec["lora_file"] == str(lora_file.absolute()) and spec["lora_rank"] == 4
    assert spec["options"] == ["joy", "fear", "neutral"]
    assert [r["prompt"] for r in spec["rows"]] == PROMPTS[:GENERATION_PROBE_ROWS]
    assert spec["targets"] == "full" and spec["backend"] == "cpu"
    (ref,) = job.train_env.specs
    assert "lora_file" not in ref and ref["options"] == spec["options"]


def test_a_float_twin_that_scores_as_the_reference_passes(split, tmp_path, adapter):
    lora_file, base = adapter
    s = split()
    twin = tmp_path / "twin.litertlm"
    twin.write_bytes(b"twin")
    job = generation_job(s, tmp_path, lora_file, base, float_twin=twin)

    checks, fields, _, limitations = probe(job, {**s["record"], **adapter_record(lora_file)})

    assert [(c.name, c.outcome) for c in checks] == [
        (LORA_CHECK, Outcome.PASSED),
        (LORA_FUNCTION_CHECK, Outcome.PASSED),
    ]
    assert fields["twin"]["max_abs_token"] == 0.0
    assert [spec["model"] for spec in job.runtime_env.specs] == [str(job.model), str(twin)]
    assert all(spec["lora_file"] == str(lora_file.absolute()) for spec in job.runtime_env.specs)
    assert not any("no --float-twin" in said for said in limitations)


def test_a_float_twin_that_scores_apart_from_the_reference_fails(split, tmp_path, adapter):
    lora_file, base = adapter
    s = split()
    twin = tmp_path / "twin.litertlm"
    twin.write_bytes(b"twin")
    # The second engine run is the twin's; its row 1 scores apart.
    runtime = FakeScoringEnv("runtime", report_extra=bound(), glitch={(2, 1)})
    job = generation_job(s, tmp_path, lora_file, base, float_twin=twin, runtime_env=runtime)

    checks, _, _, _ = probe(job, {**s["record"], **adapter_record(lora_file)})

    assert checks[-1].name == LORA_FUNCTION_CHECK
    assert checks[-1].outcome is Outcome.FAILED
    assert "largest per-token difference" in checks[-1].detail


@pytest.mark.parametrize("report_extra", [bound(0.0), bound(None), {}])
def test_a_runtime_that_did_not_bind_the_file_fails(split, tmp_path, adapter, report_extra):
    lora_file, base = adapter
    s = split()
    runtime = FakeScoringEnv("runtime", report_extra=report_extra)
    job = generation_job(s, tmp_path, lora_file, base, runtime_env=runtime)

    checks, _, _, _ = probe(job, {**s["record"], **adapter_record(lora_file)})

    assert [(c.name, c.outcome) for c in checks] == [(LORA_CHECK, Outcome.FAILED)]
    assert checks[0].detail.startswith("the runtime ")


def test_a_file_the_base_does_not_take_scores_nothing(split, tmp_path, adapter):
    lora_file, _ = adapter
    s = split()
    job = job_for(s, tmp_path, lora_file=lora_file, calibration=None, export_env=SectionEnv())

    checks, _, rank, _ = probe(job, {**s["record"], **adapter_record(lora_file)})

    assert rank is None
    assert checks[0].outcome is Outcome.FAILED
    assert "carries no litetune.lora_base section" in checks[0].detail
    assert job.train_env.specs == [] and job.runtime_env.specs == []


def test_rows_without_a_target_leave_nothing_to_probe(split, tmp_path, adapter):
    lora_file, base = adapter
    s = split()
    job = generation_job(s, tmp_path, lora_file, base)

    checks, _, _, _ = probe(
        job, {**s["record"], **adapter_record(lora_file)}, targets=[None] * len(PROMPTS)
    )

    assert (checks[0].name, checks[0].outcome) == (LORA_FUNCTION_CHECK, Outcome.FAILED)
    assert job.runtime_env.specs == []


def test_the_gpu_is_refused(split, tmp_path, adapter):
    lora_file, base = adapter
    s = split()
    job = generation_job(s, tmp_path, lora_file, base, backend="gpu")

    checks, _, rank, _ = probe(job, {**s["record"], **adapter_record(lora_file)})

    assert rank is None and checks[0].outcome is Outcome.FAILED
    assert "CPU backend only" in checks[0].detail


def test_a_merged_reference_is_refused(split, tmp_path, adapter):
    lora_file, base = adapter
    s = split()
    job = generation_job(s, tmp_path, lora_file, base)

    checks, _, _, _ = probe(job, s["record"])

    assert checks[0].outcome is Outcome.FAILED
    assert "delivery 'merged'" in checks[0].detail


# ---------------------------------------------------------------------------
# verify: the candidate gets the file
# ---------------------------------------------------------------------------


def test_the_text_candidate_carries_the_file_and_the_rank(tmp_path):
    request = VerifyRequest(
        model=tmp_path / "base.litertlm",
        reference="google/gemma-3-270m-it",
        data=tmp_path / "held.jsonl",
        lora_file=tmp_path / "task.lora.tflite",
        lora_rank=16,
    )

    candidate = verify_module._candidate_backend(request, None)

    assert isinstance(candidate, evaluate.LiteRtLmBackend)
    assert (candidate.lora_file, candidate.lora_rank) == (request.lora_file, 16)
    described = candidate.describe()
    assert described["lora_file"] == str(request.lora_file) and described["lora_rank"] == 16


def test_a_merged_candidate_describes_no_file(tmp_path):
    request = VerifyRequest(
        model=tmp_path / "m.litertlm", reference="google/gemma-3-270m-it", data=tmp_path / "h"
    )

    described = verify_module._candidate_backend(request, None).describe()

    assert "lora_file" not in described


def test_the_tool_path_candidate_carries_the_file(tmp_path, monkeypatch):
    monkeypatch.setattr(verify_module, "_tool_path_reason", lambda request, decl: (True, "why"))
    request = VerifyRequest(
        model=tmp_path / "base.litertlm",
        reference="google/functiongemma-270m-it",
        data=tmp_path / "held.jsonl",
        lora_file=tmp_path / "task.lora.tflite",
        lora_rank=8,
    )

    candidate = verify_module._candidate_backend(request, [{"type": "function"}])

    assert isinstance(candidate, toolpath.ToolPathBackend)
    assert (candidate.lora_file, candidate.lora_rank) == (request.lora_file, 8)
    assert candidate.describe()["lora_file"] == str(request.lora_file)


def test_a_lora_spec_without_a_rank_is_refused(tmp_path):
    with pytest.raises(ValueError, match="rank"):
        evaluate.lora_spec(tmp_path / "x.lora.tflite", None)
    assert evaluate.lora_spec(None, None) == {}
    assert evaluate.lora_spec(Path("x.lora.tflite"), 4) == {
        "lora_file": str(Path("x.lora.tflite").absolute()),
        "lora_rank": 4,
    }


# ---------------------------------------------------------------------------
# the generation script: the file on every conversation and session
# ---------------------------------------------------------------------------


class _Runner:
    def __init__(self, log, kind, kwargs):
        self.log, self.kind, self.kwargs = log, kind, kwargs

    def __enter__(self):
        self.log.append((self.kind, self.kwargs))
        return self

    def __exit__(self, *exc):
        return False


class _Engine:
    def __init__(self, log):
        self.log = log

    def create_conversation(self, **kwargs):
        return _Runner(self.log, "conversation", kwargs)

    def create_session(self, **kwargs):
        return _Runner(self.log, "session", kwargs)


@pytest.fixture
def fake_litert_lm(monkeypatch):
    module = types.ModuleType("litert_lm")

    class LoraConfig:
        def __init__(self, lora_path):
            self.lora_path = lora_path

    class LoraRankConfig:
        def __init__(self, lora_rank):
            self.lora_rank = lora_rank

    module.LoraConfig = LoraConfig
    module.LoraRankConfig = LoraRankConfig
    interfaces = types.ModuleType("litert_lm.interfaces")
    interfaces.CPU = lambda thread_count=None: ("cpu", thread_count)
    interfaces.GPU = lambda: ("gpu",)
    monkeypatch.setitem(sys.modules, "litert_lm", module)
    monkeypatch.setitem(sys.modules, "litert_lm.interfaces", interfaces)
    return module


@pytest.mark.parametrize("runtime_rendered", [True, False])
def test_every_prompt_is_answered_with_the_file(fake_litert_lm, tmp_path, runtime_rendered):
    ns = evaluate._litertlm_script()
    spec = {"lora_file": "/x/task.lora.tflite", "lora_rank": 16, "backend": "cpu"}
    log: list[Any] = []
    ns["text_from_conversation"] = lambda runner, message: "answer"
    ns["text_from_session"] = lambda runner, prompt: "answer"
    out = (tmp_path / "rows.jsonl").open("w")
    for i in range(2):
        ns["score_one"](_Engine(log), runtime_rendered, i, "p", out, lora=ns["lora_kwargs"](spec))
    out.close()

    assert len(log) == 2
    assert all(kw["lora_config"].lora_path == "/x/task.lora.tflite" for _, kw in log)
    assert ns["engine_kwargs"](spec)["lora_rank_config"].lora_rank == 16
    rows = [json.loads(line) for line in (tmp_path / "rows.jsonl").read_text().splitlines()]
    assert [r["text"] for r in rows] == ["answer", "answer"]


def test_without_a_file_no_lora_argument_is_passed(fake_litert_lm, tmp_path):
    ns = evaluate._litertlm_script()
    log: list[Any] = []
    ns["text_from_conversation"] = lambda runner, message: "answer"
    with (tmp_path / "rows.jsonl").open("w") as out:
        ns["score_one"](_Engine(log), True, 0, "p", out, lora=ns["lora_kwargs"]({}))

    assert "lora_config" not in log[0][1]
    assert "lora_rank_config" not in ns["engine_kwargs"]({"backend": "cpu"})


def test_the_request_carries_no_rank_until_verify_reads_the_base(tmp_path):
    request = VerifyRequest(
        model=tmp_path / "b", reference="r", data=tmp_path / "h", lora_file=tmp_path / "f"
    )

    assert request.lora_rank is None
    assert replace(request, lora_rank=4).lora_rank == 4
