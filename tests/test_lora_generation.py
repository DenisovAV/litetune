# ruff: noqa: F811 -- `split`, imported from test_decision_verify, is a fixture parameter here
"""A LoRA file on a generative checkpoint: verify's probe, the generation scripts, the bundle copy.

The probe (`decision_verify.verify_lora_generation`) scores a few held-out
prompts on those rows' completions with the scoring scripts the decision path uses, answered here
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
    rows, options, own = generation_probe_targets(
        ["a", "b", "c", "d", "e", "f"], [None, "x", " ", "x", "y", "z"]
    )

    assert rows == ["b", "d", "e", "f"][:GENERATION_PROBE_ROWS]
    assert options == ["x", "y", "z"]
    # Each row's own completion, by index into the shared targets.
    assert own == [0, 0, 1, 2][:GENERATION_PROBE_ROWS]


def test_a_long_target_is_cut():
    _, options, _ = generation_probe_targets(["a"], ["w" * (GENERATION_PROBE_CHARS + 50)])

    assert options == ["w" * GENERATION_PROBE_CHARS]


# ---------------------------------------------------------------------------
# the probe
# ---------------------------------------------------------------------------


def test_a_bound_file_passes_and_only_the_runtime_sees_it(split, tmp_path, adapter):
    lora_file, base = adapter
    s = split()
    job = _with_twin(s, tmp_path, lora_file, base)

    checks, fields, rank, _ = probe(job, {**s["record"], **adapter_record(lora_file)})

    assert [c.outcome for c in checks] == [Outcome.PASSED] * 2, [c.detail for c in checks]
    assert checks[0].name == LORA_CHECK
    assert rank == 4 and job.lora_rank == 4
    assert fields["rank_slots"] == 4 and fields["probe"]["effect_nats"] == 0.25
    spec = job.runtime_env.specs[0]
    assert spec["lora_file"] == str(lora_file.absolute()) and spec["lora_rank"] == 4
    assert spec["options"] == ["joy", "fear", "neutral"]
    assert [r["prompt"] for r in spec["rows"]] == PROMPTS[:GENERATION_PROBE_ROWS]
    assert spec["targets"] == "full" and spec["backend"] == "cpu"
    (ref,) = job.train_env.specs
    assert "lora_file" not in ref and ref["options"] == spec["options"]


def test_without_a_float_twin_nothing_is_scored(split, tmp_path, adapter):
    """The probe prefills a start token with the file on some families; the twin's token-by-token
    comparison is what shows the file applied in decode, so it is required."""
    lora_file, base = adapter
    s = split()
    job = generation_job(s, tmp_path, lora_file, base)

    checks, _, rank, _ = probe(job, {**s["record"], **adapter_record(lora_file)})

    assert rank is None
    assert [(c.name, c.outcome) for c in checks] == [(LORA_FUNCTION_CHECK, Outcome.FAILED)]
    assert "needs --float-twin" in checks[0].detail
    assert job.train_env.specs == [] and job.runtime_env.specs == []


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
    job = _with_twin(s, tmp_path, lora_file, base, runtime_env=runtime)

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
def test_every_prompt_is_answered_with_the_file(
    fake_litert_lm, tmp_path, runtime_rendered, monkeypatch
):
    ns = evaluate._litertlm_script()
    spec = {"lora_file": "/x/task.lora.tflite", "lora_rank": 16, "backend": "cpu"}
    log: list[Any] = []
    # The namespace is cached for the session: patched, so it is put back.
    monkeypatch.setitem(ns, "text_from_conversation", lambda runner, message: "answer")
    monkeypatch.setitem(ns, "text_from_session", lambda runner, prompt: "answer")
    out = (tmp_path / "rows.jsonl").open("w")
    for i in range(2):
        ns["score_one"](_Engine(log), runtime_rendered, i, "p", out, lora=ns["lora_kwargs"](spec))
    out.close()

    assert len(log) == 2
    assert all(kw["lora_config"].lora_path == "/x/task.lora.tflite" for _, kw in log)
    assert ns["engine_kwargs"](spec)["lora_rank_config"].lora_rank == 16
    rows = [json.loads(line) for line in (tmp_path / "rows.jsonl").read_text().splitlines()]
    assert [r["text"] for r in rows] == ["answer", "answer"]


def test_without_a_file_no_lora_argument_is_passed(fake_litert_lm, tmp_path, monkeypatch):
    ns = evaluate._litertlm_script()
    log: list[Any] = []
    monkeypatch.setitem(ns, "text_from_conversation", lambda runner, message: "answer")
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


# ---------------------------------------------------------------------------
# the probe's refusals: each says why, none crashes, none passes
# ---------------------------------------------------------------------------


def _with_twin(s, tmp_path, lora_file, base, **kwargs):
    twin = tmp_path / "twin.litertlm"
    twin.write_bytes(b"twin")
    return generation_job(s, tmp_path, lora_file, base, float_twin=twin, **kwargs)


def test_a_float_twin_that_scores_nan_fails(split, tmp_path, adapter):
    """`max` drops a NaN; the comparison must not."""
    from test_decision_verify import default_scores

    lora_file, base = adapter
    s = split()
    runtime = FakeScoringEnv("runtime", report_extra=bound())

    def scores(i, prompt, option, ids):
        values = default_scores(i, prompt, option, ids)
        return [float("nan")] * len(values) if runtime.engine_runs == 2 else values

    runtime.scores = scores
    job = _with_twin(s, tmp_path, lora_file, base, runtime_env=runtime)

    checks, fields, _, _ = probe(job, {**s["record"], **adapter_record(lora_file)})

    assert (checks[-1].name, checks[-1].outcome) == (LORA_FUNCTION_CHECK, Outcome.FAILED)
    assert "not finite" in checks[-1].detail
    assert "twin" not in fields


@pytest.mark.parametrize(
    ("train", "runtime", "name", "said"),
    [
        ({"skip_rows": {1}}, {}, LORA_FUNCTION_CHECK, "the reference: 1 of 4 probe rows"),
        ({}, {"skip_for_run": {1: {0}}}, LORA_CHECK, "the runtime: 1 of 4 probe rows"),
        ({}, {"skip_for_run": {2: {2}}}, LORA_FUNCTION_CHECK, "the float twin: 1 of 4"),
        ({}, {"report_extra": {**bound(), "cont_ids": [[9]]}}, LORA_CHECK, "tokenises"),
    ],
)
def test_a_probe_run_that_left_something_out_fails_with_its_reason(
    split, tmp_path, adapter, train, runtime, name, said
):
    lora_file, base = adapter
    s = split()
    job = _with_twin(
        s,
        tmp_path,
        lora_file,
        base,
        train_env=FakeScoringEnv("train", **train),
        runtime_env=FakeScoringEnv("runtime", **{"report_extra": bound(), **runtime}),
    )

    checks, _, _, _ = probe(job, {**s["record"], **adapter_record(lora_file)})

    assert (checks[-1].name, checks[-1].outcome) == (name, Outcome.FAILED)
    assert said in checks[-1].detail


def test_a_twin_that_did_not_bind_the_file_fails_the_function_check(split, tmp_path, adapter):
    lora_file, base = adapter
    s = split()
    runtime = FakeScoringEnv("runtime", report_extra=bound())
    job = _with_twin(s, tmp_path, lora_file, base, runtime_env=runtime)
    real_run = runtime.run

    def run(argv, timeout=None, env=None):
        done = real_run(argv, timeout, env)
        if runtime.engine_runs == 2:
            spec = json.loads(Path(argv[2]).read_text(encoding="utf-8"))
            report = json.loads(Path(spec["report"]).read_text(encoding="utf-8"))
            report["lora"] = probe_record(0.0)
            Path(spec["report"]).write_text(json.dumps(report), encoding="utf-8")
        return done

    runtime.run = run

    checks, _, _, _ = probe(job, {**s["record"], **adapter_record(lora_file)})

    assert (checks[-1].name, checks[-1].outcome) == (LORA_FUNCTION_CHECK, Outcome.FAILED)
    assert checks[-1].detail.startswith("the float twin ")


def probe_record(effect):
    return bound(effect)["lora"]


def test_a_missing_model_file_is_refused_before_anything_runs(split, tmp_path, adapter):
    lora_file, base = adapter
    s = split()
    job = generation_job(s, tmp_path, lora_file, base, float_twin=tmp_path / "absent.litertlm")

    checks, _, rank, _ = probe(job, {**s["record"], **adapter_record(lora_file)})

    assert (
        rank is None and "--float-twin" in checks[0].detail and "is not a file" in checks[0].detail
    )
    assert job.train_env.specs == [] and job.runtime_env.specs == []


def test_a_looser_twin_tolerance_is_said_with_its_reason(split, tmp_path, adapter):
    lora_file, base = adapter
    s = split()
    job = _with_twin(
        s, tmp_path, lora_file, base, twin_tolerance=5e-2, twin_tolerance_reason="measured so"
    )

    checks, _, _, limitations = probe(job, {**s["record"], **adapter_record(lora_file)})

    assert checks[-1].outcome is Outcome.PASSED
    assert any("held to 0.05" in said and "measured so" in said for said in limitations)


def test_only_each_rows_own_completion_is_compared(split, tmp_path, adapter):
    """A target scored on another row's prompt is off the distribution the file was trained on:
    the twin is held to the tolerance on each row's own completion only."""
    from test_decision_verify import default_scores

    lora_file, base = adapter
    s = split()
    runtime = FakeScoringEnv("runtime", report_extra=bound())

    def scores(i, prompt, option, ids):
        values = default_scores(i, prompt, option, ids)
        # The twin run: every row's score on "fear" (row 1's own target) moved, except row 1's.
        if runtime.engine_runs == 2 and option == "fear" and i != 1:
            return [v + 0.5 for v in values]
        return values

    runtime.scores = scores
    job = _with_twin(s, tmp_path, lora_file, base, runtime_env=runtime)

    checks, fields, _, _ = probe(job, {**s["record"], **adapter_record(lora_file)})

    assert checks[-1].outcome is Outcome.PASSED, checks[-1].detail
    assert fields["twin"]["max_abs_token"] == 0.0


# ---------------------------------------------------------------------------
# the generation script's main: the file on every runner, its binding probed there
# ---------------------------------------------------------------------------


def _lora_runtime(monkeypatch, effect=0.25):
    """test_evaluate's fake runtime, taught LiteRT-LM 0.20.0's LoRA arguments and scoring."""
    import test_evaluate

    real = test_evaluate._fake_litert_lm

    def fake(*args, **kwargs):
        engines = real(*args, **kwargs)
        module = sys.modules["litert_lm"]

        class LoraConfig:
            def __init__(self, lora_path):
                self.lora_path = lora_path

        class LoraRankConfig:
            def __init__(self, lora_rank):
                self.lora_rank = lora_rank

        module.LoraConfig = LoraConfig
        module.LoraRankConfig = LoraRankConfig
        return engines

    def run_prefill(self, texts):
        # What the fake's own run_prefill keeps, for a session that answers.
        self._prompt = texts[0]
        self.prefilled = list(texts)

    def run_text_scoring(self, targets, store_token_lengths=False):
        shift = effect if self.kwargs.get("lora_config") is not None else 0.0
        return types.SimpleNamespace(token_scores=[[-1.0 + shift, -2.0 + shift]])

    monkeypatch.setattr(test_evaluate, "_fake_litert_lm", fake)
    # One id per character, so a one-token prefill is one character.
    monkeypatch.setattr(
        test_evaluate._FakeEngine,
        "tokenize",
        lambda self, text: [ord(c) for c in text],
        raising=False,
    )
    monkeypatch.setattr(
        test_evaluate._FakeEngine,
        "detokenize",
        lambda self, ids: "".join(chr(i) for i in ids),
        raising=False,
    )
    monkeypatch.setattr(test_evaluate._FakeRunner, "run_prefill", run_prefill, raising=False)
    monkeypatch.setattr(
        test_evaluate._FakeRunner, "run_text_scoring", run_text_scoring, raising=False
    )
    return test_evaluate


@pytest.mark.parametrize("engine_per_prompt", [False, True])
def test_main_answers_every_prompt_with_the_file_and_probes_it(
    tmp_path, monkeypatch, engine_per_prompt
):
    test_evaluate = _lora_runtime(monkeypatch)
    report = tmp_path / "report.json"
    lora_file = str(tmp_path / "task.lora.tflite")

    rows, engines = test_evaluate._run_script(
        tmp_path,
        ["one", "two"],
        monkeypatch=monkeypatch,
        report=report,
        engine_per_prompt=engine_per_prompt,
        extra={"lora_file": lora_file, "lora_rank": 16},
    )

    assert [r["text"] for r in rows] == ["answer to one", "answer to two"]
    assert all(e.kwargs["lora_rank_config"].lora_rank == 16 for e in engines)
    runners = [r for e in engines for r in e.runners]
    answering = [r for r in runners if not hasattr(r, "prefilled")]
    probing = [r for r in runners if hasattr(r, "prefilled")]
    assert len(answering) == 2
    assert all(r.kwargs["lora_config"].lora_path == lora_file for r in answering)
    # The probe: with the file, without it, without it again; on Engines of
    # their own when every prompt gets one.
    assert [r.kwargs.get("lora_config") is not None for r in probing] == [True, False, False]
    # One token prefilled, so every scored token goes through decode.
    assert all(r.prefilled == ["T"] for r in probing)
    assert len(engines) == (2 + 3 if engine_per_prompt else 1)
    said = json.loads(report.read_text())["lora"]
    assert said["file"] == lora_file and said["rank"] == 16
    assert said["effect_nats"] == pytest.approx(0.25) and said["repeat_nats"] == 0.0
    assert evaluate.lora_unbound(json.loads(report.read_text()), "x") is None


def test_main_without_a_file_probes_nothing(tmp_path, monkeypatch):
    test_evaluate = _lora_runtime(monkeypatch)
    report = tmp_path / "report.json"

    _, engines = test_evaluate._run_script(
        tmp_path, ["one"], monkeypatch=monkeypatch, report=report
    )

    assert not any(hasattr(r, "prefilled") for e in engines for r in e.runners)
    assert "lora" not in json.loads(report.read_text())
    assert "lora_rank_config" not in engines[0].kwargs


class _ScriptEnv:
    """A runtime environment that runs the generation script's main in this process."""

    name = "runtime"
    requirements: tuple[str, ...] = ()

    def __init__(self, monkeypatch, effect):
        self.monkeypatch, self.effect, self.specs = monkeypatch, effect, []

    def provision(self, events=None, force=False):
        return Path("/nonexistent")

    def system_requirements_on(self):
        return ()

    def run(self, argv, timeout=None, env=None):
        import subprocess

        spec = json.loads(Path(argv[2]).read_text(encoding="utf-8"))
        self.specs.append(spec)
        _lora_runtime(self.monkeypatch, self.effect)
        import test_evaluate

        test_evaluate._fake_litert_lm(self.monkeypatch)
        ns = evaluate._litertlm_script()
        self.monkeypatch.setitem(ns, "bundle_sampler", lambda path: None)
        ns["main"](argv[2])
        return subprocess.CompletedProcess(argv, 0, "", "")


@pytest.mark.parametrize(("effect", "unbound"), [(0.25, False), (0.0, True)])
def test_the_backend_refuses_answers_the_file_was_not_shown_to_reach(
    tmp_path, monkeypatch, effect, unbound
):
    env = _ScriptEnv(monkeypatch, effect)
    backend = evaluate.LiteRtLmBackend(
        model=tmp_path / "base.litertlm",
        env=env,
        auto_provision=False,
        lora_file=tmp_path / "task.lora.tflite",
        lora_rank=4,
    )

    generations = backend.generate(["one", "two"])

    (spec,) = env.specs
    assert spec["lora_file"] == str((tmp_path / "task.lora.tflite").absolute())
    assert spec["lora_rank"] == 4
    if unbound:
        assert all(
            g.harness_error and "not shown to be bound" in g.harness_error for g in generations
        )
    else:
        assert [g.text for g in generations] == ["answer to one", "answer to two"]
        assert all(g.harness_error is None for g in generations)


# ---------------------------------------------------------------------------
# the tool path's script: the file on every conversation, its binding probed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("effect", "bound_"), [(0.25, True), (0.0, False)])
def test_the_tool_path_script_attaches_and_probes_the_file(tmp_path, monkeypatch, effect, bound_):
    import test_toolpath

    runtime = test_toolpath.FakeRuntime(
        replies=[test_toolpath._reply("set_colour", {"colour": "red"})]
    )
    real = test_toolpath._fake_litert_lm
    sessions: list[dict] = []
    prefilled: list[list[str]] = []

    def fake(rt):
        module = real(rt)

        class Session:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
                sessions.append(kwargs)

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return None

            def run_prefill(self, texts):
                prefilled.append(list(texts))

            def run_text_scoring(self, targets, store_token_lengths=False):
                shift = effect if self.kwargs.get("lora_config") is not None else 0.0
                return types.SimpleNamespace(token_scores=[[-1.0 + shift]])

        module.Engine.create_session = lambda self, **kwargs: Session(**kwargs)
        module.Engine.tokenize = lambda self, text: [ord(c) for c in text]
        module.Engine.detokenize = lambda self, ids: "".join(chr(i) for i in ids)
        module.LoraConfig = lambda lora_path: types.SimpleNamespace(lora_path=lora_path)
        module.LoraRankConfig = lambda lora_rank: types.SimpleNamespace(lora_rank=lora_rank)
        return module

    monkeypatch.setattr(test_toolpath, "_fake_litert_lm", fake)
    lora_file = str(tmp_path / "task.lora.tflite")

    code, out = test_toolpath._run(runtime, tmp_path, monkeypatch, lora_file=lora_file, lora_rank=8)

    assert code == 0
    assert all(c["lora_config"].lora_path == lora_file for c in runtime.conversations)
    assert sys.modules["litert_lm"].engine_args["lora_rank_config"].lora_rank == 8
    assert [s.get("lora_config") is not None for s in sessions] == [True, False, False]
    assert prefilled == [["T"]] * 3
    device = json.loads(out.read_text())["device"]
    assert (toolpath_unbound(device) is None) is bound_


def toolpath_unbound(device):
    return evaluate.lora_unbound(device, "the tool path's runtime")


def test_the_tool_path_probe_passes_the_file_and_rank_to_its_script(tmp_path):
    backend = toolpath.ToolPathBackend(
        model=tmp_path / "base.litertlm",
        declarations=[{"type": "function"}],
        lora_file=tmp_path / "task.lora.tflite",
        lora_rank=8,
    )
    captured = {}

    class Probe(toolpath.ToolPathProbe):
        def observe(self, *args, **kwargs):
            captured["probe"] = self
            raise toolpath.ToolPathError("stop here")

    import unittest.mock

    with unittest.mock.patch.object(toolpath, "ToolPathProbe", Probe):
        backend.generate(["p"])

    probe = captured["probe"]
    assert (probe.lora_file, probe.lora_rank) == (tmp_path / "task.lora.tflite", 8)


# ---------------------------------------------------------------------------
# the budget and the GPU preflight carry the file too
# ---------------------------------------------------------------------------


class _CapturingEnv:
    name = "runtime"
    requirements: tuple[str, ...] = ()

    def __init__(self):
        self.calls: list[tuple[dict, Any]] = []

    def provision(self, events=None, force=False):
        return Path("/nonexistent")

    def system_requirements_on(self):
        return ()

    def run(self, argv, timeout=None, env=None):
        import subprocess

        self.calls.append((json.loads(Path(argv[2]).read_text(encoding="utf-8")), timeout))
        return subprocess.CompletedProcess(argv, 0, "", "")


@pytest.mark.parametrize(
    ("lora", "budgets"), [(True, 2 + evaluate.LORA_PROBE_SESSIONS), (False, 2)]
)
def test_the_split_budget_covers_the_probe(tmp_path, lora, budgets):
    env = _CapturingEnv()
    backend = evaluate.LiteRtLmBackend(
        model=tmp_path / "base.litertlm",
        env=env,
        auto_provision=False,
        timeout_s=10,
        **({"lora_file": tmp_path / "task.lora.tflite", "lora_rank": 4} if lora else {}),
    )

    backend.generate(["one", "two"])

    ((_, timeout),) = env.calls
    assert timeout == 10 * budgets


def test_the_gpu_preflight_opens_the_engine_the_split_opens(tmp_path):
    env = _CapturingEnv()
    backend = evaluate.LiteRtLmBackend(
        model=tmp_path / "base.litertlm",
        env=env,
        auto_provision=False,
        backend_flag="gpu",
        lora_file=tmp_path / "task.lora.tflite",
        lora_rank=4,
    )

    backend._gpu_preflight("one", None)

    ((spec, _),) = env.calls
    assert spec["lora_file"] == str((tmp_path / "task.lora.tflite").absolute())
    assert spec["lora_rank"] == 4


# ---------------------------------------------------------------------------
# the rendering check sends its sample through the file too
# ---------------------------------------------------------------------------


def test_the_rendering_check_sends_its_sample_with_the_file(tmp_path, monkeypatch):
    """Its sample is answered, and a base without the file answers as the base: on Qwen3-0.6B
    that left the prefill it reports at 2 tokens where the prompt had 501 (2026-12-08)."""
    import test_rendering

    from litetune.rendering import _RUNTIME_SCRIPT

    engine = test_rendering.FakeEngine(bos=2)
    module = test_rendering._fake_litert_lm(engine)
    opened: dict[str, Any] = {}

    original = module.Engine

    class Engine(original):
        def __init__(self, model, backend, enable_benchmark, **kwargs):
            super().__init__(model, backend, enable_benchmark)
            opened.update(kwargs)

    module.Engine = Engine
    module.LoraConfig = lambda lora_path: types.SimpleNamespace(lora_path=lora_path)
    module.LoraRankConfig = lambda lora_rank: types.SimpleNamespace(lora_rank=lora_rank)

    test_rendering._run_script(
        _RUNTIME_SCRIPT,
        tmp_path,
        monkeypatch,
        {"litert_lm": module},
        {
            "model": "m.litertlm",
            "prompts": ["a", "bb"],
            "prefill_sample": 2,
            "lora_file": "/x/task.lora.tflite",
            "lora_rank": 16,
        },
    )

    assert opened["lora_rank_config"].lora_rank == 16
    assert engine.conversations
    assert all(c["lora_config"].lora_path == "/x/task.lora.tflite" for c in engine.conversations)


def test_the_rendering_probe_is_built_with_the_candidates_file(tmp_path):
    request = VerifyRequest(
        model=tmp_path / "base.litertlm",
        reference="google/gemma-3-270m-it",
        data=tmp_path / "held.jsonl",
        lora_file=tmp_path / "task.lora.tflite",
        lora_rank=16,
        prompt_mode=verify_module.PromptMode.RUNTIME_RENDERED,
    )

    pair = verify_module.build_backends(request)

    assert (pair.rendering.lora_file, pair.rendering.lora_rank) == (request.lora_file, 16)


# ---------------------------------------------------------------------------
# the probe's split and its maximum
# ---------------------------------------------------------------------------


def test_a_nan_anywhere_is_the_probes_largest_difference():
    ns = evaluate._litertlm_script()
    assert ns["nan_max"]([0.1, float("nan"), 0.3]) != ns["nan_max"]([0.1, float("nan"), 0.3])
    assert ns["nan_max"]([0.1, 0.3, 0.2]) == 0.3
    assert ns["nan_max"]([]) is None


@pytest.mark.parametrize(
    ("ids_of", "expected"),
    [
        # One character per token: the first character, then the rest.
        (lambda t: [ord(c) for c in t], ("T", "he quick")),
    ],
)
def test_the_probe_prefills_one_token_and_scores_the_rest(ids_of, expected):
    ns = evaluate._litertlm_script()
    engine = types.SimpleNamespace(
        tokenize=ids_of, detokenize=lambda ids: "".join(chr(i) for i in ids)
    )
    assert ns["lora_probe_split"](engine, "The quick") == expected


def test_a_first_token_that_does_not_round_trip_takes_the_rest_from_the_ids():
    ns = evaluate._litertlm_script()
    vocab = {1: "Th", 2: "e", 3: " quick"}
    engine = types.SimpleNamespace(
        tokenize=lambda t: [1, 2, 3] if t == "The quick" else [9],
        detokenize=lambda ids: "".join(vocab.get(i, "?") for i in ids),
    )
    assert ns["lora_probe_split"](engine, "The quick") == ("Th", "e quick")


# ---------------------------------------------------------------------------
# the binding is read whatever ended the run
# ---------------------------------------------------------------------------


class _EndingEnv(_CapturingEnv):
    """Writes rows and a report whose `lora` record has no probe, then exits as told."""

    def __init__(self, returncode=0, timeout=False):
        super().__init__()
        self.returncode, self.timeout = returncode, timeout

    def run(self, argv, timeout=None, env=None):
        import subprocess

        spec = json.loads(Path(argv[2]).read_text(encoding="utf-8"))
        self.calls.append((spec, timeout))
        with open(spec["out"], "w", encoding="utf-8") as out:
            for i in range(len(spec["prompts"])):
                out.write(json.dumps({"index": i, "text": "an answer"}) + "\n")
        Path(spec["report"]).write_text(
            json.dumps({"lora": {"file": spec["lora_file"], "rank": spec["lora_rank"]}}),
            encoding="utf-8",
        )
        if self.timeout:
            raise subprocess.TimeoutExpired(argv, timeout, stderr="killed")
        return subprocess.CompletedProcess(argv, self.returncode, "", "")


@pytest.mark.parametrize(("returncode", "timeout"), [(1, False), (0, True)])
def test_rows_from_an_engine_the_file_was_not_shown_on_are_refused(tmp_path, returncode, timeout):
    """A failed or killed run's rows are salvaged as answers otherwise; without the probe they
    could be the base's."""
    backend = evaluate.LiteRtLmBackend(
        model=tmp_path / "base.litertlm",
        env=_EndingEnv(returncode, timeout),
        auto_provision=False,
        lora_file=tmp_path / "task.lora.tflite",
        lora_rank=4,
    )

    generations = backend.generate(["one", "two"])

    assert all(g.harness_error and "did not report" in g.harness_error for g in generations)


def test_the_tool_path_budget_covers_the_probe(tmp_path, monkeypatch):
    seen = {}

    class Env(_CapturingEnv):
        def run(self, argv, timeout=None, env=None):
            seen["timeout"] = timeout
            raise toolpath.ToolPathError("stop here")

    for lora, extra in ((True, toolpath.LORA_PROBE_TIMEOUT_S), (False, 0)):
        probe = toolpath.ToolPathProbe(
            model=tmp_path / "m.litertlm",
            declarations=[{"type": "function"}],
            env=Env(),
            auto_provision=False,
            **({"lora_file": tmp_path / "f.lora.tflite", "lora_rank": 4} if lora else {}),
        )
        with pytest.raises(toolpath.ToolPathError):
            probe.observe(["p"], constrained=False)
        # One prompt: the split's budget, one prompt's, and the probe's.
        assert seen["timeout"] == (
            toolpath.TOOL_PATH_TIMEOUT_S + toolpath.TOOL_PATH_PROMPT_TIMEOUT_S + extra
        )


# ---------------------------------------------------------------------------
# mutants the panel's coverage run left alive
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("effect", "refused"), [(0.0, True), (0.25, False)])
def test_the_tool_path_refuses_an_engine_the_file_was_not_shown_on(tmp_path, effect, refused):
    """M09: the parent reads the probe off the tool-path script's device report."""

    class Env(_CapturingEnv):
        def run(self, argv, timeout=None, env=None):
            import subprocess

            spec = json.loads(Path(argv[2]).read_text(encoding="utf-8"))
            rows = [
                {"index": i, "calls": [], "text": "", "error": None, "kind": None}
                for i in range(len(spec["prompts"]))
            ]
            lora_record = {
                "file": spec["lora_file"],
                "rank": spec["lora_rank"],
                "effect_nats": effect,
                "repeat_nats": 0.0,
            }
            Path(spec["out"]).write_text(
                json.dumps(
                    {"runtime_version": "0.20.0", "rows": rows, "device": {"lora": lora_record}}
                ),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(argv, 0, "", "")

    probe = toolpath.ToolPathProbe(
        model=tmp_path / "m.litertlm",
        declarations=[{"type": "function"}],
        env=Env(),
        auto_provision=False,
        lora_file=tmp_path / "f.lora.tflite",
        lora_rank=4,
    )

    if refused:
        with pytest.raises(toolpath.ToolPathError, match="not shown to be bound"):
            probe.observe(["p"], constrained=False)
    else:
        assert len(probe.observe(["p"], constrained=False)) == 1


def test_the_rendering_probe_sends_the_candidates_file_to_its_script(tmp_path, monkeypatch):
    """M12: without the file the sample is answered by the base (Qwen3: prefill 2 against 501)."""
    from litetune import rendering

    seen: list[dict] = []

    def run(self, env, source, spec, events, sections=False):
        seen.append(spec)
        raise RuntimeError("stop here")

    monkeypatch.setattr(rendering.RenderingProbe, "_run", run)
    probe = rendering.RenderingProbe(
        model=tmp_path / "base.litertlm",
        reference="r",
        lora_file=tmp_path / "task.lora.tflite",
        lora_rank=16,
    )

    with pytest.raises(RuntimeError, match="stop here"):
        probe.observe(["p"])

    assert seen[0]["lora_file"] == str((tmp_path / "task.lora.tflite").absolute())
    assert seen[0]["lora_rank"] == 16


def test_a_twin_off_on_one_rows_own_target_fails(split, tmp_path, adapter):
    """M26: the comparison is each row on its own target, not every row on the first."""
    from test_decision_verify import default_scores

    lora_file, base = adapter
    s = split()
    runtime = FakeScoringEnv("runtime", report_extra=bound())

    def scores(i, prompt, option, ids):
        values = default_scores(i, prompt, option, ids)
        # The twin run: row 1 on its own target ("fear") is 0.5 off, nothing else.
        if runtime.engine_runs == 2 and option == "fear" and i == 1:
            return [v + 0.5 for v in values]
        return values

    runtime.scores = scores
    job = _with_twin(s, tmp_path, lora_file, base, runtime_env=runtime)

    checks, fields, _, _ = probe(job, {**s["record"], **adapter_record(lora_file)})

    assert (checks[-1].name, checks[-1].outcome) == (LORA_FUNCTION_CHECK, Outcome.FAILED)
    assert fields["twin"]["max_abs_token"] == pytest.approx(0.5)


def test_a_candidate_with_a_file_keeps_its_pictures_and_clips(tmp_path):
    """M22."""
    pictures = types.SimpleNamespace(images=({"path": "a.png", "sha256": "x"},))
    audio = types.SimpleNamespace(clips=({"path": "a.wav", "sha256": "y"},))
    request = VerifyRequest(
        model=tmp_path / "base.litertlm",
        reference="google/gemma-4-E2B-it",
        data=tmp_path / "held.jsonl",
        lora_file=tmp_path / "task.lora.tflite",
        lora_rank=16,
    )

    with_pictures = verify_module._candidate_backend(request, None, pictures, None)
    with_audio = verify_module._candidate_backend(request, None, None, audio)

    assert with_pictures.images == pictures.images
    assert with_audio.audio == audio.clips
    assert with_pictures.lora_file == with_audio.lora_file == request.lora_file
    assert with_pictures.lora_rank == with_audio.lora_rank == 16


def test_a_tool_path_timeout_names_the_budget_it_had(tmp_path):
    class Env(_CapturingEnv):
        def run(self, argv, timeout=None, env=None):
            import subprocess

            raise subprocess.TimeoutExpired(argv, timeout, stderr="")

    probe = toolpath.ToolPathProbe(
        model=tmp_path / "m.litertlm",
        declarations=[{"type": "function"}],
        env=Env(),
        auto_provision=False,
        lora_file=tmp_path / "f.lora.tflite",
        lora_rank=4,
    )
    budget = (
        toolpath.TOOL_PATH_TIMEOUT_S
        + toolpath.TOOL_PATH_PROMPT_TIMEOUT_S
        + toolpath.LORA_PROBE_TIMEOUT_S
    )
    with pytest.raises(toolpath.ToolPathError, match=f"no result after {budget}s"):
        probe.observe(["p"], constrained=False)


@pytest.mark.parametrize("thinking", [False, None])
def test_the_probe_renders_every_side_as_the_reference_trained(
    split, tmp_path, adapter, monkeypatch, thinking
):
    """The reference, the file's base and the float twin are each handed the
    `enable_thinking` the checkpoint trained with (`models.trained_thinking`), or none."""
    lora_file, base = adapter
    s = split()
    twin = tmp_path / "twin.litertlm"
    twin.write_bytes(b"twin")
    job = generation_job(s, tmp_path, lora_file, base, float_twin=twin)
    monkeypatch.setattr("litetune.models.trained_thinking", lambda model, base_model=None: thinking)

    probe(job, {**s["record"], **adapter_record(lora_file)})

    specs = [*job.train_env.specs, *job.runtime_env.specs]
    assert len(job.train_env.specs) == 1 and len(job.runtime_env.specs) == 2
    for spec in specs:
        assert spec.get("enable_thinking") is thinking
