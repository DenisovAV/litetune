"""`verify` for a decision checkpoint: option scores on both sides, calibration, the shipped file.

A decision model never generates in use. flutter_edge_ai's proposed
`createDecider` (the 2026-10-16 design) is to score every option's
log-probability through the runtime and answer with the best one, so that is
what this measures, as `decision_scripts.py` describes:
- **the reference**, the tuned checkpoint in PyTorch float32, scores every
  option on every calibration and held-out row;
- **the calibration** (`calibration.py`) is fitted on the reference's
  calibration scores: a temperature, and for Choice the abstain threshold;
- **the runtime** scores the shipped `.litertlm` on `engine_rows` held-out
  rows spread through the split, in the mode its self-check picks, and is
  compared with the reference on the same rows, prompt ids first, at the same
  calibration.

Scoring the runtime on every row costs too much: at 151 options a decision took
7.2 s on four threads of a server CPU (measured 2026-10-16), so 3,000 rows
would take six hours.

**Refused:** a runtime that scored another prompt than the reference; a
runtime whose answers agree with the reference's on fewer than 95 % of the
rows, a gross-failure check; a float twin whose per-token scores differ from
the reference's by more than 1e-3 nats; and a Choice question that answers no
in-scope held-out row, or clearly misses its own rule on them, by a one-sided
95 % Clopper-Pearson bound.

**The section.** The calibration and the decision travel inside the bundle as
the `litetune.decision` section; this stage writes its payload into the
manifest, and `bundle` writes it into the file.
"""

from __future__ import annotations

import json
import logging
import math
import os
import random
import statistics
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from litetune import calibration, devices, envs, jsonfile, models
from litetune import evaluate as _evaluate_lora
from litetune.checks import Check, CheckSet, Outcome
from litetune.decision_scripts import ENGINE_SCRIPT, REFERENCE_SCRIPT
from litetune.decision_section import SECTION_NAME, payload_bytes
from litetune.decisions import (
    CONTRACT_KEYS,
    TYPE_MEASURED,
    Decision,
    DecisionError,
    decision_from,
    rendered_state_problem,
)
from litetune.evaluate import (
    GPU_IDLE_READING,
    adapter_selected,
    adapter_selected_note,
    adapters_of,
    bundle_activation_error_of,
    bundle_activation_of,
    cpu_cache_dir,
    gpu_evidence,
    gpu_observed,
    gpu_read_here,
    gpu_unbound,
    gpu_unused,
    software_adapter,
    software_adapter_refusal,
    unnamed_adapter_refusal,
    windows_luid_times,
    with_adapters,
)
from litetune.events import EventStream
from litetune.metrics import collapse_whitespace, paired_difference, resolved_cost_limitation
from litetune.prepare import DECISION_FAMILY, DECISION_MEASURED_ONCE, decision_measured_when
from litetune.storage import hash_file

logger = logging.getLogger(__name__)

SCORER = "option-scoring"
SCORER_MEANS = (
    "the option whose shortest unique prefix has the highest summed log-probability, as "
    "flutter_edge_ai's proposed createDecider would score it; a Choice answer abstains below "
    "the fitted threshold or on the none_option"
)
SCORING = "unique_prefix"
# How the runtime scores one decision's options, which the section carries so
# that a decider scores them the same way: `rewind`, one session prefilled once
# and rewound to a checkpoint after each option; `fresh_engine`, an Engine and
# a session of their own for each option, never rewound, for a family whose
# rule gives every prompt an Engine (`models.ModelRules.engine_per_prompt_reason`).
METHOD_REWIND = "rewind"
METHOD_FRESH_ENGINE = "fresh_engine"

DEFAULT_ENGINE_ROWS = 200
# Where `verify_decision` hands `verify` the per-row answers, as a thunk that
# assembles them. `verify` pops it before the fields become the manifest, and
# calls it only for `--dump-rows`, inside the guard that keeps a fault there
# from touching the verdict: the rows carry prompts, and go only to that file.
ROWS_FIELD = "_rows"
DEFAULT_THREADS = 4
PROBE_ROWS = 4
AGREEMENT_FLOOR = 0.95
TWIN_TOLERANCE = 1e-3
# The runtime the method was measured correct on, against PyTorch, on a float32
# bundle: mode `once` on 0.18.0 (2026-10-16), mode `plain` on 0.19.1, 0.20.0 and
# 0.21.0 (MEASUREMENTS.md, "On LiteRT-LM 0.21.0": gemma-3-270m-it and Qwen3-0.6B,
# self-check `not dropped`, float twin within 1.74e-04 nats). On another, only a
# float twin shows it still is.
MEASURED_RUNTIME = "0.21.0"

# Seconds: a start-up allowance, then a budget per row. At 151 options the
# runtime took 7.2 s a decision on a server CPU; a phone-class CPU is slower.
STARTUP_TIMEOUT_S = 900
REFERENCE_ROW_TIMEOUT_S = 30
ENGINE_ROW_TIMEOUT_S = 120
# Per Engine load, under `fresh_engine`: one per option per row, at most twelve
# for the self-check (two prompts, three targets, twice each), and three for a
# LoRA file's binding probe (with the file, without, without again). Creating
# an Engine took 1.17 s for a gemma-3-270m bundle on LiteRT-LM 0.18.0 (E7,
# 2026-10-16); a bigger model takes longer.
ENGINE_LOAD_TIMEOUT_S = 60
SELFCHECK_LOADS = 12
LORA_PROBE_LOADS = 3

ROWS_CHECK = "rows are the decision's prompts"
REFERENCE_CHECK = "reference option scores"
CALIBRATION_CHECK = "calibration"
RUNTIME_CHECK = "runtime option scores"
TARGETS_CHECK = "both sides score the same targets"
AGREEMENT_CHECK = "runtime answers agree with the reference"
TWIN_CHECK = "float twin matches the reference"
RULE_CHECK = "the abstain rule holds on held-out rows"
CERTIFY_CHECK = "the abstain threshold is certified"
PROMPT_CHECK = "both sides score the same prompts"
# Below this many out-of-scope calibration rows, the rejection rule lets none of
# them answer (`calibration.max_answered`), so one row sets the threshold.
THIN_OUT_OF_SCOPE = 10

NO_TWIN = (
    "no --float-twin was given, so the runtime's per-token scores were not compared with the "
    "reference's on a float32 export of this checkpoint. On LiteRT-LM 0.21.0 the method the "
    "self-check picked was measured within 2.96e-05 nats of PyTorch on gemma-3-270m-it's "
    "float32 export and within 1.74e-04 on Qwen3-0.6B's (MEASUREMENTS.md, \"On LiteRT-LM "
    '0.21.0"); convert litertlm with --recipe none as well and pass that file to check it on '
    "this checkpoint"
)
TEMPERATURE_CARRIED = (
    "the temperature and the threshold were fitted on the reference's calibration scores and "
    "are applied to the runtime's. The runtime's option distribution was within the mean KL "
    "reported here of the reference's; whether a temperature fitted on the runtime would differ "
    "is not measured"
)
TYPE_LESS_MEASURED = (
    "this is a {kind} question; option scoring has trained and measured Choice on several tasks, "
    "and {kind} {measured}"
)


class DecisionRowsError(ValueError):
    """A split that is not the decision's prompts. Names the file and line."""


# ---------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DecisionRows:
    """One split's prompts and the option index each is trained to answer."""

    path: Path
    prompts: tuple[str, ...]
    targets: tuple[int, ...]

    def as_dict(self) -> dict[str, Any]:
        return {"path": str(self.path), "rows": len(self.prompts), "sha256": hash_file(self.path)}


def _auto_model(reference: str) -> dict[str, str]:
    """The reference script's `auto_model`, where the family's checkpoint loads with another
    class than `AutoModelForCausalLM` (`ModelRules.auto_model`); empty for every other."""
    rules = models.identify(reference)
    return {"auto_model": rules.auto_model} if rules is not None and rules.auto_model else {}


def read_decision_rows(path: Path, decision: Decision) -> DecisionRows:
    """`prepare`'s split rows, each checked to be the decision rendered around a state."""
    suffix = decision.render("")
    prompts: list[str] = []
    targets: list[int] = []
    try:
        lines = jsonfile.jsonl_lines(jsonfile.jsonl_text(path))
    except (OSError, UnicodeDecodeError) as exc:
        raise DecisionRowsError(f"{path} could not be read: {type(exc).__name__}: {exc}") from exc
    for lineno, line in lines:
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DecisionRowsError(
                f"{path}:{lineno}: not valid JSON: {exc}{jsonfile.bare_return_hint(line)}"
            ) from exc
        if not isinstance(row, dict):
            raise DecisionRowsError(f"{path}:{lineno}: expected an object with a 'prompt'")
        # A decision is measured on its state's text: a picture or a clip beside it is refused,
        # not scored as that text (an embedding model's picture decisions are its own verify).
        carried = [key for key in ("image", "audio") if row.get(key) is not None]
        if carried:
            raise DecisionRowsError(
                f"{path}:{lineno}: the row carries {' and '.join(repr(k) for k in carried)}, and "
                "a decision is measured on its state's text alone; drop it from the rows"
            )
        prompt, target = row.get("prompt"), row.get("target", row.get("completion"))
        if not isinstance(prompt, str) or not prompt.endswith(suffix) or prompt == suffix:
            raise DecisionRowsError(
                f"{path}:{lineno}: the prompt is not a state rendered with the decision this "
                "checkpoint records. Measure the split `prepare` wrote for it"
            )
        problem = rendered_state_problem(prompt, decision)
        if problem is not None:
            raise DecisionRowsError(f"{path}:{lineno}: {problem}")
        if target not in decision.ids:
            raise DecisionRowsError(
                f"{path}:{lineno}: the target {target!r} is not one of the decision's options"
            )
        prompts.append(prompt)
        targets.append(decision.ids.index(target))
    if not prompts:
        raise DecisionRowsError(f"{path}: no rows")
    return DecisionRows(Path(path), tuple(prompts), tuple(targets))


# ---------------------------------------------------------------------------
# Running a scoring script
# ---------------------------------------------------------------------------


@dataclass
class ScoreRun:
    """What one script produced: per-row token scores, per-row errors, its report."""

    scores: dict[int, list[list[float]]] = field(default_factory=dict)
    errors: dict[int, str] = field(default_factory=dict)
    # Milliseconds per row, as the script measured it.
    ms: dict[int, float] = field(default_factory=dict)
    # The prompt's token ids, for the rows the script was asked to give them for.
    prompt_ids: dict[int, list[int]] = field(default_factory=dict)
    report: dict[str, Any] = field(default_factory=dict)
    failure: str | None = None
    # The adapters the runtime said on stderr it selected (`evaluate.adapters_of`).
    adapters: list[dict[str, str]] = field(default_factory=list)
    # The failure is the adapter's: a software one, or none named on Linux.
    adapter_failure: bool = False


def _tail(text: str | bytes | None, limit: int = 2000) -> str:
    """The end of a child's stderr, as text: where a Python traceback says what went wrong."""
    if isinstance(text, bytes):
        text = text.decode("utf-8", "replace")
    return (text or "").strip()[-limit:]


GPU_IDLE = (
    "the GPU backend was asked for and the GPU reading (" + GPU_IDLE_READING + ") shows "
    "the {run} run did no GPU work: its scores came from somewhere else"
)
# Copies of each row still in question, in the third and last GPU run. More copies
# spread the run's few wrong scores over more calls: a process gets a few wrong
# rows however few rows it scores (row 253 of dv1 went wrong once in each of three
# processes of 12 copies).
GPU_COPIES_IN_LAST_RUN = 5
GPU_REPEAT = (
    "on the GPU every decision was scored twice, the second time in reverse order, and each "
    "row the two runs scored differently five more times in a third run, keeping the scores "
    "most of its seven readings gave, when no other did as often. The rule comes from macOS: "
    "through litert-lm's package there, which runs LiteRT's WebGPU accelerator, a few rows of "
    "300 got wrong scores in a run, at different rows each time and not repeated in any run "
    'measured (MEASUREMENTS.md, "The CPU and the GPU on a Mac"); the package runs the same '
    "WebGPU accelerator on Windows and Linux, and the rule is applied there as well. "
    "flutter_edge_ai on a Mac loads LiteRT's Metal accelerator, whose scores repeated but were "
    "not compared with these. The float twin was checked on the CPU backend. "
    "{rows} of {n} rows needed the third run"
)
GPU_NOT_SEEN = (
    "the GPU backend was asked for and nothing established that this process did GPU work in "
    "the {runs} run -- not the kernel on macOS, the GPU engine counters on Windows, or a "
    "hardware adapter named by the runtime on Linux: the numbers are the GPU backend's as asked "
    "for, not as observed"
)


def _gpu_refusal(run: ScoreRun, which: str) -> str | None:
    """Why the `which` GPU run's scores are not the GPU's, or None.

    A software adapter first, by name, then a reading that shows no GPU work.
    """
    if run.adapter_failure:
        # `run_script` has put the adapter first in the run's failure, with
        # whatever else failed after it.
        return f"the {which} GPU run: {run.failure}"
    if gpu_unused("gpu", run.report.get("device")):
        return GPU_IDLE.format(run=which)
    return None


def _bundle_activation_limit(report: dict[str, Any]) -> str | None:
    """What the GPU numbers are for, when the bundle alone would not get fp32 activations.

    The scoring script passes fp32 itself, as the text path does (`verify`); an
    app that loads the bundle without that override gets what the bundle declares.
    """
    unread = bundle_activation_error_of(report)
    if unread:
        return (
            "litetune passed fp32 activations on the GPU and could not read what the bundle "
            f"declares ({unread}), so whether an app that loads it without an override gets "
            "the same activations is not established"
        )
    declared = bundle_activation_of(report)
    if declared == "fp32":
        return None
    return (
        "litetune passed fp32 activations on the GPU; the bundle declares "
        + (f"{declared!r}" if declared else "none, and the runtime's default on a GPU is F16")
        + ". These numbers are for the bundle plus that override, not for the bundle as an app "
        "without it loads it -- `convert litertlm` writes the key"
    )


# Rows a batch of the reference takes on Apple's GPU, where larger batches paid.
MPS_ROW_BATCH = 64
REFERENCE_ON_MPS = (
    "the float reference ran on this Mac's GPU through MPS, and the runtime on LiteRT-LM: the "
    'two sides differ in hardware as well as in conversion. MEASUREMENTS.md, "The decision '
    'reference on MPS", has one decision measured both ways'
)


@dataclass
class ReferencePlacement:
    """Where the reference is asked to run, and what the report says about it."""

    # What the script is given: "mps", "cpu", or "auto" (CUDA when its own
    # torch reaches one, otherwise the CPU).
    device: str
    probe: envs.DeviceProbe
    memory: devices.MpsMemory | None = None
    limitations: list[str] = field(default_factory=list)


def place_reference(job: Any, events: EventStream) -> ReferencePlacement:
    """Ask the training environment's torch where the reference can run, as `evaluate` does.

    The probe (`envs.resolve_device`) with `LITETUNE_DEVICE` applied. On "mps"
    the run gets the memory policy `evaluate` gives its reference
    (`devices.prepare_mps`), and the policy's own limitations; a policy that
    cannot be applied puts the reference on the CPU and says so. A probe that
    could not answer leaves the choice to the script, and the report says that
    too. An environment that is not provisioned is not asked.
    """
    env = job.train_env
    if env.ready:
        probe = envs.resolve_device(env, events=events)
    else:
        detail = (
            f"no device probe was attempted: environment {env.name!r} is not provisioned at "
            f"{env.path}"
        )
        logger.warning("%s", detail)
        events.note(detail, environment=env.name)
        probe = envs.DeviceProbe(device=None, detail=detail, attempted=False)
    probe = devices.apply_device_setting(probe, job.device)
    if probe.device is None:
        return ReferencePlacement(
            "auto",
            probe,
            limitations=[
                f"{probe.detail}, so the reference script chose its device itself and reports "
                "it in its own report"
            ],
        )
    explained = (
        [probe.detail]
        if probe.cuda_build_without_a_device
        or probe.cpu_on_macos
        or probe.source == devices.DEVICE_VARIABLE
        else []
    )
    if probe.device != "mps":
        return ReferencePlacement(
            "cpu" if probe.device == "cpu" else "auto", probe, limitations=explained
        )
    try:
        memory = devices.prepare_mps(probe, os.environ)
    except devices.MpsMemoryRefused as exc:
        logger.error("the float reference is not run on MPS: %s", exc)
        return ReferencePlacement(
            "cpu", probe, limitations=[f"the float reference was not run on MPS: {exc}"]
        )
    events.note(memory.summary(), **{k: v for k, v in memory.variables.items() if v is not None})
    return ReferencePlacement("mps", probe, memory, limitations=list(memory.limitations))


def mps_ending(failure: str | None) -> str | None:
    """ "out of memory" or "a device fact" when torch says an MPS run could not go on."""
    if not failure:
        return None
    if devices.MPS_OOM_RE.search(failure):
        return "out of memory"
    if devices.MPS_DEVICE_FACT_RE.search(failure):
        return "a device fact"
    return None


def settle(runs: Sequence[dict[int, Any]], rows: Sequence[int]) -> tuple[dict[int, Any], list[int]]:
    """Per row, the scores most of `runs` gave, and the rows where that is not one value.

    A row settles on the scores at least two readings gave and no other gave as
    often; a tie, or no two readings alike, leaves it unresolved.
    """
    settled: dict[int, Any] = {}
    unresolved = []
    for i in rows:
        seen = [run[i] for run in runs if i in run]
        # One key for counting and for telling leaders apart: the JSON the
        # scores came in as.
        votes = Counter(json.dumps(a) for a in seen)
        top = max(votes.values(), default=0)
        leaders = [key for key, n in votes.items() if n == top]
        if top < 2 or len(leaders) > 1:
            unresolved.append(i)
        else:
            settled[i] = json.loads(leaders[0])
    return settled, unresolved


def _repeat_on_gpu(
    job: Any,
    spec: dict[str, Any],
    first: ScoreRun,
    n_rows: int,
    n_options: int,
    method: str,
    events: EventStream,
    readings: dict[str, Any] | None = None,
) -> dict[str, Any] | str:
    """Score every row a second time, in reverse order, and the rows the two runs differ
    on in a third run, `GPU_COPIES_IN_LAST_RUN` copies of each in a shuffled order.

    Replaces `first.scores` with the scores `settle` keeps. Returns what was done,
    or why it could not be: a run that failed, a run the kernel shows idle, or a
    row with no settled scores. The repeats take the mode the first run's
    self-check chose. A row's right scores repeated bit for bit in every run
    measured, and its wrong scores were never the same twice. The changed orders
    put rows after other rows where there are enough to differ; whether a wrong
    score depends on the row before it is not measured.
    """
    # Each run's reading as it returns, refused or not (`readings` is the caller's).
    readings = {} if readings is None else readings
    readings["devices"] = [first.report.get("device")]
    readings["observed"] = [gpu_observed("gpu", first.report.get("device"))]

    def took(run: ScoreRun) -> None:
        readings["devices"].append(run.report.get("device"))
        readings["observed"] = [gpu_observed("gpu", d) for d in readings["devices"]]

    again_spec = {**spec, "mode": first.report.get("mode") or spec["mode"]}
    events.note(f"runtime: scoring the {n_rows} rows again, on the GPU")
    second = run_script(
        job.runtime_env,
        ENGINE_SCRIPT,
        {**again_spec, "rows": list(reversed(spec["rows"]))},
        timeout=_engine_timeout(n_rows, n_options, method),
        auto_provision=False,
        events=events,
    )
    took(second)
    if second.adapter_failure:
        return str(_gpu_refusal(second, "second"))
    if second.failure or len(second.scores) < n_rows:
        return "the second GPU run left rows unscored: " + (
            second.failure or f"{n_rows - len(second.scores)} rows"
        )
    if (refused := _gpu_refusal(second, "second")) is not None:
        return refused
    observed = [gpu_observed("gpu", first.report.get("device"))]
    observed.append(gpu_observed("gpu", second.report.get("device")))
    devices = [first.report.get("device"), second.report.get("device")]
    differ = [i for i in range(n_rows) if second.scores.get(i) != first.scores.get(i)]
    runs: list[dict[int, Any]] = [first.scores, second.scores]
    if differ:
        events.note(f"runtime: {len(differ)} rows scored differently twice; a third GPU run")
        by_index = {r["index"]: r for r in spec["rows"]}
        copies = [
            {"index": n_rows * (c + 1) + i, "prompt": by_index[i]["prompt"]}
            for c in range(GPU_COPIES_IN_LAST_RUN)
            for i in differ
        ]
        # A fixed shuffle, so copies mostly follow other rows than in the first
        # two runs; with two rows in question some must follow the same one.
        random.Random(len(copies)).shuffle(copies)
        third = run_script(
            job.runtime_env,
            ENGINE_SCRIPT,
            {**again_spec, "rows": copies},
            timeout=_engine_timeout(len(copies), n_options, method),
            auto_provision=False,
            events=events,
        )
        took(third)
        if third.adapter_failure:
            return str(_gpu_refusal(third, "third"))
        if third.failure or any(c["index"] not in third.scores for c in copies):
            return "the third GPU run left rows unscored: " + (third.failure or "some rows")
        if (refused := _gpu_refusal(third, "third")) is not None:
            return refused
        observed.append(gpu_observed("gpu", third.report.get("device")))
        devices.append(third.report.get("device"))
        for c in range(GPU_COPIES_IN_LAST_RUN):
            runs.append({i: third.scores[n_rows * (c + 1) + i] for i in differ})
    settled, unresolved = settle(runs, differ)
    if unresolved:
        return (
            f"{len(unresolved)} rows got no settled score in three GPU runs (rows "
            f"{unresolved[:10]}): of the {2 + GPU_COPIES_IN_LAST_RUN} readings of each, no "
            "score was given by two and more often than any other"
        )
    first.scores.update(settled)
    return {
        "runs": 3 if differ else 2,
        # Engine row positions, 0 to n - 1, not held-out row numbers.
        "rows_rescored": len(differ),
        "engine_rows": differ[:50],
        "observed": observed,
        # Each run's reading, in run order: every run's scores take part in the
        # settled ones, so the run is observed only when each was.
        "devices": devices,
    }


def run_script(
    env: envs.StageEnv,
    source: str,
    spec: dict[str, Any],
    timeout: int,
    auto_provision: bool = True,
    events: EventStream | None = None,
    child_env: Mapping[str, str] | None = None,
) -> ScoreRun:
    """Write `source` and `spec`, run it in `env`, and read back what it wrote.

    `child_env` is added to the child's environment: the MPS memory policy of a
    reference that runs on Apple's GPU (`devices.prepare_mps`).
    """
    run = ScoreRun()
    if auto_provision:
        try:
            env.provision(events=events)
        except Exception as exc:  # noqa: BLE001 - a failed environment is a harness failure
            logger.exception("could not provision environment %r", env.name)
            run.failure = f"the {env.name} environment could not be provisioned: {exc}"
            return run
    with tempfile.TemporaryDirectory(prefix="litetune-decision-") as tmp:
        work = Path(tmp)
        script = work / "score.py"
        script.write_text(source, encoding="utf-8")
        out, report = work / "scores.jsonl", work / "report.json"
        spec_path = work / "spec.json"
        spec_path.write_text(
            json.dumps(
                {
                    # The verify run's cache folder for a CPU engine (`cpu_engine_cache`).
                    "cpu_cache_dir": cpu_cache_dir(),
                    **spec,
                    "out": str(out),
                    "report": str(report),
                }
            ),
            encoding="utf-8",
        )
        proc = None
        timed_out: str | bytes | None = None
        try:
            proc = env.run(["python", str(script), str(spec_path)], timeout=timeout, env=child_env)
        except subprocess.TimeoutExpired as expired:
            said = _tail(expired.stderr)
            timed_out = expired.stderr
            run.failure = f"no result after {timeout} s (timeout)" + (f": {said}" if said else "")
        except OSError as exc:
            run.failure = f"the script could not be started: {type(exc).__name__}: {exc}"
        if out.exists():
            for line in out.read_text(encoding="utf-8").splitlines():
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a line cut off by a kill
                if "error" in rec:
                    run.errors[rec["index"]] = str(rec["error"])
                elif "token_scores" in rec:
                    run.scores[rec["index"]] = rec["token_scores"]
                    if "ms" in rec:
                        run.ms[rec["index"]] = float(rec["ms"])
                if "prompt_ids" in rec:
                    run.prompt_ids[rec["index"]] = rec["prompt_ids"]
        if report.exists():
            try:
                run.report = json.loads(report.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                run.failure = run.failure or f"the script's report could not be read: {exc}"
        # A non-zero exit first: a script that died before its report says why
        # on stderr, and "wrote no report" alone would throw that away.
        if proc is not None and proc.returncode != 0 and run.failure is None:
            said = run.report.get("error") or _tail(proc.stderr)
            run.failure = f"the script exited {proc.returncode}: {said}"
        elif proc is not None and not report.exists() and run.failure is None:
            said = _tail(proc.stderr)
            run.failure = "the script wrote no report" + (f": {said}" if said else "")
        stderr = proc.stderr if proc is not None else timed_out
    run.adapters = adapters_of(stderr)
    # The script cannot read its own stderr, where the runtime names its adapter;
    # a timed-out run's report gets it from the stderr the kill kept.
    with_adapters(run.report.get("device"), stderr)
    if spec.get("backend") == "gpu":
        software = software_adapter(run.adapters)
        if software is not None:
            # Said first, whatever else failed: what ran, ran on the CPU.
            run.failure = software_adapter_refusal(software) + (
                f"; the run then failed: {run.failure}" if run.failure else ""
            )
            run.adapter_failure = True
        elif run.failure is None and proc is not None:
            run.failure = unnamed_adapter_refusal(run.adapters)
            run.adapter_failure = run.failure is not None
    return run


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------


def unique_lengths(cont_ids: Sequence[Sequence[int]]) -> list[int]:
    """Per option, the fewest leading ids no other option shares."""
    ks = []
    for i, ids in enumerate(cont_ids):
        k = 1
        while any(j != i and list(o[:k]) == list(ids[:k]) for j, o in enumerate(cont_ids)):
            k += 1
            if k > len(ids):
                raise ValueError(f"option {i}'s ids {list(ids)} are a prefix of another option's")
        ks.append(k)
    return ks


def summed(token_scores: Sequence[Sequence[float]], lengths: Sequence[int]) -> list[float]:
    """Each option's score: its first `lengths[j]` token log-probabilities, summed.

    Raises `ValueError` when an option has fewer token scores than its length:
    a shorter sum is a score for another target.
    """
    for j, (t, k) in enumerate(zip(token_scores, lengths, strict=True)):
        if len(t) < k:
            raise ValueError(f"option {j} has {len(t)} token score(s), and {k} are scored")
    return [math.fsum(t[:k]) for t, k in zip(token_scores, lengths, strict=True)]


def spread(total: int, count: int) -> list[int]:
    """`count` row indices out of `total`, evenly through them, in order.

    `prepare` keeps the source file's order within a split, and a file grouped
    by label would give its first rows to one or two options. Each index is the
    middle of its stretch of `total / count` rows, so the last stretch is
    sampled as the first is: 2 of 3 rows are 0 and 2, not 0 and 1.
    """
    count = min(count, total)
    return [((2 * i + 1) * total) // (2 * count) for i in range(count)]


def _not_finite(scores: dict[int, list[list[float]]]) -> int | None:
    """The first row holding a token score that is not a finite number, if any."""
    for index, per in sorted(scores.items()):
        if not all(isinstance(x, int | float) and math.isfinite(x) for t in per for x in t):
            return index
    return None


def _kl(p: Sequence[float], q: Sequence[float]) -> float:
    return math.fsum(
        a * (math.log(a) - math.log(max(b, 1e-300))) for a, b in zip(p, q, strict=True) if a > 0
    )


@dataclass(frozen=True)
class Answers:
    """One side's answers on a set of rows, at a calibration."""

    choice: tuple[int, ...]
    top: tuple[float, ...]
    probabilities: tuple[tuple[float, ...], ...]


def answers(scores: Sequence[Sequence[float]], temperature: float) -> Answers:
    probs = [calibration.softmax(row, temperature) for row in scores]
    return Answers(
        choice=tuple(calibration.argmax(row) for row in scores),
        top=tuple(max(p) for p in probs),
        probabilities=tuple(tuple(p) for p in probs),
    )


def outcome_metrics(
    side: Answers,
    targets: Sequence[int],
    fit: calibration.Fit,
    none_index: int | None,
    kind: str,
) -> dict[str, Any]:
    """Accuracy over in-scope rows, the majority answer, and for Choice the abstain rates."""
    in_scope = [i for i, t in enumerate(targets) if t != none_index]
    outside = [i for i, t in enumerate(targets) if t == none_index]
    correct = [side.choice[i] == targets[i] for i in in_scope]
    most = Counter(side.choice).most_common(1)[0]
    out: dict[str, Any] = {
        "rows": len(targets),
        "in_scope_rows": len(in_scope),
        "out_of_scope_rows": len(outside),
        "accuracy": sum(correct) / len(correct) if correct else None,
        "majority_answer": {"option": most[0], "share": most[1] / len(targets)},
    }
    if outside:
        out["out_of_scope_sent_to_none"] = sum(side.choice[i] == none_index for i in outside) / len(
            outside
        )
    if kind != "choice" or fit.rule is None:
        return out

    def answered(i: int) -> bool:
        return calibration.answers(side.top[i], side.choice[i] == none_index, fit.abstain_below)

    answered_in = [i for i in in_scope if answered(i)]
    wrong = sum(side.choice[i] != targets[i] for i in answered_in)
    out["coverage"] = len(answered_in) / len(in_scope) if in_scope else None
    out["answered"] = len(answered_in)
    out["error_on_answered"] = wrong / len(answered_in) if answered_in else None
    out["error_upper_bound_95"] = (
        calibration.upper_bound(wrong, len(answered_in)) if answered_in else None
    )
    out["error_lower_bound_95"] = (
        calibration.lower_bound(wrong, len(answered_in)) if answered_in else None
    )
    if outside:
        rejected = sum(not answered(i) for i in outside)
        out["out_of_scope_rejected"] = rejected / len(outside)
        out["out_of_scope_rejected_upper_bound_95"] = calibration.upper_bound(
            rejected, len(outside)
        )
    return out


def per_option(
    side: Answers,
    targets: Sequence[int],
    decision: Decision,
    none_index: int | None,
    fit: calibration.Fit,
) -> dict[str, dict[str, int]]:
    """Per listed option: its held-out rows, and on how many of them `side` answers it.

    Under a threshold, what the decider gives: the top option where the row does
    not abstain. Without one (`noul` and `score` never abstain; an uncertified
    error budget has none, and its check has failed) the top option.
    """
    thresholded = fit.rule is not None and fit.abstain_below is not None

    def gives(i: int, index: int) -> bool:
        if side.choice[i] != index:
            return False
        return not thresholded or calibration.answers(side.top[i], False, fit.abstain_below)

    out: dict[str, dict[str, int]] = {}
    for index, option in enumerate(decision.ids):
        if index == none_index:
            continue
        rows = [i for i, t in enumerate(targets) if t == index]
        out[option] = {"rows": len(rows), "correct": sum(gives(i, index) for i in rows)}
    return out


def unseen_options(counts: Mapping[str, Mapping[str, int]], heldout_rows: int) -> str | None:
    """A limitation naming the options the reference never answered rightly on held-out rows.

    Accuracy over every row can be high while an option with few rows is never
    answered rightly, and no gate reads options one by one. No rule says how
    many rows an option needs, so this is reported, not refused.
    """
    absent = [o for o, c in counts.items() if c["rows"] == 0]
    missed = [f"{o!r} ({c['rows']})" for o, c in counts.items() if c["rows"] and not c["correct"]]
    if not absent and not missed:
        return None
    said = []
    if missed:
        said.append(
            f"options the reference never answered rightly on the held-out rows whose target "
            f"they are, {', '.join(missed)} (their count in brackets): those rows count in the "
            "accuracy as errors or abstentions, and nothing shows the model giving that option"
        )
    if absent:
        said.append(
            f"{', '.join(repr(o) for o in absent)} "
            f"{'is' if len(absent) == 1 else 'are'} the target of no held-out row, so accuracy, "
            "agreement and the abstain rule are measured without "
            f"{'it' if len(absent) == 1 else 'them'}"
        )
    return (
        f"of the {heldout_rows} held-out rows: {'; and '.join(said)}. More rows of such an "
        "option, in training and in the held-out split, are what would show it"
    )


def section_payload(
    decision: Decision,
    fit: calibration.Fit,
    scored_lengths: Sequence[int],
    terminator: str,
    method: str,
) -> dict[str, Any]:
    """What the bundle carries in its `litetune.decision` section, for flutter_edge_ai to read.

    The decision as `tune` recorded it, then how its options were scored: each
    listed option's id followed by `terminator`, on its first `scored_lengths[i]`
    tokens (the shortest unique prefix, or the whole target where that prefix
    does not tokenise back to itself), the `none_option` last. The temperature
    and the threshold were fitted on exactly those scores, so a reader that
    tokenises the options differently is scoring something else. `method` is how
    the runtime scored them (`METHOD_REWIND` or `METHOD_FRESH_ENGINE`): a
    decider that rewinds where `fresh_engine` is written scores options on a
    state the runtime was never measured on.
    """
    return {
        **decision.as_dict(),
        "scoring": SCORING,
        "method": method,
        "terminator": terminator,
        "scored_lengths": list(scored_lengths),
        "temperature": fit.temperature,
        "abstain_rule": fit.rule,
        "abstain_below": fit.abstain_below,
    }


def decision_of_section(payload: dict[str, Any]) -> Decision:
    """The decision a section payload carries. Raises `DecisionError` naming what is wrong."""
    return decision_from(
        {key: value for key, value in payload.items() if key in CONTRACT_KEYS},
        "the decision section",
    )


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


@dataclass
class DecisionVerify:
    """Everything one decision verification needs from `verify`'s request."""

    model: Path
    reference: str
    heldout: Path
    calibration: Path | None
    float_twin: Path | None = None
    engine_rows: int = DEFAULT_ENGINE_ROWS
    threads: int = DEFAULT_THREADS
    backend: str = "cpu"
    # The family rule's `engine_per_prompt_reason`: option scoring rewinds
    # within one session, which no Engine of its own per prompt can make safe.
    engine_per_prompt_reason: str = ""
    # Set where that reason is the rule's `rewind_refused_reason` (LFM2.5's): its
    # generation keeps one Engine, and only scoring takes an Engine of its own.
    rewind_refused: bool = False
    # The family rule's `decision_twin_tolerance`, and why, for a family whose
    # float32 bundle is measured further from its model than `TWIN_TOLERANCE`.
    twin_tolerance: float = TWIN_TOLERANCE
    twin_tolerance_reason: str = ""
    # The family rule that claims the checkpoint, `None` for none. Only
    # `prepare.DECISION_FAMILY` has had the scoring method measured on it without
    # a float twin.
    family: str | None = None
    # What `verify` was asked that the decision path does not do: refused rather
    # than ignored, so a manifest never records a role or a limit nobody applied.
    reference_role: str = "float_twin"
    limit: int | None = None
    # The other verify flags given that do not apply here, by their CLI names.
    not_applicable: tuple[str, ...] = ()
    # Where the reference runs: the operator's LITETUNE_DEVICE ("auto" or
    # "cpu"); "auto" is CUDA when the training environment's torch reaches one.
    device: str = "auto"
    # A LITETUNE_DEVICE litetune does not accept, as `devices.device_setting` said.
    device_error: str | None = None
    # Why the reference's litetune.json could not be read, when it could not.
    record_error: str | None = None
    train_env: envs.StageEnv = envs.TRAIN
    runtime_env: envs.StageEnv = envs.RUNTIME
    auto_provision: bool = True
    # `verify --lora-file`: `model` is a base exported with LoRA slots
    # (`convert litertlm --lora-slots`), and this file is attached to every session the
    # runtime opens. `lora_rank` is the base's slot rank, read from its
    # `litetune.lora_base` section once the file has been checked against it.
    lora_file: Path | None = None
    lora_rank: int | None = None
    # Where the base's section is read: the environment litert-lm-builder is in.
    export_env: envs.StageEnv = envs.EXPORT


def _thinking_spec(model: str | Path) -> dict[str, Any]:
    """The reasoning setting the checkpoint was trained with, for a script that
    renders its prompts (`models.trained_thinking`): nothing for a family whose
    template is left to decide."""
    thinking = models.trained_thinking(str(model))
    return {} if thinking is None else {"enable_thinking": thinking}


def _lora_spec(job: DecisionVerify) -> dict[str, Any]:
    """What every engine spec adds for a LoRA file: nothing without one."""
    if job.lora_file is None:
        return {}
    return {"lora_file": str(Path(job.lora_file).absolute()), "lora_rank": job.lora_rank}


# The binding rule and its thresholds live with the runtime scripts, which
# generation also checks against (`evaluate.lora_unbound`).
LORA_EFFECT_REPEAT_FACTOR = _evaluate_lora.LORA_EFFECT_REPEAT_FACTOR
LORA_EFFECT_MIN_NATS = _evaluate_lora.LORA_EFFECT_MIN_NATS
_lora_unbound = _evaluate_lora.lora_unbound


LORA_CHECK = "the LoRA file matches the base and is bound"


@dataclass
class _State:
    checks: CheckSet = field(default_factory=lambda: CheckSet(name="verify:decision"))
    limitations: list[str] = field(default_factory=list)
    harness_failed: bool = False
    gate_failed: bool = False
    unchecked: bool = False

    def add(self, check: Check, events: EventStream, harness: bool = False) -> None:
        self.checks.add(check)
        events.check(check)
        if check.outcome is Outcome.FAILED:
            if harness:
                self.harness_failed = True
            else:
                self.gate_failed = True
        elif check.outcome is Outcome.UNCHECKED:
            self.unchecked = True


def verify_decision(
    job: DecisionVerify, record: dict[str, Any] | None, events: EventStream
) -> tuple[str, dict[str, Any]]:
    """Measure a decision checkpoint and its bundle. Returns (status, manifest fields).

    The status is one of `verify.Status`'s values; `verify` wraps the fields in
    its manifest. Raises nothing about the model.
    """
    state = _State()
    fields: dict[str, Any] = {"scorer": {"name": SCORER, "means": SCORER_MEANS}}

    def finish(status: str) -> tuple[str, dict[str, Any]]:
        fields["checks"] = state.checks.as_dict()
        fields["limitations"] = state.limitations
        return status, fields

    def refuse(name: str, detail: str, observed: Any = None) -> tuple[str, dict[str, Any]]:
        state.add(Check.failed(name, detail, observed=observed), events, harness=True)
        return finish("failed_harness")

    # -- what the checkpoint answers -------------------------------------------
    if job.record_error is not None:
        return refuse(
            ROWS_CHECK,
            f"the reference's litetune.json could not be read ({job.record_error}), so whether it "
            "is a decision checkpoint, and which decision it answers, is unknown",
        )
    if record is None or record.get("decision") is None:
        return refuse(
            ROWS_CHECK,
            "--calibration or --float-twin was given, but the reference records no decision. A "
            "decision checkpoint is one `tune --decision` trained; its litetune.json holds it",
        )
    if not isinstance(record.get("decision"), dict):
        return refuse(
            ROWS_CHECK,
            "the reference's litetune.json has a 'decision' that is not an object: "
            f"{json.dumps(record.get('decision'))[:200]}",
        )
    if job.reference_role != "float_twin":
        return refuse(
            ROWS_CHECK,
            f"--reference-role {job.reference_role}: a decision checkpoint is measured against "
            "itself in float32, the role float_twin; an untuned base answers a question it was "
            "never trained on",
        )
    if job.limit is not None:
        return refuse(
            ROWS_CHECK,
            "--limit does not apply to a decision checkpoint: the reference scores every held-out "
            "row, and --engine-rows sets how many the runtime scores",
        )
    if job.device_error is not None:
        return refuse(REFERENCE_CHECK, f"verification was not attempted: {job.device_error}")
    if job.not_applicable:
        return refuse(
            ROWS_CHECK,
            f"{', '.join(job.not_applicable)} do(es) not apply to a decision checkpoint, which is "
            "measured by option scoring in the prompt mode tune trained it in, against its own "
            "reference, and gated on their agreement; refused rather than ignored",
        )
    try:
        decision = decision_from(record["decision"], "the reference's litetune.json")
    except DecisionError as exc:
        return refuse(ROWS_CHECK, str(exc))
    if record.get("decision_sha256") != decision.digest():
        return refuse(
            ROWS_CHECK,
            "the reference's litetune.json records a decision whose digest is not its own: "
            f"{record.get('decision_sha256')} against {decision.digest()}. `tune --decision` "
            "records both; a record without its digest was not written by it",
        )
    fields["decision"] = {"decision": decision.as_dict(), "decision_sha256": decision.digest()}
    if decision.type != "choice":
        state.limitations.append(
            TYPE_LESS_MEASURED.format(kind=decision.type, measured=TYPE_MEASURED[decision.type])
        )
    if job.backend not in ("cpu", "gpu"):
        return refuse(
            RUNTIME_CHECK,
            f"--backend {job.backend}: option scoring runs on LiteRT-LM's CPU or GPU backend",
        )
    if job.backend == "gpu" and not gpu_read_here():
        return refuse(
            RUNTIME_CHECK,
            f"--backend gpu: option scoring on the GPU is read for GPU work on macOS, Windows "
            f"and Linux only, and this is {sys.platform}",
        )
    method = METHOD_FRESH_ENGINE if job.engine_per_prompt_reason else METHOD_REWIND
    if job.backend == "gpu" and method == METHOD_FRESH_ENGINE:
        # Its GPU work is on Engines opened and closed per option, whose kernel
        # time leaves with them: the reading would not show where the scores came
        # from, and the repeat rule was measured on one Engine that rewinds.
        return refuse(
            RUNTIME_CHECK,
            f"--backend gpu: this family scores each option on an Engine of its own (method "
            f"{METHOD_FRESH_ENGINE}), and option scoring on the GPU is measured only with one "
            "Engine that rewinds; use --backend cpu",
        )
    if method == METHOD_FRESH_ENGINE:
        state.limitations.append(
            (
                "this family's rule scores nothing by rewinding a session: "
                if job.rewind_refused
                else "this family's rule gives every prompt an Engine of its own: "
            )
            + f"{job.engine_per_prompt_reason}. Option scoring rewinds a session to the prompt "
            "for every option, so here each option is scored on an Engine and a session of "
            f"its own, never rewound (method {METHOD_FRESH_ENGINE}, which the section carries "
            "for the decider): an Engine load per option per decision, here and on a device. "
            "Creating an Engine took 1.17 s for a gemma-3-270m bundle on LiteRT-LM 0.18.0 "
            "(2026-10-16); this family's load time is not measured"
        )
    # The rewind method was measured against PyTorch on Gemma 3's caches:
    # mode `once` on 0.18.0 (2026-10-16), mode `plain` on 0.19.1, 0.20.0 and 0.21.0
    # (MEASUREMENTS.md, "On LiteRT-LM 0.21.0"). On another family only its own
    # float twin shows it holds.
    if job.family != DECISION_FAMILY:
        if job.float_twin is None:
            return refuse(
                TWIN_CHECK,
                f"this checkpoint's family is {job.family or 'one litetune has no rule for'}, "
                "and the runtime's option-scoring method was measured against PyTorch without "
                f"a float twin on {DECISION_FAMILY} only (2026-10-16). On another family a "
                "decision is verified with --float-twin, which checks the method on this "
                "checkpoint: convert litertlm with --recipe none as well and pass that file",
            )
        measured = DECISION_MEASURED_ONCE.get(job.family or "")
        if measured is None:
            state.limitations.append(
                f"decisions by option scoring have not been trained or measured on {job.family}; "
                "the float twin checks the runtime's method on this checkpoint, and nothing here "
                "measures how well the family answers such a question"
            )
        else:
            state.limitations.append(
                f"decisions by option scoring on {job.family} were trained and verified for one "
                f"task only: {' and '.join(measured)}, on an emotion question with six options "
                f"({decision_measured_when(job.family or '')}); the float twin checks the "
                "runtime's method on this checkpoint"
            )
    if job.twin_tolerance != TWIN_TOLERANCE:
        state.limitations.append(
            f"the float twin is held to {job.twin_tolerance} nats per token, not "
            f"{TWIN_TOLERANCE}: {job.twin_tolerance_reason}"
        )
    if job.calibration is None:
        return refuse(
            CALIBRATION_CHECK,
            "a decision checkpoint needs its calibration rows: pass --calibration with the "
            "calibration.jsonl `prepare` wrote beside the held-out split",
        )
    # Before the reference, which scores every row first and takes minutes.
    for flag, path in (("--model", job.model), ("--float-twin", job.float_twin)):
        if path is not None and not Path(path).is_file():
            return refuse(
                RUNTIME_CHECK,
                f"{flag} {path} is not a file; the runtime scores a converted .litertlm",
            )
    if job.lora_file is not None:
        checked = _check_lora(job, record, events)
        if isinstance(checked, Check):
            return refuse(checked.name, checked.detail, checked.observed)
        job.lora_rank, fields["lora"] = checked
    elif record.get("delivery") == "adapter":
        slotted = _check_not_slotted(job, events)
        if slotted is not None:
            return refuse(slotted.name, slotted.detail, slotted.observed)
    try:
        heldout = read_decision_rows(job.heldout, decision)
        calib = read_decision_rows(job.calibration, decision)
    except DecisionRowsError as exc:
        return refuse(ROWS_CHECK, str(exc))
    if hash_file(job.heldout) == hash_file(job.calibration):
        return refuse(
            CALIBRATION_CHECK,
            f"--calibration and --data are the same rows ({job.calibration}); a threshold fitted "
            "on the rows it is then measured on shows nothing about new ones",
        )
    trained = training_rows(job.reference, decision)
    if isinstance(trained, str):
        state.limitations.append(
            "whether the calibration and held-out rows are rows the checkpoint was trained on "
            f"was not checked: {trained}"
        )
    else:
        seen = {row_key(p) for p in trained.prompts}
        overlap = sum(row_key(p) in seen for p in calib.prompts)
        held_trained = sum(row_key(p) in seen for p in heldout.prompts)
        if held_trained:
            # Not refused: the held-out rows measure the conversion, both sides
            # on the same rows; their accuracy is what these rows inflate.
            state.limitations.append(
                f"{held_trained} of the {len(heldout.prompts)} held-out rows are rows the "
                f"checkpoint was trained on ({trained.path}): its accuracy on them is higher "
                "than on new rows, and the reference's and the runtime's alike"
            )
        if overlap:
            return refuse(
                CALIBRATION_CHECK,
                f"{overlap} of the {len(calib.prompts)} --calibration rows ({job.calibration}) "
                f"are rows the checkpoint was trained on ({trained.path}, which its tune run "
                "names): a model is surer on rows it was trained on, so a temperature and a "
                "threshold fitted on them say nothing about new ones. Pass the calibration.jsonl "
                "`prepare` wrote beside the training split",
                observed={"overlap": overlap, "training_data": str(trained.path)},
            )
    shared = len({row_key(p) for p in calib.prompts} & {row_key(p) for p in heldout.prompts})
    if shared:
        state.limitations.append(
            f"{shared} prompt(s) appear in both the calibration and the held-out rows; a "
            "dataset's own duplicates do this, and a split made by `prepare` from one file keeps "
            "every row on one side"
        )
    state.add(
        Check.passed(
            ROWS_CHECK,
            f"{len(calib.prompts)} calibration and {len(heldout.prompts)} held-out rows, each "
            f"the decision's prompt over {len(decision.ids)} options",
        ),
        events,
    )
    fields["data"] = {"heldout": heldout.as_dict(), "calibration": calib.as_dict()}
    none_index = decision.ids.index(decision.none_option) if decision.none_option else None
    # The scorers' terminator is the first token of the end of turn `tune`
    # recorded (`tune.turn_terminator`: the ids the chat template puts after an
    # assistant answer, and their text), as measured on Gemma 3, where it is
    # `<end_of_turn>` of `<end_of_turn>\n`. The reference reads that token's text
    # off the checkpoint's tokenizer, and the runtime scores the same text.
    turn = _recorded_turn(record.get("turn_terminator"))
    if isinstance(turn, str):
        return refuse(ROWS_CHECK, turn)
    turn_ids, turn_text = turn

    if job.engine_rows < 1:
        return refuse(
            RUNTIME_CHECK, f"engine_rows is {job.engine_rows}; the runtime has to score a row"
        )

    # The held-out rows the runtime scores, chosen now so that the reference
    # also returns their prompt's token ids.
    engine_rows = spread(len(heldout.prompts), job.engine_rows)
    calib_n = len(calib.prompts)

    # -- the reference -----------------------------------------------------------
    prompts = [*calib.prompts, *heldout.prompts]
    # Besides its first rows, the longest: a cache gone wrong past Gemma 3's
    # sliding window would not show on short ones.
    longest = max(range(len(prompts)), key=lambda i: len(prompts[i]))
    if job.auto_provision:
        # Before the device probe, which asks the environment's own torch.
        try:
            job.train_env.provision(events=events)
        except Exception as exc:  # noqa: BLE001 - a failed environment is a harness failure
            logger.exception("could not provision environment %r", job.train_env.name)
            return refuse(
                REFERENCE_CHECK,
                f"the {job.train_env.name} environment could not be provisioned: {exc}",
            )
    placed = place_reference(job, events)
    state.limitations.extend(placed.limitations)
    # `attempted` beside the probe's own record: an environment never asked and a
    # probe that could not answer both have no device.
    fields["harness"] = {
        "reference_device_probe": {**placed.probe.as_dict(), "attempted": placed.probe.attempted}
    }
    if placed.memory is not None:
        fields["harness"]["reference_mps_memory"] = placed.memory.as_dict()

    def score_reference(device: str, memory: devices.MpsMemory | None) -> ScoreRun:
        events.note(
            f"reference: scoring {len(decision.ids)} options on {len(prompts)} rows"
            + (" on Apple's GPU (MPS)" if device == "mps" else "")
        )
        return run_script(
            job.train_env,
            REFERENCE_SCRIPT,
            {
                "model": job.reference,
                "rows": [{"index": i, "prompt": p} for i, p in enumerate(prompts)],
                "options": list(decision.ids),
                "turn_ids": turn_ids,
                "turn_text": turn_text,
                "check_indices": [longest],
                "ids_for": [calib_n + i for i in engine_rows],
                # The rows the float twin is compared on, scored alone with no
                # cache: the twin's 1e-3 then measures the bundle, not batching.
                "alone_for": [calib_n + i for i in engine_rows[:PROBE_ROWS]],
                "device": device,
                # Bigger batches on the GPU, where they paid: MEASUREMENTS.md,
                # "The decision reference on MPS".
                **({"row_batch": MPS_ROW_BATCH} if device == "mps" else {}),
                **_thinking_spec(job.reference),
                **_auto_model(job.reference),
            },
            timeout=STARTUP_TIMEOUT_S + REFERENCE_ROW_TIMEOUT_S * len(prompts),
            auto_provision=False,
            events=events,
            child_env=memory.child_env if memory is not None else None,
        )

    ref = score_reference(placed.device, placed.memory)
    if placed.memory is not None:
        mismatch = devices.environment_mismatch(
            placed.memory, ref.report.get("mps_environment"), "reference script"
        )
        if mismatch:
            state.limitations.append(mismatch)
        ending = mps_ending(ref.failure)
        if ending is not None:
            # What the CPU always did before the reference ran on MPS: a Mac
            # short of memory for this model, or a torch without an operation
            # it needs, still gets a reference, more slowly.
            said = (
                devices.mps_oom_advice(placed.memory)
                if ending == "out of memory"
                else "torch's MPS backend could not run an operation the reference needs"
            )
            logger.warning("the float reference stopped on MPS (%s); scoring it on the CPU", ending)
            fields["harness"]["reference_on_mps"] = {
                "failure": ref.failure,
                "report": {k: v for k, v in ref.report.items() if k != "cont_ids"},
            }
            state.limitations.append(
                f"the float reference stopped on MPS ({ending}) and was scored again on the CPU. "
                f"On MPS: {said}"
            )
            ref = score_reference("cpu", None)
    fields["harness"]["reference"] = {k: v for k, v in ref.report.items() if k != "cont_ids"}
    if ref.report.get("device") == "mps":
        state.limitations.append(REFERENCE_ON_MPS)
    missing = [i for i in range(len(prompts)) if i not in ref.scores]
    if ref.failure or missing:
        return refuse(
            REFERENCE_CHECK,
            ref.failure or f"{len(missing)} of {len(prompts)} rows have no reference scores",
        )
    unusable = _not_finite(ref.scores)
    if unusable is not None:
        return refuse(REFERENCE_CHECK, f"row {unusable} has a reference score that is not finite")
    terminator = ref.report.get("terminator")
    if not isinstance(terminator, str) or not terminator or not turn_text.startswith(terminator):
        return refuse(
            REFERENCE_CHECK,
            f"the reference reported {terminator!r} as the first token of the recorded end of "
            f"turn {turn_text!r}, which it does not begin with",
        )
    cont_ids = ref.report.get("cont_ids")
    try:
        ks = unique_lengths(cont_ids or [])
    except ValueError as exc:
        return refuse(REFERENCE_CHECK, str(exc))
    if len(ks) != len(decision.ids):
        return refuse(REFERENCE_CHECK, "the reference reported no tokenisation of the options")
    row_batch = ref.report.get("row_batch")
    batching = f", {row_batch} rows at a time" if isinstance(row_batch, int) else ""
    fell_back = ref.report.get("batch_trial")
    if fell_back:
        # Slower, not wrong: said here so a sixfold slowdown has a reason.
        batching += f"; batching fell back to one row at a time ({fell_back})"
    state.add(
        Check.passed(
            REFERENCE_CHECK,
            f"{len(prompts)} rows on {ref.report.get('device')}, "
            f"{ref.report.get('cache_variant')} scoring{batching}",
        ),
        events,
    )

    # -- the runtime ---------------------------------------------------------------
    # Before the calibration: the runtime decides how many tokens each option is
    # scored on. A unique prefix that does not tokenise back to its own ids is
    # scored in full there, and then on both sides, so that the calibration, the
    # comparison and the section all describe the scores an application gets.
    n_engine = len(engine_rows)
    engine_prompts = [heldout.prompts[i] for i in engine_rows]
    events.note(f"runtime: scoring {len(decision.ids)} options on {n_engine} held-out rows")
    # The CPU threads every LiteRT-LM CPU run here uses: one on a CPU with SME2
    # or one whose answer could not be read (`devices.runtime_cpu_threads`),
    # whatever --threads asked. The float twin always runs on the CPU; a GPU
    # run takes no thread count and is given none.
    cpu = devices.runtime_cpu_threads(job.threads)
    on_cpu = job.backend == "cpu"
    engine_spec = {
        "model": str(job.model),
        "rows": [{"index": i, "prompt": p} for i, p in enumerate(engine_prompts)],
        "options": list(decision.ids),
        "terminator": terminator,
        "threads": cpu.used if on_cpu else None,
        "targets": "unique",
        "mode": "auto",
        "method": method,
        "backend": job.backend,
        **_lora_spec(job),
        **_thinking_spec(job.reference),
    }
    eng = run_script(
        job.runtime_env,
        ENGINE_SCRIPT,
        engine_spec,
        timeout=_engine_timeout(n_engine, len(decision.ids), method),
        auto_provision=job.auto_provision,
        events=events,
    )
    fields["harness"]["runtime"] = {
        k: v for k, v in eng.report.items() if k not in ("cont_ids", "k", "scored_lengths")
    }
    fields["harness"]["runtime_cpu_threads"] = cpu.as_dict() if on_cpu else None
    if on_cpu and (threads_said := cpu.limitation("the runtime's option scoring")):
        state.limitations.append(threads_said)
    if "selfcheck" in eng.report:
        fields["decision"]["selfcheck"] = eng.report["selfcheck"]
    missing = [i for i in range(n_engine) if i not in eng.scores]
    if job.backend == "gpu" and eng.adapter_failure:
        # Before every other refusal: what this run did, it did on the CPU.
        return refuse(RUNTIME_CHECK, str(_gpu_refusal(eng, "first")))
    if eng.failure or missing:
        detail = eng.failure or (
            f"{len(missing)} of {n_engine} rows have no runtime scores"
            + (f": {next(iter(eng.errors.values()))}" if eng.errors else "")
        )
        return refuse(RUNTIME_CHECK, detail)
    if job.lora_file is not None and (unbound := _lora_unbound(eng.report, "the runtime")):
        return refuse(LORA_CHECK, unbound)
    mode = eng.report.get("mode")
    if eng.report.get("method") != method:
        return refuse(
            RUNTIME_CHECK,
            f"the runtime scored by method {eng.report.get('method')!r}, and {method!r} was "
            "asked for: the scores would describe another decider",
        )
    if eng.report.get("cont_ids") != cont_ids or eng.report.get("k") != ks:
        return refuse(
            TARGETS_CHECK,
            "the runtime tokenises the options differently from the reference, so the two sides "
            "would score different targets",
            observed={"reference_k": ks, "runtime_k": eng.report.get("k")},
        )
    lengths = eng.report.get("scored_lengths")
    if (
        not isinstance(lengths, list)
        or len(lengths) != len(ks)
        or any(not k <= n <= len(c) for k, n, c in zip(ks, lengths, cont_ids or [], strict=False))
    ):
        return refuse(TARGETS_CHECK, f"the runtime reported unusable scored lengths: {lengths}")
    # After the first run's method and targets are checked: a run refused on
    # those does not cost two more on the GPU.
    if job.backend == "gpu":
        if (refused := _gpu_refusal(eng, "first")) is not None:
            return refuse(RUNTIME_CHECK, refused)
        # Filled as each repeat returns, so a refused repeat still records every
        # run's reading and whether it was observed.
        readings: dict[str, Any] = {}
        repeated = _repeat_on_gpu(
            job, engine_spec, eng, n_engine, len(decision.ids), method, events, readings
        )
        if isinstance(repeated, str):
            fields["harness"]["gpu_repeat"] = {"refused": repeated, **readings}
            return refuse(RUNTIME_CHECK, repeated)
        fields["harness"]["gpu_repeat"] = repeated
        state.limitations.append(GPU_REPEAT.format(rows=repeated["rows_rescored"], n=n_engine))
        unseen = [
            n
            for n, seen in zip(("first", "second", "third"), repeated["observed"], strict=False)
            if not seen
        ]
        if unseen:
            state.limitations.append(GPU_NOT_SEEN.format(runs=" and ".join(unseen)))
        for n, device in enumerate(repeated.get("devices", [eng.report.get("device")]), 1):
            selected = adapter_selected_note("gpu", device)
            if selected is not None:
                state.limitations.append(f"run {n}: {selected}")
        activation = _bundle_activation_limit(eng.report)
        if activation:
            state.limitations.append(activation)
    mismatched = eng.report.get("mismatches") or []
    fields["decision"].update({"k": ks, "scored_lengths": lengths, "option_tokens": cont_ids})
    state.add(
        Check.passed(
            TARGETS_CHECK,
            f"both sides tokenise all {len(ks)} options alike and score {sum(lengths)} tokens per "
            "decision"
            + (
                f"; {len(mismatched)} option(s) whose unique prefix does not tokenise back to its "
                "own ids are scored in full on both sides"
                if mismatched
                else ""
            ),
            observed={"k": ks, "scored_lengths": lengths, "mismatches": mismatched},
        ),
        events,
    )
    state.add(
        Check.passed(
            RUNTIME_CHECK,
            f"{n_engine} rows by method {method!r} in mode {mode!r}, picked by the runtime "
            f"self-check ({(eng.report.get('selfcheck') or {}).get('verdict')})",
            observed=eng.report.get("selfcheck"),
        ),
        events,
    )
    # The same prompt on both sides: the reference's ids, as its chat template
    # renders them, against what the runtime's session reads -- the ids it puts
    # first on a first turn (`session_prefix`: the BOS, for a bundle whose
    # metadata has a start token), then the rendering's. Which of the two
    # writes a BOS differs by family: Gemma 3's template prints it and LiteRT-LM
    # hands its template none, so the session adds it; Qwen's tokenizers have
    # none (`bos_token` null in Qwen3-0.6B's and Qwen2.5-0.5B-Instruct's
    # tokenizer_config.json). An empty render, a BOS on one side only, a second
    # BOS or another tokenisation of the text would otherwise show only as
    # disagreement, if at all.
    prefix = eng.report.get("session_prefix")
    if not isinstance(prefix, list) or not all(
        isinstance(i, int) and not isinstance(i, bool) for i in prefix
    ):
        return refuse(
            PROMPT_CHECK,
            "the runtime did not report the ids its session puts before the prompt "
            f"(session_prefix: {json.dumps(prefix)[:100]}), so its prompt cannot be compared "
            "with the reference's",
        )
    differing = [
        j
        for j, i in enumerate(engine_rows)
        if eng.prompt_ids.get(j) is None
        or ref.prompt_ids.get(calib_n + i) != [*prefix, *eng.prompt_ids[j]]
    ]
    if differing:
        j = differing[0]
        want, got = ref.prompt_ids.get(calib_n + engine_rows[j]), eng.prompt_ids.get(j)
        return refuse(
            PROMPT_CHECK,
            f"on {len(differing)} of {n_engine} rows the runtime's prompt is not the "
            f"reference's. First, held-out row {engine_rows[j]}: the reference's "
            f"{_ids_text(want)}, the runtime's session prefix {prefix} and then "
            f"{_ids_text(got)}",
        )
    fields["decision"]["session_prefix"] = prefix
    state.add(
        Check.passed(
            PROMPT_CHECK,
            f"on all {n_engine} rows the runtime's prompt ids, after "
            + (f"the ids {prefix} its session puts first" if prefix else "nothing put first")
            + ", are the reference's",
        ),
        events,
    )
    try:
        ref_scores = [summed(ref.scores[i], lengths) for i in range(len(prompts))]
    except ValueError as exc:
        return refuse(REFERENCE_CHECK, f"the reference scored too few tokens: {exc}")
    try:
        eng_scores = [summed(eng.scores[i], lengths) for i in range(n_engine)]
    except ValueError as exc:
        return refuse(RUNTIME_CHECK, f"the runtime scored too few tokens: {exc}")
    calib_scores, held_scores = ref_scores[:calib_n], ref_scores[calib_n:]

    # -- the calibration --------------------------------------------------------
    uncertified: str | None = None
    try:
        fit = calibration.fit(decision.type, calib_scores, calib.targets, none_index)
    except calibration.NoCertifiedThreshold as exc:
        # The model and its calibration rows, not the harness: a failed gate. The
        # fit without a threshold carries on, so the runtime and the float twin are
        # still measured and the manifest still carries the section bundle reads.
        fit, uncertified = exc.fit, str(exc)
    except calibration.CalibrationError as exc:
        return refuse(CALIBRATION_CHECK, str(exc))
    state.add(
        Check.passed(
            CALIBRATION_CHECK,
            f"temperature {fit.temperature:.4f}"
            + (
                f", abstain below {calibration.threshold_text(fit.abstain_below)} ({fit.rule})"
                if fit.rule is not None and fit.abstain_below is not None
                else ""
            ),
            observed=fit.as_dict(),
        ),
        events,
    )
    # The note says the threshold is certified; an uncertified fit has none.
    if fit.rule == calibration.C1 and uncertified is None:
        state.limitations.append(calibration.C1_NOTE)
    if fit.temperature_note is not None:
        state.limitations.append(fit.temperature_note)
    cert = fit.certification
    if uncertified is not None:
        state.add(
            Check.failed(CERTIFY_CHECK, uncertified, observed=fit.as_dict().get("certification")),
            events,
        )
    elif fit.rule == calibration.C1 and cert is not None and fit.abstain_below is not None:
        where = (
            "every one of them answered, so no row abstains on its top probability: the "
            "threshold is 0, the candidate after the lowest observed top probability, which "
            "answers the same certification rows"
            if cert.every_row
            else f"at or above {calibration.threshold_text(fit.abstain_below)}"
        )
        state.add(
            Check.passed(
                CERTIFY_CHECK,
                f"{cert.errors} errors on the {cert.answered} of the {cert.rows} certification "
                f"rows that can answer, {where}; the "
                f"{1 - calibration.CERTIFY_DELTA:.0%} upper bound "
                f"{calibration.upper_bound(cert.errors, cert.answered):.4f} is within the "
                f"{calibration.ERROR_BUDGET} budget (fixed-sequence test from the median, "
                + (
                    f"temperature {fit.temperature:g} in place of one fitted on the "
                    if fit.temperature_note
                    else "temperature fitted on "
                )
                + f"{fit.temperature_rows} other rows)",
                observed=fit.as_dict().get("certification"),
            ),
            events,
        )
    if fit.rule == calibration.C2 and fit.out_of_scope_rows < THIN_OUT_OF_SCOPE:
        state.limitations.append(
            f"the calibration rows hold {fit.out_of_scope_rows} out-of-scope row(s); with fewer "
            f"than {THIN_OUT_OF_SCOPE}, the rejection rule lets none of them be answered, so the "
            "most confidently misread one sets the threshold"
        )
    payload = section_payload(decision, fit, lengths, terminator, method)
    fields["decision"].update(
        {
            "fit": fit.as_dict(),
            "section": {
                "name": SECTION_NAME,
                "payload": payload,
                "bytes": len(payload_bytes(payload)),
            },
        }
    )
    ref_answers = answers(held_scores, fit.temperature)
    ref_metrics = outcome_metrics(ref_answers, heldout.targets, fit, none_index, decision.type)
    ref_metrics["per_option"] = per_option(ref_answers, heldout.targets, decision, none_index, fit)
    fields["measurements"] = {"reference": ref_metrics}
    unanswered = unseen_options(ref_metrics["per_option"], len(heldout.prompts))
    if unanswered is not None:
        state.limitations.append(unanswered)

    # -- does the rule hold on held-out rows? (Choice) ----------------------------
    # Without a certified threshold there is no rule to hold: its check has failed.
    if decision.type == "choice" and fit.rule is not None and fit.abstain_below is not None:
        state.add(_rule_check(fit, ref_metrics), events)

    # -- runtime against reference, on the same rows -------------------------------
    sub_ref = answers([held_scores[i] for i in engine_rows], fit.temperature)
    sub_eng = answers(eng_scores, fit.temperature)
    targets = tuple(heldout.targets[i] for i in engine_rows)
    agree = sum(a == b for a, b in zip(sub_ref.choice, sub_eng.choice, strict=True)) / n_engine
    # What the application returns: the option, or an abstention. A runtime
    # that keeps the reference's top option but crosses the threshold the other
    # way gives another answer, which the top option alone does not show.
    given_ref = [_given(sub_ref, i, fit, none_index) for i in range(n_engine)]
    given_eng = [_given(sub_eng, i, fit, none_index) for i in range(n_engine)]
    answer_agree: float | None = (
        sum(a == b for a, b in zip(given_ref, given_eng, strict=True)) / n_engine
    )
    # Without a certified threshold every row would abstain on both sides, and
    # the answers would agree trivially: only the top option is compared.
    if fit.rule == calibration.C1 and fit.abstain_below is None:
        answer_agree = None
    fields[ROWS_FIELD] = lambda: decision_rows(
        decision, heldout, engine_rows, ref_answers, sub_eng, fit, none_index
    )
    kl = [_kl(p, q) for p, q in zip(sub_ref.probabilities, sub_eng.probabilities, strict=True)]
    in_scope = [i for i, t in enumerate(targets) if t != none_index]
    ms = [eng.ms[i] for i in range(n_engine)]
    fields["measurements"]["candidate"] = outcome_metrics(
        sub_eng, targets, fit, none_index, decision.type
    )
    # In the shape the generative path records, so `bundle` reads the runtime
    # and the CPU these numbers were taken on the same way.
    # Every GPU run's scores take part in the settled ones (`_repeat_on_gpu`).
    run_devices = (fields["harness"].get("gpu_repeat") or {}).get(
        "devices", [eng.report.get("device")]
    )
    every_run_observed = all(gpu_observed(job.backend, d) for d in run_devices)
    fields["measurements"]["candidate"]["engine"] = {
        "engine": "litert-lm",
        "backend": job.backend,
        # Whether the GPU work was read (`evaluate.gpu_observed`) in every run;
        # False on the CPU.
        "backend_observed": every_run_observed,
        # The run's evidence only when every run's reading showed the GPU; each
        # run's own beside it, in run order.
        "gpu_evidence": gpu_evidence(job.backend, run_devices[0]) if every_run_observed else None,
        "gpu_luids": (windows_luid_times(run_devices[0]) or None if every_run_observed else None),
        "adapter_selected": all(adapter_selected(job.backend, d) for d in run_devices),
        # Why a run's reading could not be tied to its adapter, from every run
        # whose scores took part, each one's beside it.
        "gpu_unbound": "; ".join(
            f"run {n}: {why}"
            for n, why in enumerate((gpu_unbound(job.backend, d) for d in run_devices), 1)
            if why
        )
        or None,
        "gpu_unbound_by_run": [gpu_unbound(job.backend, d) for d in run_devices],
        "adapter_selected_note_by_run": [
            adapter_selected_note(job.backend, d) for d in run_devices
        ],
        "gpu_evidence_by_run": [gpu_evidence(job.backend, d) for d in run_devices],
        "adapter_selected_by_run": [adapter_selected(job.backend, d) for d in run_devices],
        "runtime_version": (eng.report.get("runtime") or {}).get("litert-lm"),
        "cpu": {"model": eng.report.get("cpu")},
        "threads": cpu.used if on_cpu else None,
        "threads_requested": job.threads if on_cpu else None,
        "threads_reason": cpu.reason if on_cpu else None,
    }
    fields["measurements"]["reference_on_runtime_rows"] = outcome_metrics(
        sub_ref, targets, fit, none_index, decision.type
    )
    fields["quality"] = {
        "available": True,
        "rows": n_engine,
        "argmax_agreement": agree,
        "answer_agreement": answer_agree,
        "mean_kl": math.fsum(kl) / len(kl),
        "max_kl": max(kl),
        "accuracy_difference": (
            paired_difference(
                [sub_eng.choice[i] == targets[i] for i in in_scope],
                [sub_ref.choice[i] == targets[i] for i in in_scope],
            ).as_dict()
            if in_scope
            else None
        ),
    }
    if in_scope:
        # Reference minus runtime, the sign every conversion cost has.
        loud = resolved_cost_limitation(
            paired_difference(
                [sub_ref.choice[i] == targets[i] for i in in_scope],
                [sub_eng.choice[i] == targets[i] for i in in_scope],
            ),
            candidate="the runtime",
            metric="decision accuracy",
        )
        if loud is not None:
            state.limitations.append(loud)
    # Mode `once` re-prefills the prompt's last token; `plain` scores right after
    # the prefill (`decision_scripts`, `decide`).
    reprefill = ", the re-prefill of mode 'once'" if mode == "once" else ""
    fields["cost"] = {
        "measures": (
            f"per decision: the session's prefill{reprefill}, and every option's scoring; "
            "not rendering or tokenising the prompt"
            if method == METHOD_REWIND
            else "per decision, for every option: an Engine load, a session, the prompt's "
            f"prefill{reprefill} and the option's scoring; not rendering or tokenising the "
            "prompt"
        ),
        "method": method,
        "ms_per_decision_median": statistics.median(ms),
        "ms_per_decision_max": max(ms),
        "options": len(decision.ids),
        "scored_tokens_per_decision": sum(lengths),
        "mode": mode,
        # The first run's times. On the GPU the threads do not apply, and the CPU
        # model is not what computed.
        "backend": job.backend,
        "threads": cpu.used if on_cpu else None,
        "threads_requested": job.threads if on_cpu else None,
        "threads_reason": cpu.reason if on_cpu else None,
        "cpu": eng.report.get("cpu") if on_cpu else None,
        "runtime": eng.report.get("runtime"),
        "rows": n_engine,
    }
    worst = agree if answer_agree is None else min(agree, answer_agree)
    compared = (
        "; no threshold was certified, so answers with abstentions were not compared"
        if answer_agree is None
        else f" and its answer, abstentions included, on {answer_agree:.4f}"
    )
    state.add(
        (Check.passed if worst >= AGREEMENT_FLOOR else Check.failed)(
            AGREEMENT_CHECK,
            f"the runtime's top option is the reference's on {agree:.4f} of {n_engine} rows"
            f"{compared} (refused below {AGREEMENT_FLOOR}); mean KL "
            f"{fields['quality']['mean_kl']:.2e}",
            observed={"argmax": agree, "answer": answer_agree, "rows": n_engine},
        ),
        events,
    )
    if n_engine < len(heldout.prompts):
        state.limitations.append(
            f"the runtime scored {n_engine} of the {len(heldout.prompts)} held-out rows, spread "
            "evenly through the file; the reference scored them all. Runtime accuracy and "
            "agreement are on those rows"
        )
    state.limitations.append(TEMPERATURE_CARRIED)

    # -- the float twin -----------------------------------------------------------------
    runtime_version = (eng.report.get("runtime") or {}).get("litert-lm")
    if job.float_twin is None:
        if runtime_version == MEASURED_RUNTIME and mode == "plain":
            state.limitations.append(NO_TWIN)
        elif runtime_version == MEASURED_RUNTIME:
            state.add(
                Check.unchecked(
                    TWIN_CHECK,
                    f"the self-check picked mode {mode!r} on litert-lm {MEASURED_RUNTIME}, where "
                    "the measured method is 'plain', and no --float-twin was given to show which "
                    "is right on this build",
                ),
                events,
            )
        else:
            state.add(
                Check.unchecked(
                    TWIN_CHECK,
                    f"the runtime is litert-lm {runtime_version}, not {MEASURED_RUNTIME}, on which "
                    "the method was measured against PyTorch, and no --float-twin was given to "
                    "measure it on this one",
                ),
                events,
            )
    else:
        state.add(
            _twin_check(
                job,
                decision,
                terminator,
                heldout,
                engine_rows,
                calib_n,
                ref,
                mode,
                method,
                events,
                cpu,
                state.limitations,
            ),
            events,
            harness=True,
        )

    # A gate that failed outranks a check that could not run, as everywhere
    # (`checks.worst`). A failed harness check outranks the gate: the only one that
    # can sit beside a gate's result is the float twin's, which runs the same
    # option scoring on the unconverted model, and when it disagrees with the
    # reference the runtime's scores the gate read are not established either.
    if state.harness_failed:
        return finish("failed_harness")
    if state.gate_failed:
        return finish("failed_gate")
    if state.unchecked:
        return finish("inconclusive")
    return finish("passed")


def row_key(prompt: str) -> str:
    """A decision row as `prepare` keys a split (`prepare.content_key`, which has no picture or
    clip for a decision): its prompt with the whitespace collapsed."""
    return collapse_whitespace(prompt)


def training_rows(reference: str, decision: Decision) -> DecisionRows | str:
    """The rows the checkpoint at `reference` was trained on, or why they cannot be read.

    `tune` writes its report, `tune.json`, into its --output-dir, and the
    checkpoint into `model/` there; the report's `request.data` is the training
    file, absolute since litetune 0.12 (`TuneRequest.as_dict`). Rows are compared
    as `prepare` keys a split, by the prompt with its whitespace collapsed, so a
    copy of the training file under another name is caught too. The file is read
    as it is now: the report records its path, not its digest.
    """
    model = Path(reference)
    if not model.is_dir():
        return f"the reference {reference} is not a local folder, so no tune run names its data"
    report = model.resolve().parent / "tune.json"
    try:
        loaded = json.loads(report.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return (
            f"{report} is missing: `tune` writes it into its --output-dir, beside the `model/` "
            "folder --reference names, and it names the training data"
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return f"{report} could not be read: {type(exc).__name__}: {exc}"
    if not isinstance(loaded, dict):
        return f"{report} is not a JSON object"
    request = loaded.get("request")
    data = request.get("data") if isinstance(request, dict) else None
    if not isinstance(data, str) or not data:
        return f"{report} names no training data (request.data)"
    if not Path(data).is_absolute():
        # Written by a `tune` before 0.12, relative to wherever it ran.
        return (
            f"{report} names its training data by a relative path, {data}, and the directory "
            "tune ran in is not recorded"
        )
    # The digest `tune` took of the file when it trained (`checkpoint_manifest`,
    # in `train_config.json` beside `tune.json`): a file `prepare` wrote again
    # since then holds other rows under the same name.
    config = report.parent / "train_config.json"
    try:
        recorded = json.loads(config.read_text(encoding="utf-8"))
        then = recorded["checkpoint"]["manifest"]["data_sha256"]
    except FileNotFoundError:
        return f"{config} is missing, so the training file cannot be shown to be the one trained on"
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError) as exc:
        return (
            f"{config} records no digest of the training data ({type(exc).__name__}: {exc}), so "
            "the training file cannot be shown to be the one trained on"
        )
    try:
        now = hash_file(Path(data))
    except (OSError, ValueError) as exc:
        return f"the training data {report} names could not be read: {type(exc).__name__}: {exc}"
    if now != then:
        return (
            f"the training data {data} has changed since tune trained on it (sha256 "
            f"{str(then).split(':')[-1][:16]} then, {now.split(':')[-1][:16]} now): `prepare` "
            "wrote it again, or it was edited"
        )
    try:
        return read_decision_rows(Path(data), decision)
    except (DecisionRowsError, ValueError) as exc:
        return f"the training data {report} names could not be read as the decision's rows: {exc}"


def _recorded_turn(recorded: Any) -> tuple[list[int], str] | str:
    """The end of turn `tune` recorded, as (ids, text), or why it cannot be scored with."""
    if not isinstance(recorded, dict):
        return (
            "the checkpoint records no end of turn in the shape `tune` writes ({ids, source, "
            f"text}}), got {json.dumps(recorded)[:200]}; option scoring scores each option "
            "followed by the first token of the turn's end, and nothing else says which it is"
        )
    ids, text, source = recorded.get("ids"), recorded.get("text"), recorded.get("source")
    if source != "chat_template":
        return (
            f"`tune` took this checkpoint's end of turn from {source!r}, not from its chat "
            "template; a decision is trained and scored through the template's turn, and the "
            "token that closes it is what each option is scored with"
        )
    if (
        not isinstance(ids, list)
        or not ids
        or not all(isinstance(i, int) and not isinstance(i, bool) for i in ids)
        or not isinstance(text, str)
        or not text
    ):
        return (
            "the checkpoint's recorded end of turn has no ids or no text: "
            f"{json.dumps(recorded)[:200]}"
        )
    return list(ids), text


def _engine_timeout(rows: int, options: int, method: str) -> int:
    """Seconds for the runtime script: start-up, the self-check's loads, and every row's."""
    if method == METHOD_FRESH_ENGINE:
        per_row = ENGINE_ROW_TIMEOUT_S + ENGINE_LOAD_TIMEOUT_S * options
        loads = SELFCHECK_LOADS + LORA_PROBE_LOADS
        return STARTUP_TIMEOUT_S + ENGINE_LOAD_TIMEOUT_S * loads + per_row * rows
    return STARTUP_TIMEOUT_S + ENGINE_ROW_TIMEOUT_S * rows


def _ids_text(ids: list[int] | None) -> str:
    if ids is None:
        return "no ids"
    return f"{len(ids)} ids, {ids[:6]}{' ...' if len(ids) > 6 else ''}"


def decision_rows(
    decision: Decision,
    heldout: DecisionRows,
    engine_rows: Sequence[int],
    reference: Answers,
    runtime: Answers,
    fit: calibration.Fit,
    none_index: int | None,
) -> list[dict[str, Any]]:
    """Every held-out row as `verify --dump-rows` writes it (`verify_rows`).

    `reference` answers every held-out row, `runtime` the `engine_rows` only, in
    that order; a row the runtime did not score has `candidate: null`. Each side
    names its top option, the answer an application is given (`_given`: `null`
    where it abstains), `top_correct` (the top option is the target, what
    `outcome_metrics` counts as accuracy on an in-scope row) and `correct`, the
    application's outcome:
    - an in-scope row (`in_scope`: its target is not the none option) is correct
      when the answer is the target, so an abstention there is not;
    - an out-of-scope row is correct when the answer is an abstention or the
      none option -- with a fitted rule exactly the rows `outcome_metrics`
      counts in `out_of_scope_rejected`, without one those in
      `out_of_scope_sent_to_none`.
    """
    scored_at = {row: j for j, row in enumerate(engine_rows)}

    def side(answers: Answers, j: int, expected: int) -> dict[str, Any]:
        given = _given(answers, j, fit, none_index)
        if expected == none_index:
            correct = given is None or given == none_index
        else:
            correct = given == expected
        return {
            "top_option": decision.ids[answers.choice[j]],
            "top_probability": answers.top[j],
            "answer": decision.ids[given] if given is not None else None,
            "top_correct": answers.choice[j] == expected,
            "correct": correct,
        }

    out: list[dict[str, Any]] = []
    for i, (prompt, expected) in enumerate(zip(heldout.prompts, heldout.targets, strict=True)):
        ref = side(reference, i, expected)
        j = scored_at.get(i)
        cand = side(runtime, j, expected) if j is not None else None
        out.append(
            {
                "index": i,
                "prompt": prompt,
                "target": decision.ids[expected],
                "in_scope": expected != none_index,
                "candidate": cand,
                "reference": ref,
                "same_answer": cand["answer"] == ref["answer"] if cand is not None else None,
                "same_verdict": cand["correct"] == ref["correct"] if cand is not None else None,
                "candidate_wrong": (not cand["correct"]) if cand is not None else None,
            }
        )
    return out


def _given(side: Answers, i: int, fit: calibration.Fit, none_index: int | None) -> int | None:
    """The answer row `i` gets: its top option, or `None` where it abstains."""
    if fit.rule is None:
        return side.choice[i]
    forced = side.choice[i] == none_index
    return side.choice[i] if calibration.answers(side.top[i], forced, fit.abstain_below) else None


def _rule_check(fit: calibration.Fit, held: dict[str, Any]) -> Check:
    """Whether the held-out rows clearly contradict the rule the threshold was fitted by.

    Under either rule, a threshold that answers no in-scope held-out row fails:
    the rejection rule alone is met by a decider that abstains on everything.
    """
    if not held.get("in_scope_rows"):
        return Check.unchecked(
            RULE_CHECK, "the held-out rows have no in-scope row to measure answers on"
        )
    if not held.get("answered"):
        return Check.failed(
            RULE_CHECK,
            f"the model abstained on every one of the {held['in_scope_rows']} in-scope held-out "
            "rows at the fitted threshold: as calibrated, it would answer nothing",
            observed=held,
        )
    if fit.rule == calibration.C2 and held.get("out_of_scope_rows"):
        bound = held["out_of_scope_rejected_upper_bound_95"]
        detail = (
            f"{held['out_of_scope_rejected']:.4f} of {held['out_of_scope_rows']} out-of-scope "
            f"rows rejected; the 95 % upper bound {bound:.4f} against the "
            f"{calibration.REJECT_TARGET} target"
        )
        ok = bound >= calibration.REJECT_TARGET
    elif fit.rule == calibration.C1:
        # The threshold was certified on calibration rows; this asks only whether
        # the held-out rows contradict it, as they would if they differed from the
        # calibration rows. Passing means only that the held-out rows show no
        # evidence against the budget; it is not a second certificate.
        bound = held["error_lower_bound_95"]
        detail = (
            f"{held['error_on_answered']:.4f} error on {held['answered']} answered rows; the 95 % "
            f"lower bound {bound:.4f} against the {calibration.ERROR_BUDGET} budget"
        )
        ok = bound <= calibration.ERROR_BUDGET
        if not ok:
            detail += (
                ". The threshold was certified on the calibration rows, so held-out rows that "
                "err this clearly more suggest the two splits differ, or that this is one of "
                "the cases the 95 % allows"
            )
    else:
        return Check.unchecked(
            RULE_CHECK, "the held-out rows have no out-of-scope row to measure rejection on"
        )
    return (Check.passed if ok else Check.failed)(RULE_CHECK, detail, observed=held)


def _twin_check(
    job: DecisionVerify,
    decision: Decision,
    terminator: str,
    heldout: DecisionRows,
    engine_rows: Sequence[int],
    calib_n: int,
    ref: ScoreRun,
    mode: str | None,
    method: str,
    events: EventStream,
    cpu: devices.CpuThreads,
    limitations: list[str],
) -> Check:
    """The float twin's per-token scores against the reference's, on a few of the runtime's rows.

    The twin runs on the CPU on `cpu`'s threads whatever the main run's
    backend, and says so in `limitations` once it has run when those are not
    the threads asked for.
    """
    rows = list(engine_rows[:PROBE_ROWS])
    n = len(rows)
    twin = run_script(
        job.runtime_env,
        ENGINE_SCRIPT,
        {
            "model": str(job.float_twin),
            "rows": [{"index": j, "prompt": heldout.prompts[i]} for j, i in enumerate(rows)],
            "options": list(decision.ids),
            "terminator": terminator,
            "threads": cpu.used,
            "targets": "full",
            "mode": mode or "auto",
            "method": method,
            **_lora_spec(job),
            **_thinking_spec(job.reference),
        },
        timeout=_engine_timeout(n, len(decision.ids), method),
        auto_provision=False,
        events=events,
    )
    if said := cpu.limitation("the float twin's option scoring"):
        limitations.append(said)
    # A run that failed reports no probe, so its failure is named before binding.
    if twin.failure or len(twin.scores) < n:
        said = twin.failure or (
            "the float twin left rows unscored"
            + (f": {next(iter(twin.errors.values()))}" if twin.errors else "")
        )
        return Check.failed(TWIN_CHECK, said)
    if job.lora_file is not None and (unbound := _lora_unbound(twin.report, "the float twin")):
        return Check.failed(TWIN_CHECK, unbound)
    unusable = _not_finite(twin.scores)
    if unusable is not None:
        return Check.failed(TWIN_CHECK, f"row {unusable} has a twin score that is not finite")
    worst = 0.0
    for j, i in enumerate(rows):
        for a, b in zip(twin.scores[j], ref.scores[calib_n + i], strict=True):
            if len(a) != len(b):
                return Check.failed(TWIN_CHECK, "the float twin scored targets of another length")
            worst = max(worst, max(abs(x - y) for x, y in zip(a, b, strict=True)))
    detail = (
        f"largest per-token difference {worst:.2e} nats on {n} rows, every option, in mode "
        f"{mode!r} (refused above {job.twin_tolerance})"
    )
    observed = {"max_abs_token": worst, "rows": n, "mode": mode, "cpu_threads": cpu.as_dict()}
    return (Check.passed if worst <= job.twin_tolerance else Check.failed)(
        TWIN_CHECK, detail, observed=observed
    )


def _check_not_slotted(job: DecisionVerify, events: EventStream) -> Check | None:
    """Why `job.model` cannot be verified without `--lora-file`, or None when it can.

    Asked when the reference records delivery `adapter`. A base with LoRA slots
    and no file attached runs with every slot zero-filled: the base model,
    scored against a reference that holds the adapter. A merged export of the
    same checkpoint carries no `litetune.lora_base` section and is measured as
    any merged model is.
    """
    from litetune import lora, lora_export

    try:
        if job.auto_provision:
            job.export_env.provision(events=events)
        base = lora_export.read_base_section(Path(job.model), env=job.export_env)
    except (ValueError, OSError) as exc:  # LoraError is a ValueError
        return Check.failed(
            LORA_CHECK,
            f"the reference was tuned with --delivery adapter, and whether --model {job.model} "
            f"carries LoRA slots could not be read: {exc}",
        )
    if base is None:
        return None
    return Check.failed(
        LORA_CHECK,
        f"--model {job.model} carries a {lora.BASE_SECTION_NAME} section, and no --lora-file "
        "was given: the base would run with every LoRA slot zero-filled and be measured "
        "against a reference that holds the adapter. Pass the adapter's file with --lora-file",
    )


def _check_lora(
    job: DecisionVerify, record: Mapping[str, Any], events: EventStream
) -> Check | tuple[int, dict[str, Any]]:
    """The base's slot rank and the manifest's `lora` record, or why the file cannot be measured.

    The runtime checks only each tensor's byte size and zero-fills an input the
    file has no tensor for, so the file is checked here against the base's own
    `litetune.lora_base` section: every slot, its shape, the rank, the lineage.
    The float twin, a `--recipe none` export of the same base, must carry the
    same slots. And the reference must be the checkpoint `tune --delivery
    adapter` wrote: the base and the adapter merged in float32, the function the
    base computes with this file attached.
    """
    from litetune import lora, lora_export

    assert job.lora_file is not None
    lora_file = Path(job.lora_file)
    if job.backend != "cpu":
        return Check.failed(
            LORA_CHECK,
            f"--backend {job.backend} with --lora-file: session-level LoRA has been measured on "
            "LiteRT-LM's CPU backend only",
        )
    if record.get("delivery") != "adapter":
        return Check.failed(
            LORA_CHECK,
            f"the reference records delivery {record.get('delivery', 'merged')!r}: a LoRA file "
            "is measured against the checkpoint `tune --delivery adapter` wrote, the base and "
            "the adapter merged in float32",
        )
    try:
        if job.auto_provision:
            job.export_env.provision(events=events)
        base = lora_export.read_base_section(Path(job.model), env=job.export_env)
        adapter = lora.read_adapter(lora_file)
        twin = (
            lora_export.read_base_section(Path(job.float_twin), env=job.export_env)
            if job.float_twin is not None
            else None
        )
    except (lora.LoraError, OSError, ValueError) as exc:
        return Check.failed(LORA_CHECK, str(exc))
    if base is None:
        return Check.failed(
            LORA_CHECK,
            f"--model {job.model} carries no {lora.BASE_SECTION_NAME} section: with --lora-file "
            "it must be a base `convert litertlm --lora-slots` exported",
        )
    problems = lora.check_adapter_file(adapter, base)
    # The file must be written from the very adapter the reference merged,
    # or the reference describes another model than the one scored.
    merged = record.get("adapter_sha256")
    source = (adapter.metadata or {}).get("source_sha256")
    if merged is None:
        problems.append(
            "the reference's litetune.json records no adapter_sha256, so which adapter it "
            "merged is unknown; `tune --delivery adapter` records it"
        )
    if source is None:
        problems.append(
            "the LoRA file records no source_sha256, so which PEFT adapter it was written from "
            "is unknown; `convert litertlm --for-base` records it"
        )
    if merged is not None and source is not None and merged != source:
        problems.append(
            f"the LoRA file was written from the PEFT adapter {source}, and the reference "
            f"merged {merged}"
        )
    if job.float_twin is not None:
        if twin is None:
            problems.append(f"the float twin carries no {lora.BASE_SECTION_NAME} section")
        else:
            for key in ("slots_digest", "lineage_id", "rank"):
                if twin.get(key) != base.get(key):
                    problems.append(f"the float twin's {key} is not the base's")
            if lora.has_mlp_slots(twin) != lora.has_mlp_slots(base):
                # Since MLP slots became convert's default, a twin exported
                # before meets a base exported after, or the other way round.
                problems.append(
                    "the float twin has "
                    + ("MLP slots" if lora.has_mlp_slots(twin) else "attention slots only")
                    + " and the base "
                    + ("MLP slots" if lora.has_mlp_slots(base) else "attention slots only")
                    + ": export both with the same --lora-slot-targets (MLP slots are the default)"
                )
            if twin.get("recipe") != "none":
                problems.append(f"the float twin's recipe is {twin.get('recipe')!r}, not none")
    if lora.has_mlp_slots(base) and job.float_twin is None:
        # MLP slots rest on undocumented runtime behaviour (`lora.MLP_SLOT_OFFSETS`).
        # A runtime that stopped binding them would zero-fill them and still
        # answer -- as the attention-only model. The float twin's per-token
        # comparison with the reference is what shows they were bound.
        problems.append(
            "the base has MLP slots, which LiteRT-LM binds by undocumented behaviour: pass "
            "--float-twin (the --recipe none export of the same base) so that the runtime is "
            "shown to bind them on this checkpoint"
        )
    if problems:
        return Check.failed(LORA_CHECK, "; ".join(problems[:5]), observed={"problems": problems})
    meta = adapter.metadata or {}
    return int(base["rank"]), {
        "file": str(lora_file),
        "sha256": hash_file(lora_file),
        "bytes": adapter.size,
        "rank_trained": meta.get("rank_trained"),
        "rank_slots": base["rank"],
        "base": base,
        "adapter": {k: v for k, v in meta.items() if k != "decision"},
    }


# -- a LoRA file on a generative checkpoint -------------------------------------------
#
# `verify --lora-file` on a checkpoint that records no decision measures the
# generated answers as every other generative verify does, with the file on
# every conversation and session. What that comparison cannot show is how the
# file reached the runtime: a file the runtime zero-filled answers as the base,
# and an MLP slot it did not bind answers as the attention half. So the first
# few held-out prompts are also scored the way the decision path scores its
# options, each on every one of those rows' expected completions: on the base
# with the file (the binding probe, `_lora_unbound`) and on the float twin with
# the file against the float32 reference, token by token, each row on its own
# completion cut to `GENERATION_PROBE_CHARS`. --float-twin is required: the twin
# with the file computes the merged function, in decode as in prefill, or it
# does not.

GENERATION_PROBE_ROWS = 4
# A target longer than this is cut. A choice that bounds the reference's cost
# (every row scores every target); not measured against whole replies.
GENERATION_PROBE_CHARS = 240
LORA_FUNCTION_CHECK = "the base with the LoRA file computes the reference's function"


def generation_probe_targets(
    prompts: Sequence[str], targets: Sequence[str | None]
) -> tuple[list[str], list[str], list[int]]:
    """The probe's prompts, its targets, and for each prompt the index of its own target.

    The first `GENERATION_PROBE_ROWS` rows with an expected text; each target cut to
    `GENERATION_PROBE_CHARS` and kept once, so two rows with one answer share it.
    """
    rows: list[str] = []
    options: list[str] = []
    own: list[int] = []
    for prompt, target in zip(prompts, targets, strict=True):
        if len(rows) == GENERATION_PROBE_ROWS:
            break
        if not isinstance(target, str) or not target.strip():
            continue
        rows.append(prompt)
        cut = target[:GENERATION_PROBE_CHARS]
        if cut not in options:
            options.append(cut)
        own.append(options.index(cut))
    return rows, options, own


def _scored_every_row(run: ScoreRun, n_rows: int, n_options: int) -> str | None:
    """Why `run` does not hold a finite score list for every option of every row, or None."""
    missing = [j for j in range(n_rows) if j not in run.scores]
    if missing:
        return f"{len(missing)} of {n_rows} probe rows have no scores" + (
            f": {next(iter(run.errors.values()))}" if run.errors else ""
        )
    short = [j for j in range(n_rows) if len(run.scores[j]) != n_options]
    if short:
        return (
            f"probe row {short[0]} has {len(run.scores[short[0]])} scored targets, not {n_options}"
        )
    bad = _not_finite({j: run.scores[j] for j in range(n_rows)})
    if bad is not None:
        return f"probe row {bad} has a score that is not finite"
    return None


def verify_lora_generation(
    job: DecisionVerify,
    record: dict[str, Any],
    prompts: Sequence[str],
    targets: Sequence[str | None],
    events: EventStream,
) -> tuple[list[Check], dict[str, Any], int | None, list[str]]:
    """The LoRA checks of a generative `verify --lora-file`: the checks, the manifest's
    `lora` fields, the base's slot rank (None when a check failed first) and limitations.

    `prompts` are the held-out prompts as text: the probe opens text sessions, so a
    row's picture or clip is not sent; `targets` each row's expected completion.
    """
    checks: list[Check] = []
    limitations: list[str] = []
    for flag, path in (("--model", job.model), ("--float-twin", job.float_twin)):
        if path is not None and not Path(path).is_file():
            return [Check.failed(LORA_CHECK, f"{flag} {path} is not a file")], {}, None, limitations
    # The file against the base's section, the reference's record and the twin's
    # slots; refuses a backend other than the CPU.
    checked = _check_lora(job, record, events)
    if isinstance(checked, Check):
        return [checked], {}, None, limitations
    rank, fields = checked
    job.lora_rank = rank
    if job.float_twin is None:
        # The binding probe prefills one token and scores the rest by decode, which on
        # a family whose session puts a start token first still prefills that token
        # with the file. The twin with the file against the reference scores every
        # target token by decode on every family, so it is what shows a runtime that
        # dropped the file in decode (MEASUREMENTS.md, "Every task through a file").
        return (
            [
                Check.failed(
                    LORA_FUNCTION_CHECK,
                    "--lora-file on a checkpoint without a decision needs --float-twin, the "
                    "--recipe none export of the same base: comparing it, with the file, to the "
                    "reference token by token is what shows the file is applied in decode",
                )
            ],
            fields,
            None,
            limitations,
        )
    rows, options, own = generation_probe_targets(prompts, targets)
    if not rows:
        return (
            [
                Check.failed(
                    LORA_FUNCTION_CHECK,
                    "no held-out row carries a prompt and its expected completion: a "
                    "`completion`, or a `target` `prepare` writes as one (text, a call in the "
                    "family's spelling, a schema row's JSON), which the probe scores",
                )
            ],
            fields,
            rank,
            limitations,
        )
    turn = _recorded_turn(record.get("turn_terminator"))
    if isinstance(turn, str):
        return [Check.failed(LORA_FUNCTION_CHECK, turn)], fields, rank, limitations
    turn_ids, turn_text = turn
    method = METHOD_FRESH_ENGINE if job.engine_per_prompt_reason else METHOD_REWIND
    cpu = devices.runtime_cpu_threads(job.threads)
    if said := cpu.limitation("the LoRA file's probe"):
        limitations.append(said)
    n, k = len(rows), len(options)
    events.note(f"LoRA file: scoring {k} targets on {n} held-out rows")
    ref = run_script(
        job.train_env,
        REFERENCE_SCRIPT,
        {
            "model": job.reference,
            "rows": [{"index": j, "prompt": p} for j, p in enumerate(rows)],
            "options": options,
            "turn_ids": turn_ids,
            "turn_text": turn_text,
            "check_indices": [0],
            "ids_for": list(range(n)),
            "alone_for": list(range(n)),
            "device": "cpu",
            **_thinking_spec(job.reference),
            **_auto_model(job.reference),
        },
        timeout=STARTUP_TIMEOUT_S + REFERENCE_ROW_TIMEOUT_S * n * k,
        auto_provision=job.auto_provision,
        events=events,
    )
    said = ref.failure or _scored_every_row(ref, n, k)
    if said:
        return (
            [Check.failed(LORA_FUNCTION_CHECK, f"the reference: {said}")],
            fields,
            rank,
            limitations,
        )
    terminator = ref.report.get("terminator")
    if not isinstance(terminator, str) or not terminator:
        return (
            [Check.failed(LORA_FUNCTION_CHECK, "the reference reported no end-of-turn token")],
            fields,
            rank,
            limitations,
        )

    def engine(model: Path, label: str) -> ScoreRun | str:
        run = run_script(
            job.runtime_env,
            ENGINE_SCRIPT,
            {
                "model": str(model),
                "rows": [{"index": j, "prompt": p} for j, p in enumerate(rows)],
                "options": options,
                "terminator": terminator,
                "threads": cpu.used,
                "targets": "full",
                "mode": "auto",
                "method": method,
                "backend": "cpu",
                **_lora_spec(job),
                **_thinking_spec(job.reference),
            },
            timeout=_engine_timeout(n, k, method),
            auto_provision=job.auto_provision,
            events=events,
        )
        said = run.failure or _scored_every_row(run, n, k)
        if said:
            return f"{label}: {said}"
        if run.report.get("cont_ids") != ref.report.get("cont_ids"):
            return (
                f"{label} tokenises the targets otherwise than the reference, so their "
                "per-token scores do not compare"
            )
        return run

    candidate = engine(Path(job.model), "the runtime")
    if isinstance(candidate, str):
        return [Check.failed(LORA_CHECK, candidate)], fields, rank, limitations
    if unbound := _lora_unbound(candidate.report, "the runtime"):
        return [Check.failed(LORA_CHECK, unbound)], fields, rank, limitations
    probe = candidate.report.get("lora") or {}
    fields["probe"] = {
        "rows": n,
        "targets": k,
        "effect_nats": probe.get("effect_nats"),
        "repeat_nats": probe.get("repeat_nats"),
    }
    checks.append(
        Check.passed(
            LORA_CHECK,
            f"the file matches the base's slots and lineage, and moved the probe by "
            f"{probe.get('effect_nats')} nats against {probe.get('repeat_nats')} between two "
            "runs without it, in a text session",
            observed=fields["probe"],
        )
    )
    assert job.float_twin is not None
    if job.twin_tolerance != TWIN_TOLERANCE:
        limitations.append(
            f"the float twin is held to {job.twin_tolerance} nats per token, not "
            f"{TWIN_TOLERANCE}"
            + (f": {job.twin_tolerance_reason}" if job.twin_tolerance_reason else "")
        )
    twin = engine(Path(job.float_twin), "the float twin")
    if isinstance(twin, str):
        checks.append(Check.failed(LORA_FUNCTION_CHECK, twin))
        return checks, fields, rank, limitations
    if unbound := _lora_unbound(twin.report, "the float twin"):
        checks.append(Check.failed(LORA_FUNCTION_CHECK, unbound))
        return checks, fields, rank, limitations
    worst = 0.0
    for j in range(n):
        a, b = twin.scores[j][own[j]], ref.scores[j][own[j]]
        if not a or len(a) != len(b):
            checks.append(
                Check.failed(
                    LORA_FUNCTION_CHECK,
                    f"the float twin scored row {j}'s completion on {len(a)} tokens and the "
                    f"reference on {len(b)}",
                )
            )
            return checks, fields, rank, limitations
        for x, y in zip(a, b, strict=True):
            d = abs(x - y)
            # Not `max`: a NaN would compare false and be dropped.
            if not d <= worst:
                worst = d if d == d else math.inf
    fields["twin"] = {"max_abs_token": worst, "rows": n}
    detail = (
        f"the float twin with the file against the reference: largest per-token difference "
        f"{worst:.2e} nats, each of {n} rows on its own completion (refused above "
        f"{job.twin_tolerance})"
    )
    checks.append(
        (Check.passed if worst <= job.twin_tolerance else Check.failed)(
            LORA_FUNCTION_CHECK, detail, observed=fields["twin"]
        )
    )
    return checks, fields, rank, limitations
