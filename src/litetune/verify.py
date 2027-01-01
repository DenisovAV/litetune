"""`verify`: what did conversion cost?

Runs standalone -- no job spec, no run directory, no prior stage, on an artifact
litetune did not produce. Given a `.litertlm` file, a float reference and a
held-out split, it produces a manifest from which the release decision can be
reconstructed months later.

The order of operations is the design:

1. read the held-out split (its content, not its path, identifies it)
2. generate with the candidate
3. run the label-free liveness tier on it -- and stop here if it does not pass,
   because every comparison after this point would be over output whose
   production is not established
4. only then generate with the reference, and run the same tier on *it*: a
   reference that did not generate makes the comparison invalid, which is a
   harness result and not a verdict about the candidate
5. refuse the comparison outright if the two sides were not measured the same
   way -- prompt mode, decoding, split
6. score both, and report training gain and conversion cost as separate
   quantities or as explicitly unavailable

Statuses distinguish "the model is bad" from "we could not tell". A run with no
labelled data is `unmeasured`, never `passed`: the liveness tier once passed a
model scoring nine times worse than its own base, so it can establish that a
model is alive and can never establish that it is right.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sys
import traceback
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any

from litetune import (
    devices,
    envs,
    litertlm_source,
    llm_audio,
    llm_images,
    llm_npu,
    llm_npu_verify,
    llm_video,
    metrics,
    models,
    onnx_convert,
    onnx_mobius,
    onnx_own_layout,
    onnx_verify,
    structured,
    verify_rows,
)
from litetune.checks import Check, CheckSet, Outcome, guard
from litetune.decision_verify import DEFAULT_ENGINE_ROWS, DEFAULT_THREADS
from litetune.declarations import digest_matches, read_declarations, recorded_digest
from litetune.devices import DEVICE_VARIABLE, DeviceSettingError, device_setting
from litetune.embedding_models import named
from litetune.embedding_tune import DIRECTION as EMBEDDING_DIRECTION
from litetune.embedding_tune import model_dir_hint
from litetune.evaluate import (
    AUDIO_BACKEND,
    BATCH_KILLED,
    DEFAULT_MAX_TOKENS,
    GENERATION_SETTINGS_NOT_APPLIED,
    GPU_IDLE_READING,
    GREEDY,
    UNKNOWN_BACKEND,
    DataError,
    DecodeConfig,
    GenerationBackend,
    HuggingFaceBackend,
    LiteRtLmBackend,
    MeasurementPoint,
    Split,
    backend_established,
    cpu_engine_cache,
    device_mismatch,
    evaluate,
    harness_mismatch,
    load_split,
)
from litetune.events import EventStream
from litetune.export import GPU_ACTIVATION
from litetune.liveness import (
    DEFAULT_THRESHOLDS,
    LivenessResult,
    LivenessThresholds,
    SkippedCheck,
    divergence_check,
    ends_with_terminator,
    exit_status_check,
    liveness_tier,
    unterminated_count,
)
from litetune.llm_images import MediaRef
from litetune.metrics import (
    REASONING_BLOCKS,
    SCORERS,
    Difference,
    Proportion,
    QualityMetrics,
    ToolCall,
    Unavailable,
    agreement,
    carries_reasoning,
    exact_mcnemar_p,
    paired_difference,
    read_row_target,
    reasoning_unclosed,
    resolved_cost_limitation,
    rows_short_of,
    runtime_calls,
    score_parsed,
    strip_reasoning,
    terminators_trimmed,
)
from litetune.models import (
    identify,
    read_training_record,
    renders_declarations_for,
    wire_format_for,
)
from litetune.prompt_mode import (
    PromptMode,
    PromptModeConflict,
    PromptModeDecision,
    parse_prompt_mode,
    resolve_prompt_mode,
)
from litetune.rendering import RENDERING_CHECK, RenderingObserver, RenderingProbe
from litetune.toolpath import (
    DISAGREEING_MODES,
    GRAMMAR_HELPED,
    GRAMMAR_HURT,
    ToolPathBackend,
    ToolPathRow,
)

logger = logging.getLogger(__name__)

MANIFEST_SCHEMA = "litetune.verify/1"


# The one measurement that answers the caveat below: litert-lm's own GPU
# backend, *and only when the run established that it ran there* -- see
# `evaluate.BACKEND_OBSERVED`. Silencing it on the strength of a flag would
# turn a request into the sentence "measured on the gpu backend of litert-lm",
# which is the claim this file exists to avoid making.
#
# Not any accelerator -- an NPU is a third executor and predicts the
# GPU no better than the CPU does -- and deliberately not a torch `cuda` device
# either. `evaluate.py` warns that `backend` holds two vocabularies under one
# key, a torch device and a litert-lm flag, overlapping only at `cpu`; a
# transformers run on cuda has told you least of all about litert-lm's on-device
# text executor, which is what the caveat below is about.
GPU_MEASURED = ("litert-lm", "gpu")
# Below this the interval swamps what the tool exists to measure: at n=200 the
# Wald half-width on a 0.91 proportion is ±0.0398, against a measured recipe
# effect of 0.024. At n=64 it is ±0.0703, which is where three conclusions were
# drawn and later overturned. This is a warning, not a gate -- a small split is
# still worth running, as long as nobody reads a difference off it.
MIN_HELDOUT_EXAMPLES = 200

# A baseline at or below this scores so close to zero that any improvement over
# it is expected by construction rather than evidence.
NEAR_ZERO = 0.05

UNMEASURED_REASON = (
    "no labelled held-out data was supplied: quality is unmeasured, which is not the same as "
    "verified. The liveness tier establishes only that the model is alive -- a run scoring nine "
    "times worse than its own base passed every check in it."
)


# The VLA scorer (`vla_verify.SCORER`): the converted policy's actions against the float
# policy's, offline and in closed-loop simulation. Named here rather than imported because
# `vla_verify` imports this module; a test pins the two equal.
VLA_SCORER = "action"


class Status(str, Enum):
    PASSED = "passed"
    FAILED_SMOKE = "failed_smoke"
    FAILED_GATE = "failed_gate"
    INCONCLUSIVE = "inconclusive"
    FAILED_HARNESS = "failed_harness"
    # Not a pass. The run completed and the quantity in question was never
    # established -- either quality was not measured at all, or it was
    # measured and could not be attributed to a cause.
    UNMEASURED = "unmeasured"
    ERROR = "error"


# Exit codes keep "could not check" distinguishable from "failed" at the shell,
# which is the whole thesis of this tool applied to its own interface.
EXIT_CODES: dict[Status, int] = {
    Status.PASSED: 0,
    Status.FAILED_SMOKE: 1,
    Status.FAILED_GATE: 1,
    Status.INCONCLUSIVE: 2,
    Status.UNMEASURED: 3,
    Status.FAILED_HARNESS: 4,
    Status.ERROR: 4,
}


# Why nothing is attributed against an untuned base (`_attribute`), and why a
# threshold on conversion cost is refused with one (`run_verify`).
CONFOUNDED = (
    "the reference is the untuned base, so the difference between it and the converted "
    "model confounds training with conversion; measure the float twin of the model under "
    "test to separate them"
)


class ReferenceRole(str, Enum):
    """What the reference model is, which decides what can be attributed.

    The two are not interchangeable. Against the float twin -- the same weights
    before conversion -- the difference *is* the conversion cost. Against an
    untuned base it confounds training with conversion, and neither quantity can
    be separated out of a single number.
    """

    FLOAT_TWIN = "float_twin"
    UNTUNED_BASE = "untuned_base"


@dataclass(frozen=True)
class VerifyRequest:
    model: Path
    reference: str
    data: Path
    limit: int | None = None
    reference_role: ReferenceRole = ReferenceRole.FLOAT_TWIN
    decode: DecodeConfig = GREEDY
    thresholds: LivenessThresholds = DEFAULT_THRESHOLDS
    # What "correct" means. Everything after this point -- the paired
    # comparison, the intervals, whether a difference resolves, the exit code --
    # reads only the per-example booleans, so this is the single place a task
    # other than tool calling has to change. `None` is "not asked": `run_verify`
    # chooses it from what it was given (`choose_scorer`, and `action` for a
    # robot policy) before anything reads it.
    scorer: str | None = None

    def __post_init__(self) -> None:
        if self.scorer is not None and self.scorer not in SCORERS and self.scorer != VLA_SCORER:
            raise DataError(
                f"unknown scorer {self.scorer!r}. Known: {sorted({*SCORERS, VLA_SCORER})}. "
                "The scorer decides what 'correct' means; litetune will not guess it"
            )

    max_conversion_cost: float | None = None
    # How the prompt reaching the model is built. A reference checkpoint `tune`
    # produced records the mode it trained under in `litetune.json`, and that
    # record wins: a declared mode or a contract that disagrees with it is
    # refused. Without a record, declared by the caller wins; otherwise
    # `contract` -- the bundle the artifact shipped with, which is where
    # `tune`'s decision is written down -- and otherwise it is inferred from the
    # split and reported as inferred. `run_verify` fills this in before
    # `build_backends` is called, so a backend never has to fall back to a
    # default nobody chose.
    prompt_mode: PromptMode | None = None
    contract: Path | None = None
    # The tool declarations to measure against, in the shape `bundle` takes. A
    # set whose digest disagrees with the one recorded beside the reference
    # checkpoint is refused rather than measured, and so is a run given none
    # for a checkpoint that recorded some.
    declarations: Path | None = None
    # The litert-lm backend the candidate is asked for, `cpu` or `gpu`. The
    # reference is untouched by this: it resolves its own torch device. On
    # `gpu` the activation type is stated on every run (see
    # `evaluate.runtime_engine_spec`), so a bundle without the GPU activation
    # key is measured rather than refused. Whether the GPU then did work is
    # asked of the kernel by the driver script, not read off this field; see
    # `device_report` in `evaluate.RUNTIME_ENGINE_SOURCE`.
    backend: str = "cpu"
    # A decision checkpoint (`tune --decision`) only. The calibration rows
    # `prepare` wrote; a `--recipe none` export of the same checkpoint, whose
    # per-token scores are compared with the reference's; how many held-out rows
    # the runtime scores; and the runtime's CPU threads.
    calibration: Path | None = None
    float_twin: Path | None = None
    # A LoRA file for `model`, a base exported with LoRA slots: attached to every
    # session and conversation the runtime opens, on the text and the tool path
    # (`lora_export`).
    lora_file: Path | None = None
    # The base's slot rank, read from its section once the file was checked
    # against it; set by `run_verify`, never by a caller.
    lora_rank: int | None = None
    engine_rows: int = DEFAULT_ENGINE_ROWS
    # None: not given. The decision and embedding paths read it as DEFAULT_THREADS; the VLA path
    # as OFFLINE_THREADS offline and every CPU of the machine in closed loop
    # (`vla_verify.run_threads`).
    threads: int | None = None
    # An embedding checkpoint (`tune --model google/embeddinggemma-2`) only. The
    # split the decider's examples are drawn from (`None`: train.jsonl beside
    # `data`), and Google's file to measure the gain over: a local copy, or
    # downloaded with `with_base`.
    train_data: Path | None = None
    base_litertlm: Path | None = None
    with_base: bool = False
    # Where every scored row is written, one JSON object per line
    # (`verify_rows`). Never over an existing file; the manifest records the
    # path and the file's sha256, never a row.
    dump_rows: Path | None = None

    @property
    def embedding_flags(self) -> tuple[str, ...]:
        """The embedding-only flags given, by their CLI names."""
        return tuple(
            flag
            for flag, given in (
                ("--train-data", self.train_data is not None),
                ("--base-litertlm", self.base_litertlm is not None),
                ("--with-base", self.with_base),
                ("--backend npu", self.backend == "npu"),
            )
            if given
        )


@dataclass(frozen=True)
class BackendPair:
    candidate: GenerationBackend
    reference: GenerationBackend
    # What proves the two sides render a `runtime_rendered` prompt identically.
    # `build_backends` always supplies one; a caller passing their own backends
    # may not, and the manifest then says the check was not run.
    rendering: RenderingObserver | None = None


TOOL_PATH_CHOSEN = (
    "measured through the runtime's tool path: {model} is {family}, whose runtime renders tool "
    "declarations into the prompt, and this run supplied {n} of them. Nothing asked for it -- the "
    "family and the declarations decide, because a flag could disagree with the model"
)
TOOL_PATH_NOT_CHOSEN = {
    "no_declarations": (
        "measured through the text path: no declarations were supplied, so there is nothing for "
        "the runtime to declare and no structured call to read back"
    ),
    "family": (
        "measured through the text path: litetune records no tool channel for {model}, so it "
        "reads generated text the way it always has"
    ),
    "prerendered": (
        "measured through the text path: the prompts are pre-rendered, which routes the runtime "
        "past the conversation the tool path needs. The two are mutually exclusive by "
        "construction rather than by choice"
    ),
}


SUPPLIED_BACKENDS = (
    "the caller supplied its own backends, so the measurement path was not selected by this run"
)


def _tool_path_reason(request: VerifyRequest, declarations: list | None) -> tuple[bool, str]:
    """Whether to measure through the tool path, and the sentence the manifest carries.

    Selected from the model and the declarations, never from a flag: a flag can
    disagree with the model, and the run would then measure a path the artifact
    does not serve. `--declarations` is not that flag -- it supplies the
    declarations themselves, which cannot be derived from anything.
    """
    if not declarations:
        return False, TOOL_PATH_NOT_CHOSEN["no_declarations"]
    renders, _ = renders_declarations_for(request.reference)
    if not renders:
        return False, TOOL_PATH_NOT_CHOSEN["family"].format(model=request.reference)
    if request.prompt_mode is not PromptMode.RUNTIME_RENDERED:
        return False, TOOL_PATH_NOT_CHOSEN["prerendered"]
    family = identify(request.reference)
    return True, TOOL_PATH_CHOSEN.format(
        model=request.reference,
        family=family.family if family else "a declaration-rendering family",
        n=len(declarations),
    )


TOOL_PATH_LIVENESS = "the runtime returned a call"

_TEXT_TIER_SKIPPED = (
    "the candidate answered with structured calls, so the text tier's checks -- non-empty "
    "output, a turn terminator, leaked control tokens, a reasoning block left open -- have "
    "nothing to read. They are not failed here; they were never in scope"
)


def _tool_path_liveness(point: MeasurementPoint, backend: GenerationBackend) -> LivenessResult:
    """Liveness for a candidate that answered with calls rather than text.

    The text tier's checks would fail every row of a healthy tool-path run, so
    they are recorded as skipped rather than failed. What stands in their place
    is whether the runtime returned a structured call -- which it does only for
    output its own parser accepted -- on the grammar-off run, the one an
    application gets by default. A run where it returned none is a model that
    produced nothing an application could use, and that is a smoke failure in
    the same sense the text tier means it. A reply with several calls returned
    calls: it is the score, not this check, that counts it wrong. The detail
    says why the rows that returned none did not, so a failure here carries the
    runtime's reasons with it.
    """
    never_ran = [g for g in point.generations if g.harness_error is not None]
    if never_ran or not isinstance(backend, ToolPathBackend):
        # Nothing was performed. `unchecked` rather than `failed`, which is the
        # distinction this whole tool exists to keep: a run that could not be
        # made is not a model that answered badly. What this reads is the
        # per-mode rows, so a backend that answers with calls and keeps none
        # leaves nothing to judge either.
        checks = CheckSet(name="liveness")
        checks.add(
            Check.unchecked(
                TOOL_PATH_LIVENESS,
                f"the tool path was not measured: {never_ran[0].harness_error}"
                if never_ran
                else f"{type(backend).__name__} declares structured answers but keeps no "
                "per-mode rows",
                observed={"n": len(point.generations)},
            )
        )
        return LivenessResult(
            checks=checks,
            skipped=[SkippedCheck(name="text liveness tier", reason=_TEXT_TIER_SKIPPED)],
        )
    rows = backend.rows["unconstrained"]
    n = len(point.generations)
    answered = sum(1 for row in rows if row.calls)
    prose = sum(1 for row in rows if not row.calls and not row.refused)
    unanswered = _unanswered(rows, list(range(len(rows))))
    parts = [f"with the grammar off, {answered} of {n} prompts returned a call"]
    if prose:
        parts.append(f"{prose} answered without calling anything")
    if unanswered["no_reply"]:
        parts.append(f"the runtime gave no reply to {_why_no_reply(unanswered)}")
    detail = "; ".join(parts)
    observed = {"answered": answered, "n": n, "without_a_call": prose} | unanswered
    checks = CheckSet(name="liveness")
    if answered:
        checks.add(Check.passed(TOOL_PATH_LIVENESS, detail, observed=observed))
    else:
        checks.add(
            Check.failed(
                TOOL_PATH_LIVENESS,
                f"{detail}. Nothing an application could act on came back from any prompt",
                observed=observed,
            )
        )
    return LivenessResult(
        checks=checks,
        skipped=[SkippedCheck(name="text liveness tier", reason=_TEXT_TIER_SKIPPED)],
    )


def _score_tool_path(
    backend: GenerationBackend,
    targets: list,
    indices: list[int],
    run: Any,
) -> tuple[dict[str, QualityMetrics], dict[str, Any]]:
    """Both decoding modes, each scored over every labelled row, by mode.

    Two numbers come out of a tool-path run and a third compares them, and they
    answer three questions, so none of them stands in for another.

    - **Grammar off: compared with the reference, and what an application gets
      by default.** The float reference is `transformers` generating greedily
      with no grammar, so the conversion cost is measured against the tool path
      with the runtime's grammar off too. LiteRT-LM v0.17.1 and v0.18.0 leave it off
      unless the caller enables it, so this is also the default.
      Measured 2026-09-17 on FunctionGemma x mobile-actions at n=640: reference
      0.9234, grammar off 0.9172, grammar on 0.7422. The first version compared
      the reference with the grammar-on number and reported a *resolved*
      conversion cost of 0.1812 that was almost entirely the grammar.
    - **Grammar on: what an application that enables it gets.**
    - **What the grammar does: the paired difference between the two**, over the
      same rows. Its own quantity with its own interval.

    **A row the runtime gave no reply to is a wrong answer**, in the mode it
    happened in, and is counted apart so the reason is visible. The reference's
    unparseable text is a wrong answer on its side, and an application handed
    no reply has nothing to act on. An earlier version kept such rows out of
    every score instead, which made the comparison easier to pass the worse the
    candidate was: on fakes, 195 of 200 rows refused read as a cost of 0.0 over
    five.
    """
    if not isinstance(backend, ToolPathBackend):
        raise TypeError(
            f"{type(backend).__name__} declares structured scoring but carries no per-mode rows"
        )
    rows = backend.rows
    if "unconstrained" not in rows:
        raise ValueError(f"the tool path reported modes {sorted(rows)}, without the grammar off")
    scored = {
        mode: score_parsed(targets, [_one_call(rows[mode][i].handed) for i in indices])
        for mode in rows
    }
    grammar: Difference | Unavailable = (
        paired_difference(scored["unconstrained"].correct, scored["constrained"].correct)
        if "constrained" in scored
        else Unavailable(
            "the grammar-on run was not measured: " + backend.unavailable.get("constrained", "")
        )
    )
    reported: dict[str, Any] = {
        "modes": {
            mode: {"score": scored[mode].as_dict()} | _unanswered(rows[mode], indices)
            for mode in rows
        }
        | _unavailable_modes(backend),
        "compared_with_reference": "unconstrained",
        "compared_with_reference_because": (
            "the reference generates with no grammar, so the conversion cost is measured against "
            "the runtime with its grammar off as well; the runtime leaves the grammar off unless "
            "the application enables it, so this is also what an application gets by default"
        ),
        "grammar_effect": grammar.as_dict()
        | (
            {"sign": "positive means the runtime's grammar lowers the score"}
            if isinstance(grammar, Difference)
            else {}
        ),
        "default_established_on": backend.grammar_default_read_from,
    }
    # Only the grammar-on run can be unmeasured here: without the grammar-off
    # one nothing is scored.
    if "constrained" in backend.unavailable:
        run.limitation(
            "the grammar-on run was not measured, so what the grammar does, and what an "
            f"application that enables it gets, are not known: {backend.unavailable['constrained']}"
        )
    for mode in rows:
        state = "on" if mode == "constrained" else "off"
        unanswered = reported["modes"][mode]
        if unanswered["no_reply"]:
            run.limitation(
                f"with the grammar {state}, the runtime gave no reply to "
                f"{_why_no_reply(unanswered)}, of {len(indices)} prompts. Each is scored as a "
                "wrong answer: an application gets nothing to act on"
            )
        if unanswered["several_calls"]:
            run.limitation(
                f"with the grammar {state}, the runtime returned more than one call on "
                f"{unanswered['several_calls']} of {len(indices)} prompts, each of which asks "
                "for one. Scored as wrong answers: an application acts on every call it is handed"
            )
    unconstrained = scored["unconstrained"].exact_match.value
    constrained = scored["constrained"].exact_match.value if "constrained" in scored else None
    if constrained is not None and constrained != unconstrained and isinstance(grammar, Difference):
        run.limitation(
            DISAGREEING_MODES.format(
                constrained=constrained,
                unconstrained=unconstrained,
                n=len(indices),
                direction=GRAMMAR_HURT if constrained < unconstrained else GRAMMAR_HELPED,
            )
            + f" The conversion cost here is measured with the grammar off; what the grammar "
            f"does is reported apart, as {grammar.detail}."
        )
    return scored, reported


def _one_call(calls: Sequence[ToolCall] | None) -> ToolCall | None:
    """The one call a reply answered with, or `None` for none, several or no reply.

    Every target is one call, so a reply carrying two is not that answer: an
    application would act on both. The same rule for the candidate and the
    reference.
    """
    return calls[0] if calls is not None and len(calls) == 1 else None


def _reference_on_the_tool_path(
    texts: Sequence[str], reference: str, tools: Sequence[Any] | None = None
) -> list[list[ToolCall] | None]:
    """The reference's texts read as the runtime reads a reply (`runtime_calls`).

    The reference is `transformers`, which has no tool path and produces text,
    so its text is read by the rule the runtime reads the candidate's with:
    only between the call markers of the reference's family, each block one
    whole call. Read any other way, the difference between the two readings
    would be reported as conversion cost. `tools` are the declarations the
    candidate's conversations were opened with, by which a format that types a
    value by them (`regex`) reads one.
    """
    wire = wire_format_for(reference).name
    return [runtime_calls(strip_reasoning(text), wire, tools) for text in texts]


def _unanswered(rows: list[ToolPathRow], indices: list[int]) -> dict[str, Any]:
    """What one mode's rows say about the prompts that got no single call back.

    Over `of` prompts, which is every row at liveness and the labelled ones
    when scored. A no-reply is a parse failure or a prompt at the token
    limit: a mode with any other reason is not measured at all
    (`toolpath._refuse_a_mode_with_unread_reasons`).
    """
    no_reply = [rows[i] for i in indices if rows[i].refused]
    return {
        "of": len(indices),
        "no_reply": len(no_reply),
        "parse_refusals": sum(1 for row in no_reply if row.kind == "parse"),
        "too_long": sum(1 for row in no_reply if row.kind == "too_long"),
        "several_calls": sum(1 for i in indices if len(rows[i].calls) > 1),
    }


def _why_no_reply(unanswered: dict[str, Any]) -> str:
    """`N prompts: P ..., L ...` from `_unanswered`, naming only what occurred."""
    parts = []
    if unanswered["parse_refusals"]:
        parts.append(
            f"{unanswered['parse_refusals']} because its call parser rejected the generation"
        )
    if unanswered["too_long"]:
        parts.append(
            f"{unanswered['too_long']} because the prompt, with the declarations the runtime "
            "renders into it, reached the bundle's token limit -- a capacity of the converted "
            "bundle rather than an answer the model gave"
        )
    return f"{unanswered['no_reply']} prompts: " + ", ".join(parts)


def _runtime_version_limitation(run: Any, backend: ToolPathBackend) -> None:
    """Say so when the runtime is not the version what litetune reads was read from.

    At the first exit a tool-path run can take, not at scoring: a reply worded
    differently is exactly what ends a run at liveness.
    """
    read_from = backend.grammar_default_read_from
    if read_from is not None and backend.runtime_version != read_from:
        run.limitation(
            "that the runtime leaves constrained decoding off unless an application enables it, "
            "and the log sentences a missing reply's kind is read from, were read from litert-lm "
            f"{read_from}'s source; this run used "
            f"{backend.runtime_version or 'a version it could not name'}, where they were not "
            "checked, so calling the grammar-off run the default is an assumption here, and a "
            "reply the runtime words differently leaves its mode unmeasured rather than scored"
        )


def _limit_cpu_threads(run: Any, backend: GenerationBackend) -> None:
    """Say so when the candidate's CPU engine got one thread instead of what was asked.

    `devices.runtime_cpu_threads` decides it, on a CPU with SME2 or one whose
    answer could not be read. Generated text was not measured at one thread
    against more, so the limitation says only what was measured, and that.
    """
    threads = getattr(backend, "cpu_threads", None)
    if not isinstance(threads, devices.CpuThreads):
        return
    what = (
        "the candidate's generation, in each decoding mode of the tool path,"
        if backend.scores_structurally
        else "the candidate's generation"
    )
    said = threads.limitation(what, text_output=True)
    if said:
        run.limitation(said)


def _limit_runtime_named(run: Any, engine: dict[str, Any]) -> None:
    """Say so when a litert-lm run cannot name its runtime, or ran another than its pin.

    Two runtimes are not to be assumed to give the same answers: 0.16.1 and 0.17.1
    did not (MEASUREMENTS.md, "Which runtime
    a number was taken on"), so a number that cannot say which one produced it
    cannot be compared with any other, and the pin beside it is not evidence.
    """
    if str(engine.get("engine") or "") != "litert-lm":
        return
    ran = engine.get("runtime_version")
    requirements = engine.get("requirements")
    # Read as pip reads a pin, and only where it applies (`models.declared_version`).
    pinned = models.declared_version(
        [r for r in (requirements if isinstance(requirements, list) else ()) if isinstance(r, str)],
        "litert-lm",
    )
    if not isinstance(ran, str) or not ran:
        pin = f"; litert-lm {pinned} was pinned" if pinned else ""
        run.limitation(
            "the candidate's runtime did not report which litert-lm it was, so which runtime "
            f"produced these numbers is not recorded{pin}; two litert-lm versions are not to "
            "be assumed to give the same answers, and 0.16.1 and 0.17.1 did not"
        )
    elif pinned and ran != pinned:
        run.limitation(
            f"the candidate ran on litert-lm {ran}, not the pinned {pinned}, so these numbers are "
            f"{ran}'s; two litert-lm versions are not to be assumed to give the same answers, "
            "and 0.16.1 and 0.17.1 did not"
        )
    cpu = engine.get("cpu")
    if not isinstance(cpu, dict) or not (cpu.get("model") or cpu.get("models")):
        run.limitation(
            "which CPU model the candidate computed on is not recorded, so these numbers cannot "
            "be matched to another run's: one litert-lm on an Intel and an AMD server CPU gave "
            "different per-token scores, and two CPU models are not to be assumed to agree"
        )
    elif cpu.get("models"):
        run.limitation(
            f"the candidate could run on more than one kind of core ({', '.join(cpu['models'])}), "
            "so which CPU model computed these numbers is not recorded"
        )


def _unavailable_modes(backend: ToolPathBackend) -> dict[str, dict[str, Any]]:
    return {
        mode: {"available": False, "reason": reason} for mode, reason in backend.unavailable.items()
    }


@dataclass(frozen=True)
class PictureInputs:
    """What both sides need for rows with a picture: the pictures, the template, the budget."""

    # Each row's picture as `{"path", "sha256"}`, or for a row with a video its manifest's
    # entry (`llm_video.video_entry`), whose frames both sides are given as pictures.
    images: tuple[dict[str, Any], ...]
    template: str
    vision_tokens: int
    template_sha256: str
    # What the candidate's driver reported giving the vision encoder; `None` (unknown)
    # until it reports, and when it never does. The backend asked for is beside it.
    requested_vision_backend: str = "cpu"
    candidate_vision_backend: str | None = None
    # Rows with a video: the recipe the checkpoint was trained by and the frames the rows
    # give (`_video_facts`); `None` for pictures.
    video: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "pictures": len(self.images),
            "distinct": len({i["sha256"] for i in self.images}),
            "vision_tokens": self.vision_tokens,
            "template_sha256": self.template_sha256,
            "requested_vision_backend": self.requested_vision_backend,
            "candidate_vision_backend": self.candidate_vision_backend,
            "reference_environment": envs.TRAIN_VISION.name,
            # Only for rows with a video, so a picture run's record is what it was.
            **({"video": dict(self.video)} if self.video is not None else {}),
        }


PICTURES_CHECK = "rows with a picture can be compared"
VIDEOS_CHECK = "rows with a video can be compared"

VIDEOS_COMPARED = (
    "the held-out rows carry videos, each the frames `prepare` sampled by recipe {recipe} with "
    "the checkpoint's own text between them, and both sides are given its frames as pictures "
    "of one turn, as `tune` trained them: the reference through the checkpoint's own processor "
    "at {tokens} soft tokens a frame, the candidate as one image part a frame, its PNG's bytes, "
    "with text parts between them, never a video part. That is the runtime's message shape: "
    "flutter_edge_ai orders a message's images before or after its text and puts no text "
    "between them (multimodal_order.dart:5-21), so an application cannot send these turns "
    "through it today"
)

VIDEO_MAX_NUM_TOKENS = (
    "the candidate engine was given max_num_tokens {tokens}, the bundle's own, for rows with a "
    "video: LiteRT-LM uses a smaller one on the GPU outside Apple platforms unless it is given "
    "one, and the one it is given in place of the bundle's anywhere (engine_settings.cc:477-495 "
    "at 0.21.0), so an application must pass at least as many"
)
VISION_BACKEND_CHECK = "picture backends keep the requested safeguards"

PICTURES_COMPARED = (
    "the held-out rows carry pictures. The reference reads each through the checkpoint's own "
    "processor at {tokens} soft tokens and the bundle's template; the candidate is sent the "
    "picture's bytes and decodes and resizes it with the runtime's own image preprocessor; the "
    "vision backend litetune gave the candidate Engine is recorded, and the sampler it "
    "decodes with is said where decoding is. The "
    "two sides do not decode and resize a picture with the same code, so "
    "a difference here holds that as well as the conversion. The rendering check compares the "
    "text around each picture's placeholder as token ids; how many soft tokens the runtime "
    "gives a picture it does not report, so that was not compared"
)


def _candidate_sampling(engine: Mapping[str, Any]) -> str:
    """What the candidate decoded with, said for the sampler it ran on."""
    declared, sent = engine.get("bundle_sampler"), engine.get("sampler_sent")
    if sent and isinstance(declared, Mapping) and declared.get("type") == llm_images.UNRUN_GREEDY:
        return (
            f"the bundle declares a greedy sampler ({declared}), which litert-lm 0.18.0's CPU "
            f"sampler does not implement, so verify sent {sent} in its place on every row. An "
            "application that passes no sampler of its own gets an error from this bundle"
        )
    if sent:
        return (
            f"the bundle declares a sampler that samples ({declared}), so verify sent "
            f"{sent} in its place on every row. This number is for an application that passes "
            "top_k 1 itself; one that passes no sampler samples with the bundle's"
        )
    if declared:
        return (
            f"the bundle declares a sampler that picks the likeliest token ({declared}), and the "
            "runtime ran on it; both sides are greedy"
        )
    return (
        "the bundle declares no sampler, and the runtime ran on its own defaults; both are "
        "greedy. An application through flutter_edge_ai that passes no sampler gets its model "
        "family's default instead, which for Gemma 4 samples"
    )


PICTURE_THREADS = (
    "the vision encoder was given the CPU backend with its default thread setting: litert-lm "
    "0.18.0's Engine sets a thread count for its text and audio backends only (`engine.py`). "
    "The text side {text}. Nothing litetune reads establishes which device ran the vision "
    "encoder itself"
)

PICTURE_BACKEND_UNKNOWN = (
    "the vision backend given is unknown because the candidate driver wrote no report. Nothing "
    "litetune reads establishes which device ran the vision encoder itself"
)

PICTURE_PREFILL_UNCHECKED = (
    "the rendering check's second half, the runtime's own prefill count against the "
    "reference's, was not run for rows with a picture: the runtime counts a picture's soft "
    "tokens itself and does not report how many, so tokens it adds outside the rendered text "
    "-- a second BOS around an image turn -- would not show here"
)


def _picture_inputs(
    request: VerifyRequest, split: Split
) -> tuple[Check | None, PictureInputs | None]:
    """Why the split's pictures cannot be compared, or what both sides are given for them. A
    split of rows with a video is held to the same, its frames being the pictures, and to the
    checkpoint's video record (`_video_entries`)."""
    images = split.images or ()
    videos = split.videos or ()
    check = VIDEOS_CHECK if videos else PICTURES_CHECK

    def refused(reason: str) -> tuple[Check, None]:
        return (
            Check.failed(
                check,
                reason,
                observed={
                    "reference": request.reference,
                    **({"videos": len(videos)} if videos else {"pictures": len(images)}),
                },
            ),
            None,
        )

    try:
        record = llm_images.image_record(request.reference)
    except (llm_images.ImageRowError, OSError, ValueError) as exc:
        return refused(f"the reference's record of its pictures could not be read: {exc}")
    if record is None:
        return refused(
            f"the held-out rows carry pictures, and {request.reference} records no training on "
            "pictures: the reference is the checkpoint `tune` trained on rows like these, whose "
            "litetune.json names the processor and the template they were trained through"
            f"{model_dir_hint(request.reference)}"
        )
    if request.declarations is not None:
        return refused(
            "the held-out rows carry pictures, and declarations were given. litetune trains "
            f"{llm_images.checkpoint_spec(request.reference).name} on pictures with text answers "
            "only"
        )
    if request.prompt_mode is not PromptMode.RUNTIME_RENDERED:
        mode = request.prompt_mode.value if request.prompt_mode is not None else "not known"
        return refused(
            f"the held-out rows carry pictures, and the prompt mode is {mode}. A picture reaches "
            "the model through the template the runtime renders: "
            f"{PromptMode.RUNTIME_RENDERED.value} only"
        )
    if request.scorer == "tool-call":
        # `choose_scorer` has run: tool-call means the labelled targets are calls,
        # or that --scorer asked for it on rows with no target.
        if any(isinstance(e.target, ToolCall) for e in split.labelled):
            return refused(
                "the held-out rows carry pictures, and their targets are calls, scored "
                "tool-call. litetune measures a picture row's answer as text: give each a "
                "string target"
            )
        return refused(
            "the held-out rows carry pictures, and --scorer tool-call was asked. litetune "
            "measures a picture row's answer as text: drop --scorer"
        )
    try:
        mismatch = llm_images.processor_mismatch(request.reference, record)
    except (OSError, ValueError) as exc:
        return refused(
            "the reference's processor files could not be compared with the ones `tune` "
            f"recorded ({type(exc).__name__}: {exc})"
        )
    if mismatch is not None:
        return refused(mismatch)
    try:
        template = llm_images.checked_template(request.reference, record)
    except llm_images.ImageRowError as exc:
        return refused(str(exc))
    entries: tuple[dict[str, Any], ...] = tuple(
        {"path": str(i.file), "sha256": i.sha256} for i in images
    )
    video: dict[str, Any] | None = None
    if videos:
        read = _video_entries(request, videos)
        if isinstance(read, str):
            return refused(read)
        entries, video = read
    return None, PictureInputs(
        images=entries,
        template=template,
        vision_tokens=int(record["vision_tokens"]),
        template_sha256=str(record["template_sha256"]),
        requested_vision_backend=request.backend,
        video=video,
    )


def _video_entries(
    request: VerifyRequest, videos: Sequence[MediaRef]
) -> str | tuple[tuple[dict[str, Any], ...], dict[str, Any]]:
    """Why the split's videos cannot be compared, or each row's entry for the scripts
    (`llm_video.video_entry`) and what the report records of them: the reference's video record
    held to its spec (`llm_video.video_record`), and each distinct manifest read as the scripts
    read it, its frames' bytes included (`llm_video.read_manifest`)."""
    try:
        record = llm_video.video_record(request.reference)
    except (OSError, ValueError) as exc:  # llm_video.VideoRecordError among them
        return f"the reference's record of its videos could not be read: {exc}"
    spec = llm_video.video_spec_for(request.reference)
    if record is None or spec is None:
        return (
            f"the held-out rows carry videos, and {request.reference} records no training on "
            "video: the reference is the checkpoint `tune` trained on rows like these, whose "
            "litetune.json names the recipe their frames were sampled by"
            f"{model_dir_hint(request.reference)}"
        )
    frames: dict[str, int] = {}
    for ref in videos:
        if ref.sha256 in frames:
            continue
        try:
            manifest = llm_video.read_manifest(ref.file, ref.sha256, spec)
        except (OSError, ValueError) as exc:
            return f"the video {ref.relative!r}: {exc}"
        frames[ref.sha256] = len(manifest["frame_paths"])
    counts = [frames[ref.sha256] for ref in videos]
    facts = {
        "recipe": spec.recipe,
        "revision": spec.revision,
        "sampling": dict(spec.sampling),
        "max_frames": spec.max_frames,
        "order": spec.order,
        "rows": len(videos),
        "videos": len(frames),
        "frames": {"min": min(counts), "max": max(counts), "total": sum(counts)},
    }
    return tuple(llm_video.video_entry(ref.file, ref.sha256, spec) for ref in videos), facts


@dataclass(frozen=True)
class AudioInputs:
    """What both sides need for rows with an audio clip: the clips and the template."""

    clips: tuple[dict[str, str], ...]
    template: str
    template_sha256: str
    # The clips whose soft-token count the reference's processor and LiteRT-LM
    # 0.20.0 give differently, by `llm_audio.reference_tokens` and
    # `llm_audio.runtime_tokens`: read from both sides' source, not measured.
    tokens_differ: int
    # Where the candidate's audio encoder runs: LiteRT-LM's backend, or for an ONNX folder the
    # execution provider it was built for, which runs its speech model too.
    audio_backend: str = AUDIO_BACKEND

    def as_dict(self) -> dict[str, Any]:
        return {
            "clips": len(self.clips),
            "distinct": len({c["sha256"] for c in self.clips}),
            "template_sha256": self.template_sha256,
            "audio_backend": self.audio_backend,
            "tokens_differ": self.tokens_differ,
            "reference_environment": envs.TRAIN_AUDIO.name,
            # What the reference's script returned from `check_audio_padding`;
            # filled in once the reference has run.
            "reference_attention": None,
        }


AUDIO_CHECK = "rows with an audio clip can be compared"

AUDIO_COMPARED = (
    "the held-out rows carry audio clips. The reference reads each with the standard library's "
    "`wave` as 16-bit samples scaled to float32 and gives them to the checkpoint's own processor "
    "with the bundle's template, the text before the clip; the candidate is sent the clip's "
    "bytes after the text, and LiteRT-LM decodes them with miniaudio and computes its own "
    "features. The two sides do not decode a clip or compute its features with the same code, "
    "so a difference here holds that as well as the conversion. The rendering check compares "
    "the text around each clip's placeholder as token ids"
)

AUDIO_TOKENS_DIFFER = (
    "the runtime does not report how many soft tokens it gives a clip. Read from the two sides' "
    "source (`llm_audio.reference_tokens` and `runtime_tokens`), {differ} of the {clips} clips "
    "get one soft token more from LiteRT-LM than from the reference's processor, which counts "
    "one mel frame fewer at some lengths; that was not measured"
)

AUDIO_ENCODER_CPU = (
    "the audio encoder was given the CPU backend: the audio spike (2026-12-06, outside "
    "litetune) measured the CPU audio backend only; {threads}. Nothing litetune reads "
    "establishes which device ran the audio encoder itself"
)

AUDIO_PREFILL_UNCHECKED = (
    "the rendering check's second half, the runtime's own prefill count against the "
    "reference's, was not run for rows with an audio clip: the runtime counts a clip's soft "
    "tokens itself and does not report how many, so tokens it adds outside the rendered text "
    "would not show here"
)

AUDIO_ATTENTION_CHECK = "the reference's audio tower ran with a working attention mask"

AUDIO_ATTENTION_UNSHOWN = (
    "the reference's run report does not show its audio tower ran with a working attention "
    "mask, so the reference is not the model `tune` trained: "
    "{problem}"
)


def _audio_inputs(
    request: VerifyRequest, split: Split, onnx: bool = False, provider: str | None = None
) -> tuple[Check | None, AudioInputs | None]:
    """Why the split's audio clips cannot be compared, or what both sides are given for them.
    `onnx`: the candidate is an ONNX folder, which runs its audio model on the provider it was
    built for (`onnx_verify.audio_refusal` held it to the reference's features), so the
    LiteRT-LM backend rule below is not its."""
    clips = split.audio_clips or ()

    def refused(reason: str) -> tuple[Check, None]:
        return (
            Check.failed(
                AUDIO_CHECK,
                reason,
                observed={"reference": request.reference, "clips": len(clips)},
            ),
            None,
        )

    try:
        record = llm_audio.audio_record(request.reference)
    except (llm_images.ImageRowError, OSError, ValueError) as exc:
        return refused(f"the reference's record of its audio could not be read: {exc}")
    if record is None:
        return refused(
            f"the held-out rows carry audio clips, and {request.reference} records no training "
            "on audio: the reference is the checkpoint `tune` trained on rows like these, whose "
            "litetune.json names the processor and the template they were trained through"
            f"{model_dir_hint(request.reference)}"
        )
    if request.declarations is not None:
        return refused(
            "the held-out rows carry audio clips, and declarations were given. litetune trains "
            "Gemma 4 on audio with text answers only"
        )
    if request.prompt_mode is not PromptMode.RUNTIME_RENDERED:
        mode = request.prompt_mode.value if request.prompt_mode is not None else "not known"
        return refused(
            f"the held-out rows carry audio clips, and the prompt mode is {mode}. A clip reaches "
            "the model through the template the runtime renders: "
            f"{PromptMode.RUNTIME_RENDERED.value} only"
        )
    if request.scorer == "tool-call":
        # As for pictures: calls in the rows, or --scorer on rows with no target.
        if any(isinstance(e.target, ToolCall) for e in split.labelled):
            return refused(
                "the held-out rows carry audio clips, and their targets are calls, scored "
                "tool-call. litetune measures an audio row's answer as text: give each a "
                "string target"
            )
        return refused(
            "the held-out rows carry audio clips, and --scorer tool-call was asked. litetune "
            "measures an audio row's answer as text: drop --scorer"
        )
    if not onnx and request.backend != AUDIO_BACKEND:
        return refused(
            f"the held-out rows carry audio clips, and --backend {request.backend} was asked. "
            f"litetune measures them with LiteRT-LM's {AUDIO_BACKEND.upper()} backend for both "
            "the text and the audio encoder: the audio spike (2026-12-06, outside litetune) "
            f"measured the CPU audio backend only; pass --backend {AUDIO_BACKEND}"
        )
    try:
        mismatch = llm_images.processor_mismatch(request.reference, record, llm_audio.AUDIO_MEDIA)
    except (OSError, ValueError) as exc:
        return refused(
            "the reference's processor files could not be compared with the ones `tune` "
            f"recorded ({type(exc).__name__}: {exc})"
        )
    if mismatch is not None:
        return refused(mismatch)
    try:
        template = llm_images.checked_template(request.reference, record, llm_audio.AUDIO_MEDIA)
    except llm_images.ImageRowError as exc:
        return refused(str(exc))
    differ = 0
    for clip in clips:
        facts = llm_audio.read_clip(clip.file)
        if facts.error is not None or facts.samples is None:
            return refused(f"{clip.relative}: {facts.error}; `prepare` accepts no such clip")
        if llm_audio.reference_tokens(facts.samples) != llm_audio.runtime_tokens(facts.samples):
            differ += 1
    return None, AudioInputs(
        clips=tuple({"path": str(c.file), "sha256": c.sha256} for c in clips),
        template=template,
        template_sha256=str(record["template_sha256"]),
        tokens_differ=differ,
        audio_backend=provider if onnx and provider else AUDIO_BACKEND,
    )


def _candidate_backend(
    request: VerifyRequest,
    declarations: list | None,
    pictures: PictureInputs | None = None,
    audio: AudioInputs | None = None,
) -> GenerationBackend:
    chosen, _ = _tool_path_reason(request, declarations)
    _, rules = _model_rules(request)
    if chosen:
        return ToolPathBackend(
            model=request.model,
            declarations=list(declarations or []),
            decode=request.decode,
            backend_flag=request.backend,
            lora_file=request.lora_file,
            lora_rank=request.lora_rank,
            model_type=(
                (rules.bundle_model_type or rules.tool_path_model_type)
                if rules is not None
                else None
            ),
            call_config=rules.bundle_call_config if rules is not None else None,
            engine_per_prompt_reason=rules.engine_per_prompt_reason if rules else "",
            enable_thinking=_rule_thinking(request),
        )
    return LiteRtLmBackend(
        model=request.model,
        decode=request.decode,
        declared_prompt_mode=request.prompt_mode,
        backend_flag=request.backend,
        engine_per_prompt_reason=rules.engine_per_prompt_reason if rules else "",
        images=pictures.images if pictures is not None else None,
        audio=audio.clips if audio is not None else None,
        lora_file=request.lora_file,
        lora_rank=request.lora_rank,
        enable_thinking=_rule_thinking(request),
    )


def _rule_thinking(request: VerifyRequest) -> bool | None:
    """What the family's rule hands the chat template as `enable_thinking`, on both sides,
    in the prompt mode where a template renders the prompt (`ModelRules.thinking_for`)."""
    if request.prompt_mode is not PromptMode.RUNTIME_RENDERED:
        return None
    thinking = models.trained_thinking(request.reference)
    rules = models.identify(request.reference)
    if thinking is not None or rules is None or rules.enable_thinking is None:
        return thinking
    try:
        recorded = models.read_training_record(request.reference)
    except (OSError, ValueError):
        recorded = None
    if recorded is not None:
        return thinking
    # A local base whose path names no size: the `--base-model` the candidate was converted
    # with names it, as it did for the bundle's template (`_conversion_identity`, which
    # digests the bundle, so it is read only here).
    given, _ = _conversion_identity(request)
    return models.trained_thinking(request.reference, given) if given else None


def _limit_gpu_reading(run: Any, engine: dict[str, Any]) -> None:
    """The two things a GPU run can be wrong about that no score shows.

    Both are limitations rather than refusals, by decision: the number is a
    real measurement, and what it is a measurement *of* is said beside it.
    """
    unused = engine.get("gpu_unused") is True
    if unused:
        # "A process", not "the": on the tool path each decoding mode runs in
        # its own, and one mode doing no GPU work is enough to say this.
        run.limitation(
            f"the GPU backend was asked for, and the GPU reading ({GPU_IDLE_READING}) "
            "showed no GPU work from a process "
            "that generated this run's answers: by that reading the GPU was not used there, "
            "and not every number here is a GPU number"
        )
    if engine.get("engine") == onnx_verify.ENGINE:
        # The activation notes below are about a .litertlm bundle's declared key; an ONNX
        # folder's activation type is set by the graph the builder wrote for its provider.
        return
    # The bundle notes stay either way: what an app gets from the bundle is
    # true whatever this run did, and on the tool path the other mode may have
    # run on the GPU with the override. Only what the number is *for* changes:
    # beside "not used" it cannot be called the bundle plus the override.
    measured = (
        "Where this run used the GPU it did so with that override, not with the bundle as "
        "shipped"
        if unused
        else "This number is for the bundle plus that override, not for the bundle as shipped"
    )
    declared = engine.get("bundle_activation")
    unread = engine.get("bundle_activation_error")
    if declared == GPU_ACTIVATION:
        return
    if unread:
        run.limitation(
            f"litetune passed {GPU_ACTIVATION} activations itself and could not read what the "
            f"bundle declares ({unread}), so whether an app that loads it without an override "
            "gets the same activations is not established"
        )
        return
    if declared is None:
        run.limitation(
            f"litetune passed {GPU_ACTIVATION} activations itself; the bundle declares none. An "
            "app that loads it on a GPU without an override gets the runtime's F16 default, "
            "measured as <pad> floods on an M4 Pro's Metal (40 of 40 rows) and on a Galaxy S24 "
            "(14 of 20) on litert-lm 0.16.1, and on the same S24 on 0.18.0 as replies with no "
            f"text and no call (8 of 20). {measured} -- `convert litertlm` writes the key, and a "
            "bundle it could not repack is named in its report"
        )
        return
    run.limitation(
        f"litetune passed {GPU_ACTIVATION} activations itself; the bundle declares "
        f"{declared!r}. An app that loads it without an override gets {declared!r}, which "
        "this run did not measure"
    )


NPU_DECISION_REFUSAL = (
    f"--backend npu measures generation only: {llm_npu.ROLLBACK_REASON}. Verify a decision "
    "checkpoint with --backend cpu or gpu"
)
NPU_NOT_ASKED = (
    "--model {model} is compiled for a Qualcomm {soc} NPU (the {report} beside it says so and "
    "names its sha256); LiteRT-LM's CPU and GPU cannot run its DISPATCH_OPs. Pass --backend "
    "npu to measure it on the NPU of a phone with that SoC that adb reaches, or verify the "
    "CPU/GPU bundle of the same checkpoint"
)
NPU_PROMPT_MODE = (
    "--backend npu measures prompts the runtime renders through the bundle's template "
    "({runtime}); the prompt mode here is {mode}, which the NPU path does not send"
)
NPU_PICTURES = (
    "--backend npu measures text: the held-out rows carry pictures, and `convert litertlm --npu` "
    "compiles no vision encoder"
)
NPU_AUDIO = (
    "--backend npu measures text: the held-out rows carry audio clips, and "
    "`convert litertlm --npu` compiles no audio encoder"
)
NPU_VIDEO = (
    "--backend npu measures text: the held-out rows carry videos, whose frames are pictures, and "
    "`convert litertlm --npu` compiles no vision encoder"
)


def _npu_llm_refusal(request: VerifyRequest, bundle: llm_npu.NpuBundle) -> str | None:
    """Why `bundle`, a file `convert litertlm --npu` wrote, cannot be verified as asked; None
    when it can be, on the phone."""
    if request.backend != "npu":
        return NPU_NOT_ASKED.format(model=request.model, soc=bundle.soc, report=llm_npu.REPORT_NAME)
    if _embedding_record(request.reference) is not None:
        return (
            f"--model {request.model} is an LLM file `convert litertlm --npu` wrote, and "
            f"{request.reference} is an embedding checkpoint: the two are not the same model"
        )
    if (
        _decision_record(request.reference)[0] is not None
        or request.calibration is not None
        or request.float_twin is not None
    ):
        return NPU_DECISION_REFUSAL
    if request.lora_file is not None:
        return (
            "--lora-file is not measured on the NPU: `convert litertlm --npu` compiles no LoRA "
            "slots"
        )
    if bundle.cache_length is None:
        return (
            f"the {llm_npu.REPORT_NAME} beside {request.model} names no cache length, which the "
            "phone's engine must be given as the bundle's: convert it again"
        )
    if bundle.prompt_mode != PromptMode.RUNTIME_RENDERED.value:
        return NPU_PROMPT_MODE.format(
            runtime=PromptMode.RUNTIME_RENDERED.value,
            mode=f"{bundle.prompt_mode!r} by the bundle's {llm_npu.REPORT_NAME}",
        )
    return None


def build_backends(
    request: VerifyRequest,
    declarations: list | None = None,
    pictures: PictureInputs | None = None,
    audio: AudioInputs | None = None,
) -> BackendPair:
    """The real backends. Tests pass their own pair to `run_verify` instead.

    `request.prompt_mode` has been resolved by the time this is called, so both
    sides are configured from one decision: the runtime is asked for
    `create_session(apply_prompt_template=False)` only when the prompts are
    pre-rendered, and the reference applies its chat template only when they
    are not.

    `declarations` arrive parsed rather than as the path on the request: the
    scripts these backends run live in other environments, which cannot read
    the caller's file, and `run_verify` has already read it to compare its
    digest against the checkpoint's record. They reach the reference and the
    rendering check only when the candidate is measured through the tool path,
    which is the only candidate they reach: the text path sends no
    declarations at all, and a reference and a rendering check given them would
    validate a prompt the candidate is never sent.
    """
    chosen, _ = _tool_path_reason(request, declarations)
    rendered = declarations if chosen else None
    _, rules = _model_rules(request)
    if request.backend == "npu":
        return _npu_backends(request, rendered)
    if onnx_convert.is_onnx_folder(Path(request.model)):
        return _onnx_backends(request, pictures, rendered, audio)
    # Rows with a picture: the reference and the rendering check's tokenizer in
    # the environment that has the image processor, each given the pictures and
    # the bundle template; the candidate the pictures' bytes.
    # Rows with an audio clip likewise, in the environment `tune` trained them in.
    reference_env = envs.TRAIN_VISION if pictures is not None else envs.TRAIN
    template = pictures.template if pictures is not None else None
    if audio is not None:
        reference_env = envs.TRAIN_AUDIO
        template = audio.template
    clips = audio.clips if audio is not None else None
    chat_template = (
        _bundle_chat_template(request, rules)
        if rendered is not None and pictures is None and audio is None
        else None
    )
    return BackendPair(
        candidate=_candidate_backend(request, declarations, pictures, audio),
        reference=HuggingFaceBackend(
            model=request.reference,
            decode=request.decode,
            env=reference_env,
            declared_prompt_mode=request.prompt_mode,
            declarations=rendered,
            enable_thinking=_rule_thinking(request),
            stop_tokens=rules.bundle_stop_tokens if rules is not None else (),
            images=pictures.images if pictures is not None else None,
            template=template,
            vision_tokens=pictures.vision_tokens if pictures is not None else None,
            audio=clips,
            chat_template=chat_template,
        ),
        rendering=RenderingProbe(
            model=request.model,
            reference=request.reference,
            declarations=rendered,
            enable_thinking=_rule_thinking(request),
            reference_env=reference_env,
            images=pictures.images if pictures is not None else None,
            template=template,
            audio=clips,
            lora_file=request.lora_file,
            lora_rank=request.lora_rank,
            chat_template=chat_template,
        ),
    )


def _bundle_chat_template(request: VerifyRequest, rules: models.ModelRules | None) -> str | None:
    """The template the reference renders text rows with on the tool path, where the
    bundle carries one the reference checkpoint does not, or `None` for its own.

    A family whose own template cannot train calls trains a run with declarations
    through the one its bundle carries (`ModelRules.declarations_train_template`), and
    the checkpoint keeps it as its own. A reference that recorded no declarations -- the
    base, or a run that trained plain text -- keeps the family's own, which LFM2.5-VL-450M
    renders with the day's date where the bundle's renders none: both sides are given the
    bundle's, so the rendering check compares the prompt the runtime is sent.
    """
    if rules is None or rules.declarations_train_template is None:
        return None
    if recorded_declarations_sha256(request.reference) is not None:
        return None
    return models.canonical_template_text(rules.declarations_train_template)


def _limit_npu(run: Any, bundle: llm_npu.NpuBundle, candidate: GenerationBackend) -> None:
    """What an NPU number holds that its score does not show: prompts past the longest the
    bundle was calibrated on, and how long a reply held on a device for this family."""
    phone = getattr(candidate, "phone", None)
    if isinstance(phone, llm_npu_verify.PhoneGeneration):
        mode = "unconstrained" if candidate.scores_structurally else llm_npu_verify.TEXT_MODE
        rows = phone.mode(mode).rows or []
        longest = bundle.longest_calibrated_tokens
        if longest is None:
            run.limitation(
                f"the bundle's {llm_npu.REPORT_NAME} names no longest calibration prompt, so "
                "whether these prompts are longer than what it was calibrated on is not known: "
                "on SM8750 a prompt past the longest calibration prompt turned into repetition "
                'where the float model answered (MEASUREMENTS.md, "LLMs on a Qualcomm NPU")'
            )
        else:
            # The calibration counts the rendered text's tokens; the runtime's ids also hold
            # the start token a session puts first, which the runner counts for us.
            ran = (phone.mode(mode).report or {}).get("device_run") or {}
            prefix = ran.get("session_prefix_tokens") if isinstance(ran, dict) else None
            prefix = prefix if isinstance(prefix, int) and not isinstance(prefix, bool) else 0
            longer = [r.index for r in rows if len(r.ids) - prefix > longest]
            if longer:
                run.limitation(
                    f"{len(longer)} of {len(rows)} prompts are longer than the {longest} tokens "
                    f"the bundle's longest calibration prompt held (its {llm_npu.REPORT_NAME}): "
                    "on SM8750 a prompt past the longest calibration "
                    "prompt turned into repetition where the float model answered "
                    '(MEASUREMENTS.md, "LLMs on a Qualcomm NPU"), so these rows hold that as well '
                    "as the conversion"
                )
    measured = llm_npu.REPLY_MEASURED.get(bundle.family or "")
    if measured:
        run.limitation(f"what a reply held to on a device before this run: {measured}")


def _limit_phone_left(run: Any, candidate: GenerationBackend) -> None:
    """Say so when the phone run left something on the phone it could not remove."""
    phone = getattr(candidate, "phone", None)
    if not isinstance(phone, llm_npu_verify.PhoneGeneration):
        return
    left = phone.device.get("left_on_phone")
    if left:
        run.limitation(
            "litetune could not remove everything it put on the phone: " + "; ".join(map(str, left))
        )


def _npu_backends(request: VerifyRequest, declarations: list | None) -> BackendPair:
    """The phone's NPU as the candidate and the rendering check's runtime side, both from one
    run on the phone (`llm_npu_verify.PhoneGeneration`); the reference as on every path."""
    _, _npu_rules = _model_rules(request)
    bundle = llm_npu.npu_bundle(Path(request.model))
    if bundle is None:
        raise ValueError(f"{request.model} is not a file `convert litertlm --npu` wrote")
    tools = declarations is not None
    phone = llm_npu_verify.PhoneGeneration(
        bundle=bundle,
        modes=llm_npu_verify.TOOL_MODES if tools else ((llm_npu_verify.TEXT_MODE, False),),
        max_tokens=request.decode.max_tokens,
        declarations=declarations,
    )
    candidate: GenerationBackend = (
        llm_npu_verify.NpuToolPathBackend(
            model=request.model,
            declarations=list(declarations or []),
            decode=request.decode,
            backend_flag="npu",
            phone=phone,
        )
        if tools
        else llm_npu_verify.NpuTextBackend(phone=phone, decode=request.decode)
    )
    return BackendPair(
        candidate=candidate,
        reference=HuggingFaceBackend(
            model=request.reference,
            decode=request.decode,
            env=envs.TRAIN,
            declared_prompt_mode=request.prompt_mode,
            declarations=declarations,
            stop_tokens=_npu_rules.bundle_stop_tokens if _npu_rules is not None else (),
        ),
        rendering=llm_npu_verify.NpuRenderingProbe(
            model=request.model,
            reference=request.reference,
            declarations=declarations,
            phone=phone,
            mode="unconstrained" if tools else llm_npu_verify.TEXT_MODE,
        ),
    )


def _onnx_backends(
    request: VerifyRequest,
    pictures: PictureInputs | None = None,
    declarations: list | None = None,
    audio: AudioInputs | None = None,
) -> BackendPair:
    """onnxruntime-genai on the folder as the candidate and the rendering check's runtime side
    (`onnx_verify`); the reference as on every path. Rows with a picture: the reference and the
    rendering check's tokenizer in the environment with the image processor, given the pictures
    and the template `tune` trained with, as for a bundle; the candidate the pictures' files.
    Rows with an audio clip likewise, in the environment `tune` trained them in.
    `declarations`, on the tool path only: every side renders them, and the candidate's replies
    are read as calls (`onnx_verify.OnnxToolPathBackend`)."""
    provider = onnx_convert.provider_of(Path(request.model))
    if provider is None:
        # `_onnx_refusal` refuses such a folder before any backend is built.
        raise ValueError(f"{request.model}: its genai_config.json names no provider verify runs")
    images = pictures.images if pictures is not None else None
    template = pictures.template if pictures is not None else None
    reference_env = envs.TRAIN_VISION if pictures is not None else envs.TRAIN
    clips = audio.clips if audio is not None else None
    if audio is not None:
        template = audio.template
        reference_env = envs.TRAIN_AUDIO
    text = onnx_verify.OnnxTextBackend(
        folder=Path(request.model),
        decode=request.decode,
        provider=provider,
        env=onnx_verify.RUNTIME_ENVS[provider],
        # Pillow is in the reference's environment for rows with a picture, not in `TRAIN`.
        picture_env=reference_env if pictures is not None else envs.TRAIN_VISION,
        images=images,
        image_token=_folder_image_token(request) if pictures is not None else None,
        vision_tokens=pictures.vision_tokens if pictures is not None else None,
        reference_around=_reference_around(request)[0] if pictures is not None else None,
        audios=clips,
        audio_token=llm_audio.AUDIO_TOKEN if audio is not None else None,
        reference_audio_around=(_reference_audio_around(request)[0] if audio is not None else None),
        trained_ids=_trained_ids(request, pictures, audio, reference_env),
        declarations=declarations,
    )
    candidate: GenerationBackend = (
        onnx_verify.OnnxToolPathBackend(
            model=Path(request.model),
            declarations=list(declarations),
            decode=request.decode,
            text=text,
            wire=wire_format_for(_tools_model(request)).name,
            # No `enable_thinking`: this backend renders nothing itself; the folder's template
            # does, written to render as training did (`onnx_convert.thinking_off_template`).
        )
        if declarations is not None
        else text
    )
    return BackendPair(
        candidate=candidate,
        reference=HuggingFaceBackend(
            model=request.reference,
            decode=request.decode,
            env=reference_env,
            declared_prompt_mode=request.prompt_mode,
            declarations=declarations,
            enable_thinking=_rule_thinking(request),
            stop_tokens=_reference_stop_tokens(request),
            images=images,
            template=template,
            vision_tokens=pictures.vision_tokens if pictures is not None else None,
            audio=clips,
        ),
        # The rendering check loads the folder with its providers cleared, on the CPU, whatever
        # it is built for: the tokenizer and template are the same, so the CPU environment serves.
        # A folder carries no `enable_thinking` (an app sets it, as the tokenizer option
        # `chat_template_kwargs`); the folder's template is written to render as training did
        # (`onnx_convert.thinking_off_template`), and the reference side is handed the setting.
        rendering=onnx_verify.OnnxRenderingProbe(
            model=Path(request.model),
            reference=request.reference,
            declarations=declarations,
            enable_thinking=_rule_thinking(request),
            reference_env=reference_env,
            images=images,
            template=template,
            audio=clips,
            image_form=_own_image_form(request, pictures),
        ),
    )


def _onnx_eos_unread(folder: Path, request: VerifyRequest) -> str | None:
    """Why the folder's eos ids and the reference's were not compared, or None; a difference
    between them is `_onnx_comparable`'s to refuse."""
    _, unread = onnx_verify.eos_comparison(
        folder, request.reference, _reference_stop_tokens(request)
    )
    return unread


def _reference_stop_tokens(request: VerifyRequest) -> tuple[str, ...]:
    """What the reference stops on beside its own eos ids, as on the LiteRT-LM path: the
    family's `bundle_stop_tokens` (Qwen 3.5's turn end, which its config.json does not name and
    onnxruntime-genai's builder adds to the folder's eos ids itself)."""
    rules = models.identify(request.reference)
    return rules.bundle_stop_tokens if rules is not None else ()


def _folder_image_token(request: VerifyRequest) -> str:
    """The placeholder the folder's tokenizer gives a picture's soft tokens: the checkpoint's,
    under the name litetune's own layout renames it to (`onnx_own_layout.OwnLayout.renames`,
    InternVL3's `<IMG_CONTEXT>` as `<image>`)."""
    spec = llm_images.checkpoint_spec(request.reference)
    layout = onnx_own_layout.layout_for(spec.family)
    renames = layout.renames if layout is not None else {}
    return renames.get(spec.image_token, spec.image_token)


def _reference_around(request: VerifyRequest) -> tuple[tuple[int, int, int] | None, str | None]:
    """(the reference's ids for a picture's opening marker, soft token and closing marker, or
    None, and why they were not read): the folder's names for them (`onnx_verify.PICTURE_MARKERS`
    and `_folder_image_token`) in the checkpoint's own names (`onnx_own_layout.OwnLayout.renames`,
    InternVL3's `<|image_start|>` as `<img>`), read from the reference's tokenizer.json
    (`onnx_verify.reference_picture_ids`). The folder's processor is held to these, so that a
    folder whose tokenizer moved a marker's name onto another id does not pass on its own word."""
    spec = llm_images.checkpoint_spec(request.reference)
    exporter = onnx_convert.exporter_for(spec.family)
    if isinstance(exporter, onnx_mobius.MobiusPath):
        # mobius' folder: the Gemma 4 processor's markers, the spec's.
        markers, unread = onnx_verify.reference_picture_ids(
            request.reference, (spec.start_of_image, spec.image_token, spec.end_of_image)
        )
        if markers is None:
            return None, unread
        return (markers[0], markers[1], markers[2]), None
    layout = onnx_own_layout.layout_for(spec.family)
    theirs = {ours: name for name, ours in (layout.renames if layout is not None else {}).items()}
    start, end = onnx_verify.PICTURE_MARKERS
    names = [theirs.get(n, n) for n in (start, _folder_image_token(request), end)]
    ids, unread = onnx_verify.reference_picture_ids(request.reference, names)
    if ids is None:
        return None, unread
    return (ids[0], ids[1], ids[2]), None


def _reference_audio_around(request: VerifyRequest) -> tuple[tuple[int, ...] | None, str | None]:
    """`_reference_around` for a clip: the reference's ids for the Gemma 4 processor's audio
    markers and its soft token (`llm_audio`)."""
    names = (llm_audio.START_OF_AUDIO, llm_audio.AUDIO_TOKEN, llm_audio.END_OF_AUDIO)
    ids, unread = onnx_verify.reference_picture_ids(request.reference, names)
    return (ids, None) if ids is not None else (None, unread)


def _trained_ids(
    request: VerifyRequest,
    pictures: PictureInputs | None,
    audio: AudioInputs | None,
    reference_env: envs.StageEnv,
) -> onnx_verify.TrainedIds | None:
    """For a folder mobius built, where its processor ids are held to the reference's own: the
    reference's tokenizer rendering each row with the template `tune` trained with, a clip's
    placeholder written with the runtime's wrap (`onnx_mobius.MobiusPath.runtime_wrap`), which
    training did not have, so that the ids are held to exactly that difference. None for any
    other folder, whose processor ids are held to its rendering (`onnx_verify.RUNTIME_SCRIPT`)."""
    if pictures is None and audio is None:
        return None
    exporter = onnx_convert.exporter_for(llm_images.checkpoint_spec(request.reference).family)
    if not isinstance(exporter, onnx_mobius.MobiusPath):
        return None
    if audio is not None:
        before, after = exporter.runtime_wrap.get("audio", ("", ""))
        token = llm_audio.AUDIO_TOKEN
        return onnx_verify.TrainedIds(
            reference=request.reference,
            env=reference_env,
            template=audio.template,
            media="audio",
            form=(token, before + token + after) if before or after else None,
        )
    assert pictures is not None
    return onnx_verify.TrainedIds(
        reference=request.reference,
        env=reference_env,
        template=pictures.template,
        media="picture",
        form=None,
    )


def _own_image_form(
    request: VerifyRequest, pictures: PictureInputs | None
) -> tuple[str, str] | None:
    """For rows with a picture and a checkpoint whose folders are in litetune's own layout:
    how the rendering check's reference writes the folder's image part
    (`onnx_own_layout.OwnLayout.reference_image_form`); `None` otherwise."""
    if pictures is None:
        return None
    family = llm_images.checkpoint_spec(request.reference).family
    exporter = onnx_convert.exporter_for(family)
    if isinstance(exporter, onnx_mobius.MobiusPath):
        # The folder's template writes the image part bare (`onnx_mobius.folder_template`).
        return exporter.folder_image_part
    layout = onnx_own_layout.layout_for(family)
    return layout.reference_image_form if layout is not None else None


def _onnx_provenance(folder: onnx_convert.OnnxFolder) -> dict[str, Any]:
    """The folder's provenance, from the digest `onnx_folder` took: every file in it."""
    record: dict[str, Any] = {"path": str(folder.path), "exists": True, "kind": "onnx"}
    if folder.files is None:
        record["files"] = None
        record["provenance_error"] = folder.report_problem
        return record
    record["bytes"] = folder.files.total_bytes
    record["files"] = folder.files.as_dict()
    return record


def _onnx_comparable(request: VerifyRequest, folder: onnx_convert.OnnxFolder) -> str | None:
    """Why the folder and the reference are not one model measured two ways, or None."""
    problem, _ = onnx_verify.eos_comparison(
        folder.path, request.reference, _reference_stop_tokens(request)
    )
    if problem is not None:
        return problem
    if folder.family is not None:
        rules = models.identify(request.reference)
        if rules is not None and not rules.config_only and rules.family != folder.family:
            return (
                f"the folder's convert.json says it was built from a {folder.family} checkpoint, "
                f"and the reference {request.reference} is {rules.family}: they are not one model"
            )
        # Convert took the identity it was given, which convert.json records, once the
        # checkpoint's config.json was that size's (`onnx_convert.config_refusal`); the same
        # check here, so that a reference of the family at another size (Qwen3-1.7B for a folder
        # built from Qwen3-0.6B) is refused too, and so is a local reference no family rule
        # claims, by its config.json alone. A reference whose config.json says only what
        # FunctionGemma and Gemma 3 share (`gemma3-text-unidentified`) has no family to compare,
        # and this is its only check.
        identity = folder.report.identity if folder.report is not None else None
        size = onnx_convert.size_of(identity) if identity else None
        if size is None:
            return None
        reference = Path(request.reference)
        if (rules is not None and rules.config_only) or (reference / "config.json").is_file():
            refusal = onnx_convert.config_refusal(reference, size)
        else:
            named = onnx_convert.size_of(request.reference)
            refusal = (
                f"it is {named.name}, where the folder is {size.name}"
                if named is not None and named != size
                else None
            )
        if refusal is not None:
            return (
                f"the folder's convert.json says it was built from {identity}, and the "
                f"reference {request.reference} is not that model: {refusal}"
            )
    return None


def _onnx_refusal(request: VerifyRequest, folder: onnx_convert.OnnxFolder) -> str | None:
    """Why an ONNX folder cannot be verified as asked; None when it can be. Everything here is
    known before the split is read."""
    if request.backend == "npu":
        return onnx_verify.NPU_REFUSAL
    provider = folder.execution_provider
    if provider is None:
        return onnx_verify.provider_refusal(folder.path)
    expected = onnx_convert.backend_for_provider(provider)
    if request.backend != expected:
        return onnx_verify.BACKEND_REFUSAL.format(
            backend=request.backend, provider=provider, expected=expected
        )
    if provider == "cuda" and sys.platform == "darwin":
        return onnx_verify.CUDA_HOST_REFUSAL.format(platform="macOS")
    if not request.decode.greedy:
        return f"an ONNX folder is measured greedily only, not with {request.decode.as_dict()}"
    if _embedding_record(request.reference) is not None:
        return onnx_verify.EMBEDDING_REFUSAL.format(
            why=f"{request.reference} is an embedding checkpoint"
        )
    if request.embedding_flags:
        return onnx_verify.EMBEDDING_REFUSAL.format(
            why=f"{', '.join(request.embedding_flags)} are for an embedding checkpoint"
        )
    if (
        _decision_record(request.reference)[0] is not None
        or request.calibration is not None
        or request.float_twin is not None
        or request.lora_file is not None
        or request.engine_rows != DEFAULT_ENGINE_ROWS
        or (request.threads is not None and request.threads != DEFAULT_THREADS)
    ):
        return onnx_verify.DECISION_REFUSAL
    try:
        recorded = recorded_declarations_sha256(request.reference)
    except (OSError, ValueError) as exc:
        return f"the reference's litetune.json cannot be read: {exc}"
    if (request.declarations is not None or recorded is not None) and wire_format_for(
        _tools_model(request)
    ).name is None:
        why = (
            "--declarations was given"
            if request.declarations is not None
            else f"{request.reference} records tool declarations ({recorded})"
        )
        return onnx_verify.TOOLS_REFUSAL.format(why=why) + (
            f", and litetune reads no calls of {request.reference}'s family"
        )
    return None


SCORER_CHECK = "the scorer reads what the candidate returns"
# How the scorer a manifest names was chosen (`scorer.chosen_by`).
BY_FLAG = "--scorer"
BY_SCHEMA = "the held-out rows give a 'schema'"
BY_CALLS = "every labelled held-out target is a call (an object with a 'name')"
BY_STRINGS = "every labelled held-out target is a string"
BY_POLICY = "the model is a robot policy's export and the reference the policy"
NOT_CHOSEN = (
    "not chosen: without --scorer it is chosen from the held-out rows, and this run stopped "
    "before reading them"
)
NO_TARGETS = "none: no held-out row carries a target, so nothing is scored"
VLA_NOT_CHOSEN = (
    "not chosen: one of the model and the reference is a robot policy's and the other is not, "
    "so neither the rows nor the pair decides"
)
# A decision or embedding run is scored by what its reference is, never from the
# rows or --scorer; this is what its manifest says until that scorer is recorded.
NOT_CHOSEN_BY_KIND = (
    "not chosen: a decision or embedding run is scored by what its reference is, and this "
    "run stopped before that was recorded"
)


BY_KIND = "the reference is a decision or embedding checkpoint, whose kind fixes how it is scored"


def _keep_scorer_choice(manifest: dict[str, Any], request: VerifyRequest) -> None:
    """Say how a decision or embedding run's scorer was chosen, after its verifier
    replaced the record: by the reference's kind, never by --scorer, which these
    runs refuse; a --scorer that was given stays named, as `asked`."""
    scorer = manifest.get("scorer")
    if not isinstance(scorer, dict):
        return
    record = {**scorer, "chosen_by": BY_KIND}
    if request.scorer is not None:
        record["asked"] = request.scorer
    manifest["scorer"] = record


def _scored_by_kind(run: _Run, request: VerifyRequest) -> None:
    """A decision or embedding run's manifest, until its own scorer is recorded.

    `_Run` starts every manifest as a text run's, whose scorer is chosen from
    the rows; these runs never choose one there, so a run of theirs that stops
    early must not say it did. An explicit --scorer stays named: they refuse it.
    """
    if request.scorer is None:
        run.manifest["scorer"] = {"name": None, "chosen_by": NOT_CHOSEN_BY_KIND}


def _tool_path_scorer_refusal(scorer: str, chosen_by: str) -> str:
    """Why a text scorer cannot measure a candidate on the tool path.

    The candidate answers with calls and the reference with text; scored by
    different rules the two sides would not be one comparison, and a string
    target has no call to compare a call with. The scorer agrees with the rows
    by now (`choose_scorer`): asked by --scorer, the rows may carry no target
    at all, so only the flag is named.
    """
    if chosen_by == BY_FLAG:
        return (
            f"--scorer {scorer} compares text, and the tool path returns calls. A model whose "
            "runtime renders its declarations is measured on rows whose targets are calls"
        )
    return (
        "the candidate is measured through the tool path, which returns calls, and the "
        f"held-out rows are scored by {scorer}, which compares text ({chosen_by}). A model "
        "whose runtime renders its declarations is measured on rows whose targets are calls"
    )


CONTRACT_CHECK = "prompt-rendering mode is known"


@dataclass(frozen=True)
class ScorerChoice:
    """The scorer a text split is measured by, and how it came to be that one."""

    name: str | None
    chosen_by: str


def scorer_record(name: str, chosen_by: str) -> dict[str, Any]:
    """The manifest's `scorer`: its name, what it counts as correct, and how it was chosen."""
    return {"name": name, "means": SCORERS[name].describes, "chosen_by": chosen_by}


def choose_scorer(asked: str | None, split: Split) -> ScorerChoice | str:
    """The scorer `split` is measured by, or why `asked` and the rows disagree.

    The shape of a row declares its task (`metrics.read_target`): a row with a
    `schema` is structured output, an object target with a `name` is a call,
    a bare string is the answer itself. So the rows choose, and `--scorer` can
    only agree with them: a scorer that reads the other shape scores every row
    wrong on both sides, after the whole run. A split of both shapes is two
    tasks, and is refused whatever was asked. Unlabelled rows choose nothing.
    `structured_refusal` has already refused a text scorer on schema rows.
    """
    if split.structured_output is not None:
        return ScorerChoice(structured.SCORER, BY_SCHEMA)
    calls = sum(isinstance(e.target, ToolCall) for e in split.labelled)
    texts = sum(isinstance(e.target, str) for e in split.labelled)
    if calls and texts:
        return (
            f"the held-out rows mix two tasks: of their labelled targets, {calls} are calls "
            f"(objects with a 'name', scored tool-call) and {texts} are strings (scored "
            "exact-text). One run measures one task; put each kind in a file of its own"
        )
    implied = "tool-call" if calls else "exact-text" if texts else None
    if asked is None:
        if implied is None:
            return ScorerChoice(None, NO_TARGETS)
        return ScorerChoice(implied, BY_CALLS if calls else BY_STRINGS)
    if implied is not None and asked != implied:
        shape = "calls (objects with a 'name')" if calls else "strings"
        return (
            f"--scorer {asked} was asked, and the labelled held-out targets are {shape}: "
            f"these rows are scored by {implied}. Scored by {asked}, every row would be wrong "
            "on both sides; drop --scorer"
        )
    return ScorerChoice(asked, BY_FLAG)


DEVICE_CHECK = "reference device setting"
DECLARATIONS_CHECK = "declarations match the checkpoint's record"

INFERRED_PROMPT_MODE = (
    "the prompt-rendering mode was not declared and no bundle contract was supplied, so it was "
    "inferred from the held-out prompts: {evidence}. This is a guess about a calling convention. "
    "Pre-rendered is narrow, not general -- it routes the runtime to create_session"
    "(apply_prompt_template=False) instead of create_conversation(), bypassing the chat "
    "template, the <|turn>model anchor, tool handling and channel extraction. It is right "
    "only when the caller built the whole prompt, including every control token the model "
    "expects, which is what "
    "training decided. Pass the mode explicitly, or point --contract at the bundle this model "
    "shipped with"
)

REFERENCE_SETTINGS_LEFT_OUT = (
    "the float reference decoded greedily without these settings from its checkpoint's "
    "generation config, which transformers would otherwise have merged into its generate "
    "call: {settings}. Of that config it keeps only the bos, eos and pad token ids and the "
    "cache settings"
)


def _reference_settings_left_out(engine: dict[str, Any]) -> str | None:
    """The limitation naming what the reference left out of its checkpoint's
    generation config, or `None` when the engine record names nothing."""
    left_out = engine.get(GENERATION_SETTINGS_NOT_APPLIED)
    if not isinstance(left_out, dict) or not left_out:
        return None
    settings = ", ".join(f"{key}={json.dumps(value)}" for key, value in sorted(left_out.items()))
    return REFERENCE_SETTINGS_LEFT_OUT.format(settings=settings)


def contract_prompt_mode(path: Path) -> PromptMode:
    """The mode recorded in a bundle contract. Raises if it is not readable.

    `tune` decides the mode, `bundle` writes it here, and this reads it back:
    the whole point of that field is that nothing downstream has to guess.
    """
    # Imported here rather than at module scope: `bundle` is downstream of
    # `verify` in the pipeline, and a top-level import would point the
    # dependency backwards.
    from litetune.bundle import Contract

    payload = structured.loads_strict(path.read_text(encoding="utf-8"))
    return Contract.read(payload).prompt_mode


def recorded_prompt_mode(reference: str) -> PromptMode | None:
    """The mode `tune` recorded beside a local reference checkpoint, if it recorded one.

    `None` when the checkpoint records no mode, and under every condition
    `read_training_record` returns `None` for. Those conditions are written
    down there rather than here, because they are the same for every question
    asked of the sidecar and two copies of them would drift. Falling back to
    the contract or to the prompts when a record exists would silently replace
    a mode the checkpoint wrote down, which is why an unreadable record raises
    instead of reading as absent.
    """
    read = read_training_record(reference)
    return None if read is None else prompt_mode_in(read)


def prompt_mode_in(record: tuple[dict, Path]) -> PromptMode | None:
    """The mode in a record `read_training_record` returned, `None` if it names none."""
    data, sidecar = record
    raw = data.get("prompt_mode")
    return None if raw is None else parse_prompt_mode(raw, str(sidecar))


def recorded_declarations_sha256(reference: str) -> str | None:
    """The declarations digest `tune` recorded beside a local reference checkpoint.

    `None` under the same conditions `recorded_prompt_mode` returns `None`, and
    additionally for a checkpoint that recorded no declarations -- every run
    that trained plain text. Comparing against `None` is not a disagreement:
    it is the absence of anything to disagree with.
    """
    read = read_training_record(reference)
    return None if read is None else declarations_sha256_in(read)


def declarations_sha256_in(record: tuple[dict, Path]) -> str | None:
    """The declarations digest in a record `read_training_record` returned, if any."""
    data, sidecar = record
    raw = data.get("declarations_sha256")
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ValueError(f"{sidecar} records declarations_sha256 {raw!r}, which is not a string")
    return raw


def _resolve_mode(request: VerifyRequest, split: Split) -> PromptModeDecision:
    """The training record, then declared, then the contract, then the prompts."""
    contract_mode = contract_prompt_mode(request.contract) if request.contract is not None else None
    return resolve_prompt_mode(
        split.prompts,
        declared=request.prompt_mode,
        contract=contract_mode,
        recorded=recorded_prompt_mode(request.reference),
        family=rules.family if (rules := models.identify(request.reference)) is not None else None,
    )


def _model_rules(request: VerifyRequest) -> tuple[str, models.ModelRules | None]:
    """Which model the family rules were looked up for, and what they are.

    The reference is asked first: it is a checkpoint id, where the family is
    written down, while the artifact under test is a `.litertlm` path that may be
    called anything at all.
    """
    for candidate in (request.reference, str(request.model)):
        rules = models.identify(candidate)
        if rules is not None and candidate == request.reference and rules.config_only:
            # A local checkpoint whose config.json cannot say its family: identified, as
            # convert identified it, by the name convert was given for this artifact.
            given, _ = _conversion_identity(request)
            named = models.identify(given) if given else None
            if (
                given
                and named is not None
                and not named.config_only
                and models.config_conflict(request.reference, given) is None
            ):
                return given, named
        if rules is not None:
            return candidate, rules
    return request.reference, None


def _tools_model(request: VerifyRequest) -> str:
    """The model whose family's call format the run reads and writes calls in: the reference,
    or, for a reference whose config.json cannot say its family (`config_only`), the identity
    `_model_rules` recovers from what convert recorded (FunctionGemma converted with
    `--base-model`)."""
    rules = models.identify(request.reference)
    if rules is not None and rules.config_only:
        return _model_rules(request)[0]
    return request.reference


def _conversion_identity(request: VerifyRequest) -> tuple[str | None, str]:
    """The identity `convert` was given for the candidate, from the record it left: an ONNX
    folder's convert.json, or `--base-model` in the `source.json` beside a `.litertlm` that
    names this reference as its checkpoint. None and why when there is none."""
    path = Path(request.model)
    if onnx_convert.is_onnx_folder(path):
        folder = onnx_convert.onnx_folder(path)
        report = folder.report if folder is not None else None
        if report is None:
            why = folder.report_problem if folder is not None else None
            return None, f"the folder's convert.json cannot be used ({why or 'not read'})"
        return report.identity, ""
    if path.is_file():
        try:
            seen = path.stat()
        except OSError as exc:
            return None, f"{path} could not be read ({exc})"
        key = (str(path), request.reference, seen.st_mtime_ns, seen.st_size)
        if key not in _RECORDED_BASE_MODELS:
            found = litertlm_source.recorded_base_model(path, request.reference)
            if found[0] is None:
                return found  # not kept: a file that could not be read may be read later
            _RECORDED_BASE_MODELS[key] = found
        return _RECORDED_BASE_MODELS[key]
    return None, f"{path} is not a file or folder convert wrote"


# `litertlm_source.recorded_base_model` found, once per file as it is: it digests the file
# and the checkpoint, and `_model_rules` is asked several times in one run.
_RECORDED_BASE_MODELS: dict[tuple[str, str, int, int], tuple[str | None, str]] = {}


def _unidentified_reference(request: VerifyRequest) -> str | None:
    """The limitation of a reference whose config.json cannot say its family and for which
    convert's identity could not be used (`_model_rules`); None otherwise."""
    rules = models.identify(request.reference)
    if rules is None or not rules.config_only:
        return None
    given, why = _conversion_identity(request)
    named = models.identify(given) if given else None
    conflict = models.config_conflict(request.reference, given) if given else None
    if named is not None and not named.config_only and conflict is None:
        return None
    if conflict is not None:
        why = f"the identity convert was given cannot be this checkpoint: {conflict}"
    elif given:
        why = f"the identity convert was given, {given!r}, names no family litetune has a rule for"
    return (
        f"the reference {request.reference} says only `gemma3_text` in its config.json, which "
        f"FunctionGemma and Gemma 3 share, and the identity convert was given could not be "
        f"used: {why}. No family's rules were applied to this run (`model_rules` is "
        f"{rules.family}); a litetune.json beside the reference naming its base settles it"
    )


@dataclass
class VerifyResult:
    status: Status
    manifest: dict[str, Any]

    @property
    def exit_code(self) -> int:
        return EXIT_CODES[self.status]


def _tool_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    from litetune._version import __version__

    try:
        installed = version("litetune")
    except PackageNotFoundError:
        # Running from a checkout, a vendored copy or a zipapp. The module knows
        # its own version; only the distribution metadata is missing. Recording
        # "unknown" here put an unusable value in the field the whole manifest
        # exists to make trustworthy.
        return __version__
    if installed != __version__:
        logger.warning(
            "installed litetune distribution reports %s, package says %s; recording the package",
            installed,
            __version__,
        )
    return __version__


def _model_provenance(path: Path) -> dict[str, Any]:
    """Identify the artifact under test well enough to recognise it later."""
    if onnx_convert.is_onnx_folder(path):
        # Filled in by `run_verify` from the one read of the folder (`_onnx_provenance`).
        return {"path": str(path), "exists": True, "kind": "onnx"}
    record: dict[str, Any] = {"path": str(path), "exists": path.is_file()}
    if not record["exists"]:
        return record
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        record["bytes"] = path.stat().st_size
        record["sha256"] = digest.hexdigest()
    except OSError as exc:
        # Provenance is what lets a disputed result be reconstructed, so a
        # failure to read it is recorded rather than silently omitted.
        logger.exception("could not hash %s", path)
        record["sha256"] = None
        record["provenance_error"] = f"{type(exc).__name__}: {exc}"
    return record


@dataclass
class _Run:
    """Mutable state of one verification, assembled into a manifest at the end."""

    request: VerifyRequest
    events: EventStream
    manifest: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.manifest = {
            "schema": MANIFEST_SCHEMA,
            "tool_version": _tool_version(),
            "status": None,
            "model": _model_provenance(self.request.model),
            "reference": {
                "ref": self.request.reference,
                "role": self.request.reference_role.value,
            },
            # What "correct" meant. Two manifests scored differently are not
            # comparable, and nothing else in the file would say so. Without
            # `--scorer` it is chosen once the held-out rows are read; a run that
            # stops before that says so rather than naming one.
            "scorer": (
                {"name": None, "chosen_by": NOT_CHOSEN}
                if self.request.scorer is None
                else scorer_record(self.request.scorer, BY_FLAG)
            ),
            # Recorded here, before any check runs, for the reason the thresholds
            # are: the vocabulary decides verdicts. Every liveness check after the
            # first trims against it before judging, so a `failed_smoke` manifest
            # has to carry the list that produced its own verdict. The same list
            # governs exact-text scoring later; one field serves both.
            "harness": {
                "decode_requested": self.request.decode.as_dict(),
                "liveness_thresholds": self.request.thresholds.as_dict(),
                "terminators": list(metrics.active_terminators()),
                # Reasoning through the last closing marker is removed from both
                # sides before scoring. Recorded for the same reason: two runs
                # that removed different markers scored different text.
                "reasoning_blocks": [list(pair) for pair in REASONING_BLOCKS],
            },
            "checks": [],
            "measurements": {},
            "liveness": {},
            "quality": Unavailable("verification did not reach the quality tier").as_dict(),
            "attribution": {},
            "gates": [],
            "limitations": [],
        }

    def record(self, check: Check) -> Check:
        self.manifest["checks"].append(check.as_dict())
        self.events.check(check)
        return check

    def limitation(self, text: str) -> None:
        self.manifest["limitations"].append(text)

    def finish(self, status: Status) -> VerifyResult:
        _rows_not_reached(self.request, self.manifest, status.value)
        self.manifest["status"] = status.value
        self.events.stage_finished(status.value)
        return VerifyResult(status=status, manifest=self.manifest)


def _default_gpu_cache_limitation(model: Path, platform: str) -> str | None:
    """Name default LiteRT-LM GPU caches already beside ``model`` for this very file, if any.

    litert-lm 0.18.0 names the text model's `<model>_<mtime>_<size>_mldrift_*cache.bin`
    and a vision encoder's `<model>.vision_encoder_<mtime>_<size>_mldrift_*cache.bin`
    (MEASUREMENTS.md#a-gpu-cache-built-on-a-software-adapter), with the file's mtime in
    seconds and its size: only names carrying this file's are its caches. Linux only, the
    one platform where a cache was shown to be read by a later run. A scan that cannot
    look says so rather than reading as a clean directory; it never ends the run.
    """
    if platform != "linux":
        return None
    try:
        stat = model.stat()
    except FileNotFoundError:
        return None
    except OSError as exc:
        return f"could not look for default LiteRT-LM GPU caches beside the model: {exc}"
    key = f"_{int(stat.st_mtime)}_{stat.st_size}_mldrift_"
    pattern = re.compile(
        r"(?:\.vision_encoder)?" + re.escape(key) + r"(?:weight|program)_cache\.bin"
    )
    try:
        entries = list(model.parent.iterdir())
    except OSError as exc:
        return f"could not look for default LiteRT-LM GPU caches beside the model: {exc}"
    caches = []
    for path in entries:
        if not path.name.startswith(model.name):
            continue
        if not pattern.fullmatch(path.name[len(model.name) :]):
            continue
        try:
            if path.is_file():
                caches.append(path.name)
        except OSError:
            # One entry that cannot be read does not hide the others.
            continue
    if not caches:
        return None
    named = ", ".join(sorted(caches))
    return (
        f"default LiteRT-LM GPU cache files already exist beside the model: {named}; "
        "an app or the CLI opening this file with its default cache would read them. "
        "litetune gives its text, picture and tool-path GPU engines a cache directory of "
        "their own instead of the default"
    )


def _decision_record(reference: str) -> tuple[dict[str, Any] | None, str | None]:
    """The reference's training record when it records a decision, and why it could not be read.

    `(None, None)` for a reference that records no decision. An unreadable
    record is `(None, reason)`: the generative path reads it again and says what
    is wrong with it, and the decision path, entered for `--calibration`, says
    the same rather than that no decision was recorded.
    """
    try:
        read = read_training_record(reference)
    except (OSError, ValueError) as exc:
        return None, f"{type(exc).__name__}: {exc}"
    if read is None or "decision" not in read[0] or read[0]["decision"] is None:
        return None, None
    return read[0], None


def _embedding_record(reference: str) -> tuple[dict[str, Any], str] | None:
    """The reference's record and where it was read, when it is an embedding record.

    A record that cannot be read is `None` here: the decision and generative
    paths read it again and say what is wrong with it.
    """
    try:
        read = read_training_record(reference)
    except (OSError, ValueError):
        # Not this check's to report: the prompt-mode check reads the same
        # record and fails `verify` on one it cannot read.
        return None
    if read is None or read[0].get("direction") != EMBEDDING_DIRECTION:
        return None
    return read[0], str(read[1])


def _verify_embedding(
    request: VerifyRequest, record: tuple[dict[str, Any], str], run: _Run, events: EventStream
) -> VerifyResult:
    from litetune.embedding_tune import EmbeddingRecord
    from litetune.embedding_verify import RECORD_CHECK, EmbeddingVerify, verify_embedding

    manifest = run.manifest
    for key in ("harness", "measurements", "quality", "gates"):
        manifest.pop(key, None)
    if request.dump_rows is not None:
        manifest["rows_file"] = verify_rows.not_written(
            request.dump_rows, verify_rows.EMBEDDING_REFUSAL
        )
        run.record(Check.failed("request", verify_rows.EMBEDDING_REFUSAL))
        manifest["status"] = Status.FAILED_HARNESS.value
        events.stage_finished(Status.FAILED_HARNESS.value)
        return VerifyResult(status=Status.FAILED_HARNESS, manifest=manifest)
    try:
        parsed = EmbeddingRecord.from_dict(record[0], record[1])
    except ValueError as exc:
        check = Check.failed(RECORD_CHECK, f"the reference's embedding record is malformed: {exc}")
        run.record(check)
        manifest["status"] = Status.FAILED_HARNESS.value
        events.stage_finished(Status.FAILED_HARNESS.value)
        return VerifyResult(status=Status.FAILED_HARNESS, manifest=manifest)
    not_applicable = tuple(
        flag
        for flag, given in (
            ("--scorer", request.scorer is not None),
            ("--prompt-mode", request.prompt_mode is not None),
            ("--contract", request.contract is not None),
            ("--declarations", request.declarations is not None),
            ("--max-tokens", request.decode != GREEDY),
            ("the liveness thresholds", request.thresholds != DEFAULT_THRESHOLDS),
            ("--calibration", request.calibration is not None),
            ("--float-twin", request.float_twin is not None),
            ("--lora-file", request.lora_file is not None),
            ("--engine-rows", request.engine_rows != DEFAULT_ENGINE_ROWS),
        )
        if given
    )
    job = EmbeddingVerify(
        model=request.model,
        reference=request.reference,
        heldout=request.data,
        train=request.train_data,
        base_litertlm=request.base_litertlm,
        with_base=request.with_base,
        threads=request.threads if request.threads is not None else DEFAULT_THREADS,
        max_conversion_cost=request.max_conversion_cost,
        backend=request.backend,
        reference_role=request.reference_role.value,
        limit=request.limit,
        not_applicable=not_applicable,
    )
    status, fields = verify_embedding(job, parsed, events)
    checks = fields.pop("checks")
    manifest["checks"] = list(manifest.get("checks") or []) + checks["checks"]
    manifest.update(fields)
    _keep_scorer_choice(manifest, request)
    manifest["status"] = status
    events.stage_finished(status)
    return VerifyResult(status=Status(status), manifest=manifest)


def _verify_decision(
    request: VerifyRequest,
    record: dict[str, Any] | None,
    unreadable: str | None,
    run: _Run,
    events: EventStream,
) -> VerifyResult:
    from litetune.decision_verify import (
        ROWS_FIELD,
        TWIN_TOLERANCE,
        DecisionVerify,
        verify_decision,
    )

    # What a generative run reads and this one does not: refused by name rather
    # than dropped, so that no manifest records a gate or a mode nobody applied.
    not_applicable = (
        tuple(
            flag
            for flag, given in (
                ("--scorer", request.scorer is not None),
                ("--max-conversion-cost", request.max_conversion_cost is not None),
                ("--prompt-mode", request.prompt_mode is not None),
                ("--contract", request.contract is not None),
                ("--declarations", request.declarations is not None),
                ("--max-tokens", request.decode != GREEDY),
                ("the liveness thresholds", request.thresholds != DEFAULT_THRESHOLDS),
            )
            if given
        )
        + request.embedding_flags
    )
    device, device_error = "auto", None
    try:
        device = device_setting(os.environ)
    except DeviceSettingError as exc:
        device_error = str(exc)
    _, rules = _model_rules(request)
    job = DecisionVerify(
        model=request.model,
        reference=request.reference,
        engine_per_prompt_reason=rules.fresh_engine_reason if rules else "",
        rewind_refused=bool(rules and rules.rewind_refused_reason),
        twin_tolerance=(rules.decision_twin_tolerance if rules else None) or TWIN_TOLERANCE,
        twin_tolerance_reason=rules.decision_twin_tolerance_reason if rules else "",
        family=rules.family if rules else None,
        heldout=request.data,
        calibration=request.calibration,
        float_twin=request.float_twin,
        engine_rows=request.engine_rows,
        threads=request.threads if request.threads is not None else DEFAULT_THREADS,
        backend=request.backend,
        reference_role=request.reference_role.value,
        lora_file=request.lora_file,
        runtime_env=envs.RUNTIME,
        limit=request.limit,
        not_applicable=not_applicable,
        device=device,
        device_error=device_error,
        record_error=unreadable,
    )
    status, fields = verify_decision(job, record, events)
    # The rows carry prompts, so they never reach the manifest: assembled and
    # written to their own file when asked for, never assembled otherwise.
    rows_for = fields.pop(ROWS_FIELD, None)
    manifest = run.manifest
    for key in ("harness", "measurements", "quality"):
        manifest.pop(key, None)
    manifest.update(fields)
    if (unidentified := _unidentified_reference(request)) is not None and isinstance(
        manifest.get("limitations"), list
    ):
        manifest["limitations"].append(unidentified)
    _keep_scorer_choice(manifest, request)
    if request.dump_rows is not None and rows_for is not None:
        _dump_rows(run, request.dump_rows, rows_for)
    _rows_not_reached(request, manifest, status)
    manifest["status"] = status
    events.stage_finished(status)
    return VerifyResult(status=Status(status), manifest=manifest)


def _lora_probe_rows(
    data: Path, limit: int | None, wire_format: models.WireFormat | None = None
) -> tuple[list[str], list[str | None]]:
    """The split's prompts and their completions, for the LoRA file's probe.

    What the model was trained to write: a row's `completion` as written, else its target as
    `prepare` writes one into a completion (`prepare.completion_for`) -- text as it is, a call
    in the family's spelling (`wire_format`), a schema row's value as JSON. A row whose target
    cannot be written so (no target, or a call where the family's spelling is not known) has
    none, and the probe leaves it out.
    """
    prompts: list[str] = []
    targets: list[str | None] = []
    with Path(data).open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get("prompt"), str):
                continue
            prompts.append(row["prompt"])
            text = row.get("completion")
            if not isinstance(text, str):
                text = _rendered_target(row, wire_format)
            targets.append(text)
            if limit is not None and len(prompts) >= limit:
                break
    return prompts, targets


def _rendered_target(row: Mapping[str, Any], wire_format: models.WireFormat | None) -> str | None:
    """A row's target as `prepare` writes it into a completion, or `None` where it cannot."""
    from litetune.prepare import completion_for

    try:
        target = read_row_target(row)
        if target is None:
            return None
        if isinstance(target, ToolCall) and (wire_format is None or not wire_format.known):
            # FunctionGemma's spelling is `prepare`'s default only for a split prepared
            # without a model; this reference names one, whose spelling is not known.
            return None
        rendered = completion_for(target, wire_format)
    except ValueError:
        logger.debug("a held-out target could not be rendered for the probe", exc_info=True)
        return None
    return rendered if isinstance(rendered, str) else None


def _check_lora_generation(
    run: Any, request: VerifyRequest, mode: PromptMode, events: EventStream, tool_path: bool
) -> int | None:
    """Record the LoRA file's checks for a generative checkpoint; the slot rank when they pass.

    The probe sends its prompts through the template the runtime renders, as the
    decision path does, so a prerendered checkpoint is refused rather than probed
    with a template applied twice.
    """
    from litetune import decision_verify
    from litetune.decision_verify import TWIN_TOLERANCE, DecisionVerify

    if mode is not PromptMode.RUNTIME_RENDERED:
        run.record(
            Check.failed(
                decision_verify.LORA_CHECK,
                f"--lora-file is measured with {PromptMode.RUNTIME_RENDERED.value} prompts, and "
                f"this run's are {mode.value}: the file's probe sends its prompts through the "
                "template the runtime renders, which a pre-rendered prompt would get twice",
            )
        )
        return None
    try:
        read = read_training_record(request.reference)
    except (OSError, ValueError) as exc:
        run.record(Check.failed(decision_verify.LORA_CHECK, f"the reference's record: {exc}"))
        return None
    if read is None:
        run.record(
            Check.failed(
                decision_verify.LORA_CHECK,
                f"{request.reference} has no litetune.json: a LoRA file is measured against the "
                "checkpoint `tune --delivery adapter` wrote, which records the adapter it merged",
            )
        )
        return None
    record = read[0]
    _, rules = _model_rules(request)
    job = DecisionVerify(
        model=request.model,
        reference=request.reference,
        heldout=request.data,
        calibration=None,
        float_twin=request.float_twin,
        threads=request.threads if request.threads is not None else DEFAULT_THREADS,
        backend=request.backend,
        engine_per_prompt_reason=rules.fresh_engine_reason if rules else "",
        # The family's tool-path tolerance on a tool-path run, where it was measured;
        # the default on every other generative run. Never the decision tolerance,
        # which was measured on option scores.
        twin_tolerance=(
            rules.tool_path_twin_tolerance
            if tool_path and rules is not None and rules.tool_path_twin_tolerance is not None
            else TWIN_TOLERANCE
        ),
        twin_tolerance_reason=(
            rules.tool_path_twin_tolerance_reason
            if tool_path and rules is not None and rules.tool_path_twin_tolerance is not None
            else ""
        ),
        family=rules.family if rules else None,
        lora_file=request.lora_file,
        runtime_env=envs.RUNTIME,
    )
    base_model = record.get("base_model")
    wire = (
        models.wire_format_for(models.canonical_model_id(base_model))
        if isinstance(base_model, str)
        else None
    )
    try:
        prompts, targets = _lora_probe_rows(request.data, request.limit, wire)
    except (OSError, ValueError) as exc:
        run.record(Check.failed(decision_verify.LORA_CHECK, f"the held-out rows: {exc}"))
        return None
    checks, fields, rank, limitations = decision_verify.verify_lora_generation(
        job, record, prompts, targets, events
    )
    run.manifest["lora"] = fields
    for said in limitations:
        run.limitation(said)
    failed = False
    for check in checks:
        run.record(check)
        failed = failed or check.outcome is not Outcome.PASSED
    return None if failed else rank


def structured_refusal(request: VerifyRequest, split: Split, contract: Any) -> str | None:
    """Why a split and a request cannot be measured as structured output together, or `None`.

    The rows decide whether this is structured output: a split whose rows give
    a `schema` is scored by `json-schema`, and `--scorer` has nothing to choose
    there except a scorer that would read the wrong thing.
    """
    if contract is None:
        if request.scorer == structured.SCORER:
            return (
                f"--scorer {structured.SCORER} was asked, and no held-out row gives a 'schema'. "
                "The json-schema scorer is chosen by rows that give one; drop --scorer and "
                "these rows choose their own"
            )
        return None
    if request.scorer in ("exact-text", "tool-call"):
        return (
            f"the held-out rows give a 'schema', and --scorer {request.scorer} was asked. Rows "
            f"with a schema are scored by {structured.SCORER}, which reads the answer as JSON; "
            "drop --scorer"
        )
    if request.declarations is not None:
        return (
            "the held-out rows give a 'schema', and --declarations was given. A structured-output "
            "model answers with a JSON value, never with a tool call"
        )
    if split.images or split.audio_clips or split.videos:
        return (
            "the held-out rows give a 'schema' and media. litetune measures structured output on "
            "text rows only"
        )
    return None


def contract_schema_refusal(path: Path | None, contract: Any) -> str | None:
    """Why `--contract`'s schema is not the held-out rows', or `None`.

    A structured-output bundle's contract carries the schema the application
    holds the model to (`structured_output`); measuring it against rows that
    give another, or none, would measure another contract. An unreadable file
    is the prompt-mode check's to report, which reads the same one.
    """
    if path is None:
        return None
    try:
        payload = structured.loads_strict(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    section = payload.get("structured_output") if isinstance(payload, dict) else None
    recorded = section.get("schema_sha256") if isinstance(section, dict) else None
    given = contract.schema_sha256 if contract is not None else None
    if recorded == given:
        return None
    if recorded is None:
        return f"the held-out rows give a schema ({given}), and {path} carries none"
    if given is None:
        return f"{path} carries the schema {recorded}, and the held-out rows give none"
    return f"the held-out rows give the schema {given}, and {path} carries {recorded}"


def trained_schema_refusal(reference: str, contract: Any) -> str | None:
    """Why these rows' schema is not the one the reference checkpoint was trained on, or `None`.

    `tune` records the digest of a structured-output split's schema beside the
    checkpoint (`structured_output_sha256` in `litetune.json`). The schema's
    property order is the order the model learned to write, and the bundle
    ships the held-out rows' schema as the contract, so held-out rows giving
    another schema -- or none, or one where training had none -- are refused
    rather than measured. A reference with no record (a Hub id, a checkpoint
    from before the field) has nothing to compare and is not refused.
    """
    try:
        read = read_training_record(reference)
    except (OSError, ValueError):
        # Not this check's to report: the prompt-mode check reads the same
        # record and fails `verify` on one it cannot read.
        return None
    if read is None:
        return None
    data, sidecar = read
    if "structured_output_sha256" not in data:
        return None
    recorded = data.get("structured_output_sha256")
    given = contract.schema_sha256 if contract is not None else None
    if recorded == given:
        return None
    if recorded is None:
        return (
            f"the held-out rows give a schema ({given}), and {sidecar} records that the reference "
            "was trained on rows without one"
        )
    if given is None:
        return (
            f"{sidecar} records that the reference was trained on rows with the schema "
            f"{recorded}, and the held-out rows give none"
        )
    return (
        f"the held-out rows give the schema {given}, and {sidecar} records that the reference "
        f"was trained on {recorded}. The schema's property order is the order the model writes "
        "its answer in, and the bundle would ship the held-out rows' schema as the contract"
    )


def _candidate_spelling(run: _Run, request: VerifyRequest) -> str | None:
    """How the completions the candidate was trained on were spelled; `None` when unknown.

    The bundle's contract states it of the candidate, so it is the candidate's own: what
    `convert` recorded in the `source.json` beside the file, whatever the reference is. The
    reference's record is read only where the reference is shown to be the candidate's source,
    for a `source.json` from before convert recorded the spelling; and with `--lora-file`,
    whose twin the LoRA checks hold to the adapter the file was written from, while the
    base's `source.json` does not describe the tuned model (`_twin`).
    """
    if request.lora_file is not None:
        return models.trained_spelling(request.reference)
    sha = _mapping_of(run.manifest.get("model")).get("sha256")
    sha = sha if isinstance(sha, str) else None
    source, _ = litertlm_source.read(_resolved(Path(request.model)), sha)
    if source is None:
        return None
    if litertlm_source.SPELLING in source:
        recorded = source[litertlm_source.SPELLING]
        return recorded if isinstance(recorded, str) else None
    twin = litertlm_source.twin_check(Path(request.model), sha, request.reference)
    if twin.relation is not litertlm_source.Relation.SAME:
        return None
    return models.trained_spelling(request.reference)


def run_verify(
    request: VerifyRequest,
    events: EventStream | None = None,
    backends: BackendPair | None = None,
) -> VerifyResult:
    """Verify one converted artifact (`_run_verify`), every CPU LiteRT-LM engine it opens caching
    into one folder of this run's own, removed when the run ends (`evaluate.cpu_engine_cache`).

    A cache folder that cannot be made is no reason not to verify: the engines then write no
    file cache, as before there was one, and only load more slowly.
    """
    with ExitStack() as stack:
        try:
            stack.enter_context(cpu_engine_cache())
        except OSError:
            logger.warning(
                "no engine cache folder could be made; engines load without one", exc_info=True
            )
        return _run_verify(request, events, backends)


def _scored_family(reference: str) -> str | None:
    """The family whose generations a run scores (`metrics.terminators_of`): the reference's,
    or None where litetune has no rule for it or cannot read what it is."""
    try:
        rules = models.identify(reference)
    except (OSError, ValueError):
        return None
    return rules.family if rules is not None else None


def _run_verify(
    request: VerifyRequest,
    events: EventStream | None = None,
    backends: BackendPair | None = None,
) -> VerifyResult:
    """`_verify_artifact`, its generations scored as its reference's family ends an answer: that
    family's own markers (SmolVLM2's `<end_of_utterance>`, `metrics.FAMILY_TERMINATORS`) end
    one too, and every other family's generations are scored as they were."""
    with metrics.terminators_of(_scored_family(request.reference)):
        return _verify_artifact(request, events, backends)


def _verify_artifact(
    request: VerifyRequest,
    events: EventStream | None = None,
    backends: BackendPair | None = None,
) -> VerifyResult:
    """Verify one converted artifact. Returns a status and a manifest.

    Raises nothing about the model: every failure becomes a check and a status,
    which is the point. The one thing that does come through is
    `envs.StageInterrupted` -- a termination signal reaching litetune while a
    stage was running. That is not a verdict and must not be turned into one,
    so it is deliberately allowed past.
    """
    events = events or EventStream(echo_json=False)
    # A run's own record of which host variables it dropped. Without this the
    # second `verify` in one process -- a notebook, a service -- inherits the
    # first one's "already said that" and reports nothing.
    envs.forget_reported_drops()
    events.stage_started("verify", model=str(request.model), reference=request.reference)
    # -- a VLA policy and its ONNX export: actions, not text ---------------------
    # First, because `_Run` resolves the scorer against the text scorers and has no
    # entry for "action". Recognised by what was given (`vla_dataset`), not by a flag.
    if _is_vla_run(request):
        return _verify_vla(request, events)
    run = _Run(request=request, events=events)

    # -- an LLM bundle compiled for an NPU runs on a phone's NPU, or not at all ---
    # First, before any routing by the reference: a decision or an embedding reference would
    # otherwise take the file to a path that only fails once it tries to run it.
    # `convert litertlm --npu` writes one with a convert.json naming its sha256; LiteRT-LM's CPU and
    # GPU have no kernel for its DISPATCH_OPs, so it is measured only with --backend npu, on
    # the phone adb reaches (`llm_npu_verify`).
    npu_bundle = llm_npu.npu_bundle(Path(request.model))
    if npu_bundle is not None:
        npu_refusal = _npu_llm_refusal(request, npu_bundle)
        if npu_refusal is not None:
            run.record(Check.failed("candidate", npu_refusal))
            return run.finish(Status.FAILED_HARNESS)
        run.manifest["harness"]["npu"] = {
            "soc": npu_bundle.soc,
            "cache_length": npu_bundle.cache_length,
            "longest_calibrated_tokens": npu_bundle.longest_calibrated_tokens,
            "family": npu_bundle.family,
        }

    # -- a folder onnxruntime-genai loads runs there ------------------------------
    # Before the routing by reference too, for the same reason: `convert onnx` wrote
    # it (or something with its layout did), and only generation, on text or with a
    # picture, has an ONNX runtime side.
    recipes_inside = onnx_convert.onnx_subfolders(Path(request.model))
    if recipes_inside:
        run.record(
            Check.failed(
                "candidate",
                onnx_verify.ROOT_HINT.format(
                    model=request.model,
                    names=", ".join(recipes_inside),
                    first=Path(request.model) / recipes_inside[0],
                ),
            )
        )
        return run.finish(Status.FAILED_HARNESS)
    onnx = onnx_convert.onnx_folder(Path(request.model)) if npu_bundle is None else None
    if onnx is not None:
        run.manifest["model"] = _onnx_provenance(onnx)
        onnx_refusal = _onnx_refusal(request, onnx)
        if onnx_refusal is not None:
            run.record(Check.failed("candidate", onnx_refusal))
            return run.finish(Status.FAILED_HARNESS)
        run.manifest["harness"]["onnx"] = {
            "family": onnx.family,
            "recipe": onnx.recipe,
            "execution_provider": onnx.execution_provider,
            "convert_json_matches": onnx.convert_json_matches,
            "report_problem": onnx.report_problem,
        }
        not_comparable = _onnx_comparable(request, onnx)
        if not_comparable is not None:
            run.record(Check.failed("comparable measurement", not_comparable))
            return run.finish(Status.FAILED_HARNESS)
        eos_unread = _onnx_eos_unread(onnx.path, request)
        if eos_unread is not None:
            run.limitation(eos_unread)
        if onnx.report_problem is not None:
            run.limitation(
                f"{onnx.report_problem}; the folder is measured as it is, and the family and "
                "recipe it was built with are not on record"
            )

    # -- a decision checkpoint is measured by option scoring --------------------
    # Before anything generative: such a model never generates in use, and the
    # checks below are about generations.
    # An embedding checkpoint records a decision too, and is measured by the
    # decider the application builds from its vectors: first.
    embedding_record = _embedding_record(request.reference)
    if embedding_record is not None:
        _scored_by_kind(run, request)
        # An embedding convert writes no source.json: its convert.json ties the
        # file to the checkpoint (`embedding_verify`). One that is there is read.
        if _not_its_source(run, request, only_if_recorded=True):
            return run.finish(Status.FAILED_HARNESS)
        return _verify_embedding(request, embedding_record, run, events)
    # -- can the rows file be written where it was asked for? -------------------
    # Before anything runs: a path that exists, or a directory that does not,
    # would otherwise surface after the whole measurement.
    if request.dump_rows is not None:
        unwritable = verify_rows.destination_refusal(request.dump_rows)
        if unwritable is not None:
            run.manifest["rows_file"] = verify_rows.not_written(request.dump_rows, unwritable)
            run.record(Check.failed("request", unwritable))
            return run.finish(Status.FAILED_HARNESS)
    decision_record, unreadable = _decision_record(request.reference)
    # A float twin is the decision path's, except beside a LoRA file on a generative
    # checkpoint, where the file's probe compares the twin with the file to the reference.
    decision_twin = request.float_twin is not None and request.lora_file is None
    if decision_record is not None or request.calibration is not None or decision_twin:
        _scored_by_kind(run, request)
        if request.backend == "npu":
            run.record(Check.failed("request", NPU_DECISION_REFUSAL))
            return run.finish(Status.FAILED_HARNESS)
        if _not_its_source(run, request, only_if_recorded=False):
            return run.finish(Status.FAILED_HARNESS)
        return _verify_decision(request, decision_record, unreadable, run, events)
    # -- a threshold no run against this reference can apply ---------------------
    # Refused before any model runs: against an untuned base the conversion cost
    # is never attributed (`_attribute`), so the gate could only ever say it
    # could not be applied, after both models had been measured. After the
    # decision and embedding routes, which refuse the role itself, as a VLA
    # policy does (`vla_verify`).
    if (
        request.reference_role is ReferenceRole.UNTUNED_BASE
        and request.max_conversion_cost is not None
    ):
        run.record(
            Check.failed(
                "request",
                f"--max-conversion-cost {request.max_conversion_cost} cannot be applied with "
                f"--reference-role {ReferenceRole.UNTUNED_BASE.value}: {CONFOUNDED}. Refused "
                "before running either model",
            )
        )
        return run.finish(Status.FAILED_HARNESS)

    if request.lora_file is not None and request.backend == "npu":
        run.record(
            Check.failed(
                "request",
                "--lora-file is not measured on the NPU: `convert litertlm --npu` compiles no "
                "LoRA slots",
            )
        )
        return run.finish(Status.FAILED_HARNESS)
    flags = tuple(
        f for f in request.embedding_flags if not (npu_bundle is not None and f == "--backend npu")
    )
    if flags:
        run.record(
            Check.failed(
                "request",
                f"{', '.join(flags)} {'does' if len(flags) == 1 else 'do'} not apply here: "
                "they are for an embedding checkpoint, one whose litetune.json "
                f"`tune --model` wrote for an embedding model ({named()}), and "
                f"{request.reference} records "
                f"none{model_dir_hint(request.reference)}"
                + (
                    f"; --backend npu also runs an LLM file `convert litertlm --npu` wrote, and "
                    f"{request.model} has no {llm_npu.REPORT_NAME} of that convert beside it "
                    "naming its sha256"
                    if "--backend npu" in flags
                    else ""
                )
                + ". Refused rather than ignored",
            )
        )
        return run.finish(Status.FAILED_HARNESS)

    # -- did the operator ask for a device litetune knows? ---------------------
    # First, because it costs nothing and everything after it costs minutes: a
    # LITETUNE_DEVICE litetune does not accept would otherwise surface only
    # once the candidate has been measured and the reference is about to start.
    # Read as "auto" instead, it would place the reference on the accelerator
    # it was set to avoid.
    try:
        device_setting(os.environ)
    except DeviceSettingError as exc:
        run.record(
            Check.unchecked(
                DEVICE_CHECK,
                f"verification was not attempted: {exc}",
                observed={DEVICE_VARIABLE: os.environ.get(DEVICE_VARIABLE)},
            )
        )
        return run.finish(Status.FAILED_HARNESS)

    # -- the split ---------------------------------------------------------
    with guard("held-out data") as sink:
        # A row's audio clip is read only when the reference takes clips; for any other
        # reference a split with one is refused, not scored as the row's text. A row's video is
        # read for a reference with a video spec, whose frames both sides are given as pictures.
        media = llm_video.split_media_for(request.reference)
        split = load_split(request.data, limit=request.limit, media=media)
        unheard = 0 if "audio" in media else llm_audio.audio_rows_in(request.data)
        # As for a clip: a reference without a video spec reads no row's video, so a split
        # with one is refused, not scored as the rows' text (`tune` refuses it alike).
        unseen = 0 if "video" in media else llm_video.video_rows_in(request.data)
        sink.append(
            Check.failed(
                "held-out data",
                f"{unheard} of the split's rows carry an audio clip, and {request.reference} "
                f"is not {llm_audio.audio_models()}, the models litetune trains on audio "
                "clips; scored as their text alone, the rows would measure answers to clips "
                "the model never hears",
                observed={"data": str(request.data), "rows": unheard},
            )
            if unheard
            else Check.failed(
                "held-out data",
                llm_video.unseen_videos(request.reference, unseen, "measure"),
                observed={"data": str(request.data), "rows": unseen},
            )
            if unseen
            else Check.passed(
                "held-out data",
                f"{split.n} examples ({len(split.labelled)} labelled), content {split.id}",
                observed=split.as_dict(),
            )
        )
    if run.record(sink[0]).outcome is not Outcome.PASSED:
        return run.finish(Status.ERROR)
    run.manifest["data"] = split.as_dict()
    if npu_bundle is not None and split.images:
        run.record(Check.failed("candidate", NPU_PICTURES))
        return run.finish(Status.FAILED_HARNESS)
    if npu_bundle is not None and split.videos:
        run.record(Check.failed("candidate", NPU_VIDEO))
        return run.finish(Status.FAILED_HARNESS)
    if onnx is not None and (split.images or split.videos):
        # A folder without its convert.json is taken for the reference's family, which the
        # comparability check above has held it to where convert.json names one.
        refused = onnx_verify.picture_refusal(onnx.path, _onnx_family(onnx, request))
        if refused is None and split.videos:
            # A video's frames reach the vision graph in one run: the folder's own record must
            # say it takes as many as the spec gives.
            refused = _onnx_frames_refusal(onnx, request)
        if refused is None:
            # What the folder's processor is held to around each picture: the reference's ids.
            refused = _reference_around(request)[1]
        if refused is not None:
            run.record(Check.failed("candidate", refused))
            return run.finish(Status.FAILED_HARNESS)
    if onnx is not None and split.audio_clips:
        refused = onnx_verify.audio_refusal(
            onnx.path, _onnx_family(onnx, request), request.reference
        )
        if refused is None:
            # What the folder's processor is held to in place of each clip: the reference's ids.
            refused = _reference_audio_around(request)[1]
        if refused is not None:
            run.record(Check.failed("candidate", refused))
            return run.finish(Status.FAILED_HARNESS)
    if npu_bundle is not None and split.audio_clips:
        run.record(Check.failed("candidate", NPU_AUDIO))
        return run.finish(Status.FAILED_HARNESS)
    # -- structured output: the rows name the scorer ------------------------
    contract = split.structured_output
    mismatch = (
        structured_refusal(request, split, contract)
        or trained_schema_refusal(request.reference, contract)
        or contract_schema_refusal(request.contract, contract)
    )
    if mismatch is not None:
        run.record(Check.failed("held-out data", mismatch))
        return run.finish(Status.FAILED_HARNESS)
    # -- what "correct" means: chosen by the rows, or by --scorer where it agrees --
    # Before anything runs: a scorer that reads the other shape of row scores
    # every row wrong on both sides, and only says so after the whole run.
    choice = choose_scorer(request.scorer, split)
    if isinstance(choice, str):
        run.record(Check.failed(SCORER_CHECK, choice))
        return run.finish(Status.FAILED_HARNESS)
    request = replace(request, scorer=choice.name)
    run.request = request
    run.manifest["scorer"] = (
        scorer_record(choice.name, choice.chosen_by)
        if choice.name is not None
        else {"name": None, "chosen_by": choice.chosen_by}
    )
    if contract is not None:
        run.manifest["structured_output"] = {
            "schema": dict(contract.schema),
            "schema_sha256": contract.schema_sha256,
            "spelling": _candidate_spelling(run, request),
        }
    if split.n < MIN_HELDOUT_EXAMPLES:
        run.limitation(
            f"held-out split has {split.n} examples, below {MIN_HELDOUT_EXAMPLES}: intervals here "
            "are wide enough to swamp the effects this tool measures, so treat differences as "
            "unresolved unless the interval says otherwise"
        )

    # Observable from the targets alone, before any generation, so it asserts no
    # cause and cannot fire where the condition is absent: it is a fact about
    # the held-out data, not about either model.
    if request.scorer == "exact-text":
        marked = sum(1 for e in split.labelled if metrics._strip_terminators(str(e.target))[1])
        if marked:
            run.limitation(
                f"{marked} of {len(split.labelled)} held-out targets end in a turn marker this "
                "tool lists at `harness.terminators`, so `exact-text` requires the generation to "
                "reproduce it. If those markers are your dataset's copy of the model's stop token "
                "rather than part of the answer, a runtime that consumes its stop token before "
                "returning text cannot reproduce them, and the difference between the two sides "
                "is a decoding artefact rather than a conversion cost."
            )

    # -- which calling convention is this measurement taken in? ------------
    # Resolved before the backends are built, so both sides are configured from
    # one decision and neither falls back to a default nobody made.
    with guard(CONTRACT_CHECK) as sink:
        try:
            decision = _resolve_mode(request, split)
        except PromptModeConflict as exc:
            # Two sources name different modes and one of them is what the
            # weights learned. No measurement either way can be attributed.
            sink.append(Check.unchecked(CONTRACT_CHECK, str(exc)))
    if sink:
        # A contract or a training record could not be read, or disagreed with
        # the record. Falling back to inference here would be a silent
        # substitution for a mode the caller had told us where to find.
        run.record(sink[0])
        return run.finish(Status.FAILED_HARNESS)

    run.manifest["harness"]["prompt_mode_decision"] = decision.as_dict()
    events.note(
        f"prompt mode {decision.mode.value} ({decision.source}): {decision.evidence}",
        prompt_mode=decision.mode.value,
        source=decision.source,
    )
    if decision.inferred:
        run.limitation(INFERRED_PROMPT_MODE.format(evidence=decision.evidence))
    request = replace(request, prompt_mode=decision.mode)
    if npu_bundle is not None and decision.mode is not PromptMode.RUNTIME_RENDERED:
        run.record(
            Check.failed(
                CONTRACT_CHECK,
                NPU_PROMPT_MODE.format(
                    runtime=PromptMode.RUNTIME_RENDERED.value, mode=decision.mode.value
                ),
            )
        )
        return run.finish(Status.FAILED_HARNESS)
    if onnx is not None and decision.mode is not PromptMode.RUNTIME_RENDERED:
        run.record(
            Check.failed(
                CONTRACT_CHECK, onnx_verify.PROMPT_MODE_REFUSAL.format(mode=decision.mode.value)
            )
        )
        return run.finish(Status.FAILED_HARNESS)

    # -- are these the declarations the checkpoint trained against? ---------
    # Before the backends, for the same reason the mode is: a model measured
    # against a different tool list than it learned is measured on another
    # task, and the number that comes out looks like a conversion cost.
    # Initialised before the guard, not inside it: `guard` turns an exception
    # into a recorded check rather than a raise, so an assignment made only in
    # the body is not one the code below can rely on.
    # A checkpoint that recorded declarations and a run given none is the same
    # disagreement from the other side: the model would be measured on a prompt
    # without the tool list it learned, which measured 0 of 5 on both sides.
    declarations: list | None = None
    with guard(DECLARATIONS_CHECK) as sink:
        recorded = recorded_declarations_sha256(request.reference)
        if request.declarations is None:
            # Only where the runtime renders them: in `prerendered` the prompts
            # already carry the tool list, so the flag changes nothing measured.
            if recorded is not None and request.prompt_mode is PromptMode.RUNTIME_RENDERED:
                sink.append(
                    Check.failed(
                        DECLARATIONS_CHECK,
                        f"the checkpoint at {request.reference} records that it was trained "
                        f"against declarations ({recorded}), and none were given. Pass "
                        "--declarations with the same file `tune` was given; without it the "
                        "model is measured on a prompt that lacks the tool list it learned",
                    )
                )
        else:
            declarations, listed = read_declarations(
                request.declarations, wire_format_for(request.reference).name
            )
            prerendered = request.prompt_mode is PromptMode.PRERENDERED
            # What `tune` records for this mode, so the manifest and the
            # checkpoint name the file the same way.
            digest = recorded_digest(listed, request.declarations, prerendered)
            if recorded is not None and not digest_matches(
                recorded, listed, request.declarations, prerendered
            ):
                sink.append(
                    Check.failed(
                        DECLARATIONS_CHECK,
                        f"{request.declarations} hashes {digest}, and the checkpoint at "
                        f"{request.reference} records {recorded}. The model learned to call one "
                        "tool list and would be measured against another",
                    )
                )
    if sink:
        run.record(sink[0])
        return run.finish(Status.FAILED_HARNESS)
    if request.declarations is not None:
        run.manifest["harness"]["declarations_sha256"] = digest
    # A reference whose LoRA trained on a 4-bit base is the merged checkpoint like any
    # other, so the conversion cost reads as usual; what it was trained on is said here.
    trained = read_training_record(request.reference)
    quantized = trained[0].get("quantized_base") if trained is not None else None
    if quantized:
        run.manifest["harness"]["quantized_base"] = quantized
        run.limitation(
            "the float reference is a LoRA trained on a 4-bit base (QLoRA) and merged into those "
            "weights, dequantized: the conversion cost is measured from there and does not "
            "include what training in 4 bits cost"
        )

    # -- does the scorer read what the tool path returns? -------------------
    # Known from the rule alone, so refused here: before the LoRA probe and the
    # backends, each of which can take minutes. Backends the caller supplies
    # choose the path themselves and are checked once they exist (below).
    if backends is None and request.scorer is not None and request.scorer != "tool-call":
        on_tool_path, _ = _tool_path_reason(request, declarations)
        if on_tool_path:
            run.record(
                Check.failed(
                    SCORER_CHECK,
                    _tool_path_scorer_refusal(request.scorer, run.manifest["scorer"]["chosen_by"]),
                )
            )
            return run.finish(Status.FAILED_HARNESS)

    # -- what does litetune know about this model family? ------------------
    rules_for, rules = _model_rules(request)
    run.manifest["model_rules"] = models.report(rules_for)
    if (unidentified := _unidentified_reference(request)) is not None:
        run.limitation(unidentified)
    for text in rules.limitations if rules is not None else ():
        run.limitation(text)

    # -- rows with a picture -------------------------------------------------
    # Before the backends: what the reference is given for each picture comes
    # from the checkpoint's record, and a record or a processor that is not the
    # one the pictures were trained through leaves nothing to compare.
    pictures: PictureInputs | None = None
    if split.images is not None or split.videos is not None:
        refusal, pictures = _picture_inputs(request, split)
        if refusal is not None:
            run.record(refusal)
            return run.finish(Status.FAILED_HARNESS)
        assert pictures is not None
        video = pictures.video
        accepted = Check.passed(
            VIDEOS_CHECK if video is not None else PICTURES_CHECK,
            (
                f"{video['rows']} rows with a video, {video['videos']} videos of "
                f"{video['frames']['min']} to {video['frames']['max']} frames by recipe "
                f"{video['recipe']}"
                if video is not None
                else f"{len(pictures.images)} rows with a picture"
            )
            + "; the reference's processor files and the bundle template (sha256 "
            f"{pictures.template_sha256[:12]}) are the ones `tune` recorded",
            observed=pictures.as_dict(),
        )
        run.record(accepted)
        run.manifest["harness"]["pictures"] = pictures.as_dict()
        if video is not None:
            run.limitation(
                VIDEOS_COMPARED.format(recipe=video["recipe"], tokens=pictures.vision_tokens)
            )
        if onnx is not None:
            run.limitation(onnx_verify.PICTURES_COMPARED.format(tokens=pictures.vision_tokens))
        else:
            run.limitation(PICTURES_COMPARED.format(tokens=pictures.vision_tokens))
            run.limitation(PICTURE_PREFILL_UNCHECKED)

    # -- rows with an audio clip -----------------------------------------------
    # The same, for clips: the record, the processor and the template `tune`
    # trained them through, and the backends it measured them on.
    audio: AudioInputs | None = None
    if split.audio_clips is not None:
        refusal, audio = _audio_inputs(
            request,
            split,
            onnx=onnx is not None,
            provider=onnx.execution_provider if onnx is not None else None,
        )
        if refusal is not None:
            run.record(refusal)
            return run.finish(Status.FAILED_HARNESS)
        assert audio is not None
        run.record(
            Check.passed(
                AUDIO_CHECK,
                f"{len(audio.clips)} rows with an audio clip; the reference's processor files "
                f"and the bundle template (sha256 {audio.template_sha256[:12]}) are the ones "
                "`tune` recorded",
                observed=audio.as_dict(),
            )
        )
        run.manifest["harness"]["audio"] = audio.as_dict()
        if onnx is not None:
            run.limitation(onnx_verify.audio_compared(_onnx_family(onnx, request)))
        else:
            run.limitation(AUDIO_COMPARED)
            run.limitation(AUDIO_PREFILL_UNCHECKED)
            run.limitation(
                AUDIO_TOKENS_DIFFER.format(differ=audio.tokens_differ, clips=len(audio.clips))
            )

    # -- a LoRA file on a base with slots ------------------------------------
    # Before the generation: the file is checked against the base and shown
    # bound, and with --float-twin (required for a base with MLP slots) the twin
    # with the file is compared with the reference token by token
    # (`decision_verify.verify_lora_generation`).
    if request.lora_file is not None:
        on_tool_path, _ = _tool_path_reason(request, declarations)
        rank = _check_lora_generation(run, request, decision.mode, events, on_tool_path)
        if rank is None:
            return run.finish(Status.FAILED_HARNESS)
        request = replace(request, lora_rank=rank)
        if pictures is not None or audio is not None:
            run.limitation(
                "the LoRA file's binding was shown in text sessions, on the engine that "
                "generated as well; that the runtime applies it in a session sent a "
                + ("picture" if pictures is not None else "clip")
                + " rests on the generated answers alone"
            )

    # Immediately before the generative candidate can open its GPU engine. The
    # decision path above disables caching instead, and never reaches here.
    if request.backend == "gpu":
        default_cache = _default_gpu_cache_limitation(request.model, sys.platform)
        if default_cache is not None:
            run.limitation(default_cache)

    # A text split calls it as it always has, so a stand-in that takes two
    # arguments still stands in for it.
    if backends is not None:
        pair = backends
    elif pictures is not None:
        pair = build_backends(request, declarations, pictures)
    elif audio is not None:
        pair = build_backends(request, declarations, audio=audio)
    else:
        pair = build_backends(request, declarations)
    if pictures is not None:
        inspect_backend = getattr(pair.candidate, "picture_backend_problem", None)
        if callable(inspect_backend):
            with guard(VISION_BACKEND_CHECK) as sink:
                problem = inspect_backend(events)
                if problem is not None:
                    sink.append(Check.failed(VISION_BACKEND_CHECK, problem))
            if sink:
                run.record(sink[0])
                return run.finish(Status.FAILED_HARNESS)
    # Which path the candidate is measured through, and why. From what actually
    # runs rather than from the rule alone: a caller that supplies its own
    # backends has chosen the path itself, and a manifest that named the rule's
    # answer instead would describe a run that did not happen.
    chosen, why = _tool_path_reason(request, declarations)
    ran = pair.candidate.scores_structurally
    run.manifest["harness"]["tool_path_selection"] = {
        "tool_path": ran,
        "why": why if ran == chosen else SUPPLIED_BACKENDS,
    }
    if ran and request.scorer is not None and request.scorer != "tool-call":
        # Here only for backends the caller supplied: with litetune's own, the
        # rule's answer was refused before anything was built (above).
        run.record(
            Check.failed(
                SCORER_CHECK,
                _tool_path_scorer_refusal(request.scorer, run.manifest["scorer"]["chosen_by"]),
            )
        )
        return run.finish(Status.FAILED_HARNESS)

    # -- do both sides put the same prompt tokens in front of the model? ---
    # Before any generation: a candidate and a reference that were shown
    # different prompts produce a difference no score can attribute, and the
    # generations are the expensive part of this run.
    if decision.mode is PromptMode.RUNTIME_RENDERED:
        if pair.rendering is None:
            reason = (
                "the backends were supplied by the caller without a rendering observer, so "
                "nothing established that the runtime and the reference render these prompts into "
                "the same token ids"
            )
            run.manifest["harness"]["rendering_check"] = {"applied": False, "reason": reason}
            run.limitation(reason)
        else:
            # Written before the attempt: if `observe` raises, the guard records
            # the failure in the checks, and a manifest reader still finds this
            # key rather than a KeyError on the one path where it matters.
            run.manifest["harness"]["rendering_check"] = {
                "applied": False,
                "reason": "the rendering check did not finish",
            }
            with guard(RENDERING_CHECK) as sink:
                comparison = pair.rendering.observe(split.prompts, events=events)
                run.manifest["harness"]["rendering_check"] = comparison.as_dict()
                threads_said = (
                    comparison.cpu_threads.limitation("the rendering check")
                    if comparison.cpu_threads
                    else None
                )
                if threads_said:
                    run.limitation(threads_said)
                sink.append(comparison.check())
            if run.record(sink[0]).outcome is not Outcome.PASSED:
                # Could not look, or looked and found the sides differ. Neither is
                # a verdict about the model, and neither leaves anything to score.
                _limit_phone_left(run, pair.candidate)
                return run.finish(Status.FAILED_HARNESS)
    else:
        run.manifest["harness"]["rendering_check"] = {
            "applied": False,
            "reason": "prerendered: neither side applies a chat template, so there is no "
            "rendering to compare",
        }

    # -- the candidate -----------------------------------------------------
    # An empty sink means the evaluator returned; anything in it is the reason
    # it did not, and that is `could not check`, not a verdict.
    with guard("run candidate model") as sink:
        candidate = evaluate(pair.candidate, split, label="candidate", events=events)
    _limit_phone_left(run, pair.candidate)
    if sink:
        if pictures is not None:
            # The driver writes its vision choice before constructing the
            # engine. Preserve that early report even when generation raises
            # and `evaluate` cannot return an Evaluation.
            early_engine = pair.candidate.describe()
            run.manifest["measurements"]["candidate"] = {"engine": early_engine}
            given_vision = early_engine.get("vision_backend")
            constraints = early_engine.get("vision_backend_constraints")
            early_vision_reason = early_engine.get("vision_backend_reason")
            if isinstance(given_vision, str):
                run.manifest["harness"]["pictures"]["candidate_vision_backend"] = given_vision
            run.manifest["harness"]["pictures"]["vision_backend_constraints"] = constraints
            if isinstance(early_vision_reason, str) and early_vision_reason:
                run.limitation(early_vision_reason)
        run.record(sink[0])
        return run.finish(Status.FAILED_HARNESS)
    run.manifest["measurements"]["candidate"] = candidate.as_dict()
    if npu_bundle is not None:
        _limit_npu(run, npu_bundle, pair.candidate)
    onnx_text = (
        pair.candidate.text
        if isinstance(pair.candidate, onnx_verify.OnnxToolPathBackend)
        else pair.candidate
    )
    if isinstance(onnx_text, onnx_verify.OnnxTextBackend):
        for text in onnx_verify.limitations(onnx_text):
            run.limitation(text)
    if isinstance(pair.candidate, onnx_verify.OnnxToolPathBackend):
        run.limitation(onnx_verify.CALLS_READ_BY)
    if pictures is not None:
        given_vision = candidate.engine.get("vision_backend")
        constraints = candidate.engine.get("vision_backend_constraints")
        vision_reason = candidate.engine.get("vision_backend_reason")
        if isinstance(given_vision, str):
            run.manifest["harness"]["pictures"]["candidate_vision_backend"] = given_vision
        run.manifest["harness"]["pictures"]["vision_backend_constraints"] = constraints
        if isinstance(vision_reason, str) and vision_reason:
            run.limitation(vision_reason)
        elif (
            given_vision in ("cpu", "gpu")
            and given_vision != request.backend
            and isinstance(constraints, Mapping)
            and constraints
        ):
            shown = ", ".join(
                f"{section}={value!r}"
                for section, value in sorted(constraints.items(), key=lambda item: str(item[0]))
            )
            run.limitation(
                f"--backend {request.backend} was asked for, but the bundle's vision encoder "
                f"state {shown}, so the candidate Engine was given a "
                f"{given_vision.upper()} vision backend; the constraints are recorded from "
                "the bundle"
            )
    # The terminator vocabulary is `metrics.TERMINATORS`, recorded at
    # harness.terminators. A count here moves only for a marker the vocabulary
    # lists but the runtime did not consume. On a litert-lm candidate it has
    # been observed at zero -- and nothing between the runtime and here
    # removes a stop token: the driver script writes the stream's own text
    # items to JSONL, and the only edits on the way are the channel markers it
    # composes around channel content and a `.strip()`. So what is trimmed here
    # is what the runtime handed back, not what survived a scrape. A candidate
    # count
    # above zero is the model emitting its terminator as text and continuing,
    # the defect README describes as "trained to emit the wrong one never
    # closes its turn".
    candidate_trimmed = _trimmed_record(candidate)
    run.manifest["measurements"]["candidate"]["terminators_trimmed"] = candidate_trimmed
    prompt_opened = bool(rules and rules.prompt_opens_reasoning)
    run.manifest["measurements"]["candidate"]["reasoning_removed"] = _reasoning_record(
        candidate, prompt_opened
    )
    # Not on an ONNX candidate: its text is its generated ids decoded with special tokens kept,
    # as the reference's is (`onnx_verify`), so a terminator at its end is the stop token it
    # generated, not one a runtime failed to consume.
    if candidate_trimmed["generations_trimmed"] and not isinstance(
        pair.candidate, onnx_verify.OnnxTextBackend | onnx_verify.OnnxToolPathBackend
    ):
        run.limitation(
            f"{candidate_trimmed['generations_trimmed']} of "
            f"{candidate_trimmed['over_generations_that_ran']} candidate generations end in a "
            "marker from `harness.terminators` that the runtime did not consume, one of them "
            f"carrying {candidate_trimmed['most_trimmed_from_one_generation']}. On a litert-lm "
            "run the runtime consumes its own stop token before returning text, so this is the "
            "model emitting a terminator as text and continuing"
        )
    if candidate.prompt_mode is not decision.mode:
        # Only reachable when the caller supplied their own backends:
        # `build_backends` configures both sides from the decision. The
        # measurement's own mode is the one that describes the numbers, so the
        # manifest carries both rather than letting them silently disagree.
        run.limitation(
            f"the prompt mode resolved as {decision.mode.value} ({decision.source}) but the "
            f"candidate was measured {candidate.prompt_mode.value}: the backend was supplied by "
            "the caller and did not take the resolved mode. The mode recorded against the "
            "measurement is the one the numbers were produced in"
        )
    # This limitation carries no measurement, deliberately. "an optimistic
    # estimate" was the previous wording and was half wrong -- `export.GPU_ACTIVATION`'s
    # table supports it for bundles with no activation key and not for keyed ones
    # -- but every attempt to state that here needed the numbers, and the numbers
    # are one phone, one recipe, one model, none of them the run holding this
    # manifest. A per-run limitation quoting another run's figures is the
    # borrowing this whole correction exists to undo, and it rots: every review
    # finding against the old wording but the first was about the borrowed half.
    # What is true of every run is the sentence below, and it points at
    # docs/limitations.md, where the figures live with the conditions that make
    # them readable.
    #
    # Silenced only for a litert-lm run on its GPU backend, and only when the
    # backend was observed rather than asked for: there, and only there, the
    # sentence would name the executor the run already used. An NPU, a torch
    # cuda device, an unestablished backend and a backend nobody read back all
    # keep it.
    # `or` rather than a default: a third-party backend may put the key there
    # with a null value, which `.get`'s default does not cover, and this module
    # promises never to raise.
    backend = str(candidate.engine.get("backend") or UNKNOWN_BACKEND)
    engine = str(candidate.engine.get("engine") or UNKNOWN_BACKEND)
    # The stem, not only the caveat. Gating the caveat alone left the sentence
    # "measured on the gpu backend of litert-lm" in the manifest and merely
    # appended a contradiction to it, which is the claim this file is here to
    # not make, with a footnote.
    established = backend_established(candidate.engine)
    measured_on = (
        f"measured on the {backend} backend of {engine}"
        if established
        else f"asked {engine} for its {backend} backend; nothing established which device "
        "served the run"
    )
    if not established and (engine.lower(), backend.lower()) == GPU_MEASURED:
        # Asked for the very executor the other caveat compares against: the
        # doubt is not which executor it predicts but whether it ran there.
        run.limitation(
            f"{measured_on}, so this may not be a GPU number. litetune reads GPU work from the "
            "kernel on macOS and from the selected adapter's GPU engine counters on Windows, "
            "and on Linux takes the hardware adapter the runtime names together with nvidia-smi "
            "listing the process; only a reading that shows it establishes the GPU, and "
            "https://github.com/DenisovAV/litetune/blob/main/docs/limitations.md says what "
            "each reading is"
        )
    elif engine == onnx_verify.ENGINE:
        provider = str(candidate.engine.get("execution_provider") or "cpu")
        evidence = candidate.engine.get("gpu_evidence")
        if provider == "cpu":
            run.limitation(
                f"{measured_on}: onnxruntime's CPU execution provider, which the folder is built "
                "for. Another provider, or another CPU, is not measured by this number"
            )
        elif established and isinstance(evidence, str) and evidence:
            run.limitation(
                f"{measured_on}: onnxruntime's {provider} execution provider, which the folder is "
                f"built for; {evidence}. Another GPU, or another provider, is not measured by "
                "this number"
            )
        else:
            run.limitation(
                f"{measured_on}: the folder is built for onnxruntime's {provider} execution "
                "provider and the runtime was asked for it, but no reading showed the work on a "
                "GPU (litetune reads the kernel on macOS and nvidia-smi on Linux), so this may "
                "not be a GPU number"
            )
            if sys.platform == "win32":
                run.limitation(onnx_verify.WINDOWS_UNREAD)
    elif not established or (engine.lower(), backend.lower()) != GPU_MEASURED:
        run.limitation(
            f"{measured_on}. litert-lm's GPU backend is a different executor and this "
            "number does not predict it; "
            "https://github.com/DenisovAV/litetune/blob/main/docs/limitations.md carries what "
            "one bundle measured on each, and what has to be in a bundle for the comparison to "
            "mean anything"
        )
    else:
        # Not dropped but replaced: what the caveat warned about is still true
        # of every GPU but this one. The reading shows work on this host's
        # GPU, through this runtime, with the activations litetune chose --
        # which predicts neither a phone's GPU, a different backend of the
        # same runtime, nor an app that leaves the bundle's key to decide. The
        # reading is said as the backend recorded it (`evaluate.gpu_evidence`).
        evidence = candidate.engine.get("gpu_evidence")
        if not isinstance(evidence, str) or not evidence:
            # A backend that says it observed the GPU and not how: litetune's
            # own always say (`evaluate.gpu_evidence`).
            evidence = "the backend reported GPU work from the candidate's process, not how"
        run.limitation(
            f"{measured_on}: {evidence}. That is litert-lm's GPU backend here, with fp32 "
            "activations passed by litetune; a phone's GPU is a different backend of the same "
            "runtime, and an app there gets the activations the bundle declares"
        )
    if backend.lower() == "gpu":
        selected = candidate.engine.get("adapter_selected_note")
        if isinstance(selected, str) and selected:
            run.limitation(selected)
        _limit_gpu_reading(run, candidate.engine)
    _limit_runtime_named(run, candidate.engine)
    _limit_cpu_threads(run, pair.candidate)
    # litert-lm's: an ONNX folder's vision model runs on the folder's provider, which the
    # limitation of its own above says (`onnx_verify.PICTURES_COMPARED`).
    if pictures is not None and engine != onnx_verify.ENGINE:
        if candidate.engine.get("vision_backend") == "cpu":
            threads = candidate.engine.get("cpu_threads") or {}
            used = threads.get("threads") if isinstance(threads, Mapping) else None
            text = (
                "was given the GPU backend"
                if candidate.engine.get("backend") == "gpu"
                else f"was given {used} thread(s)"
                if used
                else "was left at the default count too"
            )
            run.limitation(PICTURE_THREADS.format(text=text))
        elif candidate.engine.get("vision_backend") is None:
            run.limitation(PICTURE_BACKEND_UNKNOWN)
        if pictures.video is not None and "max_num_tokens_sent" in candidate.engine:
            tokens = candidate.engine.get("max_num_tokens_sent")
            run.limitation(
                VIDEO_MAX_NUM_TOKENS.format(tokens=tokens)
                if tokens
                else "the candidate's driver reported no max_num_tokens given to the engine for "
                "rows with a video, so which cache length they ran at is not recorded"
            )
    if audio is not None:
        threads = candidate.engine.get("cpu_threads") or {}
        used = threads.get("threads") if isinstance(threads, Mapping) else None
        run.limitation(
            AUDIO_ENCODER_CPU.format(
                threads=(
                    f"it was given the text backend's {used} thread(s)"
                    if used
                    else "it was left at the runtime's default thread count, as the text backend"
                )
            )
        )

    # Check 5 (divergence) is deferred: the caller decides whether it applies,
    # and generating the reference before the candidate is known alive would pay
    # for a comparison that must not be made.
    if pair.candidate.scores_structurally:
        # The tier reads text, and this candidate produced calls. Its checks --
        # non-empty output, a turn terminator, leaked control tokens -- would
        # fail every row of a perfectly healthy tool-path run, which is a
        # statement about the tier rather than about the model. What replaces
        # it is stronger than any of them: the runtime returned a structured
        # call, which it does only for output its own parser accepted.
        live = _tool_path_liveness(candidate, pair.candidate)
        if isinstance(pair.candidate, ToolPathBackend):
            # What each mode's rows say, written now: a run that ends at the
            # liveness check still carries the runtime's reasons. Quality, when
            # it is reached, replaces this with the scored report.
            run.manifest["tool_path"] = {
                "modes": {
                    mode: _unanswered(rows, list(range(len(rows))))
                    for mode, rows in pair.candidate.rows.items()
                }
                | _unavailable_modes(pair.candidate)
            }
            _runtime_version_limitation(run, pair.candidate)
    else:
        live = liveness_tier(
            candidate,
            thresholds=request.thresholds,
            baseline=None,
            baseline_absent_reason=None,
            events=events,
        )
    run.manifest["liveness"]["candidate"] = live.as_dict()
    if live.outcome is Outcome.UNCHECKED:
        return run.finish(Status.FAILED_HARNESS)
    if live.outcome is Outcome.FAILED:
        # The rows it ran, unscored, where they were asked for: which rows were empty or ran
        # on is what a reader needs to find why, and the manifest names only counts.
        if request.dump_rows is not None and not pair.candidate.scores_structurally:
            _dump_rows(
                run,
                request.dump_rows,
                lambda: verify_rows.unscored_rows(split.examples, candidate.generations),
                unscored=True,
            )
        return run.finish(Status.FAILED_SMOKE)

    # -- do we need the reference? ----------------------------------------
    labelled = split.labelled
    needs_reference = bool(labelled) or request.reference_role is ReferenceRole.UNTUNED_BASE
    if not needs_reference:
        _skip_divergence(live)
        run.manifest["liveness"]["candidate"] = live.as_dict()
        run.manifest["measurements"]["reference"] = Unavailable(
            "no labelled examples, so the reference was not run"
        ).as_dict()
        run.manifest["quality"] = Unavailable(UNMEASURED_REASON).as_dict()
        run.manifest["attribution"] = _unattributable("quality was not measured on either side")
        return run.finish(Status.UNMEASURED)

    # -- can the reference's environment even load this model? -------------
    # Checked here rather than earlier because it is a fact about the reference
    # side: a version too old raises `AttributeError: 'list' object has no
    # attribute 'keys'` from inside a tokenizer load, and a named check is worth
    # more than that traceback.
    if rules is not None and rules.min_transformers:
        version_check = models.transformers_check(
            rules_for,
            rules,
            models.declared_version(pair.reference.describe().get("requirements") or ()),
            f"the reference backend ({pair.reference.name})",
            unknown_reason="it declares no pinned transformers version",
        )
        run.record(version_check)
        if version_check.outcome is Outcome.FAILED:
            return run.finish(Status.FAILED_HARNESS)
        if not version_check.conclusive:
            run.limitation(version_check.detail)

    with guard("run reference model") as sink:
        reference = evaluate(pair.reference, split, label="reference", events=events)
    if sink:
        run.record(sink[0])
        return run.finish(Status.FAILED_HARNESS)
    run.manifest["measurements"]["reference"] = reference.as_dict()
    if audio is not None:
        # The rule `tune`'s record is held to (`llm_audio.attention_problem`):
        # a reference whose audio tower is not shown to have run with a working
        # mask measured something else, so nothing is compared against it.
        attention = reference.engine.get("audio_attention")
        run.manifest["harness"]["audio"]["reference_attention"] = attention
        problem = llm_audio.attention_problem(attention, "audio_attention")
        if problem is not None:
            run.record(
                Check.failed(
                    AUDIO_ATTENTION_CHECK,
                    AUDIO_ATTENTION_UNSHOWN.format(problem=problem),
                    observed={"audio_attention": attention},
                )
            )
            return run.finish(Status.FAILED_HARNESS)
        run.record(
            Check.passed(
                AUDIO_ATTENTION_CHECK,
                "the reference's audio tower ran with an attention mask that keeps padding out: "
                "its output at a clip's frames did not move when padding was added",
                observed={"audio_attention": attention},
            )
        )
    # `tune.py` records a limitation when the training side's own device probe
    # could not answer, and another when a CUDA build sees no device -- see
    # `run_tune`. The reference side asks the identical question through the
    # identical `envs.resolve_device` and used to drop both answers on the
    # floor: an unanswered probe reached only `events.note`, which `--json`
    # does not capture, and `device_mismatch` below excludes the unknown
    # sentinel from producing a limitation by design, so neither case reached
    # the manifest. `isinstance` rather than a wider `getattr`: only
    # `HuggingFaceBackend` runs this probe at all, and this is the reason a
    # `LiteRtLmBackend` candidate is not expected to have one.
    if isinstance(pair.reference, HuggingFaceBackend) and pair.reference.last_probe is not None:
        probe = pair.reference.last_probe
        if not probe.answered:
            # The tail depends on whether a probe was attempted, and that is
            # a field rather than a phrase found in `detail`: a sentence built
            # in another module is not a protocol, and the first rewording
            # would have taken this branch out silently.
            #
            # Where the probe ran and could not answer, the generation script
            # still starts and picks a device itself, so its run report is the
            # place to look. Where there was nothing to probe, the environment
            # is unusable and no script starts -- `env.run` reaches a missing
            # interpreter -- so promising a run report points at an artifact
            # that does not exist.
            tail = (
                "so the reference run's device was not established before it started. The "
                "generation script decided for itself and reports what it chose in its own "
                "run report"
                if probe.attempted
                else "so the reference run has no device on record"
            )
            run.limitation(f"{probe.detail}, {tail}")
        elif (
            probe.cuda_build_without_a_device
            or probe.cpu_on_macos
            or probe.source == DEVICE_VARIABLE
        ):
            run.limitation(probe.detail)
        if pair.reference.mps_refusal is not None:
            run.limitation(pair.reference.mps_refusal)
        if pair.reference.mps_memory is not None:
            for text in pair.reference.mps_memory.limitations:
                run.limitation(text)
        if pair.reference.mps_environment_mismatch is not None:
            run.limitation(pair.reference.mps_environment_mismatch)
        # A reference reused from the cache ran under the memory policy of the
        # run that produced it, whose limitations the cache kept.
        for text in pair.reference.cached_limitations:
            run.limitation(text)
        if pair.reference.mps_out_of_memory is not None:
            # The record itself is in the reference's engine description. A
            # mismatch goes with the advice: the budget it names may not be
            # the limit the script ran under.
            oom = pair.reference.mps_out_of_memory
            mismatch = oom.get("mps_environment_mismatch")
            run.limitation(
                "the float reference ran out of memory on mps and was started again, from the "
                f"first prompt, on the CPU. On mps: {oom['advice']}"
                + (f". On that attempt, {mismatch}" if mismatch else "")
            )
    # Read off the measurement rather than the backend, like the device: what
    # the manifest records is what the limitation names.
    left_out = _reference_settings_left_out(reference.engine)
    if left_out is not None:
        run.limitation(left_out)
    # Same vocabulary, opposite baseline: `generate` on the transformers side
    # halts at the first eos, so a generation that stopped on its own carries
    # at least one terminator -- but not every generation is guaranteed to
    # stop on its own: the share checked below tolerates some ending without
    # one, for a marker the vocabulary does not list or one that ran to the
    # token bound instead. Nor is one the fixed count even for a generation
    # that did stop cleanly: a family whose eos set does not include its own
    # template close runs past it into `<end_of_turn>` then `<eos>`, two
    # markers on a healthy run, so this count has no single fixed value to
    # compare against either way.
    run.manifest["measurements"]["reference"]["terminators_trimmed"] = _trimmed_record(reference)
    run.manifest["measurements"]["reference"]["reasoning_removed"] = _reasoning_record(
        reference, bool(rules and rules.prompt_opens_reasoning)
    )

    # The reference is one side of the comparison; if it did not generate, the
    # comparison is unavailable rather than the candidate being at fault.
    ref_live = liveness_tier(
        reference,
        thresholds=request.thresholds,
        baseline=None,
        baseline_absent_reason="the reference is the baseline; it is not compared against itself",
        events=events,
    )
    run.manifest["liveness"]["reference"] = ref_live.as_dict()
    if not ref_live.passed:
        run.record(
            Check.unchecked(
                "reference is comparable",
                "the reference model's own liveness tier did not pass "
                f"({ref_live.outcome.value}); the comparison was not attempted",
                observed=ref_live.as_dict(),
            )
        )
        return run.finish(Status.FAILED_HARNESS)

    # The reference-terminator invariant. `HuggingFaceBackend` is configured
    # with `skip_special_tokens=False` and `generate` halts at eos, so every
    # generation it returns should end in a marker `TERMINATORS` lists. Zero
    # A share, not an all-or-nothing test: one generation that happens to end
    # in a marker the vocabulary does know cannot vouch for the rest. Checked
    # per generation and compared against a threshold recorded beside the
    # others, because a generation that ran to the token bound is indis-
    # tinguishable in the text from one that closed with an unknown marker. Checked only on the
    # `transformers` engine: a fake or a future backend that already decodes
    # with special tokens stripped would trip this for a reason that has
    # nothing to do with the vocabulary.
    # Every generation here has run: the tier above refuses the comparison on the
    # first failed one. The filter is kept so this count and `terminators_trimmed`
    # describe the same population rather than agreeing by accident.
    #
    # Below the threshold nothing here says how much of the tolerated share
    # was scored, or which of its two causes produced any one row of it: a
    # marker the vocabulary does not recognise and a generation cut at the
    # token bound read identically in the text, and the two move a scored
    # comparison in opposite ways. Telling them apart needs a fact this text
    # does not carry -- what `generate` actually halted on, recorded per
    # generation at the point it happens rather than inferred afterwards from
    # a vocabulary.
    reference_ran = [g for g in reference.generations if g.ok]
    if pair.reference.describe().get("engine") == "transformers" and reference_ran:
        unterminated = unterminated_count(reference)
        share = unterminated / len(reference_ran)
        if share > request.thresholds.max_unterminated_share:
            unrecognised = next(
                (g.text for g in reference_ran if not ends_with_terminator(g.text)), ""
            )
            detail = (
                "the reference decoder is asked to keep special tokens, so a generation that "
                f"stopped on its own ends in one -- {unterminated} of {len(reference_ran)} did "
                f"not ({share:.4f}, threshold {request.thresholds.max_unterminated_share:.2f}). "
                "Either this model's turn terminator is absent from `harness.terminators`, or "
                "that many generations ran to the token limit without closing their turn. "
                "Either way a comparison against them comes down to a marker rather than an "
                "answer."
            )
            run.record(
                Check.unchecked(
                    "reference terminator recognised",
                    detail,
                    observed={
                        "generations_ran": len(reference_ran),
                        "unterminated": unterminated,
                        "unterminated_share": round(share, 6),
                        "threshold": request.thresholds.max_unterminated_share,
                        "terminators": list(metrics.active_terminators()),
                        "first_unrecognised_tail": unrecognised[-24:],
                    },
                )
            )
            run.manifest["quality"] = Unavailable(detail).as_dict()
            run.manifest["attribution"] = _unattributable(detail)
            return run.finish(Status.FAILED_HARNESS)

    # -- were both sides measured the same way? ---------------------------
    mismatch = harness_mismatch(candidate, reference)
    if mismatch is not None:
        run.record(Check.failed("comparable measurement", mismatch))
        run.manifest["harness"]["equivalent"] = False
        run.manifest["harness"]["mismatch"] = mismatch
        run.manifest["attribution"] = _unattributable(mismatch)
        return run.finish(Status.FAILED_HARNESS)
    run.record(
        Check.passed(
            "comparable measurement",
            f"both sides: {candidate.prompt_mode.value} prompts, split {candidate.split_id}, "
            f"{candidate.decode.fingerprint}",
        )
    )
    # Not a refusal. `harness_mismatch` above refuses the differences that
    # make the two numbers answer different questions; a device difference
    # makes them answer the same question on different hardware, which is
    # reported and kept. See `evaluate.device_mismatch`.
    devices = device_mismatch(candidate, reference)
    if devices is not None:
        run.limitation(devices)
        run.manifest["harness"]["device_mismatch"] = devices
    for point in (candidate, reference):
        if point.batch_failures:
            run.limitation(
                f"{point.batch_failures} of {point.n} {point.label} generations came from a "
                f"process that did not end cleanly -- it exited non-zero after writing them, or "
                f"was killed before it finished the split; the outputs exist and are scored, but "
                f"the run that produced them did not complete"
            )
    run.manifest["harness"]["equivalent"] = True
    run.manifest["harness"]["prompt_mode"] = candidate.prompt_mode.value
    # The typed field, not the engine dict: read from `describe()` this
    # compared `None != None` for any backend that omitted the key, so the
    # limitation silently vanished for exactly the third-party backend that
    # most needs it.
    if candidate.decode_enforced != reference.decode_enforced:
        # Both sides declare the same decoding, but only the reference is handed
        # all of it: the runtime gets no token limit, and a sampler only when the
        # bundle declares one that samples (`_candidate_sampling` says which).
        # Greedy on both sides is what makes the comparison admissible at all --
        # but a differing token limit would show as truncation on one side only,
        # so it is named rather than assumed away.
        # How far the unverified limit could reach is measurable even though the
        # limit is not: a generation that ends with a terminator stopped on its
        # own and no bound touched it. The count is not proof -- a runtime may
        # strip the terminator before we see the text -- but it turns a standing
        # caveat into a number that moves, and a run where it is large is a run
        # whose model is not stopping.
        loose = unterminated_count(candidate)
        run.limitation(
            f"decoding was passed explicitly to {reference.backend} "
            f"({reference.decode.as_dict()}); {candidate.backend} was given no output-token "
            f"limit, and {_candidate_sampling(candidate.engine)}. The output-token limit is "
            f"unverified on the runtime side. {loose} of {candidate.n} {candidate.backend} "
            "generations end "
            "without a terminator"
        )

    # -- liveness check 5, now that a baseline exists ----------------------
    if request.reference_role is ReferenceRole.UNTUNED_BASE:
        # A tool-path candidate's text is empty whenever it called something,
        # so its texts would differ from any base's and the check could not
        # fail. Compared as calls instead, the base's read by the same parser
        # that scores it.
        if isinstance(pair.candidate, ToolPathBackend):
            check = divergence_check(
                candidate,
                _reference_on_the_tool_path(
                    reference.texts, request.reference, pair.candidate.declarations
                ),
                "the untuned base",
                request.thresholds,
                calls=[row.handed for row in pair.candidate.rows["unconstrained"]],
            )
        else:
            check = divergence_check(
                candidate, reference.texts, "the untuned base", request.thresholds
            )
        live.checks.add(check)
        events.check(check)
        run.manifest["liveness"]["candidate"] = live.as_dict()
        if check.outcome is Outcome.FAILED:
            return run.finish(Status.FAILED_SMOKE)
        if check.outcome is Outcome.UNCHECKED:
            return run.finish(Status.FAILED_HARNESS)
    else:
        _skip_divergence(live)
        run.manifest["liveness"]["candidate"] = live.as_dict()

    if not labelled:
        run.manifest["quality"] = Unavailable(UNMEASURED_REASON).as_dict()
        run.manifest["attribution"] = _unattributable(
            "the split carries no targets, so nothing was scored"
        )
        return run.finish(Status.UNMEASURED)

    # -- quality -----------------------------------------------------------
    with guard("quality measured") as sink:
        indices = [e.index for e in labelled]
        targets = [e.target for e in labelled if e.target is not None]
        if request.scorer is None:
            # `choose_scorer` names one for every split with a labelled row, and
            # an unlabelled split stopped above; reaching here without one is a
            # defect, recorded as such rather than scored by a guess.
            raise RuntimeError("labelled rows reached scoring with no scorer chosen")
        scorer = SCORERS[request.scorer]
        # The reference always produces text: it is `transformers`, which has no
        # tool path to answer on. Scored over the same rows as the candidate,
        # every one of them; on the tool path read as the runtime reads a reply,
        # where a reply with several calls is wrong on both sides.
        reference_texts = [reference.generations[i].text for i in indices]
        reference_scored = [strip_reasoning(text) for text in reference_texts]
        if pair.candidate.scores_structurally:
            scored, tool_path = _score_tool_path(pair.candidate, targets, indices, run)
            candidate_metrics = scored["unconstrained"]
            # Label-free agreement compares two texts, and the candidate
            # produced calls. Reporting zero here would read as total
            # disagreement rather than as a question that was never asked.
            agreed: Proportion | Unavailable = Unavailable(
                "the candidate answered with structured calls and the reference with text, so "
                "there is no text-to-text agreement to report. The scored comparison is between "
                "the call the runtime returned and the call the reference's text parses to"
            )
            # `_score_tool_path` has refused any other backend by now.
            assert isinstance(pair.candidate, ToolPathBackend)
            read = _reference_on_the_tool_path(
                reference_texts, request.reference, pair.candidate.declarations
            )
            # Every target is a call here: a scorer that reads text is refused
            # on the tool path, and a string among them would fail alignment.
            reference_metrics = score_parsed(
                [t for t in targets if isinstance(t, ToolCall)],
                [_one_call(calls) for calls in read],
            )
            tool_rows = pair.candidate.rows

            def rows_for() -> list[dict[str, Any]]:
                return verify_rows.tool_path_rows(
                    labelled,
                    tool_rows,
                    scored,
                    reference_texts,
                    reference_scored,
                    read,
                    reference_metrics,
                )

            tool_path["reference"] = {
                "of": len(read),
                "no_reply": sum(1 for calls in read if calls is None),
                "several_calls": sum(1 for calls in read if calls is not None and len(calls) > 1),
                "read_as": "the runtime reads a reply: between the call markers, by the "
                "family's call syntax (one whole call to a block for fc, any number of calls, "
                "in a list or one after another, for python, every match of the bundle's call "
                "regex for regex, a value typed by the declarations), a block it cannot read "
                "refusing the reply",
            }
        else:
            tool_path = None
            # The same removal on both sides, whatever shape each side's
            # reasoning takes, so an answer is compared with an answer and not
            # with markup.
            candidate_texts = [candidate.generations[i].text for i in indices]
            candidate_scored = [strip_reasoning(text) for text in candidate_texts]
            candidate_metrics = scorer(targets, candidate_scored)
            reference_metrics = scorer(targets, reference_scored)
            agreed = agreement(
                [strip_reasoning(text) for text in candidate.texts],
                [strip_reasoning(text) for text in reference.texts],
                as_json=contract is not None,
            )

            def rows_for() -> list[dict[str, Any]]:
                return verify_rows.text_rows(
                    labelled,
                    candidate_texts,
                    candidate_scored,
                    reference_texts,
                    reference_scored,
                    candidate_metrics,
                    reference_metrics,
                )

        sink.append(
            Check.passed(
                "quality measured",
                f"scored {candidate_metrics.n} labelled examples on both sides "
                f"with the {scorer.name} scorer: {scorer.describes}",
                observed={"n": candidate_metrics.n, "scorer": scorer.name},
            )
        )
    if not run.record(sink[0]).conclusive:
        return run.finish(Status.FAILED_HARNESS)

    if tool_path is not None:
        run.manifest["tool_path"] = tool_path
    run.manifest["quality"] = {
        "available": True,
        "candidate": candidate_metrics.as_dict(),
        "reference": reference_metrics.as_dict(),
        "agreement_with_reference": agreed.as_dict(),
        "note": (
            STRUCTURED_AGREEMENT_NOTE
            if contract is not None
            else "agreement is label-free and is not a quality claim on its own; it is reported "
            "only because both sides passed the liveness tier first. It is also not normalised "
            "the same way as exact_match: agreement_with_reference (comparable_form) trims every "
            "trailing marker off both sides before comparing, while exact_match "
            "(score_exact_text) holds the generation only to the markers the target itself ends "
            "with -- so the two can read differently even when scored over the same generations"
        ),
    }
    _emit_metrics(events, candidate_metrics, reference_metrics)
    # Before the constrained run too, which reports a cost of its own against
    # the same reference.
    twin = _twin(run, request)
    outcome: _ConstrainedOutcome | None = None
    if contract is not None:
        # Before the rows file, which carries each constrained reply beside the
        # unconstrained one.
        outcome = _constrained_pass(
            pair.candidate,
            split,
            contract.schema,
            [e.index for e in labelled],
            [e.target for e in labelled],
            candidate_metrics,
            reference_metrics,
            reference_scored,
            request.thresholds,
            events,
        )
        unattributed = _constrained_unattributed(request, twin)
        if unattributed is not None and "conversion_cost" in outcome.record:
            # The constrained difference is against the same reference, and it is
            # no more a conversion cost than the unconstrained one (`_attribute`).
            outcome.record["conversion_cost"] = Unavailable(unattributed).as_dict()
            outcome = replace(outcome, cost=None)
        run.manifest["structured_output"]["constrained"] = outcome.record
        if outcome.held is not None:
            unconstrained_rows = rows_for

            def rows_for() -> list[dict[str, Any]]:
                assert outcome.held is not None
                return verify_rows.with_constrained(unconstrained_rows(), *outcome.held)

        if outcome.failure is not None:
            # The run applied here, and did not complete (could not check), or
            # completed and did not hold: a reply the schema rejects -- one cut
            # short included -- or a reply that failed liveness (failed). Reported
            # beside the unconstrained measurement, not deciding the status by itself:
            # what decides it is a significant loss of exact match (`_constraint_gate`),
            # which such replies count towards as wrong answers.
            run.record(
                Check(name=CONSTRAINED_CHECK, outcome=outcome.outcome, detail=outcome.failure)
            )
            run.limitation(
                f"the constrained run did not hold: {outcome.failure}. That alone does not decide "
                "the status; a significant loss of exact match under the constraint does"
            )
        elif outcome.record.get("applicable"):
            run.record(Check.passed(CONSTRAINED_CHECK, outcome.record["held"]))
        if outcome.cost is not None:
            said = resolved_cost_limitation(
                outcome.cost,
                candidate=f"the converted model {request.model.name}, constrained to the schema",
                metric="exact match, constrained",
            )
            if said is not None:
                run.limitation(said)

    if request.dump_rows is not None:
        _dump_rows(run, request.dump_rows, rows_for)

    if reference_metrics.exact_match.value <= NEAR_ZERO:
        run.limitation(
            f"the reference scores {reference_metrics.exact_match.value:.4f}, at or near zero: "
            "a difference against it is expected by construction and is not evidence about the "
            "candidate's absolute quality"
        )

    cost, gain = _attribute(request, candidate_metrics, reference_metrics, twin)
    run.manifest["attribution"] = {
        "conversion_cost": cost.as_dict(),
        "training_gain": gain.as_dict(),
        "sign": "positive conversion_cost means the converted model scores below the reference",
    }
    if isinstance(cost, Difference):
        events.metric(
            "conversion_cost",
            cost.value,
            ci95=cost.ci95,
            low=cost.lower,
            high=cost.upper,
            resolved=cost.resolved,
        )
        if not cost.resolved:
            run.limitation(cost.detail)
        said = resolved_cost_limitation(
            cost, candidate=f"the converted model {request.model.name}", metric="exact match"
        )
        if said is not None:
            run.limitation(said)

    status = _gate(run, request, cost)
    if outcome is not None:
        status = _constraint_gate(run, outcome, status)
    return run.finish(status)


CONSTRAINED_NOTE = (
    "the candidate again, every reply constrained to the schema by LiteRT-LM's llguidance "
    "provider -- what an application gets that opens its conversation with that provider and "
    "sends the schema with each message -- against the same reference, which litetune does not "
    "constrain. Reported beside the unconstrained measurement, and gated on one thing: a "
    "loss of exact match against the same candidate unconstrained (constraint_effect) that an "
    "exact McNemar test puts below p=0.05 fails the run. The conversion-cost gate stays on what "
    "the model writes when nothing holds it to the schema. A reply the schema rejects -- "
    "one cut short as unterminated JSON included, which litetune does not tell apart, as it "
    "reads no finish reason -- is an observed reply, scored as wrong and counted in "
    "schema_valid"
)


STRUCTURED_AGREEMENT_NOTE = (
    "agreement is label-free and is not a quality claim on its own; it is reported only because "
    "both sides passed the liveness tier first. For rows that give a schema it compares the two "
    "replies as JSON values (read as the json-schema scorer reads them), so spacing and key order "
    "do not count and a reply that is not one JSON value agrees with nothing"
)
CONSTRAINED_CHECK = "constrained run held the schema"
CONSTRAINT_LOSS_CHECK = "no significant loss under the constraint"
# Two-sided. With none gained, six replies lost is the first loss below it.
CONSTRAINT_LOSS_P = 0.05


@dataclass
class _ConstrainedOutcome:
    """What the constrained run recorded, the rows file's part of it, and why it failed if it did.

    `failure` is set only where the run applies -- a LiteRT-LM candidate in
    `runtime_rendered` -- and it did not run, did not stay live, or returned a
    reply the schema rejects. The last two are measurements (`record["available"]`),
    the replies scored; the first is none. `record["applicable"]` says which of the
    two cases a record without a measurement is.
    """

    record: dict[str, Any]
    held: tuple[list[str], list[str], QualityMetrics] | None = None
    failure: str | None = None
    # The constrained check's outcome for a failure: could not check where the run did not
    # complete, failed where it completed and the replies did not hold. Not the
    # status, which `_constraint_gate` decides.
    outcome: Outcome = Outcome.UNCHECKED
    # The constrained candidate's cost against the reference, when it was measured.
    cost: Difference | None = None
    # The candidate constrained minus the candidate unconstrained, when it was measured.
    effect: Difference | None = None
    # The first row answered right unconstrained and wrong constrained: its index and reply.
    first_lost: tuple[int, str] | None = None
    # How many rows went from right to wrong under the constraint, and from wrong to right.
    lost: int = 0
    gained: int = 0


def _not_applicable(why: str) -> _ConstrainedOutcome:
    return _ConstrainedOutcome(
        {"available": False, "applicable": False, "reason": f"not applicable: {why}"}
    )


def _constrained_failure(reason: str, **extra: Any) -> _ConstrainedOutcome:
    """A constrained run that applied and did not complete: nothing was measured."""
    return _ConstrainedOutcome(
        {"available": False, "applicable": True, "reason": reason, **extra}, failure=reason
    )


# The constrained pass's output-token cap, from the data: every target's answer as training
# wrote it and every reference reply, in UTF-8 bytes, which no token of such text is shorter
# than, times a factor that leaves a valid reply room for whitespace and key order the
# target's spelling lacks; at least the reference's own decode limit.
CONSTRAINED_CAP_FACTOR = 4
CONSTRAINED_CAP_SLACK = 16
CONSTRAINED_CAP_RULE = (
    f"{CONSTRAINED_CAP_FACTOR} times the longest target answer or reference reply in UTF-8 "
    "bytes (no token of that text is shorter than a byte), plus "
    f"{CONSTRAINED_CAP_SLACK}, at least the reference's decode limit; a reply cut at it is "
    "one the schema rejects"
)


def constrained_token_cap(targets: Sequence[Any], reference_scored: Sequence[str]) -> int:
    """The output-token cap of the constrained pass (`CONSTRAINED_CAP_RULE`).

    A valid reply is the target's value, spelled with whatever whitespace and key order the
    constraint leaves: as many tokens as the target's own spelling, give or take whitespace,
    and that spelling has no more tokens than bytes. So the cap is never below what a valid
    reply needs, and well below the runtime's own limit, which a reply running on inside a
    value would otherwise reach.
    """
    answers = [
        structured.render(t.value, t.schema)
        if isinstance(t, structured.StructuredTarget)
        else (t if isinstance(t, str) else json.dumps(t, ensure_ascii=False))
        for t in targets
    ]
    longest = max((len(a.encode("utf-8")) for a in [*answers, *reference_scored]), default=0)
    return max(DEFAULT_MAX_TOKENS, CONSTRAINED_CAP_FACTOR * longest + CONSTRAINED_CAP_SLACK)


def _constrained_pass(
    candidate: GenerationBackend,
    split: Split,
    schema: Mapping[str, Any],
    indices: Sequence[int],
    targets: Sequence[Any],
    unconstrained: QualityMetrics,
    reference: QualityMetrics,
    reference_scored: Sequence[str],
    thresholds: LivenessThresholds,
    events: EventStream,
) -> _ConstrainedOutcome:
    """The candidate's constrained measurement, why it does not apply, or why it failed.

    Never raises: an exception is the run's failure, its traceback recorded.

    The constraint is set through a path no published caller exercises
    (`evaluate.constrained_conversation`), so the run proves it held rather
    than assuming it: every reply must stay live and be one JSON value the
    schema accepts. A reply that is not is what an unconstrained model writes,
    and calling such a run "constrained" would report an application a
    guarantee nobody observed.
    """
    if not isinstance(candidate, LiteRtLmBackend):
        return _not_applicable(
            f"the candidate runs on {candidate.name}; litetune constrains a reply to a schema "
            "through a LiteRT-LM conversation only"
        )
    if not candidate.uses_template:
        return _not_applicable(
            f"the prompt mode is {candidate.prompt_mode.value}: a reply is constrained through "
            "a conversation, which renders the template, and this split's prompts carry their own"
        )
    # Sent as the unconstrained run is, but for a cap on output tokens. Held to a
    # schema, a reply can run on inside a value -- whitespace between tokens of the
    # JSON -- until the runtime's own limit: measured on a weakly tuned Gemma 3 270M,
    # about 3,000 characters and 30 s a row where the unconstrained reply took under
    # a second. The cap is taken from the data so that no valid reply meets it
    # (`constrained_token_cap`), and a reply cut there is one the schema rejects,
    # observed and scored as wrong as any unterminated one.
    cap = constrained_token_cap(targets, reference_scored)
    constrained = replace(candidate, response_schema=dict(schema), max_output_tokens=cap)
    try:
        point = evaluate(constrained, split, label="candidate constrained", events=events)
    except Exception as exc:  # noqa: BLE001 - the run's failure, recorded with its traceback
        return _constrained_failure(
            f"the constrained run did not complete: {type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(),
        )
    # The label-free checks: a failed exit status is the harness's, decided
    # here; the rest are decided below, once each reply is known to conform.
    live = liveness_tier(
        point, thresholds=thresholds, baseline=None, baseline_absent_reason=None, events=events
    )
    exited = exit_status_check(point)
    if exited.outcome is not Outcome.PASSED:
        return _constrained_failure(
            f"the constrained run failed: {exited.name}: {exited.detail}", liveness=live.as_dict()
        )
    # A process that wrote every reply and then exited non-zero, or was killed
    # after flushing them, leaves each reply `ok` with the exit only in
    # `batch_returncode`, which `exit_status_check` does not read. The run did
    # not complete, so nothing it wrote shows the constraint held.
    if point.batch_failures:
        first = next(g for g in point.generations if g.batch_returncode not in (None, 0))
        how = (
            "was killed before it ended"
            if first.batch_returncode == BATCH_KILLED
            else f"exited {first.batch_returncode} after writing them"
        )
        return _constrained_failure(
            f"the constrained run did not complete: {point.batch_failures} of {point.n} replies "
            f"came from a process that {how} "
            f"({first.stderr.strip()[-200:] or 'no stderr'})",
            liveness=live.as_dict(),
        )
    raw = [point.generations[i].text for i in indices]
    texts = [strip_reasoning(text) for text in raw]
    try:
        metrics = SCORERS[structured.SCORER](targets, texts)
    except Exception as exc:  # noqa: BLE001 - as above
        return _constrained_failure(
            f"the constrained replies could not be scored: {type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(),
        )
    # The runtime reports neither why a reply stopped nor how many tokens it
    # decoded: what the stream yields are messages it buffered and
    # transformed, not decoder tokens (`evaluate.text_from_conversation`). So
    # a reply the schema rejects is not classified by how it stopped -- one
    # cut short as unterminated JSON and one the constraint did not hold look
    # the same. Either is what the application would have been handed: an
    # observed reply, scored as wrong (`schema_valid` counts it), reported
    # with the run, and not the run's failure to measure.
    rejected = [j for j, ok in enumerate(metrics.conforms) if not ok]
    failures = []
    if rejected:
        failures.append(
            f"{len(rejected)} of {len(texts)} constrained replies are not a JSON value the "
            "schema accepts (unterminated JSON included: litetune reads no finish "
            "reason, so a reply cut short -- at the cap of "
            f"{cap} output tokens or otherwise -- cannot be told apart from one the constraint "
            f"did not hold); the first: {texts[rejected[0]][:200]!r}"
        )
    if live.outcome is not Outcome.PASSED:
        # A leaked token or a degenerate repetition, as on the unconstrained run.
        stopped = next(c for c in live.checks.checks if c.outcome is not Outcome.PASSED)
        failures.append(
            f"the constrained replies failed liveness: {stopped.name}: {stopped.detail}"
        )
    cost = paired_difference(reference.correct, metrics.correct)
    effect = paired_difference(metrics.correct, unconstrained.correct)
    pairs = list(zip(unconstrained.correct, metrics.correct, strict=True))
    lost = [j for j, (free, held) in enumerate(pairs) if free and not held]
    agreed = agreement(texts, list(reference_scored), as_json=True)
    events.metric("constrained_exact_match", metrics.exact_match.value)
    return _ConstrainedOutcome(
        {
            "available": True,
            "applicable": True,
            # Whether every reply was live and one JSON value the schema accepts; `held`
            # says what was observed either way.
            "held_all": not failures,
            "held": (
                "; ".join(failures)
                if failures
                else f"all {len(texts)} constrained replies were live and one JSON value the "
                "schema accepts"
            ),
            **({"not_accepted": {"count": len(rejected), "of": len(texts)}} if rejected else {}),
            "candidate": metrics.as_dict(),
            "conversion_cost": cost.as_dict(),
            "constraint_effect": effect.as_dict(),
            "agreement_with_reference": agreed.as_dict(),
            "sign": (
                "positive conversion_cost means the constrained candidate scores below the "
                "reference; positive constraint_effect means constraining scored above the "
                "unconstrained candidate"
            ),
            "engine": constrained.describe(),
            "max_output_tokens": cap,
            "max_output_tokens_rule": CONSTRAINED_CAP_RULE,
            "liveness": live.as_dict(),
            "note": CONSTRAINED_NOTE,
        },
        (raw, texts, metrics),
        failure="; ".join(failures) if failures else None,
        outcome=Outcome.FAILED,
        cost=cost,
        effect=effect,
        first_lost=(indices[lost[0]], texts[lost[0]]) if lost else None,
        lost=len(lost),
        gained=sum(held and not free for free, held in pairs),
    )


ROWS_NOT_REACHED = (
    "verification ended {status} before both sides were scored, so there are no scored rows "
    "to write"
)


def _rows_not_reached(request: VerifyRequest, manifest: dict[str, Any], status: str) -> None:
    """Record that the rows file was asked for and never reached, unless it was."""
    if request.dump_rows is not None and "rows_file" not in manifest:
        manifest["rows_file"] = verify_rows.not_written(
            request.dump_rows, ROWS_NOT_REACHED.format(status=status)
        )


def _onnx_frames_refusal(onnx: onnx_convert.OnnxFolder, request: VerifyRequest) -> str | None:
    """Why the folder cannot be sent the held-out rows' videos, or None: the reference has a
    video spec, and the folder's convert.json records its vision graph taking that spec's
    `max_frames` in one run (`onnx_convert.folder_frames_problem`)."""
    spec = llm_video.video_spec_for(request.reference)
    if spec is None:
        return (
            f"the held-out rows carry videos, and {request.reference} is not "
            f"{llm_video.video_models()}, the models litetune trains on video"
        )
    problem = onnx_convert.folder_frames_problem(onnx, spec.max_frames)
    return f"the held-out rows carry videos, and {problem}" if problem is not None else None


def _onnx_family(onnx: onnx_convert.OnnxFolder, request: VerifyRequest) -> str | None:
    """The family an ONNX folder is read as: its convert.json's, else the reference's, which
    the comparability check holds it to where convert.json names one."""
    if onnx.family is not None:
        return onnx.family
    rules = models.identify(request.reference)
    return rules.family if rules is not None else None


def _dump_rows(
    run: _Run,
    path: Path,
    rows_for: Callable[[], Sequence[Mapping[str, Any]]],
    *,
    unscored: bool = False,
) -> None:
    """Write the rows file and record it, or record why it was not written. `unscored`: the
    rows of a run that ended before anything was scored (`verify_rows.unscored_rows`), said so
    in the record (`unscored`), which `verify_rows.pointer` reads.

    Not a verdict: the measurement is complete by the time this runs, so a file
    that could not be written leaves the status alone and is named in the
    manifest, in a limitation and in the summary instead. Every exception is
    caught for that reason: whatever a rows file's assembly or write raised,
    letting it out here would turn a finished measurement into a crash.
    """
    try:
        block = verify_rows.write_rows(path, rows_for())
        if unscored:
            block["unscored"] = True
        run.manifest["rows_file"] = block
    except Exception as exc:  # noqa: BLE001 - the verdict is already measured; see above
        logger.exception("the rows file %s was not written", path)
        # A `RowsError` names the path itself; anything else is a fault in
        # assembling the rows, named by its type.
        reason = str(exc) if isinstance(exc, verify_rows.RowsError) else repr(exc)
        run.manifest["rows_file"] = verify_rows.not_written(path, reason)
        run.limitation(f"{verify_rows.FLAG}: the rows file was not written: {reason}")


def _trimmed_record(point: MeasurementPoint) -> dict[str, int]:
    """What `metrics.TERMINATORS` had to remove from this point's generations.

    How many carried a marker at all, and the most any one of them carried,
    counted over the generations that ran (`g.ok`) -- the same population
    `liveness.unterminated_count` filters for the same point, so the two
    counts stay comparable. `n` is deliberately not the key for that
    denominator: `MeasurementPoint.as_dict()` already writes
    `generations.n` for every generation the point holds, including ones
    that never ran, and a second, differently-scoped `n` two keys below it
    would read as the same quantity.
    """
    ran = [g for g in point.generations if g.ok]
    counts = [terminators_trimmed(g.text) for g in ran]
    return {
        "generations_trimmed": sum(1 for count in counts if count),
        "most_trimmed_from_one_generation": max(counts, default=0),
        "over_generations_that_ran": len(ran),
    }


def _reasoning_record(point: MeasurementPoint, prompt_opened: bool = False) -> dict[str, int]:
    """How many of this point's generations carried reasoning, and how many never closed it.

    `prompt_opened`: the family's prompt opens the block itself
    (`models.ModelRules.prompt_opens_reasoning`), so a generation with no closing
    marker counts as unclosed.

    Over the generations that ran, the population `_trimmed_record` counts, so
    the two records beside each other describe the same generations. Reported
    and never gated: removing the block is what lets the answer be scored, and
    how often a model reasons is a property worth reading, not a failure.
    """
    ran = [g for g in point.generations if g.ok]
    return {
        "generations_with_reasoning": sum(1 for g in ran if carries_reasoning(g.text)),
        # Scored unchanged, and wrong unless the answer happens to be in the
        # reasoning: a count near the total means the token limit, not the
        # model's answer, decided these rows.
        "generations_with_unclosed_reasoning": sum(
            1 for g in ran if reasoning_unclosed(g.text, prompt_opened)
        ),
        "over_generations_that_ran": len(ran),
    }


def _skip_divergence(live: LivenessResult) -> None:
    live.skipped.append(
        SkippedCheck(
            "divergence from baseline",
            "the reference is the float twin of the model under test; agreement with it is the "
            "desired outcome of a lossless conversion, so divergence from it is not evidence of "
            f"life (pass --reference-role {ReferenceRole.UNTUNED_BASE.value} to check it)",
        )
    )


def _unattributable(reason: str) -> dict[str, Any]:
    return {
        "conversion_cost": Unavailable(reason).as_dict(),
        "training_gain": Unavailable(reason).as_dict(),
    }


def _twin(run: _Run, request: VerifyRequest) -> litertlm_source.TwinCheck | None:
    """Whether a `float_twin` reference is the checkpoint the candidate was converted from,
    recorded under the manifest's `reference`; None for any other role, and with `--lora-file`.

    A candidate with no record of its source is measured as before, with a limitation that
    says the relation was taken from the role and not checked. With `--lora-file` the
    candidate is the base and the adapter together, and the base's `source.json` names the
    checkpoint the base was converted from, never the tuned one the adapter's twin is; the
    record does not describe that pair, so it is not read.
    """
    if request.reference_role is not ReferenceRole.FLOAT_TWIN or request.lora_file is not None:
        return None
    sha = _mapping_of(run.manifest.get("model")).get("sha256")
    twin = litertlm_source.twin_check(
        Path(request.model), sha if isinstance(sha, str) else None, request.reference
    )
    run.manifest["reference"]["twin"] = twin.as_dict()
    if twin.relation is litertlm_source.Relation.UNRECORDED:
        run.limitation(f"the reference was not shown to be the candidate's source: {twin.detail}")
    return twin


SOURCE_CHECK = "candidate's source"


def _not_its_source(run: _Run, request: VerifyRequest, *, only_if_recorded: bool) -> bool:
    """For the decision and embedding routes, which compare against the reference before
    anything is attributed: whether the candidate's `source.json` shows the reference is not
    its source, or is there and cannot be read. Then the run is refused, recorded as a failed
    check, because those routes gate on agreement with that reference, and an agreement with
    another checkpoint says nothing about the conversion.

    `only_if_recorded`: the twin check runs only when a `source.json` is beside the file (the
    embedding route, whose converts write none)."""
    if only_if_recorded and not os.path.lexists(
        _resolved(Path(request.model)).parent / litertlm_source.NAME
    ):
        return False
    twin = _twin(run, request)
    if twin is None or twin.relation is not litertlm_source.Relation.NOT_SHOWN:
        return False
    run.record(Check.failed(SOURCE_CHECK, _not_twin(twin)))
    return True


def _resolved(path: Path) -> Path:
    try:
        return path.resolve()
    except (OSError, RuntimeError):
        return path


def _not_twin(twin: litertlm_source.TwinCheck) -> str:
    return (
        f"the reference is not shown to be the checkpoint the candidate was converted from: "
        f"{twin.detail}. The difference between them is not a conversion cost"
    )


def _mapping_of(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _attribute(
    request: VerifyRequest,
    candidate: QualityMetrics,
    reference: QualityMetrics,
    twin: litertlm_source.TwinCheck | None,
) -> tuple[Difference | Unavailable, Difference | Unavailable]:
    """Split the observed difference into what conversion cost and what training gained.

    Standalone `verify` has two measurement points, not three, so exactly one of
    these can ever be a number. Deriving the other from the points that exist is
    the mistake this returns `Unavailable` to avoid.

    `twin` is `_twin`'s finding. A reference the candidate's record shows is not its source
    leaves the difference unattributed: it measures what training changed as well as what
    conversion did (audit 2026-12-17 #4).
    """
    if request.reference_role is ReferenceRole.FLOAT_TWIN:
        if twin is not None and twin.relation is litertlm_source.Relation.NOT_SHOWN:
            not_twin = _not_twin(twin)
            return Unavailable(not_twin), Unavailable(not_twin)
        if reference.exact_match.value <= NEAR_ZERO:
            # A conversion cost is how far the converted model fell below its own
            # float twin, and nothing falls below a baseline already on the floor.
            # The difference is then bounded by the candidate's own score instead:
            # a candidate right on 60% of rows against a reference at zero reports
            # a *resolved* cost of -0.6000, which a threshold reads as comfortably
            # within any bar. This says nothing about why the reference is there --
            # a turn terminator the vocabulary does not list, the wrong prompt
            # mode, targets in a format it was never trained for all land here --
            # only that until it is off the floor the difference is not a cost.
            floored = (
                f"the float twin scores {reference.exact_match.value:.4f}, at or near zero: a "
                "conversion cost measures how far the converted model fell below it, and there "
                "is no room below a baseline already at the floor. The difference against it is "
                "bounded by the candidate's own score rather than by anything conversion did"
            )
            return Unavailable(floored), Unavailable(floored)
        # Paired, because both sides answered the same prompts: see
        # metrics.paired_difference for why the unpaired interval is too blunt
        # to resolve a conversion cost of the size this tool reports.
        cost = paired_difference(reference.correct, candidate.correct)
        gain = Unavailable(
            "no untuned baseline was measured; supply the base model's float score to attribute "
            "training gain"
        )
        return cost, gain

    return Unavailable(CONFOUNDED), Unavailable(CONFOUNDED)


def _constrained_unattributed(
    request: VerifyRequest, twin: litertlm_source.TwinCheck | None
) -> str | None:
    """Why the constrained run's difference against the reference is not a conversion cost,
    for the reasons `_attribute` gives for the unconstrained one; None when it is one."""
    if request.reference_role is not ReferenceRole.FLOAT_TWIN:
        return CONFOUNDED
    if twin is not None and twin.relation is litertlm_source.Relation.NOT_SHOWN:
        return _not_twin(twin)
    return None


def _emit_metrics(
    events: EventStream, candidate: QualityMetrics, reference: QualityMetrics
) -> None:
    for label, point_metrics in (("candidate", candidate), ("reference", reference)):
        for name in ("exact_match", "name_accuracy", "argument_accuracy", "parse_rate"):
            value = getattr(point_metrics, name)
            if isinstance(value, Proportion):
                events.metric(f"{label}.{name}", value.value, ci95=value.ci95, n=value.n)
            else:
                events.note(f"{label}.{name}: not available — {value.reason}")


def _gate(run: _Run, request: VerifyRequest, cost: Difference | Unavailable) -> Status:
    """Apply the configured gate, if any."""
    if request.max_conversion_cost is None:
        if isinstance(cost, Unavailable):
            # Nothing was attributed, so there is nothing for a threshold to
            # have judged. Returning PASSED here made the presence of a
            # threshold decide whether the run counted as established: the same
            # `--reference-role untuned_base` run exited 0 without one and
            # FAILED_HARNESS with one. `unmeasured` is the status for "the run
            # completed and the quantity was never established", and it is what
            # this is.
            run.manifest["gates"].append(
                {
                    "name": "conversion_cost",
                    "outcome": Outcome.UNCHECKED.value,
                    "detail": f"nothing to gate: {cost.reason}",
                }
            )
            return Status.UNMEASURED
        run.manifest["gates"].append(
            {
                "name": "conversion_cost",
                "outcome": Outcome.UNCHECKED.value,
                "detail": "no threshold configured: this says the model was measured, not that "
                "it met a bar",
            }
        )
        return Status.PASSED

    if isinstance(cost, Unavailable):
        run.record(
            Check.unchecked(
                "conversion cost within threshold",
                f"threshold {request.max_conversion_cost} could not be applied: {cost.reason}",
            )
        )
        return Status.FAILED_HARNESS

    threshold = request.max_conversion_cost
    # The interval's own ends: the paired score interval is not symmetric about the value
    # (`metrics.paired_difference`).
    low, high = cost.lower, cost.upper
    observed: dict[str, Any] = {
        "threshold": threshold,
        "value": cost.value,
        "ci95": cost.ci95,
        "low": low,
        "high": high,
    }
    if cost.ci95_rule is not None:
        observed["ci95_rule"] = cost.ci95_rule
    name = "conversion cost within threshold"
    # The comparison is between the *interval* and the threshold, not between
    # the interval's width and the threshold. Those differ, and the difference
    # matters in both directions: a 0.98 cost measured to ±0.24 clears a 0.05
    # threshold decisively even though the interval is five times wider than it,
    # while a 0.03 cost measured to ±0.04 does not settle a 0.01 threshold at
    # all. The second case is the n=64 mistake; the first would be its mirror
    # image, refusing to fail an obviously failing model.
    if low > threshold:
        check = Check.failed(
            name,
            f"conversion cost {cost.value:+.4f} (95 % interval {low:+.4f}..{high:+.4f}) is "
            f"entirely above {threshold:.4f}",
            observed=observed,
        )
        status = Status.FAILED_GATE
    elif high <= threshold:
        # A reference generation that ends without a marker `harness.
        # terminators` recognises -- see the "reference terminator recognised"
        # check above -- can bias this comparison below its own refusal
        # threshold -- and, the same way, pull a genuinely failing model out of
        # `FAILED_GATE` into the straddle branch below, so `INCONCLUSIVE` carries
        # the same unmarked risk -- and that bias is not accounted for here. An
        # earlier version of this branch added the unterminated share back onto
        # the point estimate as a flat offset, treating a share as a fixed
        # penalty rather than widening the interval -- "between the *interval*
        # and the threshold", this function's own earlier comment above -- and
        # every fixture exercising it happened to be fully labelled, so the
        # share over the population a conversion cost is actually measured over
        # was never the value doing the work. That downgrade has been removed
        # rather than patched: a verdict here does not account for this bias at
        # all. Redoing it -- correctly, as an interval adjustment rather than a
        # flat offset -- is its own change.
        check = Check.passed(
            name,
            f"conversion cost {cost.value:+.4f} (95 % interval {low:+.4f}..{high:+.4f}) is "
            f"within {threshold:.4f}",
            observed=observed,
        )
        status = Status.PASSED
    else:
        # The instrument is blunter than the question. Reporting a verdict here
        # is how a 0.172 estimate at n=64 became three conclusions that n=640
        # overturned.
        check = Check.unchecked(
            name,
            f"the interval {low:+.4f}..{high:+.4f} straddles the threshold {threshold:.4f}; "
            f"this split cannot resolve the gate{rows_short_of(threshold, cost.n_a)}",
            observed=observed,
        )
        status = Status.INCONCLUSIVE
    run.record(check)
    run.manifest["gates"].append(
        {"name": "conversion_cost", "outcome": check.outcome.value, "detail": check.detail}
        | observed
    )
    return status


def _constraint_gate(run: _Run, outcome: _ConstrainedOutcome, status: Status) -> Status:
    """Fail the run on a significant loss under the constraint; otherwise return `status`.

    No flag: an application that ships the schema constrains its replies, and a reply can
    hold the schema and lose every value -- all null, for nullable fields (#233). An exact
    test, not `Difference.resolved`, which four rows lost and none gained satisfy at any
    split size: this decides an exit code.

    The loss is between two runs of the candidate, so it outranks `inconclusive` and
    `unmeasured`, which are about the reference. `failed_harness` stays: it says the run
    could not do what was asked, which a verdict about the model does not answer.
    """
    effect = outcome.effect
    if effect is None:
        return status
    p = exact_mcnemar_p(outcome.lost, outcome.gained)
    observed = {
        "value": effect.value,
        "ci95": effect.ci95,
        "lost": outcome.lost,
        "gained": outcome.gained,
        "p_exact": p,
    }
    counts = f"{outcome.lost} replies lost, {outcome.gained} gained, exact McNemar p={p:.3g}"
    if outcome.lost > outcome.gained and p < CONSTRAINT_LOSS_P:
        detail = (
            f"holding the reply to the schema loses {-effect.value:.4f} of exact match against "
            f"the same model unconstrained ({counts})"
        )
        if outcome.first_lost is not None:
            index, text = outcome.first_lost
            detail += (
                f"; the first reply it turned from right to wrong, row {index}: {text[:200]!r}"
            )
        check = Check.failed(CONSTRAINT_LOSS_CHECK, detail, observed=observed)
        if status is not Status.FAILED_HARNESS:
            status = Status.FAILED_GATE
    else:
        check = Check.passed(CONSTRAINT_LOSS_CHECK, counts, observed=observed)
    run.record(check)
    run.manifest["gates"].append(
        {"name": "constraint_effect", "outcome": check.outcome.value, "detail": check.detail}
        | observed
    )
    return status


def _is_vla_run(request: VerifyRequest) -> bool:
    """The scorer is `action`, or the candidate or the reference is a VLA artifact."""
    from litetune.vla_dataset import is_vla_litert_folder, is_vla_onnx_folder, is_vla_policy

    return (
        request.scorer == VLA_SCORER
        or is_vla_onnx_folder(Path(request.model))
        or is_vla_litert_folder(Path(request.model))
        or is_vla_policy(Path(request.reference))
    )


def _verify_vla(request: VerifyRequest, events: EventStream) -> VerifyResult:
    """`verify` of a VLA ONNX or LiteRT folder against its float policy (`vla_verify`)."""
    from litetune.vla_dataset import is_vla_litert_folder, is_vla_onnx_folder, is_vla_policy
    from litetune.vla_verify import VlaVerifyRequest, run_vla_verify

    litert = is_vla_litert_folder(Path(request.model))
    vla_model = litert or is_vla_onnx_folder(Path(request.model))
    vla_reference = is_vla_policy(Path(request.reference))
    pair = (
        f"a VLA folder from `convert litertlm` or `convert onnx` as --model "
        f"({'it is' if vla_model else 'it is not'}) and the VLA policy it was converted from as "
        f"--reference ({'it is' if vla_reference else 'it is not'})"
    )
    mismatch = None
    if request.scorer is not None and request.scorer != VLA_SCORER:
        if vla_model and vla_reference:
            mismatch = (
                f"--scorer {request.scorer}: {request.model} and {request.reference} are a VLA "
                f"export and policy, whose output is actions: drop --scorer, or pass --scorer "
                f"{VLA_SCORER}"
            )
        else:
            mismatch = (
                f"--scorer {request.scorer} was asked, and a robot policy's run needs {pair}; "
                f"such a pair is scored by {VLA_SCORER}"
            )
    elif not (vla_model and vla_reference):
        # Named by what was given, not by a flag: without --scorer, nobody asked
        # for `action`; one side being a robot policy's is what routed the run here.
        asked = f"--scorer {VLA_SCORER}" if request.scorer is not None else VLA_SCORER
        mismatch = f"{asked} needs {pair}"
    if mismatch is not None:
        manifest: dict[str, Any] = {
            "schema": MANIFEST_SCHEMA,
            "status": Status.FAILED_HARNESS.value,
            "model": str(request.model),
            "reference": request.reference,
            "scorer": {
                "name": request.scorer,
                "chosen_by": BY_FLAG if request.scorer is not None else VLA_NOT_CHOSEN,
            },
            "checks": [Check.failed("scorer", mismatch).as_dict()],
        }
        events.stage_finished(Status.FAILED_HARNESS.value)
        return VerifyResult(status=Status.FAILED_HARNESS, manifest=manifest)
    not_applicable = tuple(
        flag
        for flag, given in (
            ("--prompt-mode", request.prompt_mode is not None),
            ("--contract", request.contract is not None),
            ("--declarations", request.declarations is not None),
            ("--max-tokens", request.decode != GREEDY),
            ("the liveness thresholds", request.thresholds != DEFAULT_THRESHOLDS),
            ("--calibration", request.calibration is not None),
            ("--float-twin", request.float_twin is not None),
            ("--lora-file", request.lora_file is not None),
            ("--engine-rows", request.engine_rows != DEFAULT_ENGINE_ROWS),
            ("--dump-rows", request.dump_rows is not None),
            ("--train-data", request.train_data is not None),
            ("--base-litertlm", request.base_litertlm is not None),
            ("--with-base", request.with_base),
            # --backend always reaches the VLA path: a LiteRT folder runs on the accelerator it
            # names, a π0.5 ONNX folder on the CPU or a GPU provider, and `run_vla_verify`
            # refuses any other ONNX folder off the CPU, saying why.
        )
        if given
    )
    job = VlaVerifyRequest(
        backend=request.backend,
        model=Path(request.model),
        reference=Path(request.reference),
        data=request.data,
        limit=request.limit,
        max_conversion_cost=request.max_conversion_cost,
        threads=request.threads,
        reference_role=request.reference_role.value,
        not_applicable=not_applicable,
    )
    result = run_vla_verify(job, events)
    scorer = result.manifest.get("scorer")
    if isinstance(scorer, dict):
        scorer["chosen_by"] = BY_FLAG if request.scorer is not None else BY_POLICY
    return VerifyResult(status=result.status, manifest=result.manifest)
