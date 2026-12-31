"""One evaluator, used for every measurement point.

The points this tool reports -- reference float, tuned float, tuned converted --
are only meaningful when subtracted from one another, and subtraction is only
valid if both sides saw the same split, the same prompts, the same prompt
construction and the same decoding. Three separate evaluators drift within
weeks, at which point the difference between two points stops measuring what it
claims to. So there is one evaluator here, parameterized by (model reference,
backend, split), and the parameters it was given travel with the result.

`PromptMode` travels with every measurement for a specific reason: asking the
runtime for a pre-rendered prompt forces its tool list to null, so a model
whose declarations are rendered by the runtime and one whose prompt was built by
the application cannot be compared at all -- the difference measures the mode,
not the model. `harness_mismatch` exists to refuse that comparison rather than
report it.

Nothing in this module raises on a failed generation. A non-zero exit is an
observation; a process that never started is a *different* observation, and
`Generation` keeps them apart rather than scoring either as a wrong answer.

Where each lands: a driver script that wrote its results and then exited
non-zero keeps its text, and the exit travels beside it in `batch_returncode`;
a prompt with no result of its own carries a `harness_error`, which `ran` reads
as "not performed". No backend here builds a generation that ran and is not ok,
so the `failed` count in `MeasurementPoint.as_dict` is currently always zero --
the shape of a verdict, not one being reported.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

from litetune import devices, envs, llm_audio, llm_reference_cache, llm_video, models, structured
from litetune.events import EventStream
from litetune.exits import read_returncode
from litetune.export import GPU_ACTIVATION
from litetune.llm_images import (
    CANDIDATE_SAMPLER,
    PICTURE_MEDIA,
    VISION_BACKEND_SOURCE,
    ImageRef,
    ImageRowError,
    MediaRef,
    checkpoint_spec,
    split_media,
)
from litetune.metrics import ToolCall, read_row_target
from litetune.picture_orientation import UPRIGHT_SOURCE
from litetune.prompt_mode import RENDERING_SOURCE, PromptMode
from litetune.structured import StructuredTarget

logger = logging.getLogger(__name__)


DEFAULT_MAX_TOKENS = 256


# What a backend falls back to when nobody declared a mode. It is what this tool
# has always done and not a considered answer, so every backend records whether
# the mode reaching it was declared or defaulted, and `verify` never leaves it
# to this.
UNDECLARED_PROMPT_MODE = PromptMode.PRERENDERED

# What `describe()["backend"]` says when a measurement's device was never
# established. The word matters: `verify.py` prints
# `unknown` when the key is missing or null, so this
# is the same word for what is, to a reader of the manifest, the same state.
UNKNOWN_BACKEND = "unknown"

# The one backend a request establishes on its own: nothing falls back past it.
CPU_BACKEND = "cpu"

# Whether `describe()["backend"]` is something the run established or something
# it asked for. One key has carried both: `HuggingFaceBackend` reads its device
# back out of the script's own run report and writes `UNKNOWN_BACKEND` when
# nothing answered, while the litert-lm backends write the flag they passed.
#
# That difference is invisible while the flag can only be "cpu". It stops being
# invisible the moment a GPU flag exists, because `verify` silences its
# "the GPU backend is a different executor" caveat for a run whose backend
# *is* the GPU.
#
# Nothing in this tree reads an accelerator back off a litert-lm engine: the
# three construction sites (`_LITERTLM_GENERATE_SCRIPT`, `toolpath.py`,
# `rendering.py`) pass a `Backend` in and read no device out, and the only
# field any of them reads afterwards is a token count off `BenchmarkInfo`
# (`rendering.py`). Whether the runtime could answer at all is a question
# about the litert-lm that `envs.RUNTIME` pins, which is installed there and not here --
# so it is a question a reader has to take to that package, and one this
# comment does not answer for them.
#
# What a request is not: on Linux with litert-lm 0.16.1, 2026-09-25, an engine
# built with `Backend.GPU()` on a machine with no usable GPU was created
# without error and then produced no token for a single prompt in fifty-five
# minutes. That is what "asked for" has to be allowed to mean.
#
# So the caveat is silenced only where the value was observed. A backend that
# cannot observe says so, and says it here rather than by convention.
BACKEND_OBSERVED = "backend_observed"

# The settings in the reference checkpoint's generation config that the float
# reference left out of its `generate` call, with their values, under this key
# in `HuggingFaceBackend.describe()` -- see `greedy_generation_config` in
# `_HF_GENERATE_SCRIPT`. `{}` when it left none out; `None` when no run report
# said. `verify` names any it finds in a limitation.
GENERATION_SETTINGS_NOT_APPLIED = "generation_settings_not_applied"
# The key `HuggingFaceBackend.describe()` says under whether the reference was
# run or reused from the reference cache (`llm_reference_cache`).
REFERENCE_CACHE = "reference_cache"
# What `HuggingFaceBackend.describe()` reports from the generation run rather
# than from its configuration or this invocation's probe: the device it read
# back, its MPS memory policy and readings, and what its run report said. A
# reference reused from the cache reports these from the run that produced it.
RUN_OBSERVED = (
    "backend",
    BACKEND_OBSERVED,
    "mps_memory",
    "mps_refusal",
    "mps_memory_sampled_max",
    "mps_environment_seen",
    "mps_out_of_memory",
    GENERATION_SETTINGS_NOT_APPLIED,
    "audio_attention",
    "audio_soft_tokens",
)
# What this invocation's device probe answered. Always this invocation's: a
# reused reference keeps them, and reports the producing run's under
# `reference_cache["producing_probe"]`.
PROBE_FIELDS = ("backend_probed", "device_source", "device_probe", "host")


@dataclass(frozen=True)
class DecodeConfig:
    """Decoding parameters. Part of what makes two points comparable."""

    max_tokens: int = DEFAULT_MAX_TOKENS
    temperature: float = 0.0  # greedy
    top_k: int = 1

    @property
    def greedy(self) -> bool:
        return self.temperature == 0.0

    def as_dict(self) -> dict:
        return {"max_tokens": self.max_tokens, "temperature": self.temperature, "top_k": self.top_k}

    @property
    def fingerprint(self) -> str:
        return json.dumps(self.as_dict(), sort_keys=True)


GREEDY = DecodeConfig()


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


class DataError(ValueError):
    """The held-out file could not be read as held-out data."""


@dataclass(frozen=True)
class Example:
    index: int
    prompt: str
    # A call for `tool-call` scoring, a string for `exact-text`, a JSON value
    # with its schema for `json-schema`, `None` for an unlabelled row -- which
    # contributes to liveness only.
    target: ToolCall | str | StructuredTarget | None
    # The row's picture, checked against its digest (`llm_images`); `None` for
    # a text row.
    image: ImageRef | None = None
    # The row's audio clip, read the same way; `None` for a text or picture row.
    audio: MediaRef | None = None
    # The row's video: the manifest `prepare` wrote for it, read the same way; its frames go to
    # both sides as pictures (`llm_video`). `None` for any other row.
    video: MediaRef | None = None


@dataclass(frozen=True)
class Split:
    """A held-out split, identified by its content rather than its location.

    Replacing the file at a path must change the identity of every measurement
    taken on it, so the id is a hash of the examples actually used -- including
    the effect of `--limit`, because a 64-example slice is a different sample
    from the 640 it was cut out of, and the README's headline mistake was
    treating one as evidence about the other.
    """

    id: str
    source: str
    examples: tuple[Example, ...]
    limit: int | None = None

    @property
    def n(self) -> int:
        return len(self.examples)

    @property
    def prompts(self) -> tuple[str, ...]:
        return tuple(e.prompt for e in self.examples)

    @property
    def labelled(self) -> tuple[Example, ...]:
        return tuple(e for e in self.examples if e.target is not None)

    @property
    def structured_output(self) -> StructuredTarget | None:
        """The schema a structured-output split's rows give (`load_split` checked there is one)."""
        return structured.one_schema(e.target for e in self.examples)

    @property
    def images(self) -> tuple[ImageRef, ...] | None:
        """Each example's picture, in order; `None` for a split of text rows."""
        found = tuple(e.image for e in self.examples if e.image is not None)
        return found if found else None

    @property
    def audio_clips(self) -> tuple[MediaRef, ...] | None:
        """Each example's audio clip, in order; `None` for a split without them."""
        found = tuple(e.audio for e in self.examples if e.audio is not None)
        return found if found else None

    @property
    def videos(self) -> tuple[MediaRef, ...] | None:
        """Each example's video manifest, in order; `None` for a split without them."""
        found = tuple(e.video for e in self.examples if e.video is not None)
        return found if found else None

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "source": self.source,
            "n": self.n,
            "n_labelled": len(self.labelled),
            "limit": self.limit,
        }


def _with_media(example: Example, ref: MediaRef) -> Example:
    """`example` with its row's medium, in the field of its kind (`llm_images.MEDIA`)."""
    if ref.kind == "image":
        return replace(example, image=ref)
    if ref.kind == "audio":
        return replace(example, audio=ref)
    if ref.kind == "video":
        return replace(example, video=ref)
    raise DataError(f"a row's medium is {ref.kind!r}, none of image, audio or video")


def load_split(
    path: Path, limit: int | None = None, media: tuple[str, ...] = PICTURE_MEDIA
) -> Split:
    """Read held-out JSONL. Raises `DataError` naming the offending line.

    `media` is what `split_media` reads of the rows: pictures unless the caller
    names more, as `verify` does for a reference of Gemma 4 E2B's family
    (`llm_audio.split_media_for`).
    """
    text = path.read_text(encoding="utf-8")
    examples: list[Example] = []
    # Rows end at `\n` alone, as `prepare` reads them: `str.splitlines()` also
    # ends one at U+2028, U+2029 and U+0085, which JSON allows raw in a string.
    for lineno, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DataError(f"{path}:{lineno}: not valid JSON: {exc}") from exc
        if not isinstance(obj, dict) or "prompt" not in obj:
            raise DataError(f"{path}:{lineno}: expected an object with a 'prompt' field")
        if isinstance(obj, dict) and "schema" in obj and (key := structured.repeated_key(line)):
            raise DataError(
                f"{path}:{lineno}: the key {key!r} is given twice in one object. JSON leaves "
                "which one counts to the reader (RFC 8259, 4), so the schema or the answer could "
                "be another one to another reader"
            )
        if "schema" in obj and "target" not in obj:
            # Unlabelled, it would carry no schema into the split's id or its
            # contract, and could give another schema than its neighbours.
            raise DataError(
                f"{path}:{lineno}: a 'schema' and no 'target'. A structured-output row is "
                f"measured against the answer its schema describes. {structured.RESERVED}"
            )
        try:
            target = read_row_target(obj)
        except ValueError as exc:
            raise DataError(f"{path}:{lineno}: {exc}") from exc
        examples.append(Example(index=len(examples), prompt=str(obj["prompt"]), target=target))
        if limit is not None and len(examples) >= limit:
            break
    if not examples:
        raise DataError(f"{path}: no examples")
    try:
        if structured.one_schema(e.target for e in examples) is not None and any(
            e.target is None for e in examples
        ):
            raise structured.SchemaError(
                "a row gives no 'schema' and no 'target' beside rows that give both. A split "
                "is one task; every row of a structured-output split gives the same schema"
            )
    except structured.SchemaError as exc:
        raise DataError(f"{path}: {exc}") from exc
    # A row's picture or audio clip is part of what it asks, so it is part of
    # the split's id; a text split's payload, and so its id, is what it always was.
    try:
        found = split_media(path, limit=limit, media=media)
    except ImageRowError as exc:
        raise DataError(str(exc)) from exc
    if found is not None:
        # The same rows, the same limit: `split_media` refuses a split where any
        # row lacks the kind of media the first one carries, so the two are one
        # for one. A video is read only for a model with a video spec
        # (`llm_video.split_media_for`).
        examples = [_with_media(e, ref) for e, ref in zip(examples, found, strict=True)]

    payload = json.dumps(
        [
            {
                "prompt": e.prompt,
                # Flattened, as every split id before targets kept their types:
                # the same file must keep the same id.
                "target": (
                    {"name": e.target.name, "args": dict(e.target.args)}
                    if isinstance(e.target, ToolCall)
                    else e.target.value
                    if isinstance(e.target, StructuredTarget)
                    else e.target
                ),
                # Only for a structured-output row, so every other split keeps
                # the id it always had.
                **(
                    {"schema_sha256": e.target.schema_sha256}
                    if isinstance(e.target, StructuredTarget)
                    else {}
                ),
                **({"image_sha256": e.image.sha256} if e.image is not None else {}),
                **({"audio_sha256": e.audio.sha256} if e.audio is not None else {}),
                **({"video_sha256": e.video.sha256} if e.video is not None else {}),
            }
            for e in examples
        ],
        sort_keys=True,
    )
    return Split(
        id=hashlib.sha256(payload.encode()).hexdigest()[:16],
        source=str(path),
        examples=tuple(examples),
        limit=limit,
    )


# ---------------------------------------------------------------------------
# Generations
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Generation:
    """What came back for one prompt.

    `returncode is None` together with `harness_error` means the generation was
    never performed -- a missing shared library, an environment that would not
    build, a process that never started. That is not a model failure and must
    not be scored as one; it is the single most repeated mistake in the work
    that produced this tool.
    """

    index: int
    prompt: str
    text: str = ""
    returncode: int | None = None
    stderr: str = ""
    harness_error: str | None = None
    # The exit status of the process that produced the *batch*, when it differs
    # from this generation's own. One `transformers` process answers a whole
    # split, so a script that wrote every result and then failed on the way out
    # is not a failure of any single generation -- but recording only
    # `returncode=0` erased the fact entirely, and putting the real code here
    # would make `ok` false for output that exists and is scoreable.
    batch_returncode: int | None = None

    @property
    def ran(self) -> bool:
        return self.harness_error is None and self.returncode is not None

    @property
    def ok(self) -> bool:
        return self.ran and self.returncode == 0


# Output from a generation host that means the host, not the model, failed.
# `litert-lm` dlopen()s a vulkan-linked library even for the CPU backend; when
# it is absent every invocation, `--help` included, dies in under a second and
# looks exactly like a model that cannot generate.
# What `errors="surrogateescape"` leaves behind: one lone surrogate per byte
# that was not UTF-8, in a range no correct text can contain. A generation
# carrying one is a decode that failed, not a model that answered.
#
# Deliberately not U+FFFD. `errors="replace"` would write that instead, and
# U+FFFD is a character a model may generate -- it is in the vocabulary of
# every byte-level tokenizer, and a dataset that has been through a lossy
# decode once is full of it. Refusing on U+FFFD would call a real answer a
# harness failure; a surrogate in this range cannot be anything but a byte
# that did not decode.
UNDECODED_BYTE = re.compile("[\udc80-\udcff]")

# `batch_returncode` for a run that was killed rather than one that exited.
# Not a signal number: `TimeoutExpired` carries no status, the stage kills with
# SIGTERM and only then SIGKILL (`envs.py`), and Windows has no SIGKILL
# (`envs.py` reads it with `getattr` for that reason; SIGTERM it has) -- so any
# number here would assert something nobody observed. What it has to be is
# non-zero and not `None`, which is all `MeasurementPoint.batch_failures`
# reads; the reason travels in `stderr` and in the limitation `verify` emits.
BATCH_KILLED = -1

# Shared by the two driver-script backends below. Neither touched `self`, and
# a second copy of this error handling is the duplication this file has been
# bitten by before: the same fault has to be reported the same way whichever
# environment the script ran in.


def read_jsonl_results(results: Path) -> tuple[dict[int, str], dict[int, str]]:
    """The texts a driver script wrote, and the rows that cannot be scored.

    Two channels, because "no result for this prompt" and "this prompt's
    result is not the model's answer" are different facts and the second one
    used to be reported as the first. A row carrying a byte that did not
    decode is the case: the runtime wrote it, `json.dumps` escaped it as a
    lone surrogate, and the file stayed valid UTF-8 all the way here -- so
    nothing raises and the row would score as an ordinary wrong answer, with
    every liveness check passing and the loss reported as a conversion cost.

    The shapes it accepts are {"index": int, "text": str} and, for a prompt the
    runtime refused, {"index": int, "error": str}. Everything else is a fault
    against whichever prompt it names, or, where it names none, a warning and
    a dropped line. The two maps it returns never both claim a prompt.
    """
    if not results.exists():
        return {}, {}
    texts: dict[int, str] = {}
    faults: dict[int, str] = {}

    def fault(index: int, message: str) -> None:
        # The two maps must not both claim a prompt: every caller checks
        # `faults` first, so a text left behind here is invisible until
        # someone reads `texts` alone -- and the duplicate branch below was
        # the only path that remembered to drop it. A file can disagree with
        # itself in more ways than that: a row with the text and a second row
        # with an error for the same prompt reached here as a fault with the
        # text still standing.
        faults[index] = message
        texts.pop(index, None)

    try:
        body = results.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        # Not decodable at all: report it as one fault rather than letting
        # it escape from a loop that exists to report per-line ones.
        logger.warning("results file %s is not valid UTF-8: %s", results.name, exc)
        return {}, {}
    for lineno, line in enumerate(body.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            # Which line, and what it looked like: the eventual error is
            # "no result for prompt N", which says nothing about why.
            logger.warning(
                "malformed result on line %d of %s (%s): %.120s",
                lineno,
                results.name,
                exc,
                line,
            )
            continue
        try:
            index = row["index"]
        except KeyError as exc:
            # Valid JSON, wrong shape. Same fault class as a malformed line
            # and it must not escape the loop that reports them.
            logger.warning(
                "result on line %d of %s lacks a usable index/text (%s)",
                lineno,
                results.name,
                exc,
            )
            continue
        # `int(index)` was how this read the field, and `int` is a coercion
        # rather than a check: `int(1.9)` is 1 and `int(True)` is 1, so a row
        # carrying either took prompt 1's slot and was scored as its answer.
        # What binds a row to a prompt is this integer and nothing else, so it
        # has to be one already. `bool` is an `int` subclass and is excluded
        # for the same reason it was reachable.
        if not isinstance(index, int) or isinstance(index, bool):
            logger.warning(
                "result on line %d of %s carries a %s where its index should be",
                lineno,
                results.name,
                type(index).__name__,
            )
            continue
        if isinstance(row.get("error"), str):
            # The driver reached this prompt, the runtime refused it, and the
            # split carried on. Not "no result": the run learned something
            # about this prompt and what it learned was a failure.
            logger.error("prompt %d was refused by the runtime: %s", index, row["error"])
            fault(
                index,
                f"the runtime raised on this prompt and the split continued without it: "
                f"{row['error'][:200]}",
            )
            continue
        text = row.get("text")
        if not isinstance(text, str):
            # `str(text)` accepted all of these, so the guard above only ever
            # caught a bad index: a JSON `null` came back as the four
            # characters "None" and scored as the model's answer, with every
            # liveness check green. Reported against its own prompt rather
            # than dropped, because the row did arrive.
            logger.error(
                "prompt %d came back with a %s where its text should be",
                index,
                type(text).__name__,
            )
            fault(
                index,
                f"the runtime's output for this prompt was a {type(text).__name__}, not a "
                f"string, so what it generated is not recoverable from this run",
            )
            continue
        undecoded = UNDECODED_BYTE.findall(text)
        if undecoded:
            # The runtime wrote a byte that is not UTF-8. `json.dumps` escaped
            # it as a lone surrogate, so the file is valid UTF-8 and nothing
            # raised on the way here -- scored, the row is wrong, every
            # liveness check passes, and the loss is reported as a conversion
            # cost. What the model generated is not in this string.
            logger.error("prompt %d came back with bytes that are not UTF-8", index)
            fault(
                index,
                f"the runtime's output for this prompt was not UTF-8: {len(undecoded)} "
                f"byte(s) did not decode, so what it generated is not recoverable from "
                f"this run",
            )
            continue
        if index in texts or index in faults:
            # Silently the last row won. Both are suspect: nothing here can
            # say which of them the runtime produced for that prompt.
            logger.error("two rows in %s claim index %d", results.name, index)
            fault(
                index,
                f"two rows in the results file claim prompt {index}, so which of them the "
                f"runtime produced for it is not recoverable from this run",
            )
            continue
        texts[index] = text
    return texts, faults


def report_stray(
    prompts: Sequence[str], texts: dict[int, str], faults: dict[int, str]
) -> list[int]:
    """Rows whose index no prompt claims, said out loud.

    Dropped without a word before -- including a fault the reader had already
    logged at ERROR, which then vanished for being unclaimable. What binds row
    N to prompt N is an integer in a file and nothing else, so a row nobody
    claims is the visible end of that.
    """
    stray = sorted((texts.keys() | faults.keys()) - set(range(len(prompts))))
    if stray:
        logger.error("%d result row(s) carry an index no prompt has: %s", len(stray), stray[:10])
    return stray


def salvage_after_kill(
    prompts: Sequence[str],
    texts: dict[int, str],
    faults: dict[int, str],
    stderr: str,
    reason: str,
) -> list[Generation]:
    """What a killed split still knows, with the kill travelling beside it.

    A salvaged row is a real answer and is scored -- and it has to say the run
    did not end. With `returncode=0` and nothing else, a split killed after
    writing every row was byte-identical to a clean one, and liveness reported
    "n/n generations exited zero" about a group that was SIGKILLed. That is the
    erasure `batch_returncode` exists to prevent.

    Shared rather than written twice: both driver scripts flush after every
    row, so both have rows to save, and the same fault has to be reported the
    same way whichever environment the script ran in.
    """
    report_stray(prompts, texts, faults)
    out: list[Generation] = []
    for i, prompt in enumerate(prompts):
        if i in faults:
            out.append(Generation(i, prompt, stderr=stderr, harness_error=faults[i]))
        elif i in texts:
            out.append(
                Generation(
                    i,
                    prompt,
                    text=texts[i].strip(),
                    returncode=0,
                    stderr=stderr,
                    batch_returncode=BATCH_KILLED,
                )
            )
        else:
            out.append(Generation(i, prompt, stderr=stderr, harness_error=reason))
    return out


def assemble_generations(
    prompts: Sequence[str],
    texts: dict[int, str],
    proc: subprocess.CompletedProcess,
    faults: dict[int, str] | None = None,
) -> list[Generation]:
    stderr = (proc.stderr or "")[-2000:]
    reading = read_returncode(proc.returncode)
    # A killed script is not a script that failed: `-9` is the out-of-memory
    # killer, and generation for a whole split is exactly the kind of job
    # that meets a memory ceiling. See `litetune.exits`.
    died = (
        reading.describe("the model")
        if not reading.conclusive
        else f"generation script exited {proc.returncode}"
    )
    # A script that wrote every result and *then* exited non-zero used to be
    # recorded as a clean run: each result carried `returncode=0, stderr=""`
    # and the process failure was erased. The generation did happen, so it
    # keeps its text and stays scoreable -- but the evidence travels with it.
    failed_after_writing = texts and proc.returncode != 0
    if failed_after_writing:
        logger.warning(
            "generation script wrote %d results and exited %s", len(texts), proc.returncode
        )
    faults = faults or {}
    report_stray(prompts, texts, faults)
    out: list[Generation] = []
    for i, prompt in enumerate(prompts):
        if i in faults:
            # Said in its own words rather than as the absence below: the row
            # arrived, and what is wrong with it is not that it is missing.
            out.append(
                Generation(
                    i, prompt, returncode=proc.returncode, stderr=stderr, harness_error=faults[i]
                )
            )
            continue
        if i in texts:
            out.append(
                Generation(
                    i,
                    prompt,
                    text=texts[i].strip(),
                    returncode=0,
                    stderr=stderr if failed_after_writing else "",
                    batch_returncode=proc.returncode if failed_after_writing else None,
                )
            )
            continue
        # A missing result cannot be distinguished from here between "the
        # model failed on this prompt" and "the environment died before
        # reaching it", so it is recorded as not performed. That is the
        # conservative direction: `could not check` rather than a verdict
        # the run did not earn.
        out.append(
            Generation(
                i,
                prompt,
                returncode=proc.returncode,
                stderr=stderr,
                harness_error=(
                    f"{died} without a result for this prompt: "
                    f"{stderr.strip()[-300:] or 'no stderr'}"
                ),
            )
        )
    return out


class GenerationBackend(Protocol):
    """A model that can be asked for completions.

    Implementations report their own identity and prompt-construction mode so
    that the measurement can record what produced it, and so that
    `harness_mismatch` can refuse to compare two points that were not produced
    the same way.
    """

    @property
    def name(self) -> str: ...

    @property
    def model_ref(self) -> str: ...

    @property
    def prompt_mode(self) -> PromptMode: ...

    @property
    def decode(self) -> DecodeConfig: ...

    @property
    def decode_enforced(self) -> bool:
        """Whether `decode` governed this run or merely describes it.

        On the Protocol rather than inside `describe()`, because a backend that
        forgets it must fail to type-check rather than be silently recorded as
        enforcing parameters it never received. The first version of this was
        `describe().get("decode_passed_to_cli", True)` in one place and
        `.get("decode_passed_to_cli")` -- defaulting to None -- in another, so
        two backends that both omitted the key compared equal and the
        limitation they exist to raise disappeared from the manifest.
        """
        ...

    @property
    def backend_observed(self) -> bool:
        """Whether `describe()["backend"]` is a device this run read back.

        Here for the same reason as `decode_enforced`, and against the same
        defect: the first version of this was a bare `describe()` key with an
        implicit default, which is exactly the shape that comment describes
        going wrong. A backend that can read its device back must say so, and
        one that forgets must fail to type-check rather than have its request
        quietly reported as a measurement.

        False is not "the backend is wrong". It is "nothing here established
        it", which is the truth for every backend that passes a flag to a
        runtime and is told nothing in return.
        """
        ...

    @property
    def scores_structurally(self) -> bool:
        """Whether this backend's answers are calls rather than text.

        Here for the same reason as `decode_enforced`: a run whose model
        answered in prose on every prompt is indistinguishable from a text run
        by looking at the rows, so the backend declares it and a backend that
        forgets fails to type-check rather than being scored the wrong way.
        """
        ...

    def describe(self) -> dict[str, Any]:
        """Engine identity: which backend and which pinned versions produced this."""

    def generate(
        self, prompts: Sequence[str], events: EventStream | None = None
    ) -> list[Generation]:
        """One `Generation` per prompt, in order. Never raises for a failed run."""


@dataclass
class LiteRtLmBackend:
    """Generation through litert-lm's Python API, one process per split.

    It used to be `litert-lm run` once per prompt: a 600-row verify started
    the process and reloaded the bundle six hundred times. Beside the bundle
    litert-lm writes an XNNPACK cache, and MEASUREMENTS.md records both for
    `weight_only_wi8_afp32` -- 2,385,932,008 bytes of cache against that
    bundle's 771,404,928 -- and a cache of 601,946,856 for `dynamic_wi8_afp32`,
    whose bundle size it does not give. What a reload reads, and what share of
    a run's wall time six hundred of them were, nothing here measured: the file
    closes that paragraph with "Nothing measured whether the cache is the
    reason."

    `litert-lm serve` plus a persistent client was the fix this docstring used
    to name, and it was rejected for the right reason: the serve path changes
    the prompt-construction surface, and that would have to be measured before
    it could be trusted. The API does not. The CLI is a thin wrapper over the
    same `Engine` and the same `create_session` / `create_conversation`, so
    this is that code reached directly rather than a second way of asking --
    which is why `runner_call` names the call instead of a flag.

    Measured rather than argued, because a transport that changed the text
    would make every number taken before it incomparable with every number
    after. On Linux CPU with `litert-lm==0.16.1`, both prompt modes, against
    the CLI path's own stdout cleaning: 36 of 36 comparisons byte-identical --
    9 prompts in both prompt modes on `Qwen3-0.6B.litertlm` from
    `litert-community/Qwen3-0.6B`, which holds four bundles, and the same 9 in
    both on `mobile-actions_q8_ekv1024.litertlm` from
    `litert-community/functiongemma-mobile-actions_q8_ekv1024.litertlm`, a
    different family, template and tokenizer. The script compared was this one:
    the run extracted it from this file rather than restating it, and the
    extraction hashes equal.

    An earlier revision of the script was run beside it on the same prompts and
    agreed on all 36 as well, which retires the two rounds taken against that
    revision and answers the one thing they could not: that revision never
    closed a channel, so had any chunk carried one the two would have differed
    by a ` [/name]` and a newline. None did. Nothing in this run composed a
    channel.

    Which is what those 36 do not cover, and it is most of the risk. Eighteen
    are session-path comparisons, and `text_from_session` reads `chunk.texts`
    and nothing else, so there is no channel branch for them to take; the other
    eighteen took it and found nothing to compose, on two families whose
    templates differ.
    Channel composition -- the one part of the driver script that is not a
    direct call -- is held by the synthetic streams in
    `test_the_driver_composes_what_the_cli_printed` instead, because a sampled
    model can only show a branch was not taken. Nothing here covers the GPU
    backend.

    Two things the change costs, both named where they happen: `timeout_s`
    still means the budget one prompt gets and the split gets the sum, so a
    hung prompt now takes the budget the rest would have had; and progress is
    one note at the start rather than a count every twenty-five prompts,
    because the parent is blocked on one child instead of watching six hundred
    finish.

    Measurement here runs on this machine -- its CPU by default, its GPU with
    `backend_flag="gpu"` -- while users run on a phone. Measured
    2026-09-05 on one Snapdragon Galaxy S24, one recipe: the device's CPU
    scored 0.8703 ±0.026 on 640 rows against 0.8906, 0.9016 and 0.8969 for
    the three reference runs of that recipe -- within about 0.03, with two of
    the three just outside the device interval. Its GPU is another matter --
    20/20 tool names on 20 rows when the bundle carries
    `prefer_activation_type = fp32`, `<pad>` floods and 3/20 when it does not
    (see `export.GPU_ACTIVATION`) -- and `describe()` records which backend
    and engine produced each figure.
    """

    model: Path
    backend_flag: str = "cpu"
    decode: DecodeConfig = GREEDY
    timeout_s: int = 300
    env: envs.StageEnv = envs.RUNTIME
    auto_provision: bool = True
    # The mode this measurement is taken in, when the caller knows it. `None`
    # means nobody said, and the fallback below is what this backend has always
    # done rather than a considered answer for the model in hand -- so it is
    # recorded as undeclared in `describe()`. `verify` always sets it, from the
    # contract or from `resolve_prompt_mode`.
    declared_prompt_mode: PromptMode | None = None
    # Why each prompt gets an Engine of its own, from the family's rule
    # (`ModelRules.engine_per_prompt_reason`); empty for one Engine per split.
    engine_per_prompt_reason: str = ""
    # What every conversation asks the bundle's template for as `enable_thinking`,
    # from the family's rule (`ModelRules.enable_thinking`); `None` asks nothing.
    enable_thinking: bool | None = None
    # The CPU threads asked for; `None` asks for none and leaves the runtime's
    # default. On a CPU with SME2 the run gets one whatever this says
    # (`devices.runtime_cpu_threads`), and `cpu_threads` records it.
    threads: int | None = None
    # Rows with a picture: each prompt's picture as `{"path", "sha256"}`, in
    # prompt order. Each is sent as the app sends it -- its bytes, base64, as an
    # `image` part before the text -- to an engine whose vision backend is given
    # `backend_flag`, unless the bundle's vision encoder constraints require
    # the other backend supported by litert-lm's Python API. Adapter constraints are
    # recorded and left to LiteRT-LM; they do not select this argument.
    images: tuple[Mapping[str, str], ...] | None = None
    # Rows with an audio clip: each prompt's clip as `{"path", "sha256"}`, in
    # prompt order. Each is sent as flutter_edge_ai sends it -- the text, then
    # the clip's bytes, base64, as an `audio` part -- to an engine given a CPU
    # audio backend (`AUDIO_BACKEND`), without which LiteRT-LM 0.21.0 refuses
    # audio ("Audio options should not be null.", `resource_manager.cc:975`).
    audio: tuple[Mapping[str, str], ...] | None = None
    # A LoRA file for `model`, a base exported with LoRA slots, and the slots'
    # rank (`verify --lora-file`): the file on every conversation or session the
    # script opens, the rank on its Engine. `None` for a merged model.
    lora_file: Path | None = None
    lora_rank: int | None = None
    # A structured-output split's schema, for the constrained pass `verify`
    # runs beside the unconstrained one: every reply constrained to it through
    # LiteRT-LM's llguidance provider (`constrained_conversation` in the
    # script). `None` for every other run, which sends what it always sent.
    response_schema: Mapping[str, Any] | None = None
    # The constrained pass's output-token cap (`verify.constrained_token_cap`): a reply held
    # to a schema can run on inside a value until the runtime's own limit. `None` sends none,
    # as every unconstrained run.
    max_output_tokens: int | None = None

    name = "litert-lm"
    # litetune passes no decoding parameters to the runtime, so `decode` is a
    # declaration here and not an instruction. Stated as a value rather than
    # left to a default, because the asymmetry is what `verify` reports as a
    # limitation -- and it is litetune's gap, not the toolchain's:
    # `create_session` and `create_conversation` both take a `sampler_config`
    # and the driver script passes `None`, so the engine uses its own.
    decode_enforced = False
    # What the driver script saw of the process after building its engine; see
    # `device_report` in `RUNTIME_ENGINE_SOURCE`. Cleared at the start of every
    # run, before any return, so one run's reading is never reported as the
    # next one's.
    device_report: dict[str, Any] | None = field(default=None, init=False)
    # The threads the last run's CPU engine used, asked for and why they differ;
    # `None` before a run and on the GPU backend, which takes no thread count.
    cpu_threads: devices.CpuThreads | None = field(default=None, init=False)
    # Text, not structured calls; a call is whatever `parse_call` makes of it.
    scores_structurally = False

    @property
    def prompt_mode(self) -> PromptMode:
        return self.declared_prompt_mode or UNDECLARED_PROMPT_MODE

    @property
    def uses_template(self) -> bool:
        return self.prompt_mode is PromptMode.RUNTIME_RENDERED

    @property
    def model_ref(self) -> str:
        return str(self.model)

    @property
    def backend_observed(self) -> bool:
        return gpu_observed(self.backend_flag, self.device_report)

    @property
    def runner_call(self) -> str:
        """Which of litert-lm's two entry points this mode uses.

        The distinction `--no-template` used to carry on a command line, said
        as the call it selects. `create_session(apply_prompt_template=False)`
        bypasses the chat template, the `<|turn>model` anchor, tool handling
        and channel extraction; it belongs on a prompt that already carries
        its own control tokens and nowhere else, which is why it is tied to
        the mode rather than chosen.
        """
        if self.uses_template:
            return "Engine.create_conversation()"
        return "Engine.create_session(apply_prompt_template=False)"

    def picture_backend_problem(self, events: EventStream | None = None) -> str | None:
        """Why a CPU request cannot safely use this picture bundle, or `None`.

        This header-only probe runs before verify's rendering check and before
        the candidate engine. A CPU run whose bundle would force vision onto
        the GPU must be restarted as an explicit GPU run so the GPU preflight,
        software-adapter refusal and evidence checks all apply. The generation
        driver repeats the decision as a backstop.
        """
        if self.images is None or self.backend_flag != "cpu":
            return None
        if (blocked := self._ensure_env(events)) is not None:
            return blocked
        with tempfile.TemporaryDirectory(prefix="litetune-vision-backend-") as tmp:
            work = Path(tmp)
            script = work / "vision_backend.py"
            spec = work / "spec.json"
            report = work / "report.json"
            script.write_text(_VISION_BACKEND_PROBE_SCRIPT, encoding="utf-8")
            spec.write_text(
                json.dumps(
                    {"model": str(self.model), "backend": self.backend_flag, "report": str(report)}
                ),
                encoding="utf-8",
            )
            try:
                proc = self.env.run(["python", str(script), str(spec)], timeout=self.timeout_s)
            except subprocess.TimeoutExpired:
                return f"the vision-backend header probe gave no result after {self.timeout_s}s"
            if proc.returncode != 0 or not report.is_file():
                said = (proc.stderr or "").strip()[-300:] or "no report"
                return f"the vision-backend header probe exited {proc.returncode}: {said}"
            try:
                reading = json.loads(report.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                return f"the vision-backend header probe wrote no readable report: {exc}"
            error = reading.get("error") if isinstance(reading, dict) else None
            return str(error) if error else None

    def describe(self) -> dict[str, Any]:
        return {
            "engine": "litert-lm",
            "backend": self.backend_flag,
            BACKEND_OBSERVED: self.backend_observed,
            # Stated rather than inherited from the bundle; see
            # `runtime_engine_spec`. `None` on the CPU backend, where nothing
            # is passed.
            "activation_data_type": runtime_engine_spec(self.backend_flag)["activation_data_type"],
            # What the script saw of its own process after building the engine,
            # verbatim, so a reader can tell "looked and found no GPU client"
            # from "did not look". `None` before a run and after one that wrote
            # nothing.
            "device_report": self.device_report,
            # Read off that report: the kernel was asked and showed no GPU work
            # from this process although the GPU was asked for, and what the
            # bundle itself declares for GPU activations.
            "gpu_unused": gpu_unused(self.backend_flag, self.device_report),
            # What established GPU work, in a sentence, and the adapters the
            # runtime said it selected; `None` where nothing established it.
            "gpu_evidence": gpu_evidence(self.backend_flag, self.device_report),
            # On Linux: the runtime selected a hardware adapter and nothing
            # showed this process working there -- "selected", not "measured on".
            "adapter_selected": adapter_selected(self.backend_flag, self.device_report),
            "adapter_selected_note": adapter_selected_note(self.backend_flag, self.device_report),
            # On Windows: the process's engine time per adapter LUID, at the
            # engine and after the work, on counters present at both.
            "gpu_luids": windows_luid_times(self.device_report) or None,
            # Why the reading could not be tied to the adapter the runtime
            # selected (two cards of one name, several GPUs on Linux); or None.
            "gpu_unbound": gpu_unbound(self.backend_flag, self.device_report),
            "adapters": (self.device_report or {}).get("adapters"),
            "bundle_activation": bundle_activation_of(self.device_report),
            "bundle_activation_error": bundle_activation_error_of(self.device_report),
            # The flag as passed, not a device torch chose: see
            # `HuggingFaceBackend.describe`, where the same key carries the
            # other vocabulary.
            "backend_vocabulary": "litert-lm Python API Backend",
            # Installed, as the script read it -- the pin says what was asked
            # for, this what ran. `None` when no report was read.
            "runtime_version": runtime_version_of(self.device_report),
            # The arithmetic depends on the CPU model as much as on the runtime,
            # so the CPU travels with the number. `None` when no report was read.
            "cpu": cpu_of(self.device_report),
            # The CPU engine's threads: used (`None`: the runtime's default),
            # asked for, and why they differ. `None` on the GPU and before a run.
            "cpu_threads": self.cpu_threads.as_dict() if self.cpu_threads else None,
            "requirements": envs.shown_requirements(self.env.requirements),
            # What this platform needs: Debian names are recorded on Linux only.
            "system_requirements": list(self.env.system_requirements_on()),
            # What the script calls, in place of the command line this
            # backend used to build. A manifest that recorded `argv` for a run
            # that never spawned one would be describing a transport by name
            # only.
            "transport": "litert_lm python api, one process per split"
            + (", one engine per prompt" if self.engine_per_prompt_reason else ""),
            "engine_per_prompt": bool(self.engine_per_prompt_reason),
            "engine_per_prompt_reason": self.engine_per_prompt_reason or None,
            # Only where a rule set it: every other family's description is as it was.
            **(
                {"enable_thinking": self.enable_thinking}
                if self.uses_template and self.enable_thinking is not None
                else {}
            ),
            "engine_init_seconds": engine_init_of(self.device_report),
            # Rows with a picture: how many, and the backend litetune gave the
            # vision encoder. `None` for text.
            "pictures": len(self.images) if self.images is not None else None,
            "vision_backend": (
                (self.device_report or {}).get("vision_backend")
                if self.images is not None
                else None
            ),
            "vision_backend_constraints": (
                (self.device_report or {}).get("vision_backend_constraints")
                if self.images is not None
                else None
            ),
            "vision_backend_reason": (
                (self.device_report or {}).get("vision_backend_reason")
                if self.images is not None
                else None
            ),
            # Rows with a video: the `max_num_tokens` the driver gave the engine, the bundle's
            # own (`video_tokens`). Absent for every other split, whose description stays.
            **(
                {"max_num_tokens_sent": (self.device_report or {}).get("max_num_tokens")}
                if any(llm_video.is_video_entry(i) for i in self.images or ())
                else {}
            ),
            # Rows with an audio clip: how many, and the backend the driver
            # reported giving the audio encoder. Absent for text and pictures,
            # whose description stays what it was.
            **(
                {
                    "audio_clips": len(self.audio),
                    "audio_backend": (self.device_report or {}).get("audio_backend"),
                }
                if self.audio is not None
                else {}
            ),
            # The sampler the bundle declares, as the driver script read it, and
            # the one sent in its place when it would sample; `None` before a run
            # and when none was sent. Separate from `decode_passed_to_runtime`,
            # which is about the output-token limit and the rest of `decode`.
            "bundle_sampler": (self.device_report or {}).get("bundle_sampler"),
            "sampler_sent": (self.device_report or {}).get("sampler_sent"),
            "sampler_enforced": (self.device_report or {}).get("sampler_sent") is not None,
            "runner_call": self.runner_call,
            # A reply constrained to a schema: its digest. Absent otherwise.
            **(
                {"constrained_to": structured.schema_digest(self.response_schema)}
                if self.response_schema is not None
                else {}
            ),
            **(
                {"max_output_tokens": self.max_output_tokens}
                if self.max_output_tokens is not None
                else {}
            ),
            # The LoRA file attached to every conversation or session, when one was.
            **(
                {"lora_file": str(self.lora_file), "lora_rank": self.lora_rank}
                if self.lora_file is not None
                else {}
            ),
            "prompt_mode": self.prompt_mode.value,
            "prompt_mode_declared": self.declared_prompt_mode is not None,
            "template_flag": None if self.uses_template else "apply_prompt_template=False",
            # Nothing here is passed to the runtime, so `decode` is the *declared*
            # configuration: greedy, to the runtime's own token limit. It is
            # recorded because comparability depends on it. There is no way to
            # pass a deviation today -- the driver script builds no sampler and
            # `create_*(sampler_config=None)` takes the engine's own -- which is
            # what `decode_enforced = False` says, and why `verify` reports the
            # asymmetry as a limitation rather than hiding it.
            "decode_declared": self.decode.as_dict(),
            "decode_passed_to_runtime": self.decode_enforced,
        }

    def generate(
        self, prompts: Sequence[str], events: EventStream | None = None
    ) -> list[Generation]:
        # First, before any return: this run's reading or none.
        self.device_report = None
        self.cpu_threads = (
            devices.runtime_cpu_threads(self.threads) if self.backend_flag == "cpu" else None
        )
        thread_count = self.cpu_threads.used if self.cpu_threads else None
        blocked = self._ensure_env(events)
        if blocked is None and self.images is not None and len(self.images) != len(prompts):
            blocked = (
                f"{len(self.images)} pictures were given for {len(prompts)} prompts; each prompt "
                "of a split with pictures is sent with its own"
            )
        if blocked is None and self.audio is not None and len(self.audio) != len(prompts):
            blocked = (
                f"{len(self.audio)} audio clips were given for {len(prompts)} prompts; each "
                "prompt of a split with audio is sent with its own"
            )
        if blocked is None and self.audio is not None and not self.uses_template:
            blocked = (
                "rows with an audio clip reach the model through the template the runtime "
                f"renders, and the prompt mode is {self.prompt_mode.value}"
            )
        if blocked is None and self.audio is not None and self.backend_flag != AUDIO_BACKEND:
            blocked = (
                f"rows with an audio clip are measured on the {AUDIO_BACKEND.upper()} backend "
                "only: the audio spike (2026-12-06, outside litetune) measured the CPU audio "
                f"backend only; --backend {self.backend_flag} was asked"
            )
        if blocked is None and self.response_schema is not None and not self.uses_template:
            blocked = (
                "a reply is constrained to a schema through a conversation, the template the "
                f"runtime renders, and the prompt mode is {self.prompt_mode.value}"
            )
        if blocked is not None:
            return [Generation(i, p, harness_error=blocked) for i, p in enumerate(prompts)]
        if not prompts:
            return []
        if self.backend_flag == "gpu" and len(prompts) > 1:
            silent = self._gpu_preflight(prompts[0], events)
            if silent is not None:
                return [Generation(i, p, harness_error=silent) for i, p in enumerate(prompts)]

        with tempfile.TemporaryDirectory(prefix="litetune-litertlm-") as tmp:
            work = Path(tmp)
            # Never the runtime's default, which on the CPU writes an XNNPACK cache file
            # beside --model: on the CPU the verify run's own cache folder
            # (`cpu_engine_cache`), on the GPU a cache of this split's own, removed with it,
            # because one built elsewhere changes answers
            # (MEASUREMENTS.md#a-gpu-cache-built-on-a-software-adapter).
            cache_dir = cpu_cache_dir()
            if self.backend_flag == "gpu":
                cache = work / "cache-candidate"
                cache.mkdir()
                cache_dir = str(cache)
            script = work / "generate.py"
            script.write_text(_LITERTLM_GENERATE_SCRIPT, encoding="utf-8")
            results = work / "generations.jsonl"
            report = work / "device.json"
            spec = work / "spec.json"
            spec.write_text(
                json.dumps(
                    {
                        "model": str(self.model),
                        "prompts": list(prompts),
                        "runtime_rendered": self.uses_template,
                        "engine_per_prompt": bool(self.engine_per_prompt_reason),
                        **(
                            {"enable_thinking": self.enable_thinking}
                            if self.enable_thinking is not None and self.uses_template
                            else {}
                        ),
                        "cache_dir": cache_dir,
                        **runtime_engine_spec(self.backend_flag, thread_count),
                        **picture_spec(self.images, self.backend_flag),
                        **audio_spec(self.audio),
                        **lora_spec(self.lora_file, self.lora_rank),
                        **(
                            {"response_schema": dict(self.response_schema)}
                            if self.response_schema is not None
                            else {}
                        ),
                        **(
                            {"max_output_tokens": int(self.max_output_tokens)}
                            if self.max_output_tokens is not None
                            else {}
                        ),
                        # Sent in place of a bundle's own sampler when that one
                        # samples or does not run (`llm_images.sampler_replaced`).
                        "greedy_sampler": dict(CANDIDATE_SAMPLER),
                        "out": str(results),
                        "report": str(report),
                    }
                ),
                encoding="utf-8",
            )
            if events:
                events.note(
                    f"{self.name}: generating {len(prompts)} completions on the "
                    f"{self.backend_flag} backend",
                    backend=self.name,
                    total=len(prompts),
                )
            try:
                # `timeout_s` still means what it always did -- the budget one
                # prompt gets -- so the whole split gets the sum of them, and a
                # run that used to be allowed 300 s per prompt is allowed no
                # less now. What is gone is the *granularity*: one prompt that
                # hangs takes the budget the rest would have had, where before
                # it was cut at 300 s and the run carried on. That is a real
                # loss and not a theoretical one: MEASUREMENTS.md records a
                # 600-row verify where one prompt exceeded the 300 s limit --
                # though `verify` refused that run rather than scoring the 599
                # that finished, so the granularity bought nothing there.
                proc = self.env.run(
                    ["python", str(script), str(spec)],
                    timeout=self.timeout_s * self._operations(len(prompts)),
                )
            except subprocess.TimeoutExpired as expired:
                budget = self.timeout_s * self._operations(len(prompts))
                logger.warning("litert-lm generation timed out after %ss", budget)
                # Read what the script had already flushed, rather than
                # discarding it. The docstring promises a run killed at prompt
                # 400 keeps the first 399, and the first version of this made
                # that true of a kill and false of a timeout -- it returned
                # before reading the file, and the temp directory took the rows
                # with it. Every row here is a complete generation: the script
                # flushes after each one, and a half-written last line fails to
                # parse and is dropped by the reader.
                texts, faults = read_jsonl_results(results)
                # `_run_guarded` kills the group and drains it precisely to put
                # the child's last words on this exception; the first version
                # of this discarded them, leaving the budget as the whole
                # diagnostic.
                killed = expired.stderr or ""
                if isinstance(killed, bytes):
                    killed = killed.decode("utf-8", "surrogateescape")
                self.device_report = with_adapters(_read_device_report(report), killed)
                software = self._software_adapter(killed, finished=False)
                killed = killed[-2000:]
                # Before salvaging the rows already written: rows from an engine the
                # file was not shown bound on are the base's, whatever ended the run.
                unbound = self._lora_unbound()
                if unbound is not None:
                    return [
                        Generation(i, p, stderr=killed, harness_error=unbound)
                        for i, p in enumerate(prompts)
                    ]
                if software is not None:
                    return [
                        Generation(i, p, stderr=killed, harness_error=software)
                        for i, p in enumerate(prompts)
                    ]
                reason = f"no result after {budget}s on the {self.backend_flag} backend (timeout)"
                return salvage_after_kill(prompts, texts, faults, killed, reason)
            except OSError as exc:
                logger.exception("could not start the litert-lm generation script")
                reason = f"{type(exc).__name__}: {exc}"
                return [Generation(i, p, harness_error=reason) for i, p in enumerate(prompts)]
            except BaseException:
                # The picture driver writes its backend decision before it
                # constructs the engine. Keep that report if the transport
                # raises so verify can describe the failed attempt accurately.
                self.device_report = _read_device_report(report)
                raise

            texts, faults = read_jsonl_results(results)
            self.device_report = with_adapters(_read_device_report(report), proc.stderr)
        # Every row, answered or not: an answer computed on a software adapter
        # is the CPU's, and scoring it as the GPU's is the report this refuses.
        software = self._software_adapter(proc.stderr, finished=proc.returncode == 0)
        if software is not None:
            stderr = (proc.stderr or "")[-2000:]
            return [
                Generation(i, p, returncode=proc.returncode, stderr=stderr, harness_error=software)
                for i, p in enumerate(prompts)
            ]
        # The file's binding, read off the probe the script ran on the engine that
        # generated (`lora_probe`), whatever the exit code: without it every row
        # written could be the base's.
        unbound = self._lora_unbound()
        if unbound is not None:
            return [
                Generation(i, p, returncode=proc.returncode, harness_error=unbound)
                for i, p in enumerate(prompts)
            ]
        return assemble_generations(prompts, texts, proc, faults)

    def _lora_unbound(self) -> str | None:
        """Why the run's report does not show the LoRA file applied, or None (and None
        without a file)."""
        if self.lora_file is None:
            return None
        return lora_unbound(self.device_report or {}, "the runtime that generated")

    def _operations(self, prompts: int) -> int:
        """How many `timeout_s` budgets a split gets: one per prompt, and with a LoRA file one
        per session of the binding probe (`lora_probe`), each on an Engine of its own for a
        family that loads one per prompt."""
        return prompts + (LORA_PROBE_SESSIONS if self.lora_file is not None else 0)

    def _software_adapter(self, stderr: str | bytes | None, finished: bool) -> str | None:
        """Why a GPU run is refused for the adapter its stderr names, or None (`adapter_refusal`).

        A software adapter always; on Linux, no hardware adapter in a run that
        `finished`.
        """
        if self.backend_flag != "gpu":
            return None
        return adapter_refusal(adapters_of(stderr), finished)

    def _gpu_preflight(self, prompt: str, events: EventStream | None) -> str | None:
        """One prompt on the GPU backend, with one prompt's budget, before the split.

        An engine built for a GPU that is not usable raises nothing and answers
        nothing: measured on Linux with litert-lm 0.16.1, created without
        error, then no token for a single prompt in fifty-five minutes. The
        split's budget is `timeout_s` per prompt, so a 600-row run would wait
        fifty hours to report what one prompt can show in `timeout_s`. Only
        the silence is judged here, and a software adapter the runtime named
        (`software_adapter_refusal`) -- anything else the run itself reports,
        with the split's own evidence. Costs one extra engine load.
        """
        if events:
            events.note(
                f"{self.name}: one prompt on the gpu backend first, within {self.timeout_s}s",
                backend=self.name,
            )
        with tempfile.TemporaryDirectory(prefix="litetune-litertlm-preflight-") as tmp:
            work = Path(tmp)
            cache = work / "cache-candidate"
            cache.mkdir()
            script = work / "generate.py"
            script.write_text(_LITERTLM_GENERATE_SCRIPT, encoding="utf-8")
            spec = work / "spec.json"
            spec.write_text(
                json.dumps(
                    {
                        "model": str(self.model),
                        "prompts": [prompt],
                        "runtime_rendered": self.uses_template,
                        "cache_dir": str(cache),
                        **runtime_engine_spec(self.backend_flag),
                        **picture_spec(self.images[:1] if self.images else None, self.backend_flag),
                        **lora_spec(self.lora_file, self.lora_rank),
                        "greedy_sampler": dict(CANDIDATE_SAMPLER),
                        "out": str(work / "generations.jsonl"),
                    }
                ),
                encoding="utf-8",
            )
            try:
                done = self.env.run(["python", str(script), str(spec)], timeout=self.timeout_s)
            except subprocess.TimeoutExpired as expired:
                # The child's last words, as the split's own timeout keeps them.
                killed = expired.stderr or ""
                if isinstance(killed, bytes):
                    killed = killed.decode("utf-8", "surrogateescape")
                software = self._software_adapter(killed, finished=False)
                if software is not None:
                    return software
                killed = killed.strip()[-2000:]
                return (
                    f"the gpu backend gave no answer to one prompt in {self.timeout_s}s, a "
                    "budget that also covered building the engine, so the split was not "
                    "started. On a host without a usable GPU litert-lm has been measured to "
                    "build a GPU engine without error and then produce nothing; a slow engine "
                    "build on a working GPU would end here too"
                    + (f". The runtime's last output: {killed}" if killed else "")
                )
            except OSError:
                # The split starts the same script and reports this with its rows.
                logger.exception("could not start the litert-lm gpu preflight")
                return None
        # A software adapter answers, slowly, and reports success: the one
        # prompt is enough to see it, before the split pays for it.
        return self._software_adapter(done.stderr, finished=done.returncode == 0)

    def _ensure_env(self, events: EventStream | None) -> str | None:
        """Provision the runtime environment. Returns why it could not be, or None."""
        if not self.auto_provision:
            return None
        try:
            self.env.provision(events=events)
        except (RuntimeError, OSError) as exc:
            logger.exception("could not provision environment %r", self.env.name)
            return f"environment {self.env.name!r} unavailable: {exc}"
        return None


# Runs inside envs.RUNTIME, the only environment with litert-lm in it.
#
# One process for a whole split, where this module used to start one per
# prompt: six hundred process starts and six hundred bundle reloads for a
# 600-row verify. What that cost in wall time is not measured here; the class
# docstring carries the sizes that are.
#
# What it must not be is a different measurement. The CLI is a thin wrapper
# over the same three calls this makes -- `Engine`, then `create_session` or
# `create_conversation`, then the stream -- so this is that code reached
# directly rather than a second way of asking. Where the CLI's behaviour is
# not obvious the script copies it deliberately and says so.
# The backends a litert-lm candidate can be asked for, in the word both the
# CLI's `--backend` and `verify --backend` use.
CANDIDATE_BACKENDS = ("cpu", "gpu")


# What the binding probe's effect must exceed: this many times the difference
# between two scorings of the probe without the file, and never less than the
# floor. Both are choices, not measurements: a file the runtime bound moves the
# probe's scores by far more than a repeat does, and one it zero-filled moves
# them by no more than a repeat.
LORA_EFFECT_REPEAT_FACTOR = 10.0
LORA_EFFECT_MIN_NATS = 1e-3


def lora_unbound(report: Mapping[str, Any], label: str) -> str | None:
    """Why `report` does not show the LoRA file bound, or None when it does.

    A runtime script scores one probe target three times: with the file,
    without it, and without it again (`decision_scripts.ENGINE_SCRIPT`, and
    `lora_probe` in the generation scripts, on the engine that generates). The
    file is bound when the largest per-token difference between the first two,
    `effect_nats`, exceeds `LORA_EFFECT_REPEAT_FACTOR` times the largest
    between the last two, `repeat_nats`, and `LORA_EFFECT_MIN_NATS`.
    """
    said = report.get("lora")
    if not isinstance(said, dict):
        return f"{label} did not report attaching the LoRA file"
    effect, repeat = said.get("effect_nats"), said.get("repeat_nats")
    if not (
        isinstance(effect, int | float)
        and isinstance(repeat, int | float)
        and math.isfinite(effect)
        and math.isfinite(repeat)
        and repeat >= 0
    ):
        return (
            f"{label} did not report the probe's effect and repeat difference as numbers "
            f"(effect {effect}, repeat {repeat}): whether the LoRA file was bound is unknown"
        )
    floor = max(LORA_EFFECT_REPEAT_FACTOR * repeat, LORA_EFFECT_MIN_NATS)
    if not effect > floor:
        return (
            f"{label} scored the probe at most {effect} nats apart with the LoRA file and "
            f"without it, not above {floor:.3g} ({LORA_EFFECT_REPEAT_FACTOR:g} times the {repeat} "
            f"nats between two runs without it, and at least {LORA_EFFECT_MIN_NATS:g}): the file "
            "was not shown to be bound, and every score could be the base's"
        )
    return None


# The sessions `lora_probe` opens: with the file, without it, without it again.
LORA_PROBE_SESSIONS = 3


def lora_spec(lora_file: Path | None, lora_rank: int | None) -> dict[str, Any]:
    """The spec keys a runtime script reads a LoRA file from (`engine_kwargs`, `lora_kwargs`)."""
    if lora_file is None:
        return {}
    if lora_rank is None:
        raise ValueError("a LoRA file needs the rank of the base's slots")
    return {"lora_file": str(Path(lora_file).absolute()), "lora_rank": int(lora_rank)}


def picture_spec(
    images: Sequence[Mapping[str, str]] | None, backend: str = "cpu"
) -> dict[str, Any]:
    """The driver script's spec keys for rows with a picture, or a video whose frames are sent
    as pictures (`llm_video.script_entry`); nothing for text."""
    if images is None:
        return {}
    return {
        "images": [llm_video.script_entry(i) for i in images],
        "vision_backend": backend,
    }


# The backend LiteRT-LM's audio encoder is given for rows with an audio clip,
# and the only one: the audio spike measured the bundle with a CPU audio
# backend and nothing else (its `lrt_eval.py`), and LiteRT-LM's own example
# passes the same (`python/litert_lm/examples/multimodal_main.py:42` at v0.20.0 and v0.21.0).
AUDIO_BACKEND = "cpu"


def audio_spec(clips: Sequence[Mapping[str, str]] | None) -> dict[str, Any]:
    """The driver script's spec keys for rows with an audio clip; nothing for the others."""
    if clips is None:
        return {}
    return {
        "audio": [{"path": str(c["path"]), "sha256": str(c["sha256"])} for c in clips],
        "audio_backend": AUDIO_BACKEND,
    }


# No file cache at all: what a CPU engine is given outside a verify run's own cache folder
# (`cpu_engine_cache`), never the runtime's default, which writes an XNNPACK cache file beside
# the model -- a file litetune cannot prove it may leave there.
NO_FILE_CACHE = ":nocache"
# Under `envs.litetune_cache_root()`: one folder per verify run, removed when the run ends.
ENGINE_CACHE_DIR_NAME = "engine-cache"
_CPU_ENGINE_CACHE: ContextVar[str | None] = ContextVar("litetune_cpu_engine_cache", default=None)


@contextmanager
def cpu_engine_cache() -> Iterator[Path]:
    """One cache folder for every CPU LiteRT-LM engine a verify run opens, removed at its end.

    A cache, because an engine with none repacks its weights on every load, measured 2 to 4
    times slower than with a cold cache, and some families open an engine per prompt. Not
    beside --model, where the runtime's default writes it; not under the temporary
    directory, because a cache is about the size of the model. Under litetune's cache folder
    (`LITETUNE_CACHE_DIR`, the place the user already points at a disk with room), in a
    folder made for this run alone and removed with everything in it when the run ends,
    however it ends. The GPU keeps a cache private to each run of its own
    (MEASUREMENTS.md#a-gpu-cache-built-on-a-software-adapter).
    """
    root = envs.litetune_cache_root() / ENGINE_CACHE_DIR_NAME
    # The folders this makes on the way, removed again if the run leaves them empty: nothing
    # that was there before is touched.
    made = [p for p in (root, *root.parents) if not p.exists()]
    root.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix="verify-", dir=root) as folder:
            token = _CPU_ENGINE_CACHE.set(folder)
            try:
                yield Path(folder)
            finally:
                _CPU_ENGINE_CACHE.reset(token)
    finally:
        for path in made:
            try:
                path.rmdir()
            except OSError:
                # Not empty (another run's folder is in it), or gone: left as it is.
                break


def cpu_cache_dir() -> str:
    """What a CPU engine is given as its cache: this verify run's folder, else no file cache."""
    return _CPU_ENGINE_CACHE.get() or NO_FILE_CACHE


def runtime_engine_spec(backend: str, thread_count: int | None = None) -> dict[str, Any]:
    """What a driver script needs to construct its engine, as spec keys.

    The activation type is stated on every GPU run rather than left to the
    bundle. The bundle's `prefer_activation_type` is only a default: the
    runtime's `--activation-data-type` overrides it (`litert_lm_cli/common.py:216`
    at v0.16.1, v0.17.1 and v0.18.0, where the option is hidden and called experimental and "may
    not always work"; that it overrides in both directions is from
    LiteRT-LM#2992). A bundle that says nothing leaves the GPU text executor
    in F16 while the engine reports success: `<pad>` on 40 of 40 rows on an
    M4 Pro's Metal, and floods on 14 of 20 on a Galaxy S24. Passing
    `export.GPU_ACTIVATION` here keeps our runs out of that state whatever the
    bundle carries -- measured on Metal, where an unkeyed bundle answered as a
    keyed one did -- and `verify` records what the bundle alone declares,
    because an app that passes no override gets that instead.

    On the CPU backend nothing is passed: the option exists to force FP32 on a
    GPU, and the CPU path has been measured with nothing passed since the
    first number in MEASUREMENTS.md.

    `thread_count` reaches the CPU backend only, and only when given: the
    count `devices.runtime_cpu_threads` settled on, one on a CPU with SME2.
    `None` leaves the runtime its default, as every run before it had. A GPU
    engine takes no thread count, and none is written for one.
    """
    if backend not in CANDIDATE_BACKENDS:
        raise ValueError(
            f"unknown litert-lm backend {backend!r}: expected one of {CANDIDATE_BACKENDS}"
        )
    spec: dict[str, Any] = {
        "backend": backend,
        "activation_data_type": GPU_ACTIVATION if backend == "gpu" else None,
    }
    if backend == "cpu" and thread_count is not None:
        spec["thread_count"] = thread_count
    return spec


def _read_device_report(path: Path) -> dict[str, Any] | None:
    """The device report a driver script wrote, or `None` if it wrote none.

    Missing is ordinary -- a script that died before building its engine, or a
    run that never started -- and it means "not established", which is what
    `gpu_observed` makes of `None`. Unreadable is not ordinary, so it is kept
    as `{"unreadable": why}`: that reads as "not established" too, and
    `bundle_activation_error_of` carries the reason into the manifest.
    """
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        logger.warning("device report %s is unreadable: %s", path.name, exc)
        return {"unreadable": f"{type(exc).__name__}: {exc}"}
    if not isinstance(payload, dict):
        logger.warning("device report %s is not a JSON object", path.name)
        return {"unreadable": f"a JSON {type(payload).__name__}, not an object"}
    return payload


# The adapter LiteRT's WebGPU accelerator picked, as it says on the process's
# stderr when it builds a GPU environment: "Selected adapter: <name>,
# arch=<arch>, vendor=<vendor>, backend=<backend>, adapterType=<type>"
# (environment.cc in litert-lm 0.18.0's log). Seen on Windows, an Intel Arc
# B390 over Direct3D 12, and on Linux, an NVIDIA L4 over Vulkan -- and on the
# same Linux host without libegl1, which NVIDIA's Vulkan driver loads, Mesa's
# llvmpipe, a rasteriser on the CPU, with "adapterType=CPU / Software". The
# runtime used it without a word: an EmbeddingGemma 2 picture took 11,443 ms
# there against 585 ms on the CPU backend, and every call succeeded
# (MEASUREMENTS.md, "The GPU on Windows and Linux").
#
# The name in the line can hold commas ("llvmpipe (LLVM 15.0.7, 256 bits)"),
# so it runs up to the first ", arch="; every other field stops at a comma, so
# a field a later runtime appends is not read into the type.
_ADAPTER_LINE = re.compile(
    r"Selected adapter: (?P<name>.*?), arch=(?P<arch>[^,\r\n]*), vendor=(?P<vendor>[^,\r\n]*), "
    r"backend=(?P<backend>[^,\r\n]*), adapterType=(?P<adapter_type>[^,\r\n]*)"
)
# Every line that announces an adapter, parsed or not: one this file cannot
# parse is kept whole (`raw`) and judged by the names in it.
_SELECTED_LINE = re.compile(r"Selected adapter:[^\r\n]*")
# The adapter type Dawn gives an adapter that computes on the CPU, as the line
# above printed it for llvmpipe; read without regard to case, either word.
SOFTWARE_ADAPTER_TYPE = re.compile(r"cpu|software", re.IGNORECASE)
# Software rasterisers a GPU request can land on: Mesa's llvmpipe (the one
# observed, above) and lavapipe, Google's SwiftShader, and Microsoft's WARP,
# which Windows lists as the Microsoft Basic Render Driver. Only llvmpipe has
# been seen in a litetune run; the others are named so that a line which
# carries one of them is not read as a GPU even if its type were not printed.
_SOFTWARE_ADAPTER_NAME = re.compile(
    r"\b(llvmpipe|lavapipe|swiftshader|warp|microsoft basic render)\b", re.IGNORECASE
)
# What a Linux host needs for NVIDIA's Vulkan driver to be offered, measured
# on Ubuntu 22.04 with driver 580.178.04: with libnvidia-gl-580-server and Mesa's
# Vulkan drivers installed and libegl1 not, the NVIDIA driver could not load
# libEGL.so.1 and Vulkan offered only llvmpipe; with libegl1 as well, the L4.
LINUX_VULKAN_PACKAGES = (
    "on Ubuntu, NVIDIA's Vulkan driver is in the package libnvidia-gl-<driver version> matching "
    "the installed driver (libnvidia-gl-580-server for a 580 server driver), and it loads "
    "libEGL.so.1 from the package libegl1; on the one host measured, without libegl1 Vulkan "
    "offered only Mesa's llvmpipe"
)
# The Vulkan loader's variables that choose its drivers instead of the system's
# list; the forced llvmpipe run of MEASUREMENTS.md used the first.
VULKAN_DRIVER_VARIABLES = ("VK_ICD_FILENAMES", "VK_DRIVER_FILES", "VK_ADD_DRIVER_FILES")


def adapters_of(stderr: str | bytes | None) -> list[dict[str, str]]:
    """Each adapter the runtime said it selected, in order, once each.

    A run may build more than one GPU environment -- an EmbeddingGemma 2 file
    with pictures logged the line twice -- and every one is kept, because one
    software adapter among them is enough to make the run not a GPU run. A
    line that does not parse is kept as `{"raw": line}`.
    """
    if isinstance(stderr, bytes):
        stderr = stderr.decode("utf-8", "replace")
    found: list[dict[str, str]] = []
    for line in _SELECTED_LINE.findall(stderr or ""):
        match = _ADAPTER_LINE.search(line)
        adapter = (
            {key: value.strip() for key, value in match.groupdict().items()}
            if match
            else {"raw": line.strip()}
        )
        if adapter not in found:
            found.append(adapter)
    return found


def _is_software(adapter: Mapping[str, Any]) -> bool:
    if "raw" in adapter:
        raw = str(adapter["raw"])
        typed = re.search(r"adapterType=([^,\r\n]*)", raw)
        return bool(
            _SOFTWARE_ADAPTER_NAME.search(raw)
            or (typed and SOFTWARE_ADAPTER_TYPE.search(typed.group(1)))
        )
    if SOFTWARE_ADAPTER_TYPE.search(str(adapter.get("adapter_type", ""))):
        return True
    if str(adapter.get("arch", "")).strip().lower() == "software":
        return True
    return bool(_SOFTWARE_ADAPTER_NAME.search(str(adapter.get("name", ""))))


def _adapters(value: Any) -> list[Mapping[str, Any]]:
    if not isinstance(value, list):
        return []
    return [a for a in value if isinstance(a, Mapping)]


def software_adapter(adapters: Any) -> Mapping[str, Any] | None:
    """The first adapter in `adapters` that computes on the CPU, or None."""
    return next((a for a in _adapters(adapters) if _is_software(a)), None)


def hardware_adapter(adapters: Any) -> Mapping[str, Any] | None:
    """The first adapter in `adapters`, when every one parsed and none is a software one."""
    listed = _adapters(adapters)
    if not listed or software_adapter(listed) is not None or any("raw" in a for a in listed):
        return None
    return listed[0]


def describe_adapter(adapter: Mapping[str, Any]) -> str:
    """ "NVIDIA L4 (vendor nvidia, Vulkan, Discrete GPU)"; an unparsed line as written."""
    if "raw" in adapter:
        return repr(str(adapter["raw"]))
    return (
        f"{adapter.get('name') or 'an unnamed adapter'} (vendor {adapter.get('vendor') or '?'}, "
        f"{adapter.get('backend') or '?'}, {adapter.get('adapter_type') or '?'})"
    )


def _nvidia_driver_present() -> bool:
    return os.path.exists("/proc/driver/nvidia/version") or shutil.which("nvidia-smi") is not None


def linux_adapter_advice(
    environ: Mapping[str, str] | None = None, nvidia: bool | None = None
) -> str:
    """What to look at on Linux when the runtime offered no hardware adapter.

    The loader's own variables first: they replace the drivers it would have
    found. NVIDIA's packages only where an NVIDIA driver is installed.
    """
    environ = os.environ if environ is None else environ
    forced = [f"{name}={environ[name]}" for name in VULKAN_DRIVER_VARIABLES if environ.get(name)]
    if forced:
        return (
            f"The Vulkan loader was told which drivers to load ({', '.join(forced)}); without "
            "that it offers the system's"
        )
    if _nvidia_driver_present() if nvidia is None else nvidia:
        return f"{LINUX_VULKAN_PACKAGES[0].upper()}{LINUX_VULKAN_PACKAGES[1:]}"
    return "No hardware Vulkan driver offered the runtime an adapter"


def software_adapter_refusal(
    adapter: Mapping[str, Any],
    platform: str | None = None,
    environ: Mapping[str, str] | None = None,
    nvidia: bool | None = None,
) -> str:
    """Why a GPU run on `adapter`, a software one, is not a GPU number.

    A harness failure wherever it is met: the runtime reports success on such
    an adapter, so nothing after it would say the GPU was never used.
    """
    platform = sys.platform if platform is None else platform
    said = (
        "the GPU backend was asked for and LiteRT-LM selected a software adapter, "
        f"{describe_adapter(adapter)}, which computes on the CPU: this is not a GPU run, and "
        "the runtime reports success on it"
    )
    if platform.startswith("linux"):
        said += ". " + linux_adapter_advice(environ, nvidia)
    return said


def unnamed_adapter_refusal(
    adapters: Any,
    platform: str | None = None,
    environ: Mapping[str, str] | None = None,
    nvidia: bool | None = None,
) -> str | None:
    """Why a finished GPU run on Linux is refused for naming no hardware adapter; or None.

    On Linux the adapter line is the only reading, and a software rasteriser
    answers with success: without a line this file can parse, the GPU cannot be
    told from one. Elsewhere the kernel or the counters are read, and a missing
    line leaves the run unobserved instead.
    """
    platform = sys.platform if platform is None else platform
    if not platform.startswith("linux") or hardware_adapter(adapters) is not None:
        return None
    if software_adapter(adapters) is not None:
        return None  # `software_adapter_refusal` says it, by name
    unparsed = [describe_adapter(a) for a in _adapters(adapters)]
    named = (
        f"named its adapter in a line litetune cannot read ({'; '.join(unparsed)})"
        if unparsed
        else "named no adapter on stderr"
    )
    return (
        f"the GPU backend was asked for and the runtime {named}, so the GPU it ran on cannot be "
        "told from a software rasteriser on the CPU. " + linux_adapter_advice(environ, nvidia)
    )


def adapter_refusal(adapters: Any, finished: bool, platform: str | None = None) -> str | None:
    """Why a GPU run's adapter makes it not a GPU run, or None.

    A software adapter whatever else happened; on Linux, no parseable hardware
    adapter once the run `finished` (one that failed earlier says why itself).
    """
    software = software_adapter(adapters)
    if software is not None:
        return software_adapter_refusal(software, platform)
    return unnamed_adapter_refusal(adapters, platform) if finished else None


def with_adapters(report: Any, stderr: str | bytes | None) -> Any:
    """`report` with the adapters `stderr` names under "adapters", when it is a dict.

    The driver script cannot read its own process's stderr, which is where the
    runtime writes; the parent captures it, so the parent adds it here, to the
    report every reading of GPU work goes through. No key when the runtime
    named none -- a CPU run, or a GPU run whose line was not found.
    """
    found = adapters_of(stderr)
    if isinstance(report, dict) and found:
        report["adapters"] = found
    return report


def gpu_read_here(platform: str | None = None) -> bool:
    """Whether a GPU run's work is read on this platform: macOS, Windows or Linux.

    Each in its own way (`device_report`, `_gpu_work`); the paths that refuse a
    GPU run they cannot read refuse it everywhere else.
    """
    platform = sys.platform if platform is None else platform
    return platform in ("darwin", "win32") or platform.startswith("linux")


# What established a GPU run on macOS, said as `verify` has said it since the
# kernel was first read there.
DARWIN_EVIDENCE = (
    "the kernel showed the candidate's process doing work on this host's GPU while it generated"
)


def _platform_of(report: Any) -> str:
    end = report.get("after_generation") if isinstance(report, dict) else None
    return str(end.get("platform") or "") if isinstance(end, dict) else ""


def _luid_of(key: str) -> str | None:
    """`0x00000000_0x0000A62B` from `luid_0x00000000_0x0000A62B_phys_0_eng_0_engtype_3D`."""
    found = re.match(r"luid_(0x[0-9a-fA-F]+_0x[0-9a-fA-F]+)_", key)
    return found.group(1).lower() if found else None


def windows_selected_luids(report: Any) -> list[str]:
    """The LUID of the DXGI adapter whose description is the selected adapter's name.

    The driver script lists DXGI's adapters (`dxgi_adapters`); the runtime names
    its adapter on stderr. Empty when either is missing, the name matches none,
    the matching adapter is DXGI's software one, or more than one hardware
    adapter carries the name -- two identical cards, which a name cannot tell
    apart (`gpu_unbound` says so) -- and then nothing is observed.
    """
    matches = _dxgi_matches(report)
    return matches if len(matches) == 1 else []


def _dxgi_matches(report: Any) -> list[str]:
    """Every hardware DXGI adapter's LUID whose description is the selected adapter's name."""
    if not isinstance(report, dict):
        return []
    adapter = hardware_adapter(report.get("adapters"))
    end = report.get("after_generation")
    listed = end.get("dxgi_adapters") if isinstance(end, dict) else None
    if adapter is None or not isinstance(listed, list):
        return []
    name = str(adapter.get("name") or "").strip()
    return [
        str(d["luid"]).lower()
        for d in listed
        if isinstance(d, dict)
        and str(d.get("description") or "").strip() == name
        and isinstance(d.get("luid"), str)
        and d.get("software") is not True
    ]


def windows_luid_times(report: Any) -> dict[str, dict[str, int | None]]:
    """Per LUID, the process's summed engine time at the engine and after the work.

    Only counters present in both readings are summed on both sides, so an
    instance that appeared in between adds nothing; None where a time was not
    read.
    """
    if not isinstance(report, dict):
        return {}
    start = (report.get("at_engine") or {}).get("gpu_clients")
    end = (report.get("after_generation") or {}).get("gpu_clients")
    if not isinstance(start, dict) or not isinstance(end, dict):
        return {}
    out: dict[str, dict[str, int | None]] = {}
    for key in sorted(set(start) & set(end)):
        luid = _luid_of(key)
        if luid is None:
            continue
        sums = out.setdefault(luid, {"start": 0, "end": 0})
        for side, values in (("start", start), ("end", end)):
            value, total = values[key], sums[side]
            sums[side] = value + total if _is_count(value) and total is not None else None
    return out


def _windows_work(report: dict) -> tuple[bool | None, str | None]:
    """Whether the selected adapter's counters grew, and the instance that grew most.

    Counted only on the LUID DXGI gives the adapter the runtime named, and only
    on counters present in both readings: on the Panther Lake machine the
    process held counters on two adapters, and an instance that appears between
    the readings has no baseline. True on growth there; False when that LUID's
    counters, all read at both readings and all still there, did not grow;
    None when the adapter was not mapped, had no counter, or a reading is
    incomplete.
    """
    luids = windows_selected_luids(report)
    start = (report.get("at_engine") or {}).get("gpu_clients")
    end = (report.get("after_generation") or {}).get("gpu_clients")
    if not luids or not isinstance(start, dict) or not isinstance(end, dict):
        return None, None
    if (report.get("at_engine") or {}).get("looked") is not True:
        return None, None
    before = {k: v for k, v in start.items() if _luid_of(k) in luids}
    after = {k: v for k, v in end.items() if _luid_of(k) in luids}
    if not before and not after:
        return None, None
    grew = {
        k: after[k] - before[k]
        for k in set(before) & set(after)
        if _is_count(before[k]) and _is_count(after[k]) and after[k] > before[k]
    }
    if grew:
        return True, max(grew, key=lambda k: grew[k])
    unread = any(
        not _is_count(before[k]) or not _is_count(after[k]) for k in set(before) & set(after)
    )
    appeared = any(not _is_count(after[k]) or after[k] > 0 for k in set(after) - set(before))
    if unread or appeared or not set(before) <= set(after):
        return None, None
    return False, None


def _is_nvidia(adapter: Mapping[str, Any] | None) -> bool:
    return adapter is not None and str(adapter.get("vendor") or "").strip().lower() == "nvidia"


def _nvidia_listed(end: Any, adapter: Mapping[str, Any] | None) -> bool:
    """nvidia-smi listed this process, the selected adapter is NVIDIA's, and it lists one GPU.

    The adapter the runtime selected is named by Vulkan, and nvidia-smi's rows
    carry no Vulkan identity, so a listing ties the process to that adapter only
    when the adapter is an NVIDIA one -- nvidia-smi sees no other vendor's -- and
    there is one NVIDIA GPU it could be on (`gpu_unbound` otherwise).
    """
    smi = end.get("nvidia_smi") if isinstance(end, dict) else None
    return (
        _is_nvidia(adapter)
        and isinstance(smi, dict)
        and smi.get("listed") is True
        and smi.get("gpus") == 1
    )


def gpu_unbound(backend: str, report: Any) -> str | None:
    """Why the GPU reading cannot be tied to the adapter the runtime selected, or None."""
    if backend != "gpu" or not isinstance(report, dict):
        return None
    adapter = hardware_adapter(report.get("adapters"))
    if adapter is None:
        return None
    platform = _platform_of(report)
    if platform == "win32":
        matches = _dxgi_matches(report)
        if len(matches) > 1:
            return (
                f"DXGI lists {len(matches)} hardware adapters named {adapter.get('name')} "
                f"(LUIDs {', '.join(matches)}), so the GPU engine counters cannot be tied to the "
                "one the runtime selected"
            )
    if platform.startswith("linux"):
        smi = (report.get("after_generation") or {}).get("nvidia_smi")
        gpus = smi.get("gpus") if isinstance(smi, dict) else None
        if not _is_nvidia(adapter):
            return (
                f"the runtime selected an adapter of vendor {adapter.get('vendor') or '?'}, and "
                "on Linux litetune reads a process on the GPU only through nvidia-smi, which "
                "sees NVIDIA's GPUs alone"
            )
        if isinstance(smi, dict) and smi.get("listed") is True and gpus is None:
            return (
                "nvidia-smi listed this process, but the reading did not record how many GPUs "
                "the host has or which one it was on, so the listing cannot be tied to the "
                "adapter the runtime selected"
            )
        if isinstance(gpus, int) and gpus > 1:
            return (
                f"nvidia-smi lists {gpus} GPUs and identifies them by nothing the runtime prints, "
                "so its listing of the process cannot be tied to the adapter the runtime selected"
            )
    return None


def gpu_evidence(backend: str, report: Any) -> str | None:
    """What established a GPU run's work, said for a manifest, or None when nothing did."""
    if not gpu_observed(backend, report):
        return None
    platform = _platform_of(report)
    if platform == "darwin":
        return DARWIN_EVIDENCE
    adapter = hardware_adapter(report.get("adapters"))
    if adapter is None:
        return None
    if platform == "win32":
        _, most = _windows_work(report)
        times = windows_luid_times(report)
        luid = _luid_of(most or "") or ""
        spent = times.get(luid, {})
        return (
            f"Windows' GPU engine counters for the process on the adapter the runtime selected, "
            f"{describe_adapter(adapter)} (LUID {luid}), grew from {spent.get('start')} to "
            f"{spent.get('end')} (100 ns units) while it ran, most on {most}"
        )
    smi = report["after_generation"].get("nvidia_smi") or {}
    return (
        f"the runtime selected a hardware adapter, {describe_adapter(adapter)}, and nvidia-smi "
        f"listed the process holding {smi.get('used_memory_mib')} MiB on the host's only NVIDIA "
        "GPU after the work: the process held a context there, which places the run on that GPU "
        "and is not a reading of each operation"
    )


def adapter_selected(backend: str, report: Any) -> bool:
    """A GPU run on Linux whose runtime selected a hardware adapter that nothing showed working.

    Said as "selected", never as "measured on": an adapter chosen is not work
    done there.
    """
    return (
        backend == "gpu"
        and _platform_of(report).startswith("linux")
        and hardware_adapter(report.get("adapters") if isinstance(report, dict) else None)
        is not None
        and not gpu_observed(backend, report)
    )


def adapter_selected_note(backend: str, report: Any) -> str | None:
    """The limitation of an `adapter_selected` run: which adapter, and why it is not "measured"."""
    if not adapter_selected(backend, report):
        return None
    adapter = hardware_adapter(report.get("adapters"))
    assert adapter is not None  # `adapter_selected` holds it
    smi = (report.get("after_generation") or {}).get("nvidia_smi")
    unbound = gpu_unbound(backend, report)
    if unbound is not None:
        why = unbound
    elif smi is None:
        why = "no nvidia-smi was there to list the process"
    elif not isinstance(smi, dict) or "error" in smi:
        error = smi.get("error") if isinstance(smi, dict) else smi
        why = f"nvidia-smi could not be read ({error})"
    elif smi.get("pids_hidden"):
        why = "nvidia-smi listed processes without pids this process could match"
    else:
        why = "nvidia-smi did not list this process after the work"
    return (
        f"the runtime selected {describe_adapter(adapter)} for the GPU backend, but {why}: the "
        "work is not shown on that adapter, so the numbers are said as selected there, not as "
        "measured on it"
    )


GPU_IDLE_READING = (
    "the kernel on macOS and the GPU engine counters on Windows; Linux has no such reading"
)


def _gpu_work(report: Any) -> tuple[bool | None, Any]:
    """What a run report says about GPU work: (did it happen, the reading).

    True when the kernel was asked after generating and one of the process's
    GPU clients showed more GPU time than it had once the engine was built --
    the runtime opened the GPU *and* worked there. False when the kernel was
    asked at both readings and showed no client for this pid either time, or
    the same clients with time that did not grow: measured on the host where
    this was built, a GPU engine always owns one from construction and its
    time grows while it decodes, so those readings say the GPU was not used.
    None when nothing was established either way -- the kernel was not asked,
    the run died before the second reading, a client seen at the engine was
    gone by the end, or the report is missing.

    On Windows the same two readings of the GPU engine counters, counted on
    the adapter the runtime named only (`_windows_work`); without a hardware
    adapter line nothing is observed there. On Linux nothing is read off the
    kernel: True when the runtime named a hardware adapter and nvidia-smi
    listed the process at the second reading; with the adapter alone the run
    is `adapter_selected`, not observed. On every platform a software adapter
    makes it False -- the GPU that was asked for was not used, whatever else
    the reading says.
    """
    if not isinstance(report, dict):
        return None, None
    end = report.get("after_generation")
    start = report.get("at_engine")
    if software_adapter(report.get("adapters")) is not None:
        return False, end
    if not isinstance(end, dict):
        return None, None
    platform = str(end.get("platform") or "")
    if platform.startswith("linux"):
        observed = _nvidia_listed(end, hardware_adapter(report.get("adapters")))
        return (True if observed else None), end
    if end.get("looked") is not True:
        return None, None
    if platform == "win32":
        return _windows_work(report)[0], end
    if isinstance(end.get("gpu_client"), str):
        return _clients_worked(start, end), end
    if (
        isinstance(start, dict)
        and start.get("looked") is True
        and not isinstance(start.get("gpu_client"), str)
    ):
        return False, end
    return None, end


def _is_count(value: Any) -> bool:
    """An integer GPU time; a bool is an int to `isinstance` and is not one."""
    return type(value) is int


def _clients_worked(start: Any, end: dict) -> bool | None:
    """Whether GPU time grew, compared client by client across the readings.

    A client's total is compared only with that same client's: one that did
    work and closed would otherwise leave a sum that did not grow, and a
    replacement would stand in for it. The key is the registry id `ioreg`
    prints (`IORegistryEntryGetRegistryEntryID`, IOKitTools ioreg.c), which
    xnu hands out from a counter it only increments (IORegistryEntry.cpp), so
    an id is not reused before a reboot. A client absent from the engine
    reading was opened after it, so all its time came later and counts from
    zero. Without a successful engine reading, or with a client whose time
    was not read there, growth is not established. No growth is a "no" only
    when every client seen at the engine is still there and every time on
    both sides was read; otherwise it is None.
    """
    after = end.get("gpu_clients")
    if not isinstance(start, dict) or start.get("looked") is not True:
        return None
    before = start.get("gpu_clients")
    if not isinstance(after, dict) or not isinstance(before, dict):
        return None
    unread = False
    for key, time in after.items():
        base = before.get(key, 0)
        if not _is_count(base):
            unread = True
            continue
        if _is_count(time) and time > base:
            return True
    if unread or not set(before) <= set(after):
        return None
    if all(_is_count(t) for t in after.values()):
        return False
    return None


def gpu_observed(backend: str, report: Any) -> bool:
    """Whether a run asked for the GPU and the kernel shows it worked there.

    The only way a litert-lm backend here comes to say it observed its device.
    A CPU run is never "observed" this way -- no GPU work does not prove the
    CPU served the run -- and `backend_established` does not need it to be: a
    CPU request is stated on its own.
    """
    return backend == "gpu" and _gpu_work(report)[0] is True


def gpu_unused(backend: str, report: Any) -> bool:
    """Whether a run asked for the GPU and the kernel shows it was not used."""
    return backend == "gpu" and _gpu_work(report)[0] is False


def cpu_of(report: Any) -> dict[str, Any] | None:
    """The CPU the driver script reported computing on, or None."""
    if isinstance(report, dict) and isinstance(report.get("cpu"), dict):
        return report["cpu"]
    return None


def engine_init_of(report: Any) -> dict[str, Any] | None:
    """How long each Engine took to build, when the driver script built one per
    prompt: count, median, max and total seconds; None otherwise."""
    if not isinstance(report, dict):
        return None
    times = report.get("engine_init_seconds")
    if not isinstance(times, list) or not times:
        return None
    if not all(isinstance(t, int | float) and not isinstance(t, bool) for t in times):
        return None
    return {
        "n": len(times),
        "median": statistics.median(times),
        "max": max(times),
        "total": sum(times),
    }


def runtime_version_of(report: Any) -> str | None:
    """The litert-lm version the driver script ran under, as it read it, or None."""
    if isinstance(report, dict) and isinstance(report.get("runtime_version"), str):
        return report["runtime_version"]
    return None


def bundle_activation_of(report: Any) -> str | None:
    """The bundle's own activation key as the driver script read it, or None."""
    if isinstance(report, dict) and isinstance(report.get("bundle_activation"), str):
        return report["bundle_activation"]
    return None


def bundle_activation_error_of(report: Any) -> str | None:
    """Why the bundle's key was not read, or None when it was.

    Kept apart from `bundle_activation_of`, whose None means both "the bundle
    declares none" and "nobody could tell": the first is a finding about the
    bundle, the second is not. So None here only for a report that carries a
    reading -- a run that wrote no report, or an unreadable one, read nothing
    about the bundle, and saying it declares none would be a claim about it.
    """
    if not isinstance(report, dict):
        return "the run wrote no device report"
    if isinstance(report.get("unreadable"), str):
        return f"the run's device report is unreadable ({report['unreadable']})"
    if isinstance(report.get("bundle_activation_error"), str):
        return report["bundle_activation_error"]
    if "bundle_activation" not in report:
        return "the run's device report carries no reading of the bundle"
    return None


# Pasted into each driver script that constructs a litert-lm engine -- the
# text path's below and the tool path's in `toolpath.py` -- so the two cannot
# disagree about how a backend is built or whether the activation type is
# passed. Scripts are written to a file and run in `envs.RUNTIME`; they cannot
# import from this package, so the one source is text.
RUNTIME_ENGINE_SOURCE = r'''

def backend_for(name, thread_count=None):
    """The engine's backend, from the same word the CLI's --backend takes.

    litert-lm is imported inside the functions that need it rather than at the
    top, so the parent can exec a script and test what it composes without
    the runtime installed. A thread count is passed to the CPU backend only
    when one is given (`evaluate.runtime_engine_spec`); without one it is
    `CPU()`, the runtime's default count.
    """
    from litert_lm.interfaces import CPU, GPU

    if name == "gpu":
        return GPU()
    if name == "cpu":
        return CPU() if thread_count is None else CPU(thread_count=int(thread_count))
    raise SystemExit("unsupported backend %r: this script knows cpu and gpu" % (name,))


def engine_kwargs(spec):
    """Everything passed to `litert_lm.Engine` beside the model and cache.

    `ActivationDataType.from_str("fp32")` is `FLOAT32`, whose value is 0, so
    nothing here may test the converted value for truth. `from_str` returns
    None for a name it does not know, and an engine given None builds as if
    nothing were asked -- which on a GPU is the F16 default this key exists to
    prevent -- so an unknown name ends the run instead.
    """
    kwargs = {"backend": backend_for(spec.get("backend", "cpu"), spec.get("thread_count"))}
    if spec.get("vision_backend"):
        # Rows with a picture: without a vision backend the engine refuses one.
        kwargs["vision_backend"] = backend_for(spec["vision_backend"])
    if spec.get("audio_backend"):
        # Rows with an audio clip: without an audio backend the engine refuses
        # one. It gets the text backend's thread count, as the audio spike's
        # driver gave both; `Engine` passes a CPU audio backend's count on as
        # its own setting (`engine.py:203-212` at litert-lm 0.21.0).
        kwargs["audio_backend"] = backend_for(spec["audio_backend"], spec.get("thread_count"))
    if spec.get("lora_file"):
        # A LoRA file (`verify --lora-file`): the rank on the Engine, the file on
        # every session and conversation (`lora_kwargs`). LiteRT-LM binds zeros to
        # a slotted base's LoRA inputs when a session names no file, which answers
        # as the base does -- so a session that missed the file would not fail, it
        # would measure the wrong model.
        from litert_lm import LoraRankConfig

        kwargs["lora_rank_config"] = LoraRankConfig(lora_rank=int(spec["lora_rank"]))
    requested = spec.get("activation_data_type")
    if requested is not None:
        from litert_lm import ActivationDataType

        kind = ActivationDataType.from_str(requested)
        if kind is None:
            raise SystemExit("unknown activation data type %r" % (requested,))
        kwargs["activation_data_type"] = kind
    return kwargs


def lora_kwargs(spec):
    """What every session and conversation is opened with for the spec's LoRA file, if any."""
    if not spec.get("lora_file"):
        return {}
    from litert_lm import LoraConfig

    return {"lora_config": LoraConfig(lora_path=spec["lora_file"])}


def thinking_kwargs(spec):
    """What every conversation is opened with for the spec's `enable_thinking`, if any.

    The binding hands it to the bundle's template as `enable_thinking`
    (`ThinkingConfig`, `Conversation` in LiteRT-LM v0.20.0), as an application
    asks for it; `None` asks for nothing and leaves the template's own default.
    """
    if spec.get("enable_thinking") is None:
        return {}
    from litert_lm import ThinkingConfig

    return {"thinking_config": ThinkingConfig(enable_thinking=bool(spec["enable_thinking"]))}


# The text the binding probe scores. Its first token is the session's prefill, and every
# token after it is scored one decode step at a time.
LORA_PROBE_TEXT = "The quick brown fox jumps over the lazy dog. The answer is"


def lora_probe_split(engine, text=LORA_PROBE_TEXT):
    """`text` as (one-token prefill, scored remainder) on `engine`'s tokenizer."""
    ids = list(engine.tokenize(text))
    first = engine.detokenize(ids[:1])
    if text.startswith(first) and list(engine.tokenize(first)) == ids[:1]:
        return first, text[len(first):]
    return first, engine.detokenize(ids[1:])


def nan_max(values):
    """The largest of `values`, NaN when any is NaN (`max` keeps whichever comes first)."""
    out = None
    for v in values:
        if v != v:
            return float("nan")
        out = v if out is None or v > out else out
    return out


def lora_probe(spec, engine_for):
    """That the spec's LoRA file is applied in the decode steps of the engine that generates.

    One token is prefilled -- on LiteRT-LM 0.18 and after it is held as pending, and
    every later token is computed by decode -- and the rest of `LORA_PROBE_TEXT` is
    scored in a session with the file, without it, and without it once more.
    Prefilling the whole prompt instead would carry the file's effect in its cache
    into every score, and a runtime that applied the file in prefill and dropped it
    in decode would pass (MEASUREMENTS.md, "Every task through a file": a base
    exported with LoRA inputs on its prefill signatures only moved such a probe by
    0.247 nats, and this one by 0.0). On a family whose session puts a start token
    first, that token is prefilled too. `engine_for()` gives the engine for each
    session as a context manager (the same one, or a new one where a family's
    sessions carry state, `engine_per_prompt`). Returns the `lora` record the parent
    reads (`lora_unbound`), or None without a file.
    """
    if not spec.get("lora_file"):
        return None
    lora = lora_kwargs(spec)
    scored = {}
    split = None
    for label, with_file in (("with", True), ("without", False), ("without_again", False)):
        with engine_for() as engine:
            prefix, target = split = split or lora_probe_split(engine)
            with engine.create_session(
                apply_prompt_template=False, **(lora if with_file else {})
            ) as session:
                session.run_prefill([prefix])
                result = session.run_text_scoring([target], store_token_lengths=True)
                scores = getattr(result, "token_scores", None)
                scored[label] = [float(v) for v in scores[0]] if scores else None

    def largest(a, b):
        if not scored[a] or not scored[b] or len(scored[a]) != len(scored[b]):
            return None
        return nan_max(abs(x - y) for x, y in zip(scored[a], scored[b]))

    return {
        "file": spec["lora_file"],
        "rank": int(spec["lora_rank"]),
        "prefill": split[0] if split else None,
        "probe": scored,
        "effect_nats": largest("with", "without"),
        "repeat_nats": largest("without", "without_again"),
    }


def device_report():
    """What the kernel says this process has done on the GPU, as of now.

    The engine cannot say where it ran: it echoes the backend it was given.
    The kernel can. A process that opens the GPU gets a user client in the
    IORegistry (`IOGPUDeviceUserClient` and its subclasses), which records
    the pid that created it and, under `AppUsage`, an `accumulatedGPUTime`
    for that client. Measured on an M4 Pro with litert-lm 0.16.1: a GPU
    engine owns such a client from the moment it is built and its GPU time
    grew from 6.5-6.9 million to 174-181 million across one generated
    reply, in each of three runs on 2026-09-25; a CPU
    engine owned none. The pid is the evidence, not a name -- every other
    process's clients are in the same listing and are ignored.

    Taken twice by each driver script -- once the engine exists, and again
    after generating -- because a client proves the runtime opened the GPU,
    and only the growth proves work was done there.

    On Windows the same two readings come from its GPU engine counters
    (`windows_gpu_report`). On Linux the kernel is not asked: what marks a
    GPU there is the adapter the runtime names on stderr, which the parent
    reads (`evaluate.with_adapters`); `nvidia-smi`'s listing of this pid is
    recorded beside it where the tool is installed, and nothing is decided on
    it. Other platforms are not looked at.

    A diagnostic, so it must never end a run: any failure is recorded in
    `error` and the report says it did not look.
    """
    import os
    import sys

    report = {
        "platform": sys.platform,
        "looked": False,
        "gpu_client": None,
        "gpu_time": None,
        "gpu_clients": None,
    }
    if sys.platform == "win32":
        return windows_gpu_report(report)
    if sys.platform.startswith("linux"):
        report["nvidia_smi"] = nvidia_smi_report()
        return report
    if sys.platform != "darwin":
        return report
    try:
        import subprocess

        done = subprocess.run(
            ["/usr/sbin/ioreg", "-r", "-c", "IOGPUDeviceUserClient", "-l"],
            capture_output=True,
            timeout=30,
        )
        if done.returncode != 0:
            report["error"] = "ioreg exited %d: %s" % (
                done.returncode,
                done.stderr.decode("utf-8", "replace").strip()[-200:],
            )
            return report
        listing = done.stdout.decode("utf-8", "replace")
        if '"IOUserClientCreator"' not in listing:
            # Not "no client of ours": no GPU client of anyone's -- ioreg lists
            # them under the driver's subclass, AGXDeviceUserClient on an M4
            # Pro -- so there was nothing to find this process among.
            report["error"] = "ioreg listed no GPU client of any process"
            return report
    except Exception as exc:  # noqa: BLE001 -- a diagnostic must not end a run
        report["error"] = "%s: %s" % (type(exc).__name__, exc)
        return report
    report["looked"] = True
    client, clients = gpu_client_of(listing, os.getpid())
    times = [t for t in clients.values() if t is not None]
    report["gpu_client"] = client
    report["gpu_time"] = sum(times) if times else None
    report["gpu_clients"] = clients
    return report


# Every GPU engine counter instance Windows keeps, with its running time:
# instances are named pid_<pid>_luid_<adapter>_phys_<n>_eng_<n>_engtype_<kind>,
# and RunningTime is in 100 ns units. Passed through a string so the 64-bit
# count is not rounded on its way through JSON; `@()` so one instance is still a
# list.
WINDOWS_GPU_QUERY = (
    "$r = @(Get-CimInstance -ClassName Win32_PerfRawData_GPUPerformanceCounters_GPUEngine | "
    "ForEach-Object { @{n = $_.Name; t = [string]$_.RunningTime} }); "
    "ConvertTo-Json -InputObject $r -Compress"
)


def windows_gpu_report(report):
    """`device_report` on Windows: this pid's GPU engine counters and DXGI's adapters, now.

    Measured on Windows 11 on an Intel Arc B390 with litert-lm 0.18.0: the
    process had no instance before its engine, a GPU engine's process had
    them from construction, and their summed running time grew from 60,343 to
    30,493,406 over 40 embeddings; a CPU engine's process had none at either
    reading. Each instance is one engine of one adapter, named with that
    adapter's LUID; DXGI's adapter list gives each LUID its description, which
    is the name the runtime prints for the adapter it selected, so the parent
    counts only that adapter's engines (`evaluate._windows_work`). No instance
    is singled out here: `gpu_client` stays None.
    """
    import json
    import os
    import subprocess

    try:
        report["dxgi_adapters"] = dxgi_adapters()
    except Exception as exc:  # noqa: BLE001 -- a diagnostic must not end a run
        report["dxgi_adapters"] = None
        report["dxgi_error"] = "%s: %s" % (type(exc).__name__, exc)
    try:
        shell = os.path.join(
            os.environ.get("SystemRoot") or "C:/Windows",
            "System32", "WindowsPowerShell", "v1.0", "powershell.exe",
        )
        done = subprocess.run(
            [shell, "-NoProfile", "-NonInteractive", "-Command", WINDOWS_GPU_QUERY],
            capture_output=True,
            timeout=60,
        )
        if done.returncode != 0:
            report["error"] = "powershell exited %d: %s" % (
                done.returncode,
                done.stderr.decode("utf-8", "replace").strip()[-200:],
            )
            return report
        rows = json.loads(done.stdout.decode("utf-8", "replace").strip() or "[]")
        if isinstance(rows, dict):
            rows = [rows]
        if not isinstance(rows, list) or not rows:
            # Not "no instance of ours": no instance of anyone's, so there was
            # nothing to find this process among.
            report["error"] = "Windows listed no GPU engine counter of any process"
            return report
    except Exception as exc:  # noqa: BLE001 -- a diagnostic must not end a run
        report["error"] = "%s: %s" % (type(exc).__name__, exc)
        return report
    report["looked"] = True
    clients = gpu_engines_of(rows, os.getpid())
    times = [t for t in clients.values() if t is not None]
    report["gpu_time"] = sum(times) if times else None
    report["gpu_clients"] = clients
    return report


def dxgi_adapters():
    """Each DXGI adapter's description and LUID, as the GPU engine counters spell the LUID.

    CreateDXGIFactory1, then IDXGIFactory1::EnumAdapters1 (vtable slot 12) and
    IDXGIAdapter1::GetDesc1 (slot 10) until DXGI_ERROR_NOT_FOUND, through
    ctypes. `software` is DXGI_ADAPTER_FLAG_SOFTWARE. Raises on any other
    failure; the caller records it.
    """
    import ctypes
    from ctypes import wintypes

    class GUID(ctypes.Structure):
        _fields_ = [("Data1", wintypes.DWORD), ("Data2", wintypes.WORD),
                    ("Data3", wintypes.WORD), ("Data4", ctypes.c_ubyte * 8)]

    class LUID(ctypes.Structure):
        _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]

    class DESC1(ctypes.Structure):
        _fields_ = [("Description", ctypes.c_wchar * 128), ("VendorId", ctypes.c_uint),
                    ("DeviceId", ctypes.c_uint), ("SubSysId", ctypes.c_uint),
                    ("Revision", ctypes.c_uint), ("DedicatedVideoMemory", ctypes.c_size_t),
                    ("DedicatedSystemMemory", ctypes.c_size_t),
                    ("SharedSystemMemory", ctypes.c_size_t), ("AdapterLuid", LUID),
                    ("Flags", ctypes.c_uint)]

    def method(obj, slot, *argtypes):
        table = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        return ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)(table[slot])

    iid = GUID(0x770AAE78, 0xF26F, 0x4DBA,
               (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87))
    factory = ctypes.c_void_p()
    hr = ctypes.WinDLL("dxgi").CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(factory))
    if hr != 0:
        raise OSError("CreateDXGIFactory1 returned 0x%08X" % (hr & 0xFFFFFFFF))
    out = []
    try:
        index = 0
        while True:
            adapter = ctypes.c_void_p()
            enum = method(factory, 12, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p))
            hr = enum(factory, index, ctypes.byref(adapter))
            if (hr & 0xFFFFFFFF) == 0x887A0002:  # DXGI_ERROR_NOT_FOUND: no more
                break
            if hr != 0:
                raise OSError("EnumAdapters1(%d) returned 0x%08X" % (index, hr & 0xFFFFFFFF))
            try:
                desc = DESC1()
                hr = method(adapter, 10, ctypes.POINTER(DESC1))(adapter, ctypes.byref(desc))
                if hr != 0:
                    raise OSError("GetDesc1 returned 0x%08X" % (hr & 0xFFFFFFFF))
                luid = desc.AdapterLuid
                out.append({
                    "description": desc.Description,
                    "luid": "0x%08X_0x%08X" % (luid.HighPart & 0xFFFFFFFF, luid.LowPart),
                    "software": bool(desc.Flags & 2),
                })
            finally:
                method(adapter, 2)(adapter)  # IUnknown::Release
            index += 1
    finally:
        method(factory, 2)(factory)
    return out


def gpu_engines_of(rows, pid):
    """The time of each GPU engine counter instance of `pid`, by its name without the pid.

    Only an instance named for this pid counts -- `pid_42_` is not a prefix of
    `pid_4242_`. A time that is not an integer is None, unread.
    """
    prefix = "pid_%d_" % pid
    clients = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = row.get("n")
        if not isinstance(name, str) or not name.startswith(prefix):
            continue
        raw = row.get("t")
        try:
            time = None if isinstance(raw, bool) else int(raw)
        except (TypeError, ValueError):
            time = None
        clients[name[len(prefix):]] = time
    return clients


def own_pids():
    """This process's pid in every pid namespace it is in, from /proc's NSpid, and getpid.

    nvidia-smi run inside a container may list the process under its pid in
    another namespace; NSpid holds all of them, outermost first.
    """
    import os

    pids = {str(os.getpid())}
    try:
        with open("/proc/self/status", encoding="utf-8") as status:
            for line in status:
                if line.startswith("NSpid:"):
                    pids.update(line.split()[1:])
    except OSError:
        pass
    return pids


def nvidia_smi_report():
    """Whether `nvidia-smi` lists this process among the GPU's compute processes, and on which.

    During a GPU generation on an NVIDIA L4 through Vulkan it listed the
    process with its memory. `gpus` is how many GPUs it lists on the host: the
    parent ties the listing to the adapter the runtime selected only when there
    is one. `pids_hidden` when it listed a process with no pid it shows (as in
    a container), which can be this one but is not read as it. None when there
    is no `nvidia-smi`; never raises.
    """
    import shutil
    import subprocess

    def ask(query):
        done = subprocess.run(
            [smi, query, "--format=csv,noheader,nounits"], capture_output=True, timeout=30
        )
        if done.returncode != 0:
            said = done.stderr.decode("utf-8", "replace").strip() or done.stdout.decode(
                "utf-8", "replace").strip()
            raise RuntimeError("nvidia-smi exited %d: %s" % (done.returncode, said[-200:]))
        lines = done.stdout.decode("utf-8", "replace").splitlines()
        return [[p.strip() for p in line.split(",")] for line in lines if line.strip()]

    try:
        smi = shutil.which("nvidia-smi")
        if smi is None:
            return None
        gpus = ask("--query-gpu=uuid")
        rows = ask("--query-compute-apps=pid,used_memory,gpu_uuid")
        mine, hidden = own_pids(), False
        for parts in rows:
            if not parts[0].isdigit():
                hidden = True
                continue
            if parts[0] in mine:
                memory = parts[1] if len(parts) > 1 else ""
                return {
                    "listed": True,
                    "used_memory_mib": int(memory) if memory.isdigit() else None,
                    "gpu_uuid": parts[2] if len(parts) > 2 else None,
                    "gpus": len(gpus),
                    "pids_hidden": hidden,
                }
        return {"listed": False, "used_memory_mib": None, "gpu_uuid": None,
                "gpus": len(gpus), "pids_hidden": hidden}
    except RuntimeError as exc:
        return {"error": str(exc)}
    except Exception as exc:  # noqa: BLE001 -- a diagnostic must not end a run
        return {"error": "%s: %s" % (type(exc).__name__, exc)}


def gpu_client_of(listing, pid):
    """The GPU clients `pid` created: the first one's name, and each one's time.

    Separate from `device_report` so the rule can be tested without a GPU:
    only a client whose creator is this pid counts. Each is keyed by its
    registry id, with the sum of `accumulatedGPUTime` across its `AppUsage`
    entries -- 0 for an empty `AppUsage = ()`, None when there is no
    `AppUsage` to read -- per client, because a process may
    hold more than one and the two readings are compared client by client.
    `ioreg -l` writes one object per `+-o` line, with its properties below
    it until the next one.
    """
    import re

    marker = '"IOUserClientCreator" = "pid %d,' % pid
    client, clients = None, {}
    for n, block in enumerate(listing.split("+-o ")):
        if marker not in block:
            continue
        if client is None:
            line = next(l for l in block.splitlines() if marker in l)
            client = line.split('" = ', 1)[1].strip().strip('"')
        found = re.search(r"\bid (0x[0-9a-fA-F]+)", block.splitlines()[0])
        times = [int(t) for t in re.findall(r'"accumulatedGPUTime"=(\d+)', block)]
        if not found:
            time = None  # no id to match across readings: not comparable
        elif times:
            time = sum(times)
        elif '"AppUsage" = ()' in block:
            time = 0  # read, and empty: no GPU time yet -- most idle clients look so
        else:
            time = None
        clients[found.group(1) if found else "#%d" % n] = time
    return client, clients


def bundle_activation(path):
    """The bundle's own `prefer_activation_type`, read from its header, or None.

    What an application gets on the GPU when it loads this bundle without an
    override. `verify` always passes fp32 itself, so its GPU number describes
    the bundle *plus* that override; this is what lets the manifest say so
    when the bundle alone would not get it. Read through
    `litert_lm_builder`, which `litert-lm` depends on, from the header only --
    no section is unpacked. None when the key is absent. Raises -- recorded
    by the caller as unreadable -- when the builder cannot be imported, the
    header cannot be read, a value is not a string, or the values disagree --
    across prefill-decode sections or within one: no single entry is the
    bundle's answer then.
    """
    import io

    from litert_lm_builder import litertlm_header_schema_py_generated as schema
    from litert_lm_builder import litertlm_peek as peek

    metadata = peek.read_litertlm_header(str(path), io.StringIO())
    sections = metadata.SectionMetadata()
    declared = []
    for i in range(sections.ObjectsLength() if sections else 0):
        section = sections.Objects(i)
        if peek.get_model_type(section) != "tf_lite_prefill_decode":
            continue
        found = []
        for j in range(section.ItemsLength()):
            item = section.Items(j)
            key = item.Key().decode("utf-8") if item is not None and item.Key() else None
            if key != "prefer_activation_type":
                continue
            if item.ValueType() != schema.VData.StringValue:
                raise ValueError("prefer_activation_type is not a string")
            value = schema.StringValue()
            value.Init(item.Value().Bytes, item.Value().Pos)
            raw = value.Value()
            found.append(raw.decode("utf-8") if raw is not None else None)
        # The builder lets `additional_metadata` repeat the key in one section.
        declared.extend(found or [None])
    if len(set(declared)) > 1:
        raise ValueError("prefill-decode sections declare %s" % sorted(map(str, declared)))
    return declared[0] if declared else None


def runtime_version():
    """The litert-lm this script runs under, as installed, or None.

    Not the pin: a manifest says what produced its numbers, and runtimes do
    not reproduce one another's answers -- MEASUREMENTS.md, "Which runtime a
    number was taken on".
    """
    try:
        from importlib.metadata import version

        return version("litert-lm")
    except Exception:  # noqa: BLE001 -- a diagnostic must not end a run
        return None


# x86 instruction-set features of the kind kernel libraries such as XNNPACK
# dispatch on, as /proc/cpuinfo names them. Recorded, not interpreted, and not a
# claim to be XNNPACK's exact list: two CPUs with the same set can still give
# different arithmetic, which is why the model is recorded too.
CPU_FLAGS = ("avx", "avx2", "fma", "f16c", "gfni", "avx512f", "avx512dq",
             "avx512cd", "avx512bw", "avx512vl", "avx512vbmi", "avx512_vnni",
             "avx512_bf16", "avx512_fp16", "avx_vnni", "amx_tile", "amx_int8",
             "amx_bf16")


def cpu_report():
    """The CPU this script computes on: model, architecture, features, count.

    litert-lm's CPU arithmetic depends on the CPU model: the same runtime and
    bundle gave per-token scores identical to the bit on three machines with one
    Intel model and different on every prompt on an AMD one, while the thread
    count changed nothing (MEASUREMENTS.md, "Which runtime a number was taken
    on"). So a number names its CPU the way it names its runtime. Never raises;
    what could not be read is None.
    """
    import os
    import platform
    import subprocess
    import sys

    report = {"machine": None, "model": None, "flags": None, "count": None}
    try:
        report["machine"] = platform.machine() or None
        # The CPUs this process may use, not the host's: a container pinned to
        # two of sixty-four computes on two.
        try:
            report["count"] = len(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            report["count"] = os.cpu_count()
        if sys.platform.startswith("linux"):
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as info:
                text = info.read()
            # One block per logical CPU. The first one this process may run on,
            # not processor 0: a pinned container on a host with two core types
            # can be kept off processor 0.
            try:
                allowed = os.sched_getaffinity(0)
            except (AttributeError, OSError):
                allowed = None
            blocks = []
            for chunk in text.split("\n\n"):
                fields = {}
                for line in chunk.splitlines():
                    key, _, value = line.partition(":")
                    fields.setdefault(key.strip(), value.strip())
                if fields:
                    blocks.append(fields)
            usable = [
                b for b in blocks
                if "processor" in b and (
                    allowed is None or not b["processor"].isdigit()
                    or int(b["processor"]) in allowed
                )
            ] or blocks[:1]

            def model_of(block):
                named = block.get("model name") or block.get("Model") or block.get("Hardware")
                if named:
                    return named
                # arm64 Linux servers name no model; the core is its
                # implementer and part, e.g. 0x41/0xd0c for a Neoverse N1.
                if block.get("CPU implementer") and block.get("CPU part"):
                    return "implementer %s part %s variant %s revision %s" % (
                        block["CPU implementer"], block["CPU part"],
                        block.get("CPU variant", "?"), block.get("CPU revision", "?"),
                    )
                return None

            models = []
            for block in usable:
                name = model_of(block)
                if name and name not in models:
                    models.append(name)
            if len(models) > 1:
                # Cores of more than one kind, all open to this process: which
                # of them computed a number is not something it can name.
                report["models"] = models
            else:
                report["model"] = models[0] if models else next(
                    # ARM lists its model once, outside the per-CPU blocks.
                    (model_of(b) for b in blocks if model_of(b)), None
                )
                chosen = usable[0] if usable else {}
                if "flags" in chosen:
                    have = set(chosen["flags"].split())
                    report["flags"] = sorted(f for f in CPU_FLAGS if f in have)
                elif "Features" in chosen:
                    report["flags"] = sorted(set(chosen["Features"].split()))
        elif sys.platform == "darwin":
            done = subprocess.run(
                ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True, timeout=10,
            )
            if done.returncode == 0:
                report["model"] = done.stdout.decode("utf-8", "replace").strip() or None
            else:
                report["error"] = "sysctl exited %d" % done.returncode
        else:
            report["model"] = platform.processor() or None
    except Exception as exc:  # noqa: BLE001 -- a diagnostic must not end a run
        report["error"] = "%s: %s" % (type(exc).__name__, exc)
    return report


def run_report(spec, at_engine, after_generation=None):
    """The report a driver script writes about its run, beside its answers.

    `bundle_activation` is read here, in the script, because `litert_lm_builder`
    is installed where the script runs and not where litetune runs.
    """
    report = {
        "at_engine": at_engine,
        "after_generation": after_generation,
        "runtime_version": runtime_version(),
        "cpu": cpu_report(),
    }
    try:
        report["bundle_activation"] = bundle_activation(spec["model"])
    except Exception as exc:  # noqa: BLE001 -- a diagnostic must not end a run
        report["bundle_activation"] = None
        report["bundle_activation_error"] = "%s: %s" % (type(exc).__name__, exc)
    return report
'''

# Pasted after `RUNTIME_ENGINE_SOURCE`'s functions with the patterns above, so a
# script whose stderr goes to a file it is told of can stop once its engine
# exists rather than compute a whole split on the CPU through a software
# adapter (an image there took 11,443 ms against 585 ms on the CPU backend).
# The parent judges the same lines again afterwards (`software_adapter`).
RUNTIME_ENGINE_SOURCE += (
    f"\n\nADAPTER_LINE = {_ADAPTER_LINE.pattern!r}\n"
    f"SELECTED_LINE = {_SELECTED_LINE.pattern!r}\n"
    f"SOFTWARE_ADAPTER_TYPE = {SOFTWARE_ADAPTER_TYPE.pattern!r}\n"
    f"SOFTWARE_ADAPTER_NAME = {_SOFTWARE_ADAPTER_NAME.pattern!r}\n"
    + r"""

def software_adapter_text(text):
    '''The first adapter `text` names that is a software one, or None.

    `evaluate.adapters_of` and `evaluate._is_software`, which this script
    cannot import: a line that does not parse is judged by the names in it.
    '''
    import re

    for line in re.findall(SELECTED_LINE, text or ""):
        match = re.search(ADAPTER_LINE, line)
        if match is None:
            typed = re.search(r"adapterType=([^,\r\n]*)", line)
            if re.search(SOFTWARE_ADAPTER_NAME, line, re.IGNORECASE) or (
                typed and re.search(SOFTWARE_ADAPTER_TYPE, typed.group(1), re.IGNORECASE)
            ):
                return {"raw": line.strip()}
            continue
        adapter = {key: value.strip() for key, value in match.groupdict().items()}
        if (
            re.search(SOFTWARE_ADAPTER_TYPE, adapter["adapter_type"], re.IGNORECASE)
            or adapter["arch"].lower() == "software"
            or re.search(SOFTWARE_ADAPTER_NAME, adapter["name"], re.IGNORECASE)
        ):
            return adapter
    return None


def software_adapter_in(path):
    '''`software_adapter_text` of the file at `path`; None without such a file or a path.'''
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            return software_adapter_text(handle.read())
    except (OSError, TypeError, ValueError):
        return None


def build_watching_adapter(make):
    '''`make()`, and the software adapter the runtime named on fd 2 while it ran, or None.

    For a script whose stderr is a pipe it cannot read: fd 2 goes to a file
    while the engine is built, which is when the runtime names its adapter,
    and what was written there is written back to the real fd 2 afterwards, so
    the parent still reads it (`evaluate.adapters_of`). Not done on Windows,
    where whether the runtime's library writes through this process's fd 2 is
    not measured; there `make()` runs as is and the parent alone judges.
    '''
    import os
    import sys
    import tempfile

    if sys.platform == "win32":
        return make(), None
    sys.stderr.flush()
    saved = os.dup(2)
    capture = tempfile.TemporaryFile()
    os.dup2(capture.fileno(), 2)
    data = b""
    try:
        made = make()
    finally:
        sys.stderr.flush()
        os.dup2(saved, 2)
        os.close(saved)
        capture.seek(0)
        data = capture.read()
        capture.close()
        if data:
            os.write(2, data)
    return made, software_adapter_text(data.decode("utf-8", "replace"))
"""
)


_VISION_BACKEND_PROBE_SCRIPT = (
    r"""
import json
import sys
from pathlib import Path
"""
    + VISION_BACKEND_SOURCE
    + r"""

def main(spec_path):
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    constraints = bundle_vision_constraints(spec["model"])
    result = {"constraints": constraints}
    try:
        backend, reason = choose_vision_backend(spec.get("backend", "cpu"), constraints)
    except ValueError as exc:
        result["error"] = str(exc)
    else:
        result["vision_backend"] = backend
        result["reason"] = reason
    Path(spec["report"]).write_text(json.dumps(result), encoding="utf-8")

if __name__ == "__main__":
    main(sys.argv[1])
"""
)


# The driver's reading of a bundle's LlmMetadata `max_num_tokens`, kept apart so that `bundle`
# runs the same source on the file it bundles (`bundle.bundle_max_num_tokens`).
BUNDLE_MAX_NUM_TOKENS_SOURCE = r'''
def bundle_max_num_tokens(path):
    """The `max_num_tokens` a bundle's LlmMetadata declares, as `export` reads it back; None
    where the bundle has no LlmMetadata or declares none."""
    import io

    from litert_lm_builder import litertlm_peek
    from litert_lm_builder.runtime.proto import llm_metadata_pb2

    header = litertlm_peek.read_litertlm_header(path, io.StringIO())
    listed = header.SectionMetadata()
    for index in range(listed.ObjectsLength() if listed else 0):
        section = listed.Objects(index)
        if section.DataType() != litertlm_peek.schema.AnySectionDataType.LlmMetadataProto:
            continue
        with open(path, "rb") as handle:
            handle.seek(section.BeginOffset())
            data = handle.read(section.EndOffset() - section.BeginOffset())
        meta = llm_metadata_pb2.LlmMetadata()
        meta.ParseFromString(data)
        return int(meta.max_num_tokens) or None
    return None
'''


_LITERTLM_GENERATE_SCRIPT = (
    r'''
"""Generation for one split through litert-lm's Python API.

Writes JSONL, one line per prompt, flushed as it goes -- a run killed at
prompt 400 keeps the first 399. A line is either {"index": int, "text": str}
or, where the runtime refused that prompt, {"index": int, "error": str}: the
reader treats the second as a fault against that prompt rather than as a
missing row, so the split carries on and the refusal is not scored as an
answer.
"""
import json
import sys
from pathlib import Path
'''
    + RUNTIME_ENGINE_SOURCE
    + "\n"
    + VISION_BACKEND_SOURCE
    # `audio_message`, the turn a row with an audio clip is sent as.
    + llm_audio.AUDIO_MESSAGE_SOURCE
    # `video_message`, the turn a row with a video is sent as: its frames as pictures.
    + llm_video.VIDEO_ENTRY_SOURCE
    + r'''

def text_from_session(session, prompt):
    """The pre-rendered path, which `--no-template` selects in the CLI.

    `create_session(apply_prompt_template=False)` is what that flag chooses,
    and prefill-then-decode is what the CLI does with it
    (`litert_lm_cli/commands/run.py::_execute_raw_prompt`).
    """
    session.run_prefill([prompt])
    parts = []
    # `run_decode_stream`, the name from 0.21.0; `run_decode_async` warns there.
    for chunk in session.run_decode_stream():
        if chunk.texts:
            parts.append(chunk.texts[0])
    return "".join(parts)


def text_from_conversation(conversation, prompt, response_format=None):
    """The runtime-rendered path, composed exactly the way the CLI composes stdout.

    Channel content reaches the score. `litert-lm run` prints it between
    `[name] ` and ` [/name]` ahead of the answer, the old stdout scraper kept
    both markers, and `metrics.REASONING_BLOCKS` is a fixed two-entry tuple
    holding `[thought]`/`[/thought]` and `<think>`/`</think>` -- so a thought
    channel comes off before scoring and any other channel name does not.
    A composition that opens a channel and never closes it does not merely
    look different: `_split_reasoning` cuts at
    the *last closing* marker, so with none the reasoning stays in the answer,
    the row scores against thought-plus-answer, and nothing fails. Where it
    lands afterwards depends on the shape: `_split_reasoning` calls it
    `unclosed` only when the text *starts* with an opening marker, so a stream
    that emitted an answer before opening the channel is counted as carrying no
    reasoning at all.

    So this mirrors `litert_lm_cli/commands/run.py` as a state machine rather
    than approximating it, from v0.18.0 through v0.21.0, the version
    `envs.RUNTIME` pins. `run.py` is byte-identical in 0.19.1 and 0.20.0; 0.21.0's
    differs (the streaming calls' new names, engine options, an NPU choice), and its
    channel state machine is the same at the same lines:
    `close_channel` (run.py:54-57) writes `" [/name]"` and a newline, and
    run.py:112-127 calls it before a chunk whose text is not empty (`text =
    str(chunk)`, the chunk's text parts joined), on a switch between channels,
    and at the end of the stream. Up to v0.17.1 it was called before every text
    item, empty ones included, so an empty text item between two pieces of one
    channel closed and reopened it. A chunk is a `Message` from v0.18.0, a dict
    whose `content` may stay a plain string, and whose list may hold a bare
    string, which `Message` reads as a text part (`_messages.py`,
    `_parse_json_fields`); all three shapes are read here, and a `content` that is
    an object prints nothing, as it does there. The one branch not
    mirrored is the bare `click.echo()` the CLI emits instead when no channel
    was open at the end, which is a trailing newline the scorer strips.
    """
    parts = []
    active = [None]

    def close():
        if active[0] is not None:
            parts.append(" [/%s]\n" % active[0])
            active[0] = None

    # Only a structured-output row's constrained pass names a response format
    # (`constrained_conversation`); every other send is the call it always was.
    # A chunk is a `Message` the runtime buffered and transformed
    # (`runtime/conversation/internal_callback_util.cc` at v0.21.0), not a
    # decoder token, so nothing here counts them. An output-token cap is the
    # conversation's (`score_one`), set for the constrained pass alone.
    sent = {"response_format": response_format} if response_format is not None else {}
    # `send_message_stream`, the name from 0.21.0; `send_message_async` warns there.
    for chunk in conversation.send_message_stream(prompt, **sent):
        content = chunk.get("content", []) or []
        if isinstance(content, str):
            text = content
        elif isinstance(content, dict):
            # `Message` reads only a string or a list as content, so the CLI
            # prints nothing for an object; iterating it here would join its keys.
            text = ""
        else:
            text = "".join(
                item if isinstance(item, str) else item.get("text", "")
                for item in content
                if isinstance(item, str)
                or (isinstance(item, dict) and item.get("type") == "text")
            )
        if text:
            close()
            parts.append(text)
        for name, content in (chunk.get("channels", {}) or {}).items():
            if active[0] != name:
                close()
                parts.append("[%s] " % name)
                active[0] = name
            parts.append(content)
    close()
    return "".join(parts)


def picture_message(prompt, picture):
    """One user turn as flutter_edge_ai sends it to Gemma 4: the picture's bytes, then the text.

    The bytes are the file's, base64, checked against the digest the split's row
    names; a picture that changed since is refused for that row.
    """
    import base64
    import hashlib

    data = Path(picture["path"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != picture["sha256"]:
        raise ValueError(
            "the picture %s is not the one the split names (sha256 %s)"
            % (picture["path"], picture["sha256"])
        )
    return {
        "role": "user",
        "content": [
            {"type": "image", "blob": base64.b64encode(data).decode("ascii")},
            {"type": "text", "text": prompt},
        ],
    }


def bundle_sampler(path):
    """The sampler a bundle's LlmMetadata declares, as `export.vision_in` reads it; or None."""
    import io

    from litert_lm_builder import litertlm_peek
    from litert_lm_builder.runtime.proto import llm_metadata_pb2

    header = litertlm_peek.read_litertlm_header(path, io.StringIO())
    listed = header.SectionMetadata()
    for index in range(listed.ObjectsLength() if listed else 0):
        section = listed.Objects(index)
        if section.DataType() != litertlm_peek.schema.AnySectionDataType.LlmMetadataProto:
            continue
        with open(path, "rb") as handle:
            handle.seek(section.BeginOffset())
            data = handle.read(section.EndOffset() - section.BeginOffset())
        meta = llm_metadata_pb2.LlmMetadata()
        meta.ParseFromString(data)
        if not meta.HasField("sampler_params"):
            return None
        params = meta.sampler_params
        kind = params.type
        try:
            kind = params.DESCRIPTOR.fields_by_name["type"].enum_type.values_by_number[kind].name
        except (AttributeError, KeyError, TypeError):
            pass
        return {"type": kind, "k": int(params.k), "p": float(params.p),
                "temperature": float(params.temperature)}
    return None

'''
    + BUNDLE_MAX_NUM_TOKENS_SOURCE
    + r'''

def video_tokens(spec):
    """The spec with `max_num_tokens` set to the bundle's own where any row carries a video.

    The engine takes the bundle's `max_num_tokens` when the caller sets none, except on the GPU
    of a build outside Apple platforms when it is above 4096: there it uses
    `((prompt + 1023) / 4096 + 1) * 4096` (LiteRT-LM 0.21.0 `engine_settings.cc:477-495`). A
    video of the checkpoint's own recipe is longer than 4096 tokens (`llm_video.VideoSpec`), so
    for rows with a video the engine is given the bundle's value, on every backend, and a
    bundle that declares none is not run. Text and picture rows are given nothing, as always.
    """
    if not any(is_video(entry) for entry in spec.get("images") or []):
        return spec
    tokens = bundle_max_num_tokens(spec["model"])
    if not tokens:
        raise ValueError(
            "the bundle declares no max_num_tokens in its LlmMetadata, and its rows carry a "
            "video, which the engine is given the bundle's own cache length for"
        )
    return {**spec, "max_num_tokens": tokens}


def generation_engine_kwargs(spec):
    """`engine_kwargs`, and the `max_num_tokens` `video_tokens` set for rows with a video."""
    kwargs = engine_kwargs(spec)
    if spec.get("max_num_tokens"):
        kwargs["max_num_tokens"] = int(spec["max_num_tokens"])
    return kwargs


def sampler_replaced(sampler):
    """`llm_images.sampler_replaced`, which this script cannot import."""
    if sampler is None:
        return False
    return not (sampler.get("type") in ("TOP_P", "TOP_K") and sampler.get("k") == 1)


def sampler_for(settings):
    """The spec's sampler as the runtime takes one; `None`, the bundle's own, without one."""
    if not settings:
        return None
    import litert_lm

    return litert_lm.SamplerConfig(**settings)


def constrained_conversation(schema):
    """What a conversation constrained to `schema` is opened with, and the format it is sent with.

    LiteRT-LM applies a JSON Schema to a reply through its llguidance provider:
    the C++ `Conversation` uses the send's constraint whenever it has a
    constraint provider, which comes from
    `litert_lm_conversation_config_set_constraint_provider` alone
    (`runtime/conversation/conversation.cc:683-713`, `:732-738` at 20a7fbbf).
    `litert_lm_conversation_config_set_enable_constrained_decoding` is another
    thing: it builds the model's tool-call grammar
    (from 0.21.0 through LLGuidance, `gemma3_data_processor.cc:115-128`), and where
    that cannot be built the conversation is refused, "Failed to create the LLGuidance
    tool call constraint provider" (`llg_constraint_provider.cc:287`). Through 0.20.0
    it was the FST provider, and on a Gemma 3 270M q8 bundle with 0.20.0's macOS
    wheel opening a conversation with it failed, "Failed to create
    GemmaModelConstraintProvider" (measured 2026-12-09). The
    Python binding nevertheless refuses `response_format` unless the
    conversation's config says `enable=True` (`conversation.py:446-456` and
    `:536-546` at 0.21.0), a check on the Python object: `engine.py:487-501` reads
    the config only when the conversation is created. So the conversation is opened
    with the provider and the flag left at the C API's default, false
    (`c/conversation_internal.h:74`) -- as Kotlin's `enableResponseFormat` sets
    the provider alone (`kotlin/java/com/google/ai/edge/litertlm/jni/litertlm.cc:1824-1827`)
    -- and the Python object's config is then told the flag, to pass the
    binding's check.
    """
    import litert_lm

    provider = litert_lm.LiteRtLmConstraintProviderType.LL_GUIDANCE
    opened = litert_lm.ConstrainedDecodingConfig(enable=False, provider=provider)
    checked = litert_lm.ConstrainedDecodingConfig(enable=True, provider=provider)
    return opened, checked, litert_lm.ResponseFormat.json(schema)


def cache_filled(runner, index, cache):
    """Refuse a row's turn that ended with the conversation's cache full: `cache` is the
    `max_num_tokens` the engine was given (`video_tokens`), and LiteRT-LM 0.21.0 ends a decode
    there as it ends one at a stop token (`ShouldStop`, runtime/core/tasks.cc:155-157), and the
    Python binding ends the stream on the engine's "Max number of tokens reached" without raising
    it (python/litert_lm/conversation.py:646-653). Its answer was cut where the cache ran out,
    and the reference, which has no such cache, was not; scored, the cut would read as
    conversion cost. A
    conversation's `token_count` is the tokens in its KV cache, prefill and decode
    (python/litert_lm/interfaces.py:908-911)."""
    if not cache:
        return
    used = int(runner.token_count)
    if used >= int(cache):
        raise ValueError(
            "prompt %d with its video filled the bundle's cache: the conversation holds %d "
            "tokens of the max_num_tokens %d the engine was given, and LiteRT-LM's Python "
            "binding ends a turn there without raising "
            "(python/litert_lm/conversation.py:646-653), so its answer was cut and is not scored. "
            "Ask about a shorter clip, or verify with a smaller --max-tokens"
            % (index, used, int(cache))
        )


def score_one(
    engine, runtime_rendered, index, prompt, out, picture=None, sampler=None, clip=None, lora=None,
    schema=None, max_tokens=None, thinking=None, cache=None,
):
    """One prompt on `engine`, its row written and flushed; with its picture or audio clip, when
    it has one, with `lora` (`lora_kwargs`) on its conversation or session, `thinking`
    (`thinking_kwargs`) on its conversation, and constrained to `schema`
    (`constrained_conversation`) when one is given. A row with a video whose turn filled the
    engine's `cache` is that row's error (`cache_filled`)."""
    lora = lora or {}
    thinking = thinking or {}
    # A runner per prompt, not one per split. A conversation keeps
    # its history, so the second prompt would be answered with the
    # first still in context -- the CLI started a process per
    # prompt and could not get this wrong; this script can, and a
    # split scored with drifting context looks like nothing.
    if is_video(picture) and not runtime_rendered:
        # A session takes text alone: the frames would be dropped and the text scored as the
        # row. The parent never asks this (`verify._picture_inputs`).
        raise ValueError(
            "prompt %d carries a video, which reaches the model only through the template the "
            "runtime renders, and this run is not runtime-rendered" % index
        )
    if clip is not None and not runtime_rendered:
        # A session renders no template and takes text alone: the clip would
        # be dropped and the text scored as the row. The parent never asks
        # this (`LiteRtLmBackend.generate`); a run that did is stopped.
        raise ValueError(
            "prompt %d carries an audio clip, which reaches the model only through the "
            "template the runtime renders, and this run is not runtime-rendered" % index
        )
    try:
        if runtime_rendered:
            message = prompt
            if is_video(picture):
                # Each frame an image part with the manifest's text between them, never a
                # video part (`llm_video.VIDEO_ENTRY_SOURCE`).
                message = video_message(prompt, picture)
            elif picture is not None:
                message = picture_message(prompt, picture)
            elif clip is not None:
                message = audio_message(prompt, clip)
            if schema is not None:
                opened, checked, response_format = constrained_conversation(schema)
                # The constrained pass's cap, when the parent sent one (`max_output_tokens`):
                # a reply held to a schema can run on inside a value to the runtime's limit.
                capped = {"max_output_tokens": int(max_tokens)} if max_tokens else {}
                with engine.create_conversation(
                    sampler_config=sampler_for(sampler), constrained_decoding_config=opened,
                    **capped, **lora, **thinking
                ) as runner:
                    runner.constrained_decoding_config = checked
                    text = text_from_conversation(runner, message, response_format)
                    if is_video(picture):
                        cache_filled(runner, index, cache)
            else:
                with engine.create_conversation(
                    sampler_config=sampler_for(sampler), **lora, **thinking
                ) as runner:
                    text = text_from_conversation(runner, message)
                    if is_video(picture):
                        cache_filled(runner, index, cache)
        elif schema is not None:
            # The parent never asks this (`LiteRtLmBackend.generate`): a
            # session has no response format to constrain.
            raise ValueError(
                "prompt %d was asked to be constrained to a schema, which only a conversation "
                "takes, and this run is not runtime-rendered" % index
            )
        else:
            with engine.create_session(
                apply_prompt_template=False, sampler_config=sampler_for(sampler), **lora
            ) as runner:
                text = text_from_session(runner, prompt)
    except MemoryError:
        # Not one prompt's problem. The engine that could not
        # allocate for this prompt will not allocate for the next
        # one either, so containing it here turns one fatal
        # condition into `len(prompts)` attempts at it, each slower
        # than the last on a box that is already thrashing, under a
        # parent budget of `timeout_s * len(prompts)`. Let it end
        # the process: the rows already flushed are salvaged by the
        # non-zero-exit path, which is what that path is for.
        raise
    except Exception as exc:  # noqa: BLE001
        # One prompt, not the rest of the split. The runtime
        # raises `RuntimeError` when rendering, prefill or a decode call
        # fails (at 0.21.0, prefill raises at `session.py:95-98` and decode
        # calls `_ffi.create_checked` at `session.py:103-106`; 0.19.1 has the
        # same code at L96-100 and L105-109) and when a
        # streamed send fails (`conversation.py`), and
        # without this the first of those ends the process: every
        # later prompt comes back as "the script exited 1".
        #
        # What this does not buy is the measurement. Any generation
        # carrying a `harness_error` makes `liveness.exit_status_check`
        # return UNCHECKED, and `verify` turns that into
        # `failed_harness` -- so the run is still refused, exactly
        # as MEASUREMENTS.md records for the split that generated
        # 599 of 600. What it buys is that the manifest names the
        # prompt and the reason, and carries the 599 rows, instead
        # of saying the script exited 1 about all six hundred.
        #
        # The CLI contained it differently and worse -- it caught
        # everything at the top of the command, printed "An error
        # occurred" to stdout and exited 0, so the old transport
        # scored that sentence as the model's answer. A row that
        # says it failed is neither that nor a lost split.
        row = {"index": index, "error": "%s: %s" % (type(exc).__name__, exc)}
    else:
        row = {"index": index, "text": text}
    out.write(json.dumps(row) + "\n")
    out.flush()


def main(spec_path):
    import contextlib
    import time

    import litert_lm

    spec = video_tokens(json.loads(Path(spec_path).read_text(encoding="utf-8")))
    runtime_rendered = bool(spec["runtime_rendered"])
    constraints = bundle_vision_constraints(spec["model"]) if spec.get("images") else {}
    vision_reason = None
    if spec.get("images"):
        requested = spec.get("backend", "cpu")
        spec["vision_backend"], vision_reason = choose_vision_backend(requested, constraints)
    engine_args = generation_engine_kwargs(spec)
    lora = lora_kwargs(spec)
    thinking = thinking_kwargs(spec)
    prompts = spec["prompts"]
    pictures = spec.get("images") or [None] * len(prompts)
    clips = spec.get("audio") or [None] * len(prompts)
    # The bundle's own sampler, unless it would sample: then the greedy one the
    # parent sent, for every row, text, picture or audio clip.
    declared = bundle_sampler(spec["model"])
    sampler = spec.get("greedy_sampler") if sampler_replaced(declared) else None
    schema = spec.get("response_schema")

    probed = {}

    def write_report(at_engine, after=None, init=None):
        if spec.get("report"):
            report = run_report(spec, at_engine, after)
            report["engine_init_seconds"] = init
            report["bundle_sampler"] = declared
            report["sampler_sent"] = sampler
            if spec.get("images"):
                report["vision_backend"] = spec["vision_backend"]
                report["vision_backend_constraints"] = constraints
                if vision_reason is not None:
                    report["vision_backend_reason"] = vision_reason
            if spec.get("max_num_tokens"):
                report["max_num_tokens"] = spec["max_num_tokens"]
            if spec.get("audio"):
                report["audio_backend"] = spec["audio_backend"]
            if spec.get("lora_file"):
                # The probe's record once it ran (`lora_probe`); before, only
                # what was asked, which the parent refuses as unbound.
                report["lora"] = probed.get("lora") or {
                    "file": spec["lora_file"],
                    "rank": int(spec["lora_rank"]),
                }
            Path(spec["report"]).write_text(json.dumps(report), encoding="utf-8")

    # Before Engine construction: a runtime failure while opening the model
    # must not erase which vision or audio backend and bundle constraints were used.
    if spec.get("images") or spec.get("audio"):
        write_report(None)

    with Path(spec["out"]).open("w", encoding="utf-8") as out:
        # The parent sends the verify run's cache folder (or `:nocache`) for a CPU run and a
        # cache directory private to the run for a GPU one (`LiteRtLmBackend.generate`), never
        # the CLI's default
        # `cache_dir=""`, which on the CPU left an XNNPACK cache file beside the model.
        # A GPU cache is private for another reason:
        # MEASUREMENTS.md#a-gpu-cache-built-on-a-software-adapter records a default cache
        # written on llvmpipe being read on NVIDIA and changing the answer.
        if spec.get("engine_per_prompt"):
            # An Engine per prompt, each closed before the next opens: for a
            # model whose state a session on a shared Engine does not reset
            # (google-ai-edge/LiteRT-LM#3165), the second prompt would
            # otherwise be answered from the first one's state.
            at_engine, init = None, []
            # The binding probe on Engines of their own, one per session, as
            # every prompt here gets one.
            probed["lora"] = lora_probe(
                spec,
                lambda: litert_lm.Engine(spec["model"], cache_dir=spec["cache_dir"], **engine_args),
            )
            for index, prompt in enumerate(prompts):
                started = time.monotonic()
                with litert_lm.Engine(
                    spec["model"], cache_dir=spec["cache_dir"], **engine_args
                ) as engine:
                    init.append(time.monotonic() - started)
                    if at_engine is None and spec.get("report"):
                        at_engine = device_report()
                    # After every Engine, so a split that dies part-way still
                    # reports every load it paid for.
                    last = index == len(prompts) - 1
                    write_report(at_engine, None, init)
                    score_one(
                        engine, runtime_rendered, index, prompt, out, pictures[index], sampler,
                        clips[index], lora, schema, spec.get("max_output_tokens"),
                        thinking=thinking, cache=spec.get("max_num_tokens"),
                    )
                    if last and spec.get("report"):
                        write_report(at_engine, device_report(), init)
            return
        with litert_lm.Engine(
            spec["model"], cache_dir=spec["cache_dir"], **engine_args
        ) as engine:
            # Before the first prompt, so a run killed part-way still says
            # where it was running -- the same reason the transformers script
            # writes its report before generating.
            # Not for the one-prompt preflight, which writes no report: on Windows
            # a reading is a PowerShell query, inside that prompt's budget.
            at_engine = device_report() if spec.get("report") else None
            # On the Engine that generates, before the first prompt.
            probed["lora"] = lora_probe(spec, lambda: contextlib.nullcontext(engine))
            write_report(at_engine)
            for index, prompt in enumerate(prompts):
                score_one(
                    engine, runtime_rendered, index, prompt, out, pictures[index], sampler,
                    clips[index], lora, schema, spec.get("max_output_tokens"),
                    thinking=thinking, cache=spec.get("max_num_tokens"),
                )
            # Again after generating, with the engine still alive: a client
            # shows the runtime opened the GPU, and only its GPU time growing
            # across the split shows work was done there.
            if spec.get("report"):
                write_report(at_engine, device_report())

if __name__ == "__main__":
    main(sys.argv[1])
'''
)


@functools.cache
def _litertlm_script() -> dict[str, Any]:
    """The driver script's own definitions, so the parent can test them.

    Read from the one source rather than copied. The composition in
    `text_from_conversation` is the only part of that script not a direct call
    into litert-lm, so it is the only part that can be wrong on its own -- and
    a copy here would be a second thing to keep right. Same device as
    `toolpath._script`.
    """
    namespace: dict[str, Any] = {"__name__": "litetune_litertlm_script"}
    exec(compile(_LITERTLM_GENERATE_SCRIPT, "litetune litertlm script", "exec"), namespace)  # noqa: S102
    return namespace


# Runs inside envs.TRAIN, or for rows with a picture or an audio clip inside
# envs.TRAIN_VISION or envs.TRAIN_AUDIO (`verify.build_backends`): the
# environments with torch and transformers in them. Written to a temp file
# rather than passed with `-c` so that a traceback carries usable line numbers.
_HF_GENERATE_SCRIPT = (
    r'''
"""Greedy generation for one split. Writes JSONL: {"index": int, "text": str}."""
import json
import sys
from pathlib import Path

# Where generation reads torch's MPS counters on mps (`sample_mps_memory`).
MPS_SAMPLE_POINTS = ("after each generate call",)
'''
    + RENDERING_SOURCE
    + devices.MPS_SCRIPT_SOURCE
    # `upright`, which turns every picture by its EXIF Orientation as `tune` and LiteRT-LM do.
    + UPRIGHT_SOURCE
    # `check_audio_padding`, which a reference for rows with an audio clip
    # calls, and the clip reader `tune` trained with;
    # defined, and not called, for any other.
    + llm_audio.AUDIO_ATTENTION_SOURCE
    + llm_audio.AUDIO_CLIP_SOURCE
    # `video_entry_turn`, the turn a row with a video is rendered as: its frames as pictures.
    + llm_video.VIDEO_ENTRY_SOURCE
    + r'''


def generation_device(torch, given=None):
    """Where generation happens: what the parent already resolved, or CUDA-if-any.

    `given` is `envs.resolve_device`'s answer, asked once by `HuggingFaceBackend`
    before this script started and taken here rather than decided again, so
    the parent knows the device of the run it is about to start. `tune.py`'s
    training script carries the same two lines for the same reason; they are
    duplicated rather than shared because neither script may import litetune --
    each runs inside a stage environment that has only torch in it.

    The fallback is not dead code. It is what runs whenever the parent has no
    answer to give: a probe that could not run, and an environment that was
    never probed. Without it the float reference would sit on the CPU of a GPU
    box because a sub-second probe failed. It never chooses mps: the parent
    sets the MPS memory policy before starting a child that will use mps
    (`devices.prepare_mps`), and a child that chose mps itself would run
    without one.
    """
    if given is not None:
        return given
    return "cuda" if torch.cuda.is_available() else "cpu"


# What the reference takes from the checkpoint's generation config: the token ids
# that start, end and pad a generation, and what transformers 5.16.1 groups as
# "Parameters that control the cache" (generation/configuration_utils.py:405-409).
# Nothing else in that config reaches `generate`. transformers fills every field a
# call leaves unset from `model.generation_config` (`_prepare_generation_config`,
# generation/utils.py:1806-1808), and builds the repetition-penalty processor,
# among others, whether or not it samples (`_get_logits_processor`, :1144-1290,
# ahead of the sampling-only block at :1296) -- so a reference that asked for
# greedy decoding and nothing more still decoded with the `repetition_penalty:
# 1.1` in Qwen2.5-0.5B-Instruct's generation_config.json at 7ae55760.
#
# The cache settings apply as they did before: `_prepare_cache_for_generation`
# builds the cache they name (generation/utils.py:1929-2028), "quantized"
# quantizes its keys and values (:2001-2011), a static one lets the forward be
# compiled on CUDA (:2119-2138, :2861-2865), and "hybrid" is cleared after the
# merge (:1817-1818).
KEPT_GENERATION_SETTINGS = (
    "bos_token_id",
    "eos_token_id",
    "pad_token_id",
    "use_cache",
    "cache_implementation",
    "cache_config",
    "max_cache_len",
)

# Left out of the call like the rest, and not reported, because none of them can
# change what this call generates, when it stops, or what it returns.
NO_EFFECT_ON_THE_CALL = (
    # The call passes `do_sample`, `num_beams` and `max_new_tokens`, and
    # `max_new_tokens` replaces `max_length` (generation/utils.py:1726-1734); the
    # checkpoint's `max_length` is otherwise read only for warnings (:2462-2466,
    # :1669-1713).
    "do_sample",
    "num_beams",
    "max_new_tokens",
    "max_length",
    # Read only under `do_sample` (:1296-1343). `top_k` also selects contrastive
    # search, but only beside `penalty_alpha` (configuration_utils.py:553-556),
    # which is reported.
    "temperature",
    "top_k",
    "top_p",
    "min_p",
    "typical_p",
    "top_h",
    "epsilon_cutoff",
    "eta_cutoff",
    # Read only by beam search: `_beam_search` (:3208) reads the first two
    # (:3261-3262), `get_generation_mode` reads `num_beam_groups` only when
    # `num_beams` > 1 (configuration_utils.py:564), and nothing in
    # generation/utils.py reads `diversity_penalty`.
    "length_penalty",
    "early_stopping",
    "num_beam_groups",
    "diversity_penalty",
    # Read by `_sample` (generation/utils.py:2830) and `_assisted_decoding`
    # (:3650) only to fill the `logits` of the dict output
    # `return_dict_in_generate` asks for (:2837, :2903-2904, :3655, :3824-3825).
    # Stopping is handed the scores, not these (:2936, :3859). Beam search, the
    # third reader (:3258), needs `num_beams` > 1, which the call never passes.
    # `output_scores` is reported: its scores reach stopping, where
    # `is_assistant` adds a criterion that reads them (:1385-1392;
    # stopping_criteria.py:611).
    "output_logits",
)

# Values that build nothing, beside transformers' own defaults: a guidance scale
# of 1 adds no processor (generation/utils.py:1144), and only `True` appends the
# log-softmax `renormalize_logits` names (:1354-1355), which can move the pick
# when a logit is not finite.
NO_OP_VALUES = {"guidance_scale": 1, "renormalize_logits": False}


def greedy_generation_config(checkpoint):
    """The config the reference generates under, and the settings it left out.

    `checkpoint` is the model's own `generation_config`. The first value is a
    new config of the same class carrying only `KEPT_GENERATION_SETTINGS` from
    it, to stand in for it on the model: a config passed to `generate` instead
    would have its unset fields filled from the checkpoint's all the same. The
    second maps each other setting the checkpoint makes to its value, leaving
    out `NO_EFFECT_ON_THE_CALL`, `NO_OP_VALUES`, and any setting equal to what
    transformers uses for a field nobody set (`_get_default_generation_params`,
    which `_prepare_generation_config` applies at generation/utils.py:1808).

    The kept settings are named and everything else is left out, rather than
    the other way round, so a field this list has never heard of -- one a
    later transformers adds -- cannot reach the call. It is reported instead,
    as is any setting the source does not show to be without effect here.
    """
    settings = json.loads(checkpoint.to_json_string(use_diff=True, ignore_metadata=True))
    neutral = {**type(checkpoint)._get_default_generation_params(), **NO_OP_VALUES}
    kept = {key: value for key, value in settings.items() if key in KEPT_GENERATION_SETTINGS}
    left_out = {
        key: value
        for key, value in settings.items()
        if key not in KEPT_GENERATION_SETTINGS
        and key not in NO_EFFECT_ON_THE_CALL
        and value != neutral.get(key)
    }
    return type(checkpoint)(**kept), left_out


def picture_inputs(tok, processor, prompt, picture, template, size=None, script=None):
    """The processor's inputs for one user turn: the picture, then the text, in `template`.

    The same rendering `tune` trains rows with a picture on: the bundle's
    template, and the processor's expansion of its image placeholder. The
    picture is decoded from its file's bytes, checked against its digest, turned
    upright by its EXIF Orientation (`upright`), and resized straight to `size`
    (`[width, height]`), bilinear, where the spec
    names one, as `tune`'s `picture_image` does. Where `script` names the text the
    template writes for an image part (`template_image`), the processor is given the
    placeholder in its place, as `tune`'s `processor_text` gives it.
    """
    import hashlib
    import io

    from PIL import Image

    data = Path(picture["path"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != picture["sha256"]:
        raise ValueError(
            "the picture %s is not the one the split names (sha256 %s)"
            % (picture["path"], picture["sha256"])
        )
    image = Image.open(io.BytesIO(data))
    image.load()
    image = upright(image, data).convert("RGB")
    if size:
        image = image.resize((int(size[0]), int(size[1])), Image.BILINEAR)
    messages = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": prompt}]}]
    text = tok.apply_chat_template(
        messages, chat_template=template, tokenize=False, add_generation_prompt=True
    )
    written = (script or {}).get("template_image")
    if written:
        if text.count(written) != 1:
            raise ValueError(
                "the bundle template wrote an image part %d times as %r, where one picture was "
                "given" % (text.count(written), written)
            )
        text = text.replace(written, script["image_token"])
    return processor(text=text, images=[image], return_tensors="pt", add_special_tokens=False)


def video_inputs(
    tok, processor, prompt, video, template, size=None, script=None, vision_tokens=None
):
    """The processor's inputs for one user turn of a row's video, in `template`.

    The same rendering `tune` trains a row with a video on (`build_image_examples`): the turn
    `video_entry_turn` builds from the row's manifest, each frame an image part with the
    manifest's text between them and the question after; each frame decoded from its bytes,
    held to the manifest's digest, and resized as a picture is (`picture_inputs`); the
    template's image part given as the processor's placeholder once per frame; and every
    frame given to the processor for the one turn. Where `vision_tokens` is given, the frames
    must become exactly that many soft tokens each, as `tune` requires.
    """
    import io

    from PIL import Image

    content, frames = video_entry_turn(prompt, video)
    pictures = []
    for frame in frames:
        data = video_frame_bytes(frame)
        image = Image.open(io.BytesIO(data))
        image.load()
        image = upright(image, data).convert("RGB")
        if size:
            image = image.resize((int(size[0]), int(size[1])), Image.BILINEAR)
        pictures.append(image)
    text = tok.apply_chat_template(
        [{"role": "user", "content": content}], chat_template=template, tokenize=False,
        add_generation_prompt=True,
    )
    written = (script or {}).get("template_image")
    if written:
        if text.count(written) != len(frames):
            raise ValueError(
                "the bundle template wrote an image part %d times as %r, where %d frames were "
                "given" % (text.count(written), written, len(frames))
            )
        text = text.replace(written, script["image_token"])
    enc = processor(text=text, images=[pictures], return_tensors="pt", add_special_tokens=False)
    if vision_tokens and (script or {}).get("image_token"):
        image_id = tok.convert_tokens_to_ids(script["image_token"])
        count = sum(1 for token in enc["input_ids"][0].tolist() if token == image_id)
        if count != len(frames) * int(vision_tokens):
            raise ValueError(
                "the row's video became %d image tokens, where its %d frames are %d each, %d"
                % (count, len(frames), int(vision_tokens), len(frames) * int(vision_tokens))
            )
    return enc


def audio_inputs(tok, processor, prompt, clip, template):
    """The processor's inputs for one user turn: the text, then the clip, in `template`.

    The same rendering `tune` trains rows with an audio clip on: the bundle's
    template, the text before the audio part as flutter_edge_ai orders them for
    Gemma 4 (`audio_turn`), and the processor's expansion of its audio
    placeholder. The clip is read by `clip_samples` (`llm_audio.AUDIO_CLIP_SOURCE`),
    the reader `tune` trained with, which checks its digest and refuses what
    `prepare` would: the feature extractor takes samples and reads no sampling
    rate (`feature_extraction_gemma4.py:227-295` in transformers 5.16.1).
    """
    samples = clip_samples(clip["path"], clip["sha256"])
    text = tok.apply_chat_template(
        audio_turn(prompt), chat_template=template, tokenize=False, add_generation_prompt=True
    )
    return processor(text=text, audio=[samples], return_tensors="pt", add_special_tokens=False)


def audio_soft_tokens(enc, audio_id, most):
    """How many audio soft tokens the processor gave a clip, refused outside 1..`most`.

    `most` is what the bundle's audio encoder gives one window
    (`llm_audio.MAX_AUDIO_TOKENS`): a clip with none would reach the model as
    nothing, and one with more is longer than `prepare` accepts.
    """
    count = sum(1 for token in enc["input_ids"][0].tolist() if token == audio_id)
    if not 1 <= count <= most:
        raise ValueError(
            "the processor gave the clip %d audio soft tokens, where 1 to %d are expected"
            % (count, most)
        )
    return count


def main() -> int:
    spec = json.loads(Path(sys.argv[1]).read_text())

    import torch
    import transformers
    from transformers import AutoTokenizer

    pictures = spec.get("images")
    # What `tune` did for these pictures in place of Gemma 4 E2B's, where the spec
    # says (`llm_images.PictureSpec.script`).
    picture = spec.get("picture") or {}
    clips = spec.get("audio")
    processor = None
    if pictures:
        # The checkpoint's processor at the budget it trained at, and its tokenizer.
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(spec["model"])
        settings = picture.get("processor_settings") or {"max_soft_tokens": spec["vision_tokens"]}
        for name, value in settings.items():
            setattr(processor.image_processor, name, value)
            kept = getattr(processor.image_processor, name)
            if kept != value:
                raise ValueError("the processor kept %s %r where %r was set" % (name, kept, value))
        tok = processor.tokenizer
    elif clips:
        # The checkpoint's processor, whose feature extractor reads the clips,
        # and its tokenizer.
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(spec["model"])
        tok = processor.tokenizer
    else:
        tok = AutoTokenizer.from_pretrained(spec["model"])
    if spec.get("chat_template") is not None:
        # The template the bundle carries, where it is not the checkpoint's own.
        tok.chat_template = spec["chat_template"]
    # Named, not left to transformers' per-model default, so the float
    # reference is one stated computation. `HuggingFaceBackend` sends eager;
    # the training attention is not threaded here, and does not need to be:
    # it is not in the checkpoint, and the export builds LiteRT's own.
    # The class `tune` loaded the checkpoint with (`ModelRules.auto_model`).
    model_class = getattr(transformers, spec.get("auto_model") or "AutoModelForCausalLM")
    model = model_class.from_pretrained(
        spec["model"],
        torch_dtype=torch.float32,
        attn_implementation=spec["attn_implementation"],
    )
    model.eval()
    # The module the spec names the vision tower (`vision_module`), as `tune` reads it.
    tower = picture.get("vision_module", "vision_tower")
    if pictures and getattr(getattr(model, "model", None), tower, None) is None:
        raise ValueError(
            "%s loaded as %s, which has no vision tower: the rows' pictures would reach nothing"
            % (spec["model"], type(model).__name__)
        )
    model.generation_config, not_applied = greedy_generation_config(model.generation_config)
    # Where the family's bundle stops beside the checkpoint's own end of sequence
    # (`ModelRules.bundle_stop_tokens`): Qwen3.5-0.8B's ends at `<|endoftext|>` while its
    # template ends every turn at `<|im_end|>`, and a reference that ran past it wrote further
    # turns the runtime never does.
    stops = spec.get("stop_tokens") or []
    if stops:
        eos = model.generation_config.eos_token_id
        eos = [] if eos is None else [eos] if isinstance(eos, int) else list(eos)
        for text in stops:
            ids = tok.encode(text, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(
                    "the stop token %r is %d tokens in this tokenizer, not one" % (text, len(ids))
                )
            if ids[0] not in eos:
                eos.append(ids[0])
        model.generation_config.eos_token_id = eos
    device = generation_device(torch, spec.get("device"))
    model.to(device)
    # Structured, not only printed. The stderr line below is for a human
    # watching a run; `_assemble` discards stderr on a clean exit, so on the
    # path that matters it reaches nobody. This file is what the parent reads
    # back, and it is written before generation starts so that a run killed
    # part-way still says where it was running -- and which MPS variables it
    # read, for the parent to compare with what it sent, and which of the
    # checkpoint's generation settings it left out.
    report = {
        "device": device,
        "mps_environment": environment_seen(),
        "generation_settings_not_applied": not_applied,
    }
    audio_id = None
    if clips:
        # On the first clip, where the model now is: its features with masked
        # frames added after them must leave the tower's output where it was.
        audio_id = tok.convert_tokens_to_ids(spec["audio_token"])
        first = audio_inputs(
            tok, processor, spec["prompts"][0], clips[0], spec["template"]
        ).to(device)
        report["audio_attention"] = {
            "padding": check_audio_padding(
                model, first["input_features"], first["input_features_mask"], torch
            )
        }
        report["audio_soft_tokens"] = []
    Path(spec["run_report"]).write_text(json.dumps(report), encoding="utf-8")
    print(f"reference generation on {device}", file=sys.stderr, flush=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    # The largest of torch's two MPS counters, read once after each generate
    # call. `None` off mps and when nothing was generated.
    mps_samples = new_mps_samples(MPS_SAMPLE_POINTS) if device == "mps" else None

    with Path(spec["out"]).open("w", encoding="utf-8") as sink:
        for i, prompt in enumerate(spec["prompts"]):
            if pictures and is_video(pictures[i]):
                enc = video_inputs(
                    tok, processor, prompt, pictures[i], spec["template"],
                    picture.get("picture_size"), picture, spec.get("vision_tokens"),
                )
                enc = enc.to(device)
                enc["pixel_values"] = enc["pixel_values"].to(torch.float32)
            elif pictures:
                enc = picture_inputs(
                    tok, processor, prompt, pictures[i], spec["template"],
                    picture.get("picture_size"), picture,
                )
                enc = enc.to(device)
                enc["pixel_values"] = enc["pixel_values"].to(torch.float32)
            elif clips:
                enc = audio_inputs(tok, processor, prompt, clips[i], spec["template"])
                report["audio_soft_tokens"].append(
                    audio_soft_tokens(enc, audio_id, spec["max_audio_tokens"])
                )
                enc = enc.to(device)
                enc["input_features"] = enc["input_features"].to(torch.float32)
            else:
                text, add_special = render_prompt(
                    tok, prompt, spec["runtime_rendered"], spec.get("tools"),
                    spec.get("enable_thinking"),
                )
                enc = tok(text, return_tensors="pt", add_special_tokens=add_special).to(device)
            with torch.no_grad():
                ids = model.generate(
                    **enc,
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=spec["max_tokens"],
                    pad_token_id=pad_id,
                )
            if mps_samples is not None:
                sample_mps_memory(torch, mps_samples)
            # skip_special_tokens=False on purpose: the liveness tier checks for
            # padding-token leakage, and decoding it away would erase the
            # evidence it looks for.
            completion = tok.decode(ids[0][enc["input_ids"].shape[-1] :], skip_special_tokens=False)
            sink.write(json.dumps({"index": i, "text": completion}) + "\n")
            sink.flush()
    report["mps_memory_sampled_max"] = finished_mps_samples(mps_samples)
    Path(spec["run_report"]).write_text(json.dumps(report), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''
)


# Added to a reference's budget per prompt on every device, so it grows with the split: a
# choice. The fixed hour alone ended measured references unfinished -- tuned Gemma 4 E2B in
# float32 on a 64-vCPU x86 CPU, 368 of 640 tool-call prompts done in 3600 s (2026-12-14), and
# LFM2.5-2.6B on a Mac's GPU (mps), 114 of 1000 prompts in 3600 s (2026-12-27). A device that
# stalls is given up on that much later -- after 33600 s rather than 3600 s for 1000 prompts --
# and no check of the rows' progress ends it sooner; the rows it wrote are kept
# (`salvage_after_kill`), not cached, and the next run starts from the first prompt.
REFERENCE_PROMPT_TIMEOUT_S = 30


@dataclass
class HuggingFaceBackend:
    """Float reference generation through `transformers`, inside `envs.TRAIN` unless the caller
    gives another environment (`verify.build_backends`: `envs.TRAIN_VISION` for rows with a
    picture, `envs.TRAIN_AUDIO` for rows with an audio clip).

    The whole split runs in one process, so a checkpoint is loaded once rather
    than once per prompt. What that saves is not measured anywhere here, and
    the litert-lm backend no longer differs on it -- it stopped starting a
    process per prompt when the transport moved to the Python API.
    """

    model: str
    decode: DecodeConfig = GREEDY
    timeout_s: int = 3600
    env: envs.StageEnv = envs.TRAIN
    auto_provision: bool = True
    runtime_rendered: bool = False
    # The tool declarations the chat template renders into a developer turn, as
    # parsed JSON rather than a path: this backend's script runs in another
    # environment, which cannot read the caller's file. `None` renders the bare
    # user turn this rendered before declarations were an input.
    declarations: list | None = None
    # What the chat template is handed as `enable_thinking`, where the family's
    # rule sets one (`models.ModelRules.enable_thinking`); `None` hands nothing.
    enable_thinking: bool | None = None
    # Tokens the reference also stops at, beside the checkpoint's end of sequence: the ones
    # the family's bundle stops at (`models.ModelRules.bundle_stop_tokens`). Empty for every
    # family that sets none, whose spec and cache key stay what they were.
    stop_tokens: tuple[str, ...] = ()
    # The float reference's attention. `verify` leaves it at eager whatever
    # training used: the choice is not saved with the checkpoint, and the
    # model under test runs the attention the export built.
    attn_implementation: str = "eager"
    # Set by `verify` from the contract or from `resolve_prompt_mode`. It wins
    # over `runtime_rendered`, which is the low-level switch this backend has
    # always had; both are reported so a measurement never hides which one
    # decided it.
    declared_prompt_mode: PromptMode | None = None
    # Rows with a picture: each prompt's picture as `{"path", "sha256"}`, in
    # prompt order; the bundle template they are rendered with, which `tune`
    # trained them on; and the processor's soft-token budget. `None` for text.
    images: tuple[Mapping[str, str], ...] | None = None
    template: str | None = None
    vision_tokens: int | None = None
    # Rows with an audio clip: each prompt's clip as `{"path", "sha256"}`, in
    # prompt order, rendered with `template` as pictures are. `None` otherwise.
    audio: tuple[Mapping[str, str], ...] | None = None
    # Text rows: the chat template the tokenizer renders with in place of the
    # checkpoint's own, where the bundle carries another (`verify._bundle_chat_template`).
    # `None` keeps the checkpoint's own, and the spec and its cache key what they were.
    chat_template: str | None = None
    # From this call's run report, for rows with an audio clip: what
    # `check_audio_padding` returned (`llm_audio`), and the soft tokens the
    # processor gave each clip.
    audio_attention: dict[str, Any] | None = None
    audio_soft_tokens: list[int] | None = None
    # Where the reference actually generated. Set twice: to what
    # `envs.resolve_device` found, before the run, and then to what the script
    # itself reported after it -- see `generate()`. `None` until `generate()`
    # has run, and after one whose probe could not answer and whose script
    # wrote no report; never silently "cpu", the same rule
    # `tune.TrainingMetrics.device` applies on the training side. `describe()`
    # reports this rather than a hardcoded constant, because a laptop's
    # manifest and a GPU box's must not be able to read identically in the one
    # field that says which produced the numbers.
    device: str | None = None
    # What the probe predicted, kept beside what the run reported rather than
    # replaced by it. They disagree whenever the script took its own fallback,
    # and a disagreement is a fact about the measurement -- `tune` keeps both
    # for the same reason (`TuneResult.device` against `metrics.device`). A
    # logger warning does not travel with a manifest.
    probed_device: str | None = None
    # This call's own probe, in full, overwritten every time `_ensure_env`
    # runs -- unlike `device` and `probed_device` above, which a failed probe
    # deliberately leaves alone so a reused backend keeps reporting its last
    # known answer. That do-not-erase rule protects the *report*; it must not
    # also protect a directive handed to the *child* process, which is what
    # reading `self.device` for `spec["device"]` used to do: a stale "cuda"
    # from a previous call, forced onto a run whose own probe could not vouch
    # for it, made `model.to("cuda")` fail on a box where CUDA had since gone
    # away. `generate()` reads this, not `self.device`, when it builds the
    # spec. `None` before `_ensure_env` has run, and after a call in which
    # provisioning itself raised -- that path returns its own blocking reason
    # and never gets as far as a probe. Where the environment merely could not
    # answer, or where there was nothing to ask, a `DeviceProbe` is left
    # carrying which of the two it was -- see `verify.py`, which also reads
    # `detail` and `cuda_build_without_a_device` off it to record the same
    # limitation `tune.py` records for its own probe.
    last_probe: envs.DeviceProbe | None = None
    # Operating system, version, machine and chip, recorded beside the probe
    # by `_ensure_env` (`devices.host_record`). `None` until a probe ran.
    host: dict[str, Any] | None = None
    # The MPS memory policy this call's generation started under, or `None`
    # when it did not run on mps. Overwritten every call, like `last_probe`.
    mps_memory: devices.MpsMemory | None = None
    # Why this call's generation did not start on mps, when the memory policy
    # refused it. `verify` records it as a limitation; the generations carry
    # it as their harness error.
    mps_refusal: str | None = None
    # From this call's run report: the largest of torch's MPS counters, read
    # after each generate call on mps (`None` off mps, or with no report), and
    # the three MPS variables as the generation script read them.
    mps_memory_sampled_max: dict[str, Any] | None = None
    mps_environment_seen: dict[str, Any] | None = None
    # Set when what the script read differs from what the memory policy
    # records reaching it (`devices.environment_mismatch`); `verify` records it.
    mps_environment_mismatch: str | None = None
    # Set when this call's generation on mps ended in torch's MPS out-of-memory
    # error and was run again, whole, on the CPU: that attempt's ending, the
    # memory policy it ran under and what to do about it. `verify` records it.
    mps_out_of_memory: dict[str, Any] | None = None
    # From this call's run report: the checkpoint's generation settings the
    # script left out of `generate` (`GENERATION_SETTINGS_NOT_APPLIED`).
    generation_settings_not_applied: dict[str, Any] | None = None
    # Whether this call's generations were run or taken from the reference
    # cache (`llm_reference_cache`), its key and entry, and why a run was not
    # looked up or not stored. `None` until `generate()` has run.
    reference_cache: dict[str, Any] | None = None
    # On a reuse: the engine description the cached run recorded, which
    # `describe()` returns, and the limitations `verify` recorded from its MPS
    # memory policy. Cleared at the start of every `generate()`.
    cached_engine: dict[str, Any] | None = None
    cached_limitations: list[str] = field(default_factory=list)

    name = "transformers"
    # `generate()` receives max_new_tokens and the stop condition, so here the
    # declared configuration is the applied one.
    decode_enforced = True
    # Set only where the run report answers, and cleared wherever `device` is.
    # `device is not None` is the wrong question: the probe writes a prediction
    # into it before the run, and `_read_run_report` deliberately leaves that
    # prediction standing when no report arrives -- so a script that died at
    # `model.to(device)` would otherwise have its probe reported as a reading.
    device_observed: bool = False
    # Text, not structured calls; a call is whatever `parse_call` makes of it.
    scores_structurally = False

    @property
    def backend_observed(self) -> bool:
        return self.device_observed

    @property
    def model_ref(self) -> str:
        return self.model

    @property
    def prompt_mode(self) -> PromptMode:
        # A declared mode wins. Otherwise the `runtime_rendered` switch decides,
        # and `harness_mismatch` refuses any comparison across the two modes
        # rather than attributing the mode's effect to conversion.
        if self.declared_prompt_mode is not None:
            return self.declared_prompt_mode
        return PromptMode.RUNTIME_RENDERED if self.runtime_rendered else PromptMode.PRERENDERED

    @property
    def uses_template(self) -> bool:
        return self.prompt_mode is PromptMode.RUNTIME_RENDERED

    def describe(self) -> dict[str, Any]:
        described = self._describe_run()
        if self.cached_engine is not None:
            # A reused reference: what its run read back is the cached run's,
            # how this backend was configured is this one's.
            described.update({k: self.cached_engine.get(k) for k in RUN_OBSERVED if k in described})
        return {**described, REFERENCE_CACHE: self.reference_cache}

    def _describe_run(self) -> dict[str, Any]:
        return {
            "engine": "transformers",
            # Resolved by `generate()`, not hardcoded: this used to say "cpu"
            # unconditionally, which made a laptop's manifest and a GPU box's
            # byte-identical in the one field meant to distinguish them.
            # "unknown" before `generate()` has run, and after one whose device
            # was never established -- not "cpu", for the same reason
            # `TrainingMetrics.device` defaults to `None` rather than guessing.
            # "unknown" and not "unresolved": `verify.py` already prints
            # `unknown` into its limitation text for a missing or null value, so a
            # second word for the same state would have put two names for one
            # thing in one manifest.
            "backend": self.device if self.device is not None else UNKNOWN_BACKEND,
            BACKEND_OBSERVED: self.backend_observed,
            # What was predicted before the run, so a reader can see the two
            # disagree rather than only the winner. `None` when nothing was
            # asked; equal to `backend` on every run that used what it was
            # told, which is the ordinary case.
            "backend_probed": self.probed_device,
            # `backend` is a torch device here and a `litert-lm --backend` flag
            # on `LiteRtLmBackend`: two vocabularies under one key, overlapping
            # only at the string "cpu", which means "torch placed the model on
            # the CPU" on this side and "the runtime was asked for its CPU
            # backend" on the other. Named so a reader comparing a candidate's
            # `backend` with a reference's is not comparing two different
            # questions.
            "backend_vocabulary": "torch device",
            # Who chose the device -- the probe, or LITETUNE_DEVICE -- and the
            # probe's whole answer, including what torch said about MPS.
            "device_source": self.last_probe.source if self.last_probe is not None else None,
            "device_probe": self.last_probe.as_dict() if self.last_probe is not None else None,
            "host": self.host,
            # Budget, Metal's recommended working set, both watermark ratios
            # and who set them, the memory reading and swap use at the
            # start. `None` off mps.
            "mps_memory": self.mps_memory.as_dict() if self.mps_memory is not None else None,
            # Why this call did not start on mps, when the policy refused it.
            "mps_refusal": self.mps_refusal,
            "mps_memory_sampled_max": self.mps_memory_sampled_max,
            "mps_environment_seen": self.mps_environment_seen,
            # The attempt on mps that ran out of memory before this reference
            # was generated on the CPU; `None` when there was none.
            "mps_out_of_memory": self.mps_out_of_memory,
            "requirements": envs.shown_requirements(self.env.requirements),
            "decode_declared": self.decode.as_dict(),
            "decode_passed_to_runtime": self.decode_enforced,
            GENERATION_SETTINGS_NOT_APPLIED: self.generation_settings_not_applied,
            "prompt_mode": self.prompt_mode.value,
            "prompt_mode_declared": self.declared_prompt_mode is not None,
            "applies_chat_template": self.uses_template,
            # Rows with a picture: how many, the budget, and the template's
            # digest -- the bundle's, which the reference renders them with.
            "pictures": len(self.images) if self.images is not None else None,
            "vision_tokens": self.vision_tokens if self.images is not None else None,
            "template_sha256": (
                hashlib.sha256(self.template.encode("utf-8")).hexdigest()
                if (self.images is not None or self.audio is not None) and self.template is not None
                else None
            ),
            # Text rows rendered with the bundle's template in place of the checkpoint's
            # own: its digest. Absent where the checkpoint's own renders them.
            **(
                {"chat_template_sha256": hashlib.sha256(self.chat_template.encode()).hexdigest()}
                if self.chat_template
                else {}
            ),
            # Rows with an audio clip: how many, and what the script's attention
            # checks and processor said. Absent for text and pictures.
            **(
                {
                    "audio_clips": len(self.audio),
                    "audio_attention": self.audio_attention,
                    "audio_soft_tokens": self.audio_soft_tokens,
                }
                if self.audio is not None
                else {}
            ),
        }

    def generate(
        self, prompts: Sequence[str], events: EventStream | None = None
    ) -> list[Generation]:
        # A run reports what it read back, not what an earlier one did:
        # `device` survives a run that established nothing, by the do-not-erase
        # rule below, and that survival must not be reported as this run's
        # reading. First, before any return: a blocked environment clears
        # `device` in `_ensure_env`, and a `True` left from the previous run
        # would then sit beside `UNKNOWN_BACKEND` claiming it was read back.
        self.device_observed = False
        # Likewise what the script said about the audio tower: this run's, or none.
        self.audio_attention = None
        self.audio_soft_tokens = None
        self.reference_cache = None
        self.cached_engine = None
        self.cached_limitations = []
        if self.images is not None and (
            len(self.images) != len(prompts) or self.template is None or not self.vision_tokens
        ):
            unfit = (
                f"{len(self.images)} pictures, template "
                f"{'given' if self.template is not None else 'missing'} and budget "
                f"{self.vision_tokens!r} for {len(prompts)} prompts; each prompt of a split with "
                "pictures needs its own, the bundle template and the budget"
            )
            return [Generation(i, p, harness_error=unfit) for i, p in enumerate(prompts)]
        if self.audio is not None and (len(self.audio) != len(prompts) or self.template is None):
            unfit = (
                f"{len(self.audio)} audio clips and template "
                f"{'given' if self.template is not None else 'missing'} for {len(prompts)} "
                "prompts; each prompt of a split with audio needs its own clip and the bundle "
                "template"
            )
            return [Generation(i, p, harness_error=unfit) for i, p in enumerate(prompts)]
        blocked = self._ensure_env(events)
        if blocked is not None:
            return [Generation(i, p, harness_error=blocked) for i, p in enumerate(prompts)]

        # This call's own probe only, not `self.device`: the do-not-erase rule
        # in `_ensure_env` deliberately lets `self.device` keep a stale answer
        # across calls for *reporting*, and that answer must not also become a
        # directive forced onto this child's device placement -- a probe that
        # could not vouch for it this run has no business deciding it. `None`
        # is exactly what `generation_device`'s own fallback inside the script
        # is for.
        device_for_run = self.last_probe.device if self.last_probe is not None else None

        # The reference cache: a complete earlier run with the same key is
        # taken instead of starting the script (`llm_reference_cache`).
        # What the script is given beside the checkpoint, its device and its
        # output paths: computed once, for the key and for every spec written.
        inputs = self._spec_inputs(prompts)
        cache_fields = self._cache_fields(inputs, device_for_run)
        if cache_fields is not None and device_for_run is not None:
            try:
                reused = self._reuse(cache_fields, prompts, device_for_run, events)
            except Exception as exc:  # noqa: BLE001 -- a cache must not end a run
                logger.exception("could not look up the reference cache")
                self._cache_failed("a cached entry was not used", exc)
                self.cached_engine = None
                self.cached_limitations = []
                reused = None
            if reused is not None:
                return reused

        # The MPS memory policy, in the parent, before the child exists: the
        # watermarks reach torch's allocator through the child's environment
        # (`devices`, "The MPS memory policy"). A reference that cannot be
        # given a budget is not started on mps with the allocator's defaults
        # instead.
        child_env: dict[str, str] | None = None
        if device_for_run == "mps" and self.last_probe is not None:
            try:
                self.mps_memory = devices.prepare_mps(self.last_probe, os.environ)
            except devices.MpsMemoryRefused as exc:
                logger.error("the reference was not started on mps: %s", exc)
                self.device = None
                self.mps_refusal = f"the reference generation was not started on mps: {exc}"
                return [
                    Generation(i, p, harness_error=self.mps_refusal) for i, p in enumerate(prompts)
                ]
            child_env = self.mps_memory.child_env

        generations, proc = self._generate_on(prompts, inputs, device_for_run, child_env, events)
        if (
            proc is not None
            and device_for_run == "mps"
            and proc.returncode != 0
            and read_returncode(proc.returncode).conclusive
            and devices.MPS_OOM_RE.search(proc.stderr or "")
        ):
            # A Mac short of memory for this model still gets a reference, on
            # the CPU. Only out of memory: the decision reference
            # (`decision_verify`) also retries on an MPS device fact, this
            # path does not. All of it, from the first prompt: rows generated
            # on mps before the error are not mixed into a CPU run's. Rows
            # with a picture are retried the same way.
            logger.warning("the reference ran out of memory on mps; generating it on the CPU")
            self.mps_out_of_memory = {
                "returncode": proc.returncode,
                "stderr_tail": (proc.stderr or "")[-2000:],
                "advice": devices.mps_oom_advice(self.mps_memory, retried_on_cpu=True),
                "mps_memory": self.mps_memory.as_dict() if self.mps_memory is not None else None,
                "mps_limitations": (
                    list(self.mps_memory.limitations) if self.mps_memory is not None else []
                ),
                # What the attempt's own run report said, before the CPU run's
                # replaces it below.
                "mps_memory_sampled_max": self.mps_memory_sampled_max,
                "mps_environment_seen": self.mps_environment_seen,
                "mps_environment_mismatch": self.mps_environment_mismatch,
                "rows_generated_on_mps": sum(1 for g in generations if g.ran),
                "retried_on": "cpu",
            }
            if events:
                events.note(
                    "the float reference ran out of memory on MPS; starting it again on the "
                    "CPU from the first prompt",
                    backend=self.name,
                )
            # What follows describes the CPU run; the attempt on mps is in
            # `mps_out_of_memory`, its memory policy with it.
            self.mps_memory = None
            self.mps_memory_sampled_max = None
            self.mps_environment_seen = None
            self.mps_environment_mismatch = None
            self.device = "cpu"
            self.device_observed = False
            generations, _ = self._generate_on(prompts, inputs, "cpu", None, events)
        if cache_fields is not None:
            try:
                self._store(cache_fields, generations, device_for_run, events)
            except Exception as exc:  # noqa: BLE001 -- a cache must not end a run
                logger.exception("could not write the reference cache")
                self._cache_failed("not cached", exc)
        return generations

    def _picture_script(self) -> Mapping[str, Any]:
        """The checkpoint's picture spec's `script` settings (`llm_images.PictureSpec`)."""
        return checkpoint_spec(self.model).script

    def _auto_model(self) -> str | None:
        """The auto class the family's checkpoint loads with (`ModelRules.auto_model`)."""
        rules = models.identify(self.model)
        return rules.auto_model if rules is not None else None

    def _cache_failed(self, what: str, exc: Exception) -> None:
        if self.reference_cache is None:
            self.reference_cache = {"source": "run"}
        self.reference_cache["note"] = f"{what}: {type(exc).__name__}: {exc}"

    def _spec_inputs(self, prompts: Sequence[str]) -> dict[str, Any]:
        """What the generation script is given beside the checkpoint, the
        device and its two output paths."""
        return {
            "prompts": list(prompts),
            "max_tokens": self.decode.max_tokens,
            "runtime_rendered": self.uses_template,
            "tools": self.declarations,
            # Only where a rule sets it: every other run's spec, and its cache key,
            # stays what it was.
            **(
                {"enable_thinking": self.enable_thinking}
                if self.enable_thinking is not None
                else {}
            ),
            **({"stop_tokens": list(self.stop_tokens)} if self.stop_tokens else {}),
            **({"chat_template": self.chat_template} if self.chat_template else {}),
            "attn_implementation": self.attn_implementation,
            **(
                {
                    "images": [llm_video.script_entry(i) for i in self.images],
                    "template": self.template,
                    "vision_tokens": self.vision_tokens,
                    # Only where the spec has any, so a Gemma 4 E2B spec is what it was.
                    **({"picture": dict(script)} if (script := self._picture_script()) else {}),
                }
                if self.images is not None
                else {}
            ),
            **({"auto_model": auto} if (auto := self._auto_model()) else {}),
            **(
                {
                    "audio": [
                        {"path": str(c["path"]), "sha256": str(c["sha256"])} for c in self.audio
                    ],
                    "template": self.template,
                    "audio_token": llm_audio.AUDIO_TOKEN,
                    "max_audio_tokens": llm_audio.MAX_AUDIO_TOKENS,
                }
                if self.audio is not None
                else {}
            ),
        }

    def _cache_fields(
        self, spec_inputs: Mapping[str, Any], device_for_run: str | None
    ) -> dict[str, Any] | None:
        """This run's reference cache key fields, or None with the reason in
        `reference_cache` when it cannot be keyed."""
        self.reference_cache = {"source": "run"}
        try:
            self.reference_cache["cache_dir"] = str(llm_reference_cache.reference_cache_dir())
            if device_for_run is None:
                raise llm_reference_cache.NotCacheable(
                    "no device was established before the run, so the run cannot be keyed"
                )
            inputs = json.loads(json.dumps(spec_inputs))
            # A picture or a clip is read by its path and checked against its
            # digest in the script, so the digest is what decides the input.
            for kind in ("images", "audio"):
                if kind in inputs:
                    inputs[kind] = [item["sha256"] for item in inputs[kind]]
            cpu = llm_reference_cache.cpu_identity()
            gpus = llm_reference_cache.gpu_names() if device_for_run == "cuda" else None
            llm_reference_cache.require_host_facts(device_for_run, self.host, cpu, gpus)
            return llm_reference_cache.reference_key_fields(
                script=_HF_GENERATE_SCRIPT,
                model_files=llm_reference_cache.checkpoint_digests(self.model),
                inputs=inputs,
                env_name=self.env.name,
                env_identity=self.env.identity,
                distributions=llm_reference_cache.installed_distributions(self.env.path),
                device=device_for_run,
                host=self.host,
                cpu=cpu,
                gpus=gpus,
                hostname=llm_reference_cache.this_hostname(),
                variables=llm_reference_cache.keyed_variables(),
            )
        except llm_reference_cache.NotCacheable as exc:
            self.reference_cache["note"] = f"not cached: {exc}"
        except Exception as exc:  # noqa: BLE001 -- a cache must not end a run
            logger.exception("could not compute the reference's cache key")
            self.reference_cache["note"] = f"not cached: no key: {type(exc).__name__}: {exc}"
        return None

    def _reuse(
        self,
        fields: dict[str, Any],
        prompts: Sequence[str],
        device_for_run: str,
        events: EventStream | None,
    ) -> list[Generation] | None:
        """The cached run's generations for these key fields, or None to run."""
        assert self.reference_cache is not None
        key = llm_reference_cache.reference_key(fields)
        self.reference_cache["key"] = key
        # Not hashed again before returning, unlike a run (`_store`): a hit
        # starts nothing that reads the folder, so these generations belong to
        # the files as they were hashed moments ago. A folder that changes after
        # that is the same as one that changes after a run has finished.
        record, unusable = llm_reference_cache.load_reference(fields, len(prompts))
        if record is None:
            if unusable is not None:
                logger.warning("a cached reference was not used: %s", unusable)
                self.reference_cache["note"] = f"a cached entry was not used: {unusable}"
            return None
        engine = record["engine"]
        self.cached_engine = dict(engine)
        self.cached_limitations = list(record["limitations"])
        self.device = device_for_run
        self.device_observed = True
        left_out = engine.get(GENERATION_SETTINGS_NOT_APPLIED)
        self.generation_settings_not_applied = left_out if isinstance(left_out, dict) else None
        attention = engine.get("audio_attention")
        self.audio_attention = attention if isinstance(attention, dict) else None
        counts = engine.get("audio_soft_tokens")
        self.audio_soft_tokens = list(counts) if isinstance(counts, list) else None
        path = llm_reference_cache.reference_cache_path(key)
        self.reference_cache = {
            "source": "cache",
            "cache_dir": self.reference_cache["cache_dir"],
            "key": key,
            "path": str(path),
            "produced": record["produced"],
            # The device probe of the run that made the entry; this
            # invocation's own is in the description beside this.
            "producing_probe": {k: engine.get(k) for k in PROBE_FIELDS},
        }
        logger.info("reference reused from %s", path)
        if events:
            events.note(
                f"{self.name}: {len(prompts)} completions reused from the reference cache "
                f"({path}, made {record['produced'].get('at')})",
                backend=self.name,
                total=len(prompts),
            )
        return [
            Generation(i, prompt, text=text, returncode=0)
            for i, (prompt, text) in enumerate(zip(prompts, record["texts"], strict=True))
        ]

    def _store(
        self,
        fields: dict[str, Any],
        generations: Sequence[Generation],
        device_for_run: str | None,
        events: EventStream | None,
    ) -> None:
        """Write this run to the reference cache when it is complete: every
        prompt answered by a script that exited cleanly, on the device it was
        keyed for, with no retry on another device."""
        assert self.reference_cache is not None
        problem = None
        if not all(g.ok and g.batch_returncode is None for g in generations):
            problem = "not every prompt was answered by a run that ended cleanly"
        elif not self.device_observed or self.device != device_for_run:
            problem = (
                f"the run reported device {self.device!r}, not the {device_for_run!r} it was "
                "keyed for"
            )
        elif self.mps_out_of_memory is not None:
            problem = "the run was retried on another device"
        elif llm_reference_cache.checkpoint_digests(self.model) != fields["checkpoint"]:
            # The script read the folder by its path while it ran: generations
            # from files other than the ones keyed must not be stored under them.
            problem = "the reference folder's files changed while the reference ran"
        if problem is not None:
            self.reference_cache["note"] = f"not cached: {problem}"
            return
        limitations = list(self.mps_memory.limitations) if self.mps_memory is not None else []
        if self.mps_environment_mismatch is not None:
            limitations.append(self.mps_environment_mismatch)
        path, why = llm_reference_cache.store_reference(
            fields, [g.text for g in generations], self._describe_run(), limitations
        )
        if path is None:
            self.reference_cache["note"] = f"not cached: {why}"
            return
        self.reference_cache["path"] = str(path)
        if events:
            events.note(f"{self.name}: reference cached at {path}", backend=self.name)

    def _generate_on(
        self,
        prompts: Sequence[str],
        inputs: Mapping[str, Any],
        device_for_run: str | None,
        child_env: dict[str, str] | None,
        events: EventStream | None,
    ) -> tuple[list[Generation], subprocess.CompletedProcess | None]:
        """One run of the generation script; the process too, when it exited."""
        with tempfile.TemporaryDirectory(prefix="litetune-hf-") as tmp:
            work = Path(tmp)
            script = work / "generate.py"
            script.write_text(_HF_GENERATE_SCRIPT, encoding="utf-8")
            results = work / "generations.jsonl"
            report = work / "run.json"
            spec = work / "spec.json"
            spec.write_text(
                json.dumps(
                    {
                        "model": self.model,
                        **inputs,
                        "device": device_for_run,
                        "out": str(results),
                        "run_report": str(report),
                    }
                ),
                encoding="utf-8",
            )
            budget = self.timeout_s + REFERENCE_PROMPT_TIMEOUT_S * len(prompts)
            if events:
                events.note(
                    f"{self.name}: generating {len(prompts)} completions, up to {budget}s",
                    backend=self.name,
                    total=len(prompts),
                )
            try:
                proc = self.env.run(
                    ["python", str(script), str(spec)], timeout=budget, env=child_env
                )
            except subprocess.TimeoutExpired as expired:
                logger.warning("transformers generation timed out after %ss", budget)
                reason = f"no result after {budget}s (timeout)"
                # The child writes its first run report immediately after
                # placing the model, before generation. Keep that observation
                # and its MPS environment when the timeout happened later; if
                # placement never completed there is no report, and the probe's
                # prediction must not be presented as an observed backend.
                run_report = self._read_run_report(report)
                if run_report is None or not self._take_run_report(run_report):
                    self.device = None
                # This script flushes after every row too, and until now every
                # one of them was thrown away here: a reference run killed at
                # prompt 600 of 640 lost all 599 it had already written, which
                # is the same erasure the litert-lm path was fixed for.
                killed = expired.stderr or ""
                if isinstance(killed, bytes):
                    killed = killed.decode("utf-8", "surrogateescape")
                texts, faults = read_jsonl_results(results)
                return salvage_after_kill(prompts, texts, faults, killed[-2000:], reason), None
            except OSError as exc:
                logger.exception("could not start the generation script")
                reason = f"{type(exc).__name__}: {exc}"
                self.device = None
                return [Generation(i, p, harness_error=reason) for i, p in enumerate(prompts)], None

            texts, faults = read_jsonl_results(results)
            # The script's own answer wins over the probe's prediction. The
            # temp directory goes away at the end of this block, so it is read
            # here rather than anywhere later.
            run_report = self._read_run_report(report)

        if run_report is not None:
            self._take_run_report(run_report)
        return assemble_generations(prompts, texts, proc, faults), proc

    def _take_run_report(self, run_report: Mapping[str, Any]) -> bool:
        """Record child observations; say whether it confirmed a device."""
        observed = run_report.get("device")
        if not isinstance(observed, str):
            observed = None
        sampled = run_report.get("mps_memory_sampled_max")
        self.mps_memory_sampled_max = sampled if isinstance(sampled, dict) else None
        seen = run_report.get("mps_environment")
        self.mps_environment_seen = seen if isinstance(seen, dict) else None
        left_out = run_report.get(GENERATION_SETTINGS_NOT_APPLIED)
        self.generation_settings_not_applied = left_out if isinstance(left_out, dict) else None
        attention = run_report.get("audio_attention")
        self.audio_attention = attention if isinstance(attention, dict) else None
        counts = run_report.get("audio_soft_tokens")
        self.audio_soft_tokens = list(counts) if isinstance(counts, list) else None
        if self.mps_memory is not None:
            self.mps_environment_mismatch = devices.environment_mismatch(
                self.mps_memory, seen, "reference generation script"
            )
        if observed is not None:
            if self.device is not None and observed != self.device:
                logger.warning(
                    "the probe resolved %r but the generation script used %r; recording %r",
                    self.device,
                    observed,
                    observed,
                )
            self.device = observed
            self.device_observed = True
        return observed is not None

    def _ensure_env(self, events: EventStream | None) -> str | None:
        """Provision the environment when asked to, then ask it its device.

        The probe is sub-second next to the generation run it precedes, and it
        is asked here -- once, in the parent -- rather than left to
        `generation_device`'s own fallback inside the subprocess.

        Gated on `env.ready`, not on `auto_provision`. The probe provisions
        nothing; a ready environment is its only precondition, and it is about
        to be used for the generation run regardless. Under the old gate a
        caller that constructs this backend with `auto_provision=False` over an
        environment that is already there -- a library caller managing the
        lifecycle itself, and every test in this suite that does the same --
        got `describe()["backend"] == "unknown"` for a run whose device was
        perfectly knowable. (No CLI path reaches that state: `verify` has no
        `--no-provision` flag and never sets this field.)

        A probe that cannot answer leaves `device` alone rather than
        overwriting it: on a reused backend the previous run's answer is a
        better record than `None`, and `None` here would claim the device was
        never established when it was. A blocked environment does clear it,
        because then no run happened at all.
        """
        self.last_probe = None
        self.host = None
        self.mps_memory = None
        self.mps_refusal = None
        self.mps_memory_sampled_max = None
        self.mps_environment_seen = None
        self.mps_environment_mismatch = None
        self.mps_out_of_memory = None
        self.generation_settings_not_applied = None
        # Before provisioning, which costs minutes: a LITETUNE_DEVICE litetune
        # does not accept stops this reference from running at all, rather
        # than being read as "auto" and placing it on the accelerator it was
        # set to avoid. `verify` refuses the same value before it measures
        # anything; this is the same rule for a caller that drives the backend
        # itself.
        try:
            setting = devices.device_setting(os.environ)
        except devices.DeviceSettingError as exc:
            logger.error("%s", exc)
            self.device = None
            self.probed_device = None
            return str(exc)
        if self.auto_provision:
            try:
                self.env.provision(events=events)
            except (RuntimeError, OSError) as exc:
                logger.exception("could not provision environment %r", self.env.name)
                self.device = None
                self.probed_device = None
                return f"environment {self.env.name!r} unavailable: {exc}"
        if not self.env.ready:
            # A third state, and it used to be reported as the first: "nobody
            # asked", "it was asked and could not say", and "there was nothing
            # to ask". Leaving `last_probe` at `None` made the manifest
            # byte-identical to a run where no probe was wanted.
            #
            # Recorded, not blocking. Whether an unprovisioned environment can
            # still generate is the caller's to decide -- a library caller that
            # manages the lifecycle itself, or a test that supplies its own
            # `run`, legitimately gets here and proceeds. What must not happen
            # is the run finishing with no trace of why its device is unknown.
            detail = (
                f"no device probe was attempted: environment {self.env.name!r} is not "
                f"provisioned at {self.env.path}"
            )
            # Its own sentence, not `envs._unanswered`'s. That one says a probe
            # "could not answer", which is the second of the three states the
            # comment above names, and this is the third. It is also the only
            # cross-module reach into an `envs` private in the package, so the
            # moment a probe-specific side effect is added there this call site
            # would start lying.
            logger.warning("%s", detail)
            if events is not None:
                events.note(detail, environment=self.env.name)
            # LITETUNE_DEVICE still applies: with nothing to ask, "cpu" is the
            # only answer there is, and a library caller that runs this
            # environment itself must not have its child fall back to CUDA.
            unprobed = envs.DeviceProbe(device=None, detail=detail, attempted=False)
            self._take_probe(devices.apply_device_setting(unprobed, setting), events)
            return None
        self._take_probe(
            devices.apply_device_setting(envs.resolve_device(self.env, events=events), setting),
            events,
        )
        return None

    def _take_probe(self, probe: envs.DeviceProbe, events: EventStream | None) -> None:
        """Record a probe's answer, with LITETUNE_DEVICE applied, as this call's."""
        self.last_probe = probe
        self.host = devices.host_record(probe)
        if probe.source == devices.DEVICE_VARIABLE and events is not None:
            events.note(probe.detail, environment=self.env.name, device=probe.device)
        if probe.answered:
            self.probed_device = probe.device
            self.device = probe.device

    def _read_run_report(self, report: Path) -> dict[str, Any] | None:
        """What the generation script wrote about its own run, or `None`.

        Its `device` is the one the script itself says it used.

        The probe before the run is a prediction; this is the observation.
        They differ whenever the script took its own fallback -- an unanswered
        probe, an environment nobody probed -- and whenever the device changed
        underneath the two. `tune.py`'s training script already writes a
        metrics file for its own reasons, so recovering this observation from
        it costs nothing there; the reference side had no such file lying
        around and needed this purpose-built report to get the same fact.
        """
        try:
            data = json.loads(report.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            # A script that died before writing this, an older one that never
            # wrote it, or one whose write was cut short mid-byte -- the same
            # decode failure `_read_results` below already accounts for. Not
            # an error: the prediction stands and says so.
            logger.warning("generation script wrote no usable run report: %s", exc)
            return None
        if not isinstance(data, dict):
            logger.warning("generation script's run report is not a JSON object")
            return None
        return data


# ---------------------------------------------------------------------------
# The evaluator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MeasurementPoint:
    """One (model, backend, split) measurement and everything needed to trust it."""

    label: str
    model_ref: str
    backend: str
    prompt_mode: PromptMode
    decode: DecodeConfig
    split_id: str
    engine: dict[str, Any]
    generations: tuple[Generation, ...] = ()
    # Whether `decode` governed this measurement or merely describes it.
    # litetune hands the device side nothing, so a device point declares the
    # same config the reference point enforces -- and comparing the two
    # fingerprints finds them equal, which is agreement about a declaration
    # rather than about what ran.
    # Required and keyword-only, with no default. `True` here is the optimistic
    # answer, and a MeasurementPoint built anywhere other than `evaluate()` -- a
    # test, a replay, a manifest reader -- would take it, compare equal to its
    # counterpart, and drop the limitation. That is the `.get(key, True)`
    # failure this field replaced, moved one layer down.
    decode_enforced: bool = field(kw_only=True)

    @property
    def n(self) -> int:
        return len(self.generations)

    @property
    def texts(self) -> tuple[str, ...]:
        return tuple(g.text for g in self.generations)

    @property
    def n_unavailable(self) -> int:
        return sum(1 for g in self.generations if g.harness_error is not None)

    @property
    def batch_failures(self) -> int:
        """Generations whose producing process exited non-zero after writing.

        Each one is usable output, so it is scored -- but the process that made
        them did not end cleanly, and a typed field nothing reads is the same
        erasure as the `returncode=0` it replaced.
        """
        return sum(1 for g in self.generations if g.batch_returncode not in (None, 0))

    @property
    def n_failed(self) -> int:
        return sum(1 for g in self.generations if g.ran and not g.ok)

    def as_dict(self) -> dict:
        return {
            "label": self.label,
            "model": self.model_ref,
            "backend": self.backend,
            "prompt_mode": self.prompt_mode.value,
            "decode": self.decode.as_dict(),
            "split_id": self.split_id,
            "engine": self.engine,
            "generations": {
                "n": self.n,
                "ok": self.n - self.n_failed - self.n_unavailable,
                "failed": self.n_failed,
                "not_performed": self.n_unavailable,
                # Scored, but produced by a process that did not exit cleanly.
                "from_a_failed_batch": self.batch_failures,
            },
            "decode_enforced": self.decode_enforced,
        }


def evaluate(
    backend: GenerationBackend,
    split: Split,
    label: str,
    events: EventStream | None = None,
) -> MeasurementPoint:
    """Run one measurement point. The only generation entry point in the tool."""
    if events:
        events.note(
            f"{label}: {split.n} prompts through {backend.name} ({backend.prompt_mode.value})",
            label=label,
            backend=backend.name,
            model=backend.model_ref,
            n=split.n,
        )
    generations = backend.generate(split.prompts, events=events)
    if len(generations) != split.n:
        # The backend contract is one generation per prompt, in order. Anything
        # else makes indexing into targets wrong, which would silently score
        # the wrong pairs.
        raise ValueError(
            f"{backend.name} returned {len(generations)} generations for {split.n} prompts"
        )
    return MeasurementPoint(
        label=label,
        model_ref=backend.model_ref,
        backend=backend.name,
        prompt_mode=backend.prompt_mode,
        decode=backend.decode,
        decode_enforced=backend.decode_enforced,
        split_id=split.id,
        engine=backend.describe(),
        generations=tuple(generations),
    )


def backend_established(engine: Mapping[str, Any]) -> bool:
    """Whether `backend` may be stated as where the work happened.

    The litert-lm backends fill it from the flag they passed. On a GPU run on
    macOS the kernel is asked as well (`BACKEND_OBSERVED`); otherwise the
    sentence is only as good as the ask. It is good enough for `cpu`: there
    is nothing below it to fall back to, and every number in MEASUREMENTS.md
    rests on asking litert-lm for its CPU backend and getting it. It is not
    good enough for an accelerator, which is the case measured to fail
    quietly -- an engine built for a GPU that was not usable was created
    without error and then produced no token for one prompt in fifty-five
    minutes (Linux, litert-lm 0.16.1).

    `UNKNOWN_BACKEND` passes because it claims nothing: "measured on the
    unknown backend" is already a statement of ignorance, and rewording it
    would put a second name on the state that constant exists to name.
    """
    if engine.get(BACKEND_OBSERVED) is True:
        return True
    return str(engine.get("backend") or UNKNOWN_BACKEND).lower() in (CPU_BACKEND, UNKNOWN_BACKEND)


def device_mismatch(a: MeasurementPoint, b: MeasurementPoint) -> str | None:
    """The two points ran on different hardware, said in full, or None.

    A limitation, not a refusal, and the difference from `harness_mismatch` is
    the decision rather than an oversight. The candidate runs on the litert-lm
    backend `verify --backend` names, `cpu` by default, and the reference
    resolves its own device, so on a machine where the reference resolves to
    cuda or mps the two sides differ in hardware as well as in conversion, and
    the "cost of conversion" carries both. Refusing that comparison would make
    a GPU box or a Mac move its reference to the CPU before it could verify at
    all; `LITETUNE_DEVICE=cpu` does that for an operator who wants it, and a
    number that says what else is in it is the default.

    Read from `engine["backend"]`, which each backend fills with the device it
    read back or the flag it passed -- `BACKEND_OBSERVED` says which, and
    `backend_established` turns that into the verb this sentence uses.

    The two vocabularies do not overlap except at
    the string "cpu" -- see `backend_vocabulary` in either `describe()` -- so
    this reports both values and names neither as the right one. A value that
    is missing or `UNKNOWN_BACKEND` is not a difference: nothing was
    established to differ from, and `describe()` already says so.
    """
    left = a.engine.get("backend")
    right = b.engine.get("backend")
    if not isinstance(left, str) or not isinstance(right, str):
        return None
    if UNKNOWN_BACKEND in (left, right) or left == right:
        return None

    # Each side gets the verb its evidence supports. Saying both "was measured
    # on" would attribute part of a score gap to hardware that, on a side
    # reporting a flag nobody read back, was never established to have served
    # the run.
    def ran(point: MeasurementPoint, value: str) -> str:
        verb = "was measured on" if backend_established(point.engine) else "asked for"
        return f"{point.label} {verb} {value} ({point.engine.get('engine') or UNKNOWN_BACKEND})"

    established = backend_established(a.engine) and backend_established(b.engine)
    carries = (
        "so the difference between them carries a hardware difference as well as a conversion one"
        if established
        else "so the difference between them may carry a hardware difference as well as a "
        "conversion one -- may, because a backend above that was asked for rather than read back"
    )
    return (
        f"{ran(a, left)} and {ran(b, right)}, {carries}. The comparison is reported rather than "
        "refused: pinning both sides to one device is not something litetune can do for the "
        "runtime side, and a refusal would leave such a machine unable to verify at all"
    )


def harness_mismatch(a: MeasurementPoint, b: MeasurementPoint) -> str | None:
    """Why `a` and `b` cannot be compared, or None if they can.

    Prompt mode is checked first and is the reason this function exists. On the
    pre-rendered path the runtime's tool list is null, so a runtime-rendered
    measurement and a pre-rendered one differ by the whole declaration block;
    subtracting them reports the effect of the rendering mode as though it were
    the effect of conversion. That comparison is refused, not annotated.
    """
    if a.prompt_mode is not b.prompt_mode:
        return (
            f"{a.label} was measured {a.prompt_mode.value} and {b.label} "
            f"{b.prompt_mode.value}; the two prompt-construction modes are mutually "
            "exclusive, so their difference measures the mode rather than the model"
        )
    if a.split_id != b.split_id:
        return f"different held-out splits: {a.split_id} against {b.split_id}"
    if a.decode.fingerprint != b.decode.fingerprint:
        return f"different decoding: {a.decode.fingerprint} against {b.decode.fingerprint}"
    # Unequal *enforcement* of equal decoding is deliberately not refused here.
    # The runtime may strip the terminator before we ever see the text, so
    # "ends without a terminator" cannot distinguish a cut generation from a
    # clean one on the device side -- and a check built on it would refuse every
    # three-point comparison forever. It is reported as a measured limitation
    # instead, with `liveness.unterminated_count` as its magnitude.
    if a.n != b.n:
        return f"{a.n} generations against {b.n}"
    return None
