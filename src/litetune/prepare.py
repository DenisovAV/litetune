"""`prepare`: a raw dataset into a split, plus the reasons it may not be measurable.

This stage exists because the two most expensive mistakes in the work behind
litetune were both made *before* a GPU was ever booked, and both were visible in
the data.

**The split is keyed by content, not by location.** Which rows land in the
held-out set is derived from the sha256 of the file's bytes and the seed,
nothing else. Two copies of the same bytes at different paths produce the same
split; one changed byte reshuffles everything, which is what makes a stale
cached checkpoint impossible to reuse under a green manifest. See
`storage.py` for the same rule one layer down.

**A small held-out set is a warning that travels with the result.** At n=64 a
recipe comparison read as 0.172; at n=640 the same comparison was 0.024, and
three separate conclusions drawn at the smaller size were overturned. So a split
below `MIN_HELDOUT_EXAMPLES` is recorded as a limitation on everything measured
from it rather than silently accepted.

**A row that does not fit is named, never dropped.** Truncating an over-length
example removes the supervised span -- the answer -- and trains the model on a
prompt with no target while the loss curve keeps going down. So the length check
fails and lists the offending rows by line number, and no split is written.

**An argument nobody could score is reported before the GPU is paid for.** In
one dataset a tool had 92 unique `message` values across 95 examples, invented
rather than quoted from the prompt, and exact match on it scored 0.00 for every
model tested including the untuned base -- there was no gradient of quality to
measure at all. Google's own reference dataset has 2,270 unique values in 2,276
examples for one field and scores fine, because the value is always a literal
span of the prompt. High cardinality alone is therefore not the signal:
`extractiveness` is, and the two are reported together per argument.

Nothing here prints. Everything is an event, a check or a limitation on the
result.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import statistics
import subprocess
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal
from pathlib import Path
from typing import Any, Protocol

from litetune import envs, jsonfile, structured
from litetune.calibration import certification_split, min_certifiable_rows
from litetune.checks import Check, CheckSet, Outcome, guard
from litetune.decisions import (
    TYPE_MEASURED,
    Decision,
    DecisionError,
    inferred_decision,
    read_questions,
    state_problem,
)
from litetune.declarations import (
    DeclarationsError,
    argument_problem,
    declared_order,
    read_declarations,
    recorded_digest,
    tool_names,
)
from litetune.embedding_convert import BASE_MODEL as EMBEDDING_MODEL
from litetune.embedding_models import family_of, is_embedding_model
from litetune.events import EventStream
from litetune.exits import read_returncode
from litetune.images import (
    IMAGES_DIR,
    MULTI_FRAME_STILL,
    ImageCheckUnavailable,
    ImageCopyError,
    ImageFacts,
    ImageInspector,
    PillowImageInspector,
    SplitImage,
    copy_checked,
)
from litetune.liveness import SkippedCheck
from litetune.llm_audio import (
    AUDIO_DIR,
    AUDIO_MODEL,
    AUDIO_SPECS,
    CLIP_TOKENS,
    FAMILY_MEDIA,
    MAX_AUDIO_TOKENS,
    audio_family_spec,
    audio_spec_for,
    has_audio,
    is_audio_model,
    read_clip,
    reference_tokens,
    runtime_tokens,
)
from litetune.llm_images import (
    GEMMA4_E2B,
    IMAGE_MODEL,
    PICTURE_SPECS,
    PictureSpec,
    has_image,
    image_family_spec,
    media_mix_problem,
    picture_spec_for,
    sha256_hex,
)
from litetune.llm_video import (
    CONTAINER_HEAD,
    FRAMES_DIR,
    VIDEO_DIR,
    VIDEO_MEDIA,
    VIDEO_NOT_BUILT,
    VIDEO_SPECS,
    ClipFacts,
    ClipRequest,
    TorchcodecVideoDecoder,
    VideoCheckUnavailable,
    VideoDecoder,
    VideoSpec,
    container_problem,
    has_video,
    video_spec_for,
)
from litetune.metrics import (
    END_CALL,
    ESCAPE_SPELLINGS,
    FUNCTIONGEMMA_CALLS,
    GEMMA4_CALLS,
    JSON_DEPTH,
    LFM2_CALLS,
    NAME_RULE,
    PYTHON_NAME_RULE,
    QWEN3_CALLS,
    QWEN35_CALLS,
    RE2_SPACE,
    CallFormat,
    Proportion,
    ToolCall,
    Unavailable,
    call_format,
    collapse_whitespace,
    json_depth,
    python_name,
    read_row_target,
    readable_name,
    reproduces_target,
    rows_to_resolve,
    runtime_calls,
    terminators_of,
)
from litetune.models import (
    WireFormat,
    declarations_train_template_text,
    hint_for,
    identify,
    renders_declarations_for,
    trained_thinking,
    wire_format_for,
)
from litetune.owned import InstallError, NotOurs, OwnedFolder, RecordRefused, output_root
from litetune.prompt_mode import PromptMode, prompt_evidence
from litetune.spec import DEFAULT_MIN_HELDOUT_EXAMPLES
from litetune.storage import hash_file
from litetune.structured import StructuredTarget

logger = logging.getLogger(__name__)

PREPARE_SCHEMA = "litetune.prepare/1"

# Below this the Wald half-width swamps the effects this tool measures: at n=200
# it is ±0.0398 on a 0.91 proportion, against a measured recipe effect of 0.024.
# A warning, never a refusal -- a small split is still worth running, as long as
# nobody reads a difference off it. Shared with `spec.Gates.min_heldout_examples`
# so that the spec and this stage cannot drift apart.
MIN_HELDOUT_EXAMPLES = DEFAULT_MIN_HELDOUT_EXAMPLES

DEFAULT_HELDOUT_FRACTION = 0.2

# A decision split also sets rows aside to fit the temperature and the abstain
# threshold on, so that neither is fitted on the rows it is then measured on.
# One in ten, as the option-scoring measurement of 2026-10-15 had: 2,000 of
# 20,000 emotion rows, 1,004 of 10,039 ABCD rows.
DEFAULT_CALIBRATION_FRACTION = 0.1

# An argument whose values are this close to all-distinct carries no repeated
# label for a model to learn. Anchored on the two measured datasets: 92/95 =
# 0.968 (unscoreable) and 2270/2276 = 0.997 (fine, because extractive).
HIGH_CARDINALITY_SHARE = 0.9

# ... and this is what separates them. Below this share of values appearing
# verbatim in their own prompt, a high-cardinality argument is being *invented*
# rather than *quoted*, and exact match on it may not tell models apart -- a
# heuristic, reported as a limitation (`_check_scoreability`).
MIN_EXTRACTIVE_SHARE = 0.5

# A base model already at or above this on a slice leaves no room to improve, so
# a fine-tune measured on it reports a difference of roughly zero whatever it
# did. Applied only when a headroom probe is supplied -- see `HeadroomProbe`.
NO_HEADROOM_ABOVE = 0.98

# Tokenizers add a BOS (and the training sequence an EOS) that a per-text count
# with `add_special_tokens=False` does not include. Counted here so that the
# length report is against the sequence that will actually be trained on rather
# than two token counts that happen to be adjacent.
SEQUENCE_OVERHEAD_TOKENS = 2

# What a row's measured length is (`LengthStats.measures`).
TRAINED_LENGTH = (
    "the sequence tune trains: the prompt as its chat template renders it (verbatim for a "
    "rendered prompt), the completion, and the ending tune appends"
)
UNRENDERED_LENGTH = "the bare prompt and completion, plus sequence_overhead_tokens"

# Reading a tokenizer is metadata work, not model work; a tokenizer that has not
# answered in ten minutes is an environment problem the training run will
# surface again in a more expensive way.
TOKEN_COUNT_TIMEOUT_S = 600

# The files a text, decision or picture split writes into --output-dir.
STAGE_FILES = ("train.jsonl", "heldout.jsonl", "calibration.jsonl", "decision.json", "prepare.json")
SPLIT_FILES = STAGE_FILES[:4]

# The manifest of --output-dir (`owned.OwnedFolder`): every file the last
# run wrote there, with its sha256. Only those, unchanged, are this stage's to
# replace or remove.
OWNER_MARKER = ".litetune-prepare-run"

LENGTH_CHECK = "every example fits the context window"
ANSWERS_CHECK = "one answer per prompt"
SPLIT_CHECK = "held-out split is usable"
SCOREABILITY_CHECK = "arguments are scoreable"

NO_HEADROOM_MEASUREMENT = (
    "no base-model measurement was supplied, so slices where the base model already scores at "
    "ceiling -- and where a fine-tune therefore cannot show a gain -- were not identified. Pass a "
    "HeadroomProbe built from a measured base-model run to fill this in."
)


ASSUMED_WIRE_FORMAT = (
    "structured targets were rendered in FunctionGemma's call format because no model was "
    "named. It is what this stage has always assumed -- but a model of another family is "
    "trained to emit a spelling its own runtime does not read (Gemma 4's calls are spelled "
    "otherwise), and nothing downstream can see it. Pass --base-model to have the format read "
    "from the model instead of assumed."
)


DECLARATIONS_NOT_COUNTED = (
    "the token lengths above count each prompt without the declaration turn the runtime puts "
    "in front of it, which this stage cannot render the way the runtime does. `tune` measures "
    "the rendered sequence and refuses a row over max_seq_length, so nothing is truncated; the "
    "check here is the earlier, cheaper one, and it undercounts"
)


OPTIONS_CHECK = "every option has a training row"
CONFLICTING_ANSWERS = (
    "{n} prompt(s) are given two or more different answers (prepare.json lists them under "
    "duplicates.conflicts, by line, with each answer and its count). Their rows are kept, each "
    "prompt's on one side: in training the model is taught toward every answer, and a held-out "
    "prompt given different answers caps every model's score on it, since one answer cannot "
    "match them all."
)
CALIBRATION_ROWS_CHECK = "the calibration rows can fit the threshold"

# The one family whose decisions have been trained and scored by option
# scoring on several tasks: google/gemma-3-270m-it, on 2026-10-15, as four models
# on three tasks (6 to 151 options). Every other family with a rule in
# `models.RULES` is accepted with a limitation, and `verify` asks it for a float twin.
DECISION_FAMILY = "gemma-3-text"
DECISION_MEASURED_MODEL = "google/gemma-3-270m-it"

# The families whose decisions were trained and passed `verify`, float twin
# included, on one task: an emotion question with six options, 2,000 held-out
# rows, on 2026-10-20 and 21, and the three picture models' on 2026-12-24
# (MEASUREMENTS.md, "Every family on emotion"; LFM2.5-VL-450M's on the CPU, where
# `verify` takes its `fresh_engine` method). They are accepted with
# `DECISION_FAMILY_MEASURED_ONCE`, every other one with `DECISION_FAMILY_UNMEASURED`.
DECISION_MEASURED_ONCE = {
    "functiongemma": ("google/functiongemma-270m-it",),
    "gemma-4-e2b": ("google/gemma-4-E2B-it",),
    "qwen-3": ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"),
    "qwen-2.5": ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"),
    "granite-4.1": ("ibm-granite/granite-4.1-3b",),
    "minicpm5": ("openbmb/MiniCPM5-1B",),
    "qwen-3.5": ("Qwen/Qwen3.5-0.8B",),
    "lfm2.5-vl": ("LiquidAI/LFM2.5-VL-450M",),
    "smolvlm2": ("HuggingFaceTB/SmolVLM2-500M-Video-Instruct",),
    "internvl3": ("OpenGVLab/InternVL3-1B-hf",),
}
# When each family in `DECISION_MEASURED_ONCE` was measured, where not 2026-10-20.
DECISION_MEASURED_ON = {
    "lfm2.5-vl": "2026-12-24",
    "smolvlm2": "2026-12-24",
    "internvl3": "2026-12-24",
}
# Where those measurements are written up, which every message naming them points at.
DECISION_MEASURED_WHERE = 'MEASUREMENTS.md, "Every family on emotion"'


def decision_measured_when(family: str) -> str:
    """The date and the section of `family`'s one-task decision measurement."""
    return f"{DECISION_MEASURED_ON.get(family, '2026-10-20')}; {DECISION_MEASURED_WHERE}"


# Out-of-scope calibration rows below which the threshold rule answers none of them.
THIN_CALIBRATION_OOS = 10

DECISION_MODEL_UNNAMED = (
    "no --base-model was named, so the model this split trains was not checked. Decisions by "
    f"option scoring have been trained and measured on several tasks on {DECISION_MEASURED_MODEL} "
    "only; this stage refuses a named model litetune has no family rule for, and says what was "
    "measured for a named model of another family"
)

DECISION_INFERRED = (
    "no --questions was given, so the options are the labels' distinct ids, sorted, with no "
    "descriptions, and every prompt asks the generic question {question!r}. A task-specific "
    "question is the measured form; a generic one is not measured. Pass --questions to name "
    "the question, the options' order and their descriptions"
)

DECISION_TYPE_LESS_MEASURED = (
    "this is a {kind} question. Option scoring has trained and measured Choice on several tasks, "
    "and {kind} {measured}"
)

DECISION_MODEL_UNMEASURED = (
    "{model} is a Gemma 3 text model, the family decisions were measured on, but only "
    f"{DECISION_MEASURED_MODEL} was trained and measured. Its accuracy and cost here are not "
    "measured"
)

DECISION_FAMILY_UNMEASURED = (
    "{model} is {family}, a family decisions by option scoring have not been trained or "
    f"measured on: that was {DECISION_MEASURED_MODEL} ({DECISION_FAMILY}) only. How its chat "
    "template renders the decision's prompt, the end of turn its options are scored with, "
    "whether the runtime's scoring method holds on its caches, and its accuracy and cost are not "
    "measured. `verify` refuses its decision without --float-twin, the float32 export that "
    "checks the method on it"
)

DECISION_FAMILY_MEASURED_ONCE = (
    "{model} is {family}, a family decisions by option scoring were trained and verified on "
    "for one task only: {measured}, on an emotion question with six options ({when}). "
    "Other tasks, option counts and models of the family are not measured. `verify` refuses "
    "its decision without --float-twin, the float32 export that checks the runtime's scoring "
    "method on the checkpoint"
)

DECISION_NO_RULE = (
    "{model} is a model litetune has no family rule for. Decisions need one: `verify` reads "
    "from the rule whether the runtime may rewind a session between options "
    "(`ModelRules.engine_per_prompt_reason`), and with no rule that is unknown. Name the base "
    "model of a family `litetune` lists"
)

DECISION_CONFIG_ONLY = (
    "{model} is identified only by its config.json, as {family}: a gemma3_text checkpoint "
    "whose name does not say which model it is, which `convert litertlm` refuses because the type "
    "override cannot be derived from it (`models.RULES`, the gemma3-text-unidentified rule). "
    "Name the model it was tuned from"
)


def is_measured_decision_model(model: str) -> bool:
    """Whether `model` names the one model decisions were trained and measured on."""
    return re.search(r"gemma-?3-270m", hint_for(model).text, re.IGNORECASE) is not None


def decision_model_refusal(model: str) -> str | None:
    """Why `model` cannot be trained or measured on a decision, or `None` when it can.

    Every family with a rule can; the one without a rule, and the rule that only
    a `config.json` matched, cannot.
    """
    rules = identify(model)
    if rules is None:
        return DECISION_NO_RULE.format(model=model)
    if rules.config_only:
        return DECISION_CONFIG_ONLY.format(model=model, family=rules.family)
    return None


def decision_model_limitation(model: str) -> str | None:
    """What was not measured for a decision on `model`, which `decision_model_refusal` accepts."""
    rules = identify(model)
    if rules is None or rules.config_only:
        return None
    if (measured := DECISION_MEASURED_ONCE.get(rules.family)) is not None:
        return DECISION_FAMILY_MEASURED_ONCE.format(
            model=model,
            family=rules.family,
            measured=" and ".join(measured),
            when=decision_measured_when(rules.family),
        )
    if rules.family != DECISION_FAMILY:
        return DECISION_FAMILY_UNMEASURED.format(model=model, family=rules.family)
    if not is_measured_decision_model(model):
        return DECISION_MODEL_UNMEASURED.format(model=model)
    return None


EMBEDDING_NOT_A_DECISION = (
    "{model} is trained by litetune on a decision only (`tune --decision`): its rows "
    "are states labelled with an option. These rows give completions or targets; pass "
    "--questions with rows of a state and a label"
)
EMBEDDING_TYPE_REFUSED = (
    "the decision is a {kind} question. {model} is trained for a choice question "
    "only: the text recipe was measured on that type, {image}"
    "and it is the one flutter_edge_ai's embedding decider answers"
)
EMBEDDING_NONE_OPTION_REFUSED = (
    "the decision has a none_option ({none!r}). The text recipe was measured on decisions "
    "without one, {image}and flutter_edge_ai's embedding "
    "decider abstains by a threshold, not by an option; `tune` refuses it. Leave the "
    "none_option out of the decision, and its rows out of the split"
)
# Said of a family that takes pictures, whose image recipe holds the same rules.
IMAGE_RECIPE_TOO = "the image recipe follows the same rule, "


def _image_clause(model: str) -> str:
    family = family_of(model)
    return IMAGE_RECIPE_TOO if family is not None and "image" in family.modalities else ""


EMBEDDING_LENGTHS = (
    "for {model} each row is measured as `tune` embeds it: the decider's prefix and "
    "the state, without the decision's question and options, counted with the tokenizer's own "
    "special tokens, against the smaller of --context-length and the recipe's "
    "max_seq_length ({max_seq})"
)
EMBEDDING_THIN_OPTIONS = (
    "{count} option(s) have fewer than {k} training rows: {named}. `tune` trains on them, and "
    "`verify`'s {k}-shot gate draws {k} rows per option, so it will refuse this split. Add "
    "training rows for them or leave them out of the decision"
)
# `verify`'s default conversion-cost gate on the embedding path, read on the
# held-out rows (`embedding_verify.gate`): with no discordant row its interval still
# reaches z²/(n + z²) (`metrics.paired_difference`).
EMBEDDING_GATE_ROWS = (
    "the held-out split has {n} rows, and `verify`'s default conversion-cost gate, {gate}, "
    "needs at least {need} to pass a bundle that costs nothing: with no row on which the two "
    "sides disagree, the interval on the cost still reaches z²/(n + z²), about 3.84/n, so on {n} "
    "rows a bundle as good as the fine-tune, and no better, ends inconclusive. Give prepare "
    "more rows or a larger --heldout-fraction or --heldout-size"
)
EMBEDDING_CALIBRATION_UNUSED = (
    "the calibration split is written as for every decision, and the embedding path does not "
    "read it: `tune` trains on train.jsonl and `verify` fits the decider on train.jsonl"
)


def thin_options_note(train: Mapping[str, int], k: int) -> str | None:
    """`EMBEDDING_THIN_OPTIONS` for the options with fewer than `k` training rows, or
    `None` when every option has `k`: verify's gate draws `k` rows per option."""
    thin = {o: n for o, n in train.items() if n < k}
    if not thin:
        return None
    shown = ", ".join(f"{o!r} ({n})" for o, n in sorted(thin.items())[:12])
    return EMBEDDING_THIN_OPTIONS.format(
        count=len(thin), k=k, named=shown + (" and more" if len(thin) > 12 else "")
    )


def embedding_decision_refusal(decision: Decision, model: str = EMBEDDING_MODEL) -> str | None:
    """Why `decision` cannot be trained on the embedding model `model`, or `None` when it can."""
    image = _image_clause(model)
    if decision.type != "choice":
        return EMBEDDING_TYPE_REFUSED.format(kind=decision.type, model=model, image=image)
    if decision.none_option is not None:
        return EMBEDDING_NONE_OPTION_REFUSED.format(none=decision.none_option, image=image)
    return None


MIRROR_NEEDS_PICTURES = (
    "the question declares 'mirror', which trains each picture's horizontal mirror as well, and "
    "these rows are not pictures for --base-model {model}: a mirrored copy of text means "
    "nothing. Drop 'mirror' from the question"
)

NO_SCOREABILITY_FOR_DECISIONS = (
    "decision rows are measured by scoring each option's log-probability, not by exact match on "
    "an argument, so there are no arguments to profile"
)

# The argument profile reads call arguments. A string target has none: `verify`
# scores it by exact-text, the whole answer as one unit, so per-argument
# cardinality does not apply. Recorded as skipped -- out of scope -- rather than
# as a check that could not run, which would end every text split
# `could_not_check` (exit 4) however sound it is.
NO_SCOREABILITY_FOR_STRINGS = (
    "does not apply: every target is a string, which verify scores by exact-text as one whole "
    "answer, so there are no call arguments to profile. Skipping it says nothing else about "
    "the split"
)

NO_SCOREABILITY_FOR_SCHEMA = (
    "does not apply: every target is a JSON value its row's schema describes, which verify "
    "scores by json-schema, whole and field by field, so there are no call arguments to "
    "profile. Skipping it says nothing else about the split"
)


def _identity(base_model: str | None, wire: WireFormat | None) -> dict[str, Any] | None:
    """What the model was resolved to, and from where. `None` when none was named."""
    if base_model is None or wire is None:
        return None
    return hint_for(base_model).as_dict() | {
        "family": wire.family,
        "wire_format": wire.name,
        "wire_format_reason": wire.reason,
    }


class PrepareError(ValueError):
    """The dataset could not be read as a dataset. The message names the row."""


class TokenCountUnavailable(RuntimeError):
    """Token lengths could not be measured. Not a statement about the data."""


# ---------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------


def render_call(call: ToolCall, wire: str | None = None) -> str:
    """Render a target back into a family's wire format, FunctionGemma's where none is named.

    `wire` is the family's recorded call format (`metrics.CALL_FORMATS`). A format
    the runtime parses with its `json` syntax -- Qwen's -- is written by
    `_render_json_call`, and what follows is about the `fc` syntax. Its body is
    one language for every format; what a format changes is the markers around
    the call and the escape around a string -- FunctionGemma's
    `<start_function_call>` and `<escape>`, Gemma 4's `<|tool_call>` and
    `<|"|>`, which its chat template writes a call in. The rules below were
    measured on FunctionGemma; what the runtime's parser reads back holds for
    both, since Gemma 4's replies go through the same `fc` parser
    (`gemma4_data_processor.cc`), while the grammar's hold on argument order has
    been measured on FunctionGemma alone. LFM2's runtime reads another syntax,
    `python`, which `_render_python_call` writes.

    The inverse of `metrics.parse_call`, and it has to stay one: the completion
    a model is trained to emit must be byte-identical to the string the scorer
    will parse, or training and measurement are working from different targets.

    **Values are typed on the wire.** A string is delimited by `<escape>`; a
    number, a boolean and a null are written bare. That is the runtime's own
    shape, and its goldens say so directly: `function_gemma_data_processor_test`
    carries `call:get_weather{location:<escape>Paris<escape>}` beside
    `call:tool_name{x:1}`, and the same rule holds in a tool response, where
    `temperature:20` sits next to `unit:<escape>C<escape>`. The parser reads the
    two differently -- `fc_parser.rs` returns an escaped value as a string and a
    bare number as a number (an integer where it fits an i64, a double otherwise,
    from v0.17.1; a double always up to v0.16.1) -- so escaping everything, which
    this did until the format was read, taught the model to send a number the
    caller receives as a string.

    **Only what the runtime can read back is written.** A name or key its
    lexer does not read as a name, a string holding an escape, the end-of-call
    marker or a stop token (`CONTROL_TEXT`), and a number some runtime would not
    hand back exactly or its grammar cannot spell are refused, with the row named,
    rather than trained: each would be a call that cannot come back as written -- and an
    end marker inside a string would let a dataset row write a second call into
    the training text.

    **A call is wrapped in its markers.** `<start_function_call>` and
    `<end_function_call>` are what the runtime's parser looks for, and a call
    without them is plain text to it: no call returned and nothing refused.
    Measured 2026-09-17, on a checkpoint trained from this function before it
    wrote them -- 0 of 5 prompts returned a call. The goldens carry them, both
    FunctionGemma templates render them, and the spike encoder that trained the
    bundle whose tool path did work wrote them. What follows the closing marker
    is not written here: it depends on who reads the reply, and `tune` asks the
    chat template for it.

    **The arguments are in declared order, because the runtime's grammar
    enforces the order the declarations list.** `declarations.py` puts every
    mapping in the file in `declared_order`; writing the arguments in the same
    order makes the order the model is trained to write the declared one.
    Measured 2026-09-17 on FunctionGemma x mobile-actions, n=640: trained in the
    dataset's own argument order, the model wrote `to, subject, body`, and with
    the runtime's grammar on it emitted `subject, to` and never `body` -- an
    argument out of declared order is not merely discouraged, it is illegal,
    and the call closes without it. 112 rows were right with the grammar off
    and wrong with it on, each for a lost argument; 0.9172 fell to 0.7422. A
    probe over 20 of them: declared `to, subject, body`, the grammar kept `body`
    on 20 of 20; declared alphabetically, on 0 of 20.
    """
    fmt = call_format(wire)
    if fmt.syntax == "python":
        return _render_python_call(call, fmt)
    if fmt.syntax == "json":
        return _render_json_call(call, fmt)
    if fmt.syntax == "regex":
        return _render_regex_call(call, fmt)
    if fmt.syntax != "fc":
        # A format whose block is another language needs a writer of its own here.
        raise ValueError(
            f"litetune writes no {fmt.syntax!r} call for {fmt.name}; supply each row's "
            "completion text instead, which is trained exactly as written"
        )
    if not readable_name(call.name):
        raise ValueError(
            f"the tool name {call.name!r} is not one the runtime's call parser reads as a name "
            f"({NAME_RULE}), so no call to it can come back under that name"
        )
    body = ",".join(_render_argument(key, call.raw[key], fmt) for key in declared_order(call.args))
    return f"{fmt.start}call:{call.name}{{{body}}}{fmt.end}"


def _render_json_call(call: ToolCall, fmt: CallFormat) -> str:
    """A call in a `json` format, as the family's chat template writes one in a conversation.

    Qwen 3's and Qwen 2.5's own templates, and LiteRT-LM's Qwen 3 template, write an
    assistant's call as `<tool_call>\n{"name": "` + the name + `", "arguments": ` + the
    arguments `| tojson` + `}\n</tool_call>` (tests/fixtures/qwen3-0.6b-c1899de.chat_template
    .jinja, qwen2.5-0.5b-instruct-7ae5576; templates/litert-lm-v0.18.0-qwen3.jinja), so a completion
    is that text: `tune` checks it against the template (`call_terminator`) and trains what the
    template puts after it. transformers' `tojson` is `json.dumps` with `ensure_ascii=False`
    and its default separators, and keeps the order it is given; so are the arguments here, in
    the order the row gives them -- the runtime's JSON parser reads any order, and there is no
    grammar to hold one (`metrics.QWEN3_CALLS`).

    Only what the runtime's parser hands back as written is written (`json_parser.rs`,
    `parsers.rs`, LiteRT-LM v0.20.2): a name the template writes between quotes unescaped is
    refused when JSON would escape it, an empty one because the parser refuses it, a number
    that is not finite because JSON has none, an integer a double does not hold because the web
    binding reads every number as one, and a string or key holding `control_text`.
    """
    name = call.name
    if not name or json.dumps(name, ensure_ascii=False) != f'"{name}"':
        raise ValueError(
            f"the tool name {name!r} is one the chat template cannot write in a call: it writes "
            "the name between quotes as it is, unescaped, and the runtime's JSON parser refuses "
            "an empty name, so no call to it can come back under that name"
        )
    _check_json_value("the tool name", name, fmt)
    _check_json_value("the arguments", call.raw, fmt)
    if 1 + json_depth(call.raw) > JSON_DEPTH:
        raise ValueError(
            f"the arguments nest {json_depth(call.raw)} arrays or objects deep, and the call "
            f"around them one more: the runtime's JSON parser reads {JSON_DEPTH} at most "
            "(serde_json's recursion limit), so the call would be refused"
        )
    arguments = json.dumps(call.raw, ensure_ascii=False)
    return f'{fmt.start}\n{{"name": "{name}", "arguments": {arguments}}}\n{fmt.end}'


def _check_json_value(where: str, value: Any, fmt: CallFormat) -> None:
    """Raise `ValueError` for anything in `value` the runtime would not hand back as written."""
    if isinstance(value, str):
        control = control_text(fmt.name)
        held = [text for text in control if text in value]
        if held:
            raise ValueError(
                f"{where} contain {held[0]!r}, which does not survive inside a string: "
                f"{control[held[0]]}, so the call would be cut there and the rest read as "
                "something else"
            )
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError(
                f"{where} carry text that is not valid Unicode ({exc.reason}), a lone surrogate, "
                "which the runtime's JSON parser refuses"
            ) from exc
    elif isinstance(value, bool) or value is None:
        return
    elif isinstance(value, int):
        try:
            exact = float(value) == value
        except OverflowError:
            exact = False
        if not exact:
            raise ValueError(
                f"{where} hold {value}, which a double cannot hold exactly, and LiteRT-LM's web "
                "binding reads every number as a double (JSON.parse, litert-lm 0.18.0): a web "
                "app would receive a different number than the one trained. Send it as a string"
            )
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(
                f"{where} hold {value}, which JSON has no number for and the runtime's JSON "
                "parser refuses"
            )
    elif isinstance(value, list):
        for item in value:
            _check_json_value(where, item, fmt)
    elif isinstance(value, dict):
        for key, item in value.items():
            _check_json_value(where, key, fmt)
            _check_json_value(where, item, fmt)
    else:
        raise ValueError(f"{where} hold a {type(value).__name__}, which JSON cannot carry")


def _render_argument(key: str, value: Any, fmt: CallFormat) -> str:
    """One `key:value` pair. Raises `ValueError` for anything the runtime cannot read back."""
    if not readable_name(key):
        raise ValueError(
            f"the argument {key!r} is not a name the runtime's call parser reads as a name "
            f"({NAME_RULE}), so no call carrying it can come back with it"
        )
    if isinstance(value, str):
        control = control_text(fmt.name)
        held = [text for text in control if text in value]
        if held:
            raise ValueError(
                f"the argument {key!r} contains {held[0]!r}, which does not survive inside a "
                f"string: {control[held[0]]}, so the call would be cut there and the rest "
                "read as something else"
            )
        return f"{key}:{fmt.escape}{value}{fmt.escape}"
    if value is None or isinstance(value, bool):
        return f"{key}:{json.dumps(value)}"
    if isinstance(value, int):
        # The bound is a double's, not an i64's. `fc_parser.rs` tries
        # `parse::<i64>()` first (v0.18.0), so a native binding hands back an
        # integer inside an i64 exactly -- but LiteRT-LM's web binding reads the
        # reply with `JSON.parse` (`js/packages/core/src/conversation.ts`,
        # v0.18.0), which makes it a double, and a bundle does not know which
        # binding it will run under.
        try:
            exact = float(value) == value
        except OverflowError:
            exact = False
        if not exact:
            raise ValueError(
                f"the argument {key!r} is {value}, which a double cannot hold exactly, and "
                "LiteRT-LM's web binding reads every number as a double (JSON.parse, litert-lm "
                "0.18.0): a web app would receive a different number than the one trained. "
                "Send it as a string"
            )
        return f"{key}:{value}"
    if isinstance(value, float):
        return f"{key}:{_render_number(key, value)}"
    raise ValueError(
        f"the argument {key!r} is a {type(value).__name__}: the runtime's parser reads a list or "
        "an object (AntlrFcParser.g4), and how the model writes one, and what its constrained "
        "decoding allows, has not been measured here. Supply the row's 'completion' text instead, "
        "which is taken as written"
    )


_ENDS_THE_BLOCK = (
    "the runtime ends a call at the first end-of-call marker, before its lexer reads the call "
    "(parser_utils.cc)"
)
_ENDS_A_STRING = "the runtime's lexer ends a string at any of its escapes (AntlrFcLexer.g4)"
_STOPS_GENERATION = (
    "generation stops at it: a FunctionGemma bundle names it a stop token "
    "(models.stop_tokens_for)"
)
_STOPS_GEMMA4 = (
    "generation stops at it: a Gemma 4 bundle names it a stop token (generation_config.json's "
    "eos_token_id, models.stop_tokens_for)"
)

# Text a string argument cannot carry, and what happens to a call that does.
# Only what has a cause that can be pointed at: other control tokens are not
# refused, because what the runtime does with one inside a string has not been
# established. The start-of-call marker is not among them: the runtime has
# already matched the call's own when it meets one inside a string, and its
# lexer reads it there as part of the string.
CONTROL_TEXT = {
    **dict.fromkeys(ESCAPE_SPELLINGS, _ENDS_A_STRING),
    END_CALL: _ENDS_THE_BLOCK,
    "<end_of_turn>": _STOPS_GENERATION,
    "<start_function_response>": _STOPS_GENERATION,
    "<eos>": _STOPS_GENERATION,
}

# The same for Gemma 4's calls: the three escapes, which its runtime's lexer
# reads as FunctionGemma's does; its end-of-call marker, at which
# `parser_utils.cc` ends the block; and the three tokens its
# generation_config.json declares as eos_token_id [1, 106, 50] -- `<eos>`,
# `<turn|>` and `<|tool_response>` (`models._GEMMA4_STOP_REASON`).
GEMMA4_CONTROL_TEXT = {
    **dict.fromkeys(ESCAPE_SPELLINGS, _ENDS_A_STRING),
    GEMMA4_CALLS.end: _ENDS_THE_BLOCK,
    "<turn|>": _STOPS_GEMMA4,
    "<|tool_response>": _STOPS_GEMMA4,
    "<eos>": _STOPS_GEMMA4,
}

# The same for LFM2's calls (`_render_python_call`). The `python` lexer reads a
# backslash with the character after it, and `python_parser.rs` hands the string
# over with only its quotes stripped: an escape comes back as written, backslash
# and all, not as the character it stands for. A quote is not here: the writer
# picks the one a string does not hold. `parser_utils.cc` ends the block at the
# end-of-call marker. And `<|im_end|>` is the token generation_config.json's
# eos_token_id names (7 in LFM2.5-350M's at 9921cd4, `<|im_end|>` in its
# tokenizer.json), at which generation stops.
_LFM2_ESCAPE_KEPT = (
    "LFM2's call parser hands a string over with its escapes as written "
    "(python_parser.rs, strip_quotes), so the call would not come back as trained"
)
LFM2_CONTROL_TEXT = {
    "\\": _LFM2_ESCAPE_KEPT,
    LFM2_CALLS.end: _ENDS_THE_BLOCK,
    "<|im_end|>": (
        "generation stops at it: it is the token an LFM checkpoint's generation_config.json "
        "names as eos_token_id"
    ),
}

# The same for Qwen's calls, which are JSON: a string is quoted and escaped, so no
# escape ends one; the end-of-call marker, at which `parser_utils.cc` ends the block
# before the JSON parser reads it; the two tokens Qwen/Qwen3-0.6B's generation_config.json
# at c1899de and Qwen/Qwen2.5-0.5B-Instruct's at 7ae5576 declare as eos_token_id
# [151645, 151643], `<|im_end|>` and `<|endoftext|>`, at which the reference's generation
# stops; and `<|im_start|>`, which opens a turn. Their tokenizers read each of the three
# as its special token wherever the text holds it.
_STOPS_QWEN = (
    "the tokenizer reads the text as that special token, an end of sequence in Qwen's "
    "generation_config.json (eos_token_id [151645, 151643]), so the model would be trained "
    "to stop there"
)
QWEN3_CONTROL_TEXT = {
    QWEN3_CALLS.end: _ENDS_THE_BLOCK,
    "<|im_start|>": (
        "the tokenizer reads the text as Qwen's turn-opening special token, so the model "
        "would be trained to open a turn inside a call"
    ),
    "<|im_end|>": _STOPS_QWEN,
    "<|endoftext|>": _STOPS_QWEN,
}
# The same for Qwen 3.5's calls (`_render_regex_call`). Its runtime reads a call with
# two lazy regexes (`metrics.QWEN35_CALLS`): a value ends at the first `</parameter>`
# after it, a call at the first `</function>`, and the block, before either is read,
# at the first `</tool_call>` (`parser_utils.cc`). `<|im_end|>` is the stop token a
# Qwen 3.5 bundle names (its LlmMetadata's `stop_tokens`, which the exporter takes from
# the tokenizer's eos_token, `<|im_end|>` in Qwen/Qwen3.5-0.8B's tokenizer_config.json
# at 2fc0636), at which generation stops.
_ENDS_THE_VALUE = (
    "the runtime's argument regex ends a value at the first `</parameter>` after it "
    "(tool_call_config, parser_utils.cc)"
)
_ENDS_THE_CALL = (
    "the runtime's call regex ends a call at the first `</function>` after it "
    "(tool_call_config, parser_utils.cc)"
)
QWEN35_CONTROL_TEXT = {
    "</parameter>": _ENDS_THE_VALUE,
    "</function>": _ENDS_THE_CALL,
    QWEN35_CALLS.end: _ENDS_THE_BLOCK,
    "<|im_end|>": (
        "generation stops at it: it is the stop token the bundle names, the tokenizer's "
        "eos_token"
    ),
    "<|endoftext|>": (
        "generation stops at it: the exporter names it as the bundle's own stop token, so a "
        "call carrying it would end on the device where training read on"
    ),
}

_CONTROL_TEXT_BY_FORMAT = {
    FUNCTIONGEMMA_CALLS.name: CONTROL_TEXT,
    GEMMA4_CALLS.name: GEMMA4_CONTROL_TEXT,
    LFM2_CALLS.name: LFM2_CONTROL_TEXT,
    QWEN3_CALLS.name: QWEN3_CONTROL_TEXT,
    QWEN35_CALLS.name: QWEN35_CONTROL_TEXT,
}


def control_text(wire: str | None = None) -> dict[str, str]:
    """The text a string argument of this call format cannot carry, and why."""
    return _CONTROL_TEXT_BY_FORMAT[call_format(wire).name]


def control_text_held(value: Any, wire: str | None = None) -> str | None:
    """The first of the format's `control_text` a string anywhere in `value` holds, or `None`."""
    control = control_text(wire)
    if isinstance(value, str):
        return next((text for text in control if text in value), None)
    if isinstance(value, dict):
        # The keys too: a JSON format writes them as text, quoted like any string.
        value = [*value.keys(), *value.values()]
    if isinstance(value, list):
        return next((held for item in value if (held := control_text_held(item, wire))), None)
    return None


def _render_number(key: str, value: float) -> str:
    """A float in a spelling the runtime's number grammar reads.

    An integral float is written as the integer it equals, which both parsers
    read back as that value -- where `json.dumps` would write
    `1.2345678901234567e+19`, a spelling the lexer refuses. `json.dumps` also
    writes `1.5e-07` for a small number, and the lexer takes a fraction or an
    exponent but never both (`AntlrFcLexer.g4`), so such a number is written in
    plain decimal instead: the same digits, read back as the same double.
    """
    if not math.isfinite(value):
        raise ValueError(
            f"the argument {key!r} is {value!r}, and the runtime's number grammar has no "
            "spelling for it"
        )
    if value.is_integer():
        return str(int(value))
    spelled = json.dumps(value)
    if "." in spelled and ("e" in spelled or "E" in spelled):
        spelled = format(Decimal(spelled), "f")
    return spelled


def _render_python_call(call: ToolCall, fmt: CallFormat) -> str:
    """A call in the `python` syntax LFM2's runtime reads: `[name(k="v", n=3)]` in its markers.

    The runtime parses the block with `AntlrPythonParser.g4` and hands each value
    over as `python_parser.rs` reads it (LiteRT-LM v0.20.0). Written as the
    checkpoints' own templates write a call -- one list, `name(` the arguments
    joined by `", "` `)` -- with a string between double quotes, as the model
    cards show the models writing one (`metrics.LFM2_CALLS`), or between single
    quotes where it holds a double quote and no single one, and the arguments in
    declared order, as `render_call` writes them for every format. Only what the
    runtime hands back as written is trained (`_render_python_argument`).
    """
    if not python_name(call.name):
        raise ValueError(
            f"the tool name {call.name!r} is not one LFM2's call parser reads as a name "
            f"({PYTHON_NAME_RULE}, AntlrPythonLexer.g4), so no call to it can come back under "
            "that name"
        )
    body = ", ".join(
        _render_python_argument(key, call.raw[key], fmt) for key in declared_order(call.args)
    )
    return f"{fmt.start}[{call.name}({body})]{fmt.end}"


def _render_python_argument(key: str, value: Any, fmt: CallFormat) -> str:
    """One `key=value`. Raises `ValueError` for anything the runtime cannot hand back as written."""
    if not python_name(key):
        raise ValueError(
            f"the argument {key!r} is not a name LFM2's call parser reads as a name "
            f"({PYTHON_NAME_RULE}, AntlrPythonLexer.g4), so no call carrying it can come back "
            "with it"
        )
    if isinstance(value, str):
        control = control_text(fmt.name)
        held = [text for text in control if text in value]
        if held:
            raise ValueError(
                f"the argument {key!r} contains {held[0]!r}, which does not survive inside a "
                f"string: {control[held[0]]}"
            )
        # The `python` lexer ends a string at its own quote and takes the other
        # inside it (`AntlrPythonLexer.g4`), and an escaped quote would come back
        # with its backslash: so the quote the string does not hold.
        quote = next((q for q in (fmt.escape, "'") if q not in value), None)
        if quote is None:
            raise ValueError(
                f"the argument {key!r} contains both a double and a single quote, which does "
                "not survive inside a string: LFM2's call parser ends a string at its own "
                "quote, and hands an escaped one back with its backslash (python_parser.rs, "
                "strip_quotes), so the call would not come back as trained"
            )
        return f"{key}={quote}{value}{quote}"
    if value is None:
        return f"{key}=None"
    if isinstance(value, bool):
        return f"{key}={value}"
    if isinstance(value, int):
        # `python_parser.rs` reads an INT with `parse::<i64>()` and fails the
        # reply past it; the double bound is `_render_argument`'s, for the web
        # binding, which reads every number as a double.
        try:
            exact = float(value) == value
        except OverflowError:
            exact = False
        if not exact or not -(2**63) <= value < 2**63:
            raise ValueError(
                f"the argument {key!r} is {value}, which a double cannot hold exactly or an i64 "
                "cannot hold, so a call carrying it would not come back as trained. Send it as a "
                "string"
            )
        return f"{key}={value}"
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(
                f"the argument {key!r} is {value!r}, and LFM2's call parser has no spelling for it"
            )
        # A FLOAT has a point and no exponent (`AntlrPythonLexer.g4`), so the
        # shortest digits that are this double, in plain decimal.
        spelled = format(Decimal(repr(value)), "f")
        return f"{key}={spelled if '.' in spelled else spelled + '.0'}"
    raise ValueError(
        f"the argument {key!r} is a {type(value).__name__}: LFM2's call parser reads a list or a "
        "dict, but the checkpoints' own templates write one as JSON, whose `true`, `false` and "
        "`null` that parser does not read, and how an LFM model writes one has not been measured "
        "here. Supply the row's 'completion' text instead, which is taken as written"
    )


def _inexact_integer(value: Any) -> int | None:
    """The first integer in a list or object that a top-level one would be refused for."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        try:
            exact = float(value) == value
        except OverflowError:
            exact = False
        return None if exact and -(2**63) <= value < 2**63 else value
    items = value.values() if isinstance(value, dict) else value if isinstance(value, list) else ()
    return next((found for item in items if (found := _inexact_integer(item)) is not None), None)


def _regex_name(name: str) -> bool:
    """Whether the runtime's regexes hand `name` back as it is: not empty, no `>`, no space.

    `[^>]+` ends a name at `>`, and the reader strips ASCII whitespace off it
    (`metrics._regex_calls`); a space inside one is refused too, as no
    declaration the reader accepts names one (`metrics.NAME_RULE`).
    """
    return bool(name) and ">" not in name and not any(char.isspace() for char in name)


def _render_regex_call(call: ToolCall, fmt: CallFormat) -> str:
    """A call as Qwen 3.5's chat templates write one, which its runtime reads back.

    `<tool_call>\\n<function=NAME>\\n`, then each argument
    `<parameter=KEY>\\nVALUE\\n</parameter>\\n` in `declared_order`, then
    `</function>\\n</tool_call>`: the spelling the checkpoint's own template
    (Qwen/Qwen3.5-0.8B at 2fc0636) and the bundle's write a call of the history in, a
    string as it is and a list or an object through `tojson` (`_render_regex_value`). The
    runtime reads it with the bundle's `tool_call_config` (`metrics.QWEN35_CALLS`).

    Whether a value comes back as its type depends on the declarations: the
    runtime hands a value over as the text it read where its property is
    declared `string`, and reads every other one as JSON. The declarations
    reader gives every property one type (`declarations._check_properties`) and
    `refuse_undeclared_tools` holds each value to it, so a string is written
    only where the runtime hands it back as text; `tune` reads every call row
    back with the declarations (`tune._refuse_calls_the_runtime_would_not_read`).

    The arguments are sorted (`declared_order`) whatever order the declarations give,
    which are kept as given (`declarations.read_declarations`): the runtime's regex
    reads them in any order, and a generic_model bundle has no grammar to hold one.
    """
    if not _regex_name(call.name):
        raise ValueError(
            f"the tool name {call.name!r} does not come back from the runtime's call regex as "
            "written: it ends a name at `>` and strips the whitespace around it "
            "(tool_call_config)"
        )
    body = "".join(
        _render_regex_argument(key, call.raw[key], fmt) for key in declared_order(call.args)
    )
    return f"{fmt.start}\n<function={call.name}>\n{body}</function>\n{fmt.end}"


def _render_regex_argument(key: str, value: Any, fmt: CallFormat) -> str:
    """One `<parameter=KEY>`. Raises `ValueError` for what the runtime would not hand back."""
    if not _regex_name(key):
        raise ValueError(
            f"the argument {key!r} does not come back from the runtime's argument regex as "
            "written: it ends a key at `>` and strips the whitespace around it "
            "(tool_call_config)"
        )
    return f"<parameter={key}>\n{_render_regex_value(key, value, fmt)}\n</parameter>\n"


def _render_regex_value(key: str, value: Any, fmt: CallFormat) -> str:
    """A value in the spelling the runtime reads back as that value.

    A string bare, as the templates' `| string` writes it: the runtime trims
    `\\s*` off both ends (`argument_regex`), so one that begins or ends in that
    whitespace is refused. An integer in decimal, and a float in plain decimal
    with a point, both JSON numbers. A list or an object as `tojson` writes it
    (`json.dumps`, `ensure_ascii=False`, the separators both renderers use).

    A boolean as JSON's `true` or `false`, not the `True` the checkpoint's
    template writes through Jinja2's `| string`: nlohmann reads the JSON
    spelling back as the boolean and `True` as the text "True"
    (`parser_utils.cc`), and MiniJinja's `| string`, which the bundle's template
    renders a call of the history with, writes `true` too. A null is refused:
    the JSON `null` reads back as null, but MiniJinja writes it `none` in a call
    of the history, and Jinja2 `None`, which both read back as text, so no
    spelling is the one all three agree on.
    """
    if isinstance(value, str):
        control = control_text(fmt.name)
        held = [text for text in control if text in value]
        if held:
            raise ValueError(
                f"the argument {key!r} contains {held[0]!r}, which does not survive inside a "
                f"value: {control[held[0]]}"
            )
        if value != value.strip(RE2_SPACE):
            raise ValueError(
                f"the argument {key!r} begins or ends in whitespace, which the runtime "
                "trims off a value (`\\s*` around it in its argument regex, tool_call_config), so "
                "the call would not come back as trained"
            )
        return value
    if value is None:
        raise ValueError(
            f"the argument {key!r} is null, which has no spelling the runtime reads back "
            "as one in every place it is written: the JSON null does, but the bundle's template "
            "writes a null of the history as `none` and the checkpoint's as `None`, both read "
            "back as text. Leave the argument out, or send it as a string"
        )
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        try:
            exact = float(value) == value
        except OverflowError:
            exact = False
        if not exact or not -(2**63) <= value < 2**63:
            raise ValueError(
                f"the argument {key!r} is {value}, which a double cannot hold exactly or an i64 "
                "cannot hold, so a call carrying it would not come back as trained. Send it as a "
                "string"
            )
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(
                f"the argument {key!r} is {value!r}, which JSON has no spelling for, so the "
                "runtime would hand it back as text"
            )
        # The shortest digits that are this double, in plain decimal: a JSON number,
        # and what MiniJinja's `| string` writes for it in a call of the history.
        spelled = format(Decimal(repr(value)), "f")
        return spelled if "." in spelled else spelled + ".0"
    if isinstance(value, list | dict):
        try:
            spelled = json.dumps(value, ensure_ascii=False, allow_nan=False)
        except ValueError as exc:
            raise ValueError(
                f"the argument {key!r} holds a number JSON has no spelling for ({exc}), so the "
                "runtime would hand it back as text"
            ) from exc
        inexact = _inexact_integer(value)
        if inexact is not None:
            raise ValueError(
                f"the argument {key!r} holds {inexact}, which a double cannot hold exactly or "
                "an i64 cannot hold, so a call carrying it would not come back as trained. Send "
                "it as a string"
            )
        # The text as written, keys included: JSON escapes none of these characters.
        control = control_text(fmt.name)
        held = [text for text in control if text in spelled]
        if held:
            raise ValueError(
                f"the argument {key!r} holds {held[0]!r}, which does not survive inside a "
                f"value: {control[held[0]]}"
            )
        return spelled
    raise ValueError(
        f"the argument {key!r} is a {type(value).__name__}, which has no JSON spelling"
    )


@dataclass(frozen=True)
class SplitClip:
    """A Gemma 4 row's audio clip: where it is read from, its digest, and its length.

    Only a PCM WAV file is accepted (`llm_audio.read_clip`), so its name in the
    split ends in `.wav`, and one clip under several rows is one file.
    """

    source: Path
    sha256: str
    samples: int
    sample_rate: int

    @property
    def name(self) -> str:
        return f"{self.sha256}.wav"

    @property
    def relative(self) -> str:
        """The split row's `audio`: relative to the split, with `/` on every platform."""
        return f"{AUDIO_DIR}/{self.name}"

    @property
    def seconds(self) -> float:
        return self.samples / self.sample_rate


@dataclass(frozen=True)
class SplitVideo:
    """A row's video: the clip it is read from, and the manifest and frames `prepare` wrote.

    One manifest per clip's bytes and recipe (`llm_video.FRAMES_SCRIPT`), named by its
    sha256, and one file per frame's bytes, so a clip under several rows, or a frame two clips
    share, is one file in the split.
    """

    source: Path
    source_sha256: str
    source_bytes: int
    manifest_sha256: str
    # Each frame's path in the split, in frame order.
    frames: tuple[str, ...]
    seconds: float

    @property
    def sha256(self) -> str:
        """The digest the split's row names: the manifest's."""
        return self.manifest_sha256

    @property
    def relative(self) -> str:
        """The split row's `video`: relative to the split, with `/` on every platform."""
        return f"{VIDEO_DIR}/{self.manifest_sha256}.json"


@dataclass(frozen=True)
class Row:
    """One example, carrying the line it came from so it can be named later."""

    lineno: int
    prompt: str
    completion: str
    # A call, a string, or a structured-output answer (`structured`): a JSON
    # value with the schema its row gave.
    target: ToolCall | str | StructuredTarget | None
    # Whether `completion` was rendered here from `target` rather than given in
    # the file. `tune` trains the completion a file gives, and refuses a row
    # that gives none; every row of a split `prepare` writes gives one.
    rendered: bool = False
    # An image decision row's picture (`images.SplitImage`). Its state is the
    # image alone, so `prompt` is empty and the record names the file instead.
    image: SplitImage | None = None
    # Whether `image` is shown with the `prompt` rather than in place of it: a
    # Gemma 4 row (`llm_images`), whose record keeps both.
    image_with_prompt: bool = False
    # A Gemma 4 row's audio clip (`llm_audio`), heard after the `prompt`.
    audio: SplitClip | None = None
    # A row's video (`llm_video`), shown before the `prompt` as the frames of its manifest.
    video: SplitVideo | None = None
    # An optional caller-supplied split group. Rows with the same value are
    # kept together; `None` preserves the split behaviour from before groups.
    group: str | None = None

    @property
    def tool(self) -> str:
        """The operation this row asks for, for the argument profile to group by.

        A string target has no operation -- the answer is the whole thing -- so
        the profile has nothing to group and says so rather than inventing a
        bucket.
        """
        if isinstance(self.target, ToolCall):
            return self.target.name
        return "<unlabelled>"

    def as_record(self) -> dict[str, Any]:
        grouped = {"group": self.group} if self.group is not None else {}
        if self.video is not None:
            # The manifest's digest: the manifest names every frame's, so `content_sha256`
            # of the JSONL covers the frames' pixels through it.
            return {
                "prompt": self.prompt,
                "video": self.video.relative,
                "video_sha256": self.video.sha256,
                "completion": self.completion,
                "target": self.target if isinstance(self.target, str) else None,
                "source_line": self.lineno,
                **grouped,
            }
        if self.audio is not None:
            # As a Gemma 4 picture row: the digest covers the clip's bytes.
            return {
                "prompt": self.prompt,
                "audio": self.audio.relative,
                "audio_sha256": self.audio.sha256,
                "completion": self.completion,
                "target": self.target if isinstance(self.target, str) else None,
                "source_line": self.lineno,
                **grouped,
            }
        if self.image is not None and self.image_with_prompt:
            return {
                "prompt": self.prompt,
                "image": self.image.relative,
                "image_sha256": self.image.sha256,
                "completion": self.completion,
                "target": self.target if isinstance(self.target, str) else None,
                "source_line": self.lineno,
                **grouped,
            }
        if self.image is not None:
            # The digest travels in the row so that `content_sha256` of the
            # JSONL covers the pixels, not only the file names.
            return {
                "image": self.image.relative,
                "image_sha256": self.image.sha256,
                "completion": self.completion,
                "target": self.target,
                "source_line": self.lineno,
                **grouped,
            }
        if isinstance(self.target, StructuredTarget):
            # The schema travels in every row, so the held-out split carries
            # its contract to `verify` wherever `--data` points.
            return {
                "prompt": self.prompt,
                "schema": self.target.schema,
                "completion": self.completion,
                "target": self.target.value,
                "source_line": self.lineno,
                **grouped,
            }
        return {
            "prompt": self.prompt,
            "completion": self.completion,
            "target": (self.target.as_dict() if isinstance(self.target, ToolCall) else self.target),
            # Kept so that a row flagged downstream can be found in the file it
            # came from. A row identified only by its position in a shuffled
            # split is a row nobody can go and look at.
            "source_line": self.lineno,
            **grouped,
        }


def _row_group(path: Path, lineno: int, obj: Mapping[str, Any]) -> str | None:
    """The optional split group on a source row, refusing every non-string value."""
    value = obj.get("group")
    if "group" in obj and not isinstance(value, str):
        raise PrepareError(f"{path}:{lineno}: 'group' must be a string; got {json.dumps(value)}")
    return value


def refuse_calls_without_declarations(rows: Sequence[Row], base_model: str) -> None:
    """Refuse structured targets for a family whose runtime renders declarations.

    Such a runtime puts the declarations into the prompt before the model ever
    sees the question. A split trained without them teaches the model to answer
    a prompt no application sends -- 79 characters where the runtime sends 809,
    measured -- and nothing downstream can see it, because the training loss and
    the scorer both work from the same short prompt.

    Named rather than inferred: the declarations cannot be derived from the
    targets. The tool names are there, but the descriptions, types, enums and
    required lists are the application's contract, and a prompt built from
    invented schemas trains the model on something no caller sends. So the
    automatic behaviour is a refusal naming the flag, the treatment
    `--prompt-mode` already gets.

    Only for bare prompts. Prompts that already carry control tokens were
    rendered by the application, declarations included -- flutter_gemma does
    that for FunctionGemma -- so nothing is missing from them. This stage has no
    mode of its own, so it asks `prompt_evidence`, the classification `tune` and
    `verify` already share, rather than a heuristic of its own; a split whose
    prompts disagree is left to `tune`, which refuses it unless a mode is
    declared.
    """
    renders, reason = renders_declarations_for(base_model)
    if not renders:
        return
    prompts = [row.prompt for row in rows]
    if prompt_evidence(prompts, _family_of(base_model)).mode is not PromptMode.RUNTIME_RENDERED:
        return
    for row in rows:
        if isinstance(row.target, ToolCall):
            raise PrepareError(
                f"this split trains tool calls for {base_model}, whose runtime renders the tool "
                "declarations into the prompt, and no declarations were given. Pass "
                "--declarations with the same JSON bundle takes. They cannot be derived from the "
                "targets: the names are there, but the descriptions, types and required lists are "
                f"the application's contract. {reason}"
            )


def refuse_undeclared_tools(
    rows: Sequence[Row],
    data: Path,
    declarations: Path,
    wire: str | None = None,
    *,
    completions: bool = False,
) -> str:
    """Refuse a row whose target calls a tool the declarations do not offer.

    Raised rather than recorded, which is this stage's exception to its own rule
    that a fact about the data belongs in the report rather than in an
    exception. A row teaching a call the prompt never offers is not a fact to
    carry forward: it cannot be trained honestly, on the same ground `read_rows`
    refuses a row with no supervised span. The model would learn to call
    something no runtime will have declared to it, and the loss curve would look
    exactly like a run that worked.

    The arguments are checked against the declaration too, on the same ground:
    an argument it does not declare, a required one left out, a value of another
    type or outside its enum would train a call that contradicts the contract
    the prompt shows the model.

    A structured target is checked. With `completions`, so is every call the
    runtime would read in a completion the row gives (`metrics.runtime_calls`,
    in `wire`'s format), because that completion is what `tune` trains: a
    completion-only row calling an undeclared tool passed when only targets
    were read. `prepare` asks for it where it knows the format.
    """
    parsed, digest = read_declarations(declarations, wire)
    offered = tool_names(parsed)

    def check(row: Row, call: ToolCall, what: str) -> None:
        if call.name not in offered:
            raise PrepareError(
                f"{data}:{row.lineno}: the {what} calls {call.name!r}, which "
                f"{declarations} does not declare. It offers "
                f"{', '.join(sorted(offered)) if offered else 'no tools at all'}"
            )
        problem = argument_problem(parsed, call.name, call.raw)
        if problem is not None:
            raise PrepareError(
                f"{data}:{row.lineno}: the {what} {problem} in {declarations}. Training it "
                "would teach a call that contradicts the declaration the prompt shows"
            )

    for row in rows:
        if isinstance(row.target, ToolCall):
            check(row, row.target, "target")
        if not completions or row.rendered:
            continue
        try:
            read = runtime_calls(row.completion, wire, parsed)
        except ValueError as exc:
            raise PrepareError(
                f"{data}:{row.lineno}: the calls in the completion could not be read against "
                f"{declarations}: {exc}"
            ) from exc
        if read is None:
            raise PrepareError(
                f"{data}:{row.lineno}: the runtime would give no reply for this completion: a "
                "block between its call markers is not one call, so what it calls cannot be "
                f"checked against {declarations}"
            )
        for call in read:
            check(row, call, "completion")
    return digest


def completion_for(
    target: ToolCall | str | StructuredTarget | None, wire_format: WireFormat | None
) -> Any:
    """The text to supervise for this target, or a refusal naming why there is none.

    A row that brings its own completion never reaches here: that is the caller
    saying what to train, and litetune does not parse it back to second-guess
    the family. A tool call has to be rendered in the family's spelling, which
    only the model knows; a structured-output target is rendered in litetune's
    one spelling (`structured.render`).
    """
    if isinstance(target, StructuredTarget):
        # litetune's one spelling, not the family's (`structured.render`).
        return structured.render(target.value, target.schema)
    if not isinstance(target, ToolCall):
        return target
    if wire_format is not None and not wire_format.known:
        raise ValueError(wire_format.reason)
    return render_call(target, wire_format.name if wire_format is not None else None)


def read_rows(path: Path, wire_format: WireFormat | None = None) -> list[Row]:
    """Read training JSONL. Raises `PrepareError` naming `path:lineno`.

    A row is `{"prompt": str}` plus either an explicit `"completion"` or a
    `"target"` this renders into one. A row with neither is an error rather than
    a skip: a training file that silently loses a tenth of its rows produces a
    model nobody can explain and a loss curve that looks normal.

    `wire_format` is what the model's family records for its calls. `None` means
    the caller named no model, which is every call that predates `--base-model`;
    those are rendered in FunctionGemma's format, as they always were, and
    `prepare` records a limitation saying so, because refusing them would refuse
    splits that work.
    """
    return _rows_from(path, read_objects(path), wire_format)


def read_objects(path: Path, images: bool = False) -> list[tuple[int, dict[str, Any]]]:
    """Each row of a JSONL dataset as an object with a `prompt`, with its line number.

    `images` also accepts a row with an `image` in place of the `prompt`
    (`is_image_row`): the EmbeddingGemma 2 path reads image decision rows, and
    nothing else does. Without it a row with an `image` and no `prompt` is
    refused as any row without a `prompt` is, and the refusal says why.
    """
    try:
        raw = path.read_bytes()
    except OSError:
        logger.exception("could not read dataset %s", path)
        raise
    # Named rather than let through: a `UnicodeDecodeError` escaped every
    # `except` here and ended the run without naming the file or the encoding,
    # and Windows PowerShell 5.1's `>` writes UTF-16 with a byte-order mark
    # (`jsonfile`).
    marked = jsonfile.marked_encoding(raw)
    if marked is not None:
        raise PrepareError(f"{path} is {marked}; save it as UTF-8 without a byte-order mark")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PrepareError(f"{path} is not UTF-8 ({exc}); save it as UTF-8") from exc

    objects: list[tuple[int, dict[str, Any]]] = []
    # A JSONL row ends at `\n` alone. `str.splitlines()` also ends one at U+2028,
    # U+2029, U+0085 and five more, which JSON allows raw inside a string, so a
    # valid row was cut in two and refused as invalid JSON. A `\r` before the
    # `\n` is whitespace to the JSON reader.
    for lineno, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            hint = (
                "; the line holds a carriage return, and rows end at a line feed: save the file "
                "with LF or CRLF line endings"
                if "\r" in line.rstrip("\r")
                else ""
            )
            raise PrepareError(f"{path}:{lineno}: not valid JSON: {exc}{hint}") from exc
        # Every row, not only one that gives a schema: Python's reader keeps the
        # last of two values for a key, so a row with two targets trained one.
        if isinstance(obj, dict) and (key := structured.repeated_key(line)):
            raise PrepareError(
                f"{path}:{lineno}: the key {key!r} is given twice in one object. JSON leaves "
                "which one counts to the reader (RFC 8259, 4), so the prompt, the answer or the "
                "schema could be another one to another reader"
            )
        try:
            # A `\ud800` escape alone decodes to a lone surrogate, which no
            # UTF-8 encoder writes: the tokenizer's input and the split's bytes
            # would both fail on it later, or carry it into a key nothing reads.
            json.dumps(obj, ensure_ascii=False).encode("utf-8")
        except UnicodeEncodeError as exc:
            raise PrepareError(
                f"{path}:{lineno}: a string holds a lone UTF-16 surrogate "
                f"({exc.object[exc.start : exc.end]!r}), half of a pair, which is no character "
                "and has no UTF-8 spelling. Write the character itself, or both halves of its "
                "escape"
            ) from exc
        if not isinstance(obj, dict) or not ("prompt" in obj or (images and "image" in obj)):
            said = f"{path}:{lineno}: expected an object with a 'prompt' field"
            if images:
                said += " or an 'image' field"
            elif isinstance(obj, dict) and "image" in obj:
                said += f"; a row with an 'image' and no 'prompt' is an image row, {IMAGE_ROWS_FOR}"
            raise PrepareError(said)
        if "prompt" in obj:
            _refuse_prompt(f"{path}:{lineno}", obj)
        objects.append((lineno, obj))
    if not objects:
        raise PrepareError(f"{path}: no examples")
    return objects


def _refuse_prompt(where: str, obj: Mapping[str, Any]) -> None:
    """A row's `prompt` is text, and text there is, unless a picture or a clip asks the question.

    `str()` made `null`, `123` and `["a"]` into the prompts "None", "123" and
    "['a']", and a model was trained on them.
    """
    prompt = obj["prompt"]
    if not isinstance(prompt, str):
        raise PrepareError(
            f"{where}: the 'prompt' is {json.dumps(prompt)[:80]}, not a string; it must be the "
            "text the model is asked"
        )
    if not prompt.strip() and not (has_image(obj) or has_audio(obj) or has_video(obj)):
        raise PrepareError(
            f"{where}: the prompt is empty. A text row asks the model something; a row that "
            "asks nothing trains an answer to no question"
        )


def _completion_problem(
    target: ToolCall | str | StructuredTarget | None, completion: str
) -> str | None:
    """Why a completion the row gives is not its target's, or `None` when it is.

    `tune` trains the completion and `verify` scores the target, so a row
    whose two answers disagree trains one thing and is scored on another. A
    string target is compared as the exact-text scorer compares an answer with
    it (`metrics.reproduces_target`). A call is held to the least every format
    shares: its completion names the tool, as a word. For a family whose
    format litetune records, `tune`'s own check -- the runtime's reading of the
    completion against the target -- runs too (`_refuse_what_tune_refuses`).
    A schema row is compared before this (`_rows_from`).
    """
    if isinstance(target, str):
        if reproduces_target(target, completion):
            return None
        return (
            f"the 'completion' {completion[:80]!r} is not the 'target' {target[:80]!r}, compared "
            "as the exact-text scorer compares them (whitespace collapsed). `tune` trains the "
            "completion and `verify` scores the target; give one answer, or drop the "
            "completion to have it written from the target"
        )
    if isinstance(target, ToolCall):
        named = re.search(rf"(?<![\w.-]){re.escape(target.name)}(?![\w.-])", completion)
        if named is not None:
            return None
        return (
            f"the 'completion' {completion[:80]!r} does not name the target's tool "
            f"{target.name!r}. `tune` trains the completion and `verify` scores the target's "
            "call; drop the completion to have it written from the target"
        )
    return None


def _refuse_disagreeing_answers(path: Path, rows: Sequence[Row], *, calls_read: bool) -> None:
    """Refuse an empty string target, and a given completion that is not its row's target.

    `calls_read` says `tune`'s own call check has read every call row's
    completion against its target (`_refuse_what_tune_refuses`); the tool-name
    test is then not asked again.
    """
    for row in rows:
        if isinstance(row.target, str) and not row.target.strip():
            # Scored exact-text, an empty answer is matched by a model that says
            # nothing, and a completion beside it trains something else.
            raise PrepareError(
                f"{path}:{row.lineno}: the 'target' is empty. A string target is the answer "
                "`verify` scores; give the answer, or leave the target out of a row that has none"
            )
        if row.rendered or (calls_read and isinstance(row.target, ToolCall)):
            continue
        problem = _completion_problem(row.target, row.completion)
        if problem is not None:
            raise PrepareError(f"{path}:{row.lineno}: {problem}")


def _family_of(model: str | None) -> str | None:
    """The family of `model`, `--base-model`, whose own turn openings the prompts are read with
    (`prompt_mode.FAMILY_TURN_OPENINGS`) and whose own markers end an answer
    (`metrics.terminators_of`); None without a model or a rule for it. `prepare` knows the family
    from `--base-model` alone: without it a SmolVLM2 opening is read as bare text here, and a split
    that mixes it with bare prompts is refused by `tune`, which is given the model."""
    rules = identify(model) if model else None
    return rules.family if rules is not None else None


def _refuse_mixed_prompt_modes(path: Path, rows: Sequence[Row], family: str | None = None) -> None:
    """Refuse prompts that mix rendered and bare text, as `tune` refuses them, in its words.

    `prepare` takes no `--prompt-mode`, so this is `tune.decide_prompt_mode`
    with none declared, naming each row by its line in `path`. `family` is
    `--base-model`'s (`_family_of`), and None without one.
    """
    from litetune.tune import TuneError, decide_prompt_mode

    try:
        decide_prompt_mode(
            [row.prompt for row in rows],
            None,
            where=[f"{path}:{row.lineno}" for row in rows],
            family=family,
        )
    except TuneError as exc:
        raise PrepareError(
            f"{exc}. `prepare` takes no --prompt-mode: it writes one split for one prompt mode"
        ) from exc


def _refuse_what_tune_refuses(
    request: PrepareRequest, base_model: str, mode: PromptMode, rows: Sequence[Row]
) -> bool:
    """Run `tune`'s checks of calls and tool channels on these rows, for `--base-model`.

    The functions `tune` runs before it provisions anything
    (`_refuse_calls_of_a_family_litetune_cannot_tell`,
    `_refuse_calls_the_runtime_would_not_read`,
    `_refuse_declarations_for_an_unrecorded_tool_channel`), on the rows this
    stage is about to write: a split they refuse was written here and refused
    there, on the machine rented to train it. Returns whether the call check
    read the completions -- a family with a recorded format, `runtime_rendered`.
    """
    from litetune.tune import (
        TuneError,
        TuneRequest,
        _refuse_calls_of_a_family_litetune_cannot_tell,
        _refuse_calls_the_runtime_would_not_read,
        _refuse_declarations_for_an_unrecorded_tool_channel,
    )

    try:
        asked = TuneRequest(
            model=base_model,
            data=request.data,
            output_dir=request.output_dir,
            declarations=request.declarations,
        )
    except TuneError as exc:
        raise PrepareError(str(exc)) from exc
    for refusal in (
        _refuse_calls_of_a_family_litetune_cannot_tell(asked, mode, rows),
        _refuse_calls_the_runtime_would_not_read(asked, mode, rows),
        _refuse_declarations_for_an_unrecorded_tool_channel(asked, mode),
    ):
        if refusal is not None:
            raise PrepareError(f"`tune` would refuse this split: {refusal.detail}")
    wire = wire_format_for(base_model)
    if mode is not PromptMode.RUNTIME_RENDERED or not wire.known:
        return False
    # A `regex` format is read with readable declarations only; without them
    # `tune` waits for its declarations check, and so does this.
    return call_format(wire.name).syntax != "regex" or request.declarations is not None


def _rows_from(
    path: Path,
    objects: Sequence[tuple[int, dict[str, Any]]],
    wire_format: WireFormat | None,
    *,
    preparing: bool = False,
) -> list[Row]:
    """`preparing`: the rows are `prepare`'s input, not a split `tune` trains, so a completion
    in the old spelling is theirs to drop rather than a reason to prepare again."""
    rows: list[Row] = []
    for lineno, obj in objects:
        try:
            target = read_row_target(obj)
        except ValueError as exc:
            raise PrepareError(f"{path}:{lineno}: {exc}") from exc
        if "schema" in obj and "target" not in obj:
            raise PrepareError(
                f"{path}:{lineno}: a 'schema' and no 'target'. A training row needs the answer "
                f"its schema describes. {structured.RESERVED}"
            )
        if isinstance(target, StructuredTarget) and "completion" in obj:
            # A split `prepare` wrote carries the completion it rendered; any
            # other is a second answer that could disagree with the target.
            spelled = structured.render(target.value, target.schema)
            if obj["completion"] != spelled:
                if obj["completion"] == structured.render_spaced(target.value, target.schema):
                    remedy = (
                        "Drop the 'completion', which `prepare` writes from the 'target', or "
                        "spell it with no space after a comma or a colon"
                        if preparing
                        else "Prepare again from the raw rows, and train the split it writes"
                    )
                    raise PrepareError(
                        f"{path}:{lineno}: the 'completion' is spelled as `prepare` wrote it up to "
                        "0.13.3, with a space after each comma and colon, which LiteRT-LM cannot "
                        "write on a ByteLevel tokenizer when it holds the reply to the schema. "
                        f"{remedy}"
                    )
                raise PrepareError(
                    f"{path}:{lineno}: a structured-output row's answer is its 'target', and "
                    "this one also gives a 'completion' that is not the target as litetune "
                    f"writes it ({spelled[:60]!r}...). Drop the completion: litetune writes it "
                    "from the target, in one spelling for every row"
                )

        completion = obj.get("completion")
        if completion is not None and (not isinstance(completion, str) or not completion.strip()):
            raise PrepareError(
                f"{path}:{lineno}: the 'completion' is empty or not a string "
                f"({json.dumps(completion)[:40]}): it is the text `tune` trains. Give it, or "
                "leave it out of a row with a 'target' to have it written from the target"
            )
        rendered = completion is None and target is not None
        if rendered:
            # A string target is already the text to supervise; a call has to be
            # rendered into the wire format the model is trained to emit.
            try:
                completion = completion_for(target, wire_format)
            except ValueError as exc:
                raise PrepareError(f"{path}:{lineno}: {exc}") from exc
        if not isinstance(completion, str) or not completion.strip():
            if "label" in obj:
                raise PrepareError(
                    f"{path}:{lineno}: a row with a 'label' and no completion is a decision row, "
                    "and this file is read as ordinary rows. `prepare` renders decision rows "
                    "into the prompt the model is asked in when --questions is given, or when "
                    "rows have labels and none gives a completion or a target; train on the "
                    "split it writes"
                )
            raise PrepareError(
                f"{path}:{lineno}: no supervised span. A row needs a 'completion' string or a "
                "'target' to render one from; training on a row with no answer contributes "
                "gradient toward nothing while the loss curve keeps falling"
            )
        rows.append(
            Row(
                lineno=lineno,
                prompt=obj["prompt"],
                completion=completion,
                target=target,
                rendered=rendered,
                group=_row_group(path, lineno, obj),
            )
        )
    if not rows:
        raise PrepareError(f"{path}: no examples")
    given = [row for row in rows if isinstance(row.target, StructuredTarget)]
    if given and len(given) != len(rows):
        other = next(row for row in rows if not isinstance(row.target, StructuredTarget))
        raise PrepareError(
            f"{path}:{other.lineno}: no 'schema', beside rows that give one. A split is one "
            "task; every row of a structured-output split gives the same schema"
        )
    # Calls and strings in one file are two tasks as well, and `verify` refuses
    # such held-out rows whatever --scorer says (`verify.choose_scorer`). Refused
    # here, with the same words, before anyone trains on them.
    calls = [row for row in rows if isinstance(row.target, ToolCall)]
    texts = [row for row in rows if isinstance(row.target, str)]
    if calls and texts:
        # The first row whose kind differs from the first labelled row's.
        odd = max(calls[0], texts[0], key=lambda row: row.lineno)
        raise PrepareError(
            f"{path}:{odd.lineno}: the rows mix two tasks: of their targets, {len(calls)} are "
            f"calls (objects with a 'name', scored tool-call) and {len(texts)} are strings "
            "(scored exact-text). One run measures one task; put each kind in a file of its own"
        )
    try:
        structured.one_schema(row.target for row in rows)
    except structured.SchemaError as exc:
        raise PrepareError(f"{path}: {exc}") from exc
    return rows


def has_schema(objects: Sequence[tuple[int, dict[str, Any]]]) -> bool:
    """Whether any row gives a `schema`: a structured-output split (`structured`)."""
    return any("schema" in obj for _, obj in objects)


# ---------------------------------------------------------------------------
# Decision rows
# ---------------------------------------------------------------------------


def is_decision_split(
    objects: Sequence[tuple[int, dict[str, Any]]], questions: Path | None
) -> bool:
    """Whether these rows are decisions: `--questions` was given, or labels without answers.

    A row that gives a completion or a target alongside a label is read as it
    always was, the label unread, so a dataset that merely carries a `label`
    column trains what it trained before.
    """
    if questions is not None:
        return True
    return any("label" in obj for _, obj in objects) and not any(
        "completion" in obj or "target" in obj for _, obj in objects
    )


def read_decision_rows(
    path: Path, objects: Sequence[tuple[int, dict[str, Any]]], questions: Path | None
) -> tuple[Decision, str | None, list[Row]]:
    """Decision rows rendered into the prompt the model is asked in.

    A row is `{"prompt": <the state>, "label": <option id>}`; a `null` label is
    a row outside every option, trained as the decision's `none_option`. The
    decision is `--questions`, or the Choice question the labels imply.
    Returns it, the digest of the `--questions` file (`None` when inferred),
    and the rows, each with the rendered prompt and the id as its completion.

    Every refusal names the row, on the ground `read_rows` refuses a row with no
    answer: a label outside the options, or a state the template would read as
    structure, cannot be trained honestly.
    """
    for lineno, obj in objects:
        where = f"{path}:{lineno}"
        _refuse_unlabelled(where, obj)
        given = [key for key in ("completion", "target") if key in obj]
        if given:
            raise PrepareError(
                f"{where}: a decision row's answer is its 'label', and this one also gives "
                f"{given}, which could disagree with it"
            )
        problem = state_problem(obj["prompt"])
        if problem is not None:
            raise PrepareError(f"{where}: {problem}")
        _refuse_label_type(where, obj["label"])
    try:
        decision, digest = _decision_for(objects, questions)
        rows = []
        for lineno, obj in objects:
            answer = decision.answer_for(obj["label"], f"{path}:{lineno}")
            rows.append(
                Row(
                    lineno=lineno,
                    prompt=decision.render(obj["prompt"]),
                    completion=answer,
                    target=answer,
                    rendered=True,
                    group=_row_group(path, lineno, obj),
                )
            )
    except DecisionError as exc:
        raise PrepareError(str(exc)) from exc
    return decision, digest, rows


def _refuse_unlabelled(where: str, obj: Mapping[str, Any]) -> None:
    if "label" not in obj:
        raise PrepareError(
            f"{where}: no 'label'. Every row of a decision split names its option, or null "
            "for a row outside every option"
        )


def _refuse_label_type(where: str, label: Any) -> None:
    if label is not None and not isinstance(label, str):
        raise PrepareError(
            f"{where}: the label must be an option id, as a string, or null for a row outside "
            f"every option; got {json.dumps(label)}"
        )


def _decision_for(
    objects: Sequence[tuple[int, dict[str, Any]]], questions: Path | None
) -> tuple[Decision, str | None]:
    """`--questions` and its digest, or the Choice question the labels imply and `None`.

    Raises `DecisionError`."""
    if questions is not None:
        return read_questions(questions)
    return inferred_decision(obj["label"] for _, obj in objects if obj["label"] is not None), None


# ---------------------------------------------------------------------------
# Image decision rows
# ---------------------------------------------------------------------------


IMAGE_ROWS_FOR = (
    f"which prepare reads for --base-model {EMBEDDING_MODEL} only, the one model litetune trains "
    "on images"
)

IMAGE_ROWS_NOT_COUNTED = (
    "image rows have no text to count: the state of an image row is its picture, so no token "
    "length was measured and no tokenizer was run"
)

# The formats an image row may be. LiteRT-LM decodes the picture an application
# gives it with stb_image; PNG and JPEG are what litetune accepts for it, an MPO
# being JPEG streams one after another (`images.MULTI_FRAME_STILL`). Pillow's
# names for them.
IMAGE_FORMATS: tuple[str, ...] = ("PNG", "JPEG", MULTI_FRAME_STILL)

IMAGE_FLAGS_FOR_TEXT = (
    "{flags}: these are image rows, which have no text to measure, so no context window and no "
    "tokenizer is applied to them; drop the flags rather than have a report name settings that "
    "were never used"
)
CONTEXT_LENGTH_REQUIRED = (
    "--context-length is required for text rows: the binding context window, the smaller of "
    "export.context_length and train.max_seq_length"
)

IMAGE_DUPLICATES = (
    "{count} image row(s) give the same bytes as an earlier row with the same label. Each is "
    "trained as a row of its own, so those pictures weigh more than the others. The rows of one "
    "picture are kept in one split, so no held-out row scores a picture the model was trained on"
)


def is_image_row(obj: Mapping[str, Any]) -> bool:
    """Whether a row is an image row: it has an `image` and no `prompt`.

    A row with a `prompt` is a text row whatever else it carries, as it was
    before image rows existed; `prepare` refuses one that gives both for
    EmbeddingGemma 2 (`refuse_image_and_prompt`).
    """
    return "image" in obj and "prompt" not in obj


def refuse_image_and_prompt(path: Path, objects: Sequence[tuple[int, dict[str, Any]]]) -> None:
    """Refuse, naming the first, a row that gives both an `image` and a `prompt`.

    For EmbeddingGemma 2 a row is a picture or a text, and one that names both
    would be trained as the text with the picture dropped.
    """
    for lineno, obj in objects:
        if "image" in obj and "prompt" in obj:
            raise PrepareError(
                f"{path}:{lineno}: this row gives both an 'image' and a 'prompt'. A row for "
                f"{EMBEDDING_MODEL} is an image row (an 'image' and a 'label') or a text row (a "
                "'prompt'); keep the one it is"
            )


def rows_are_images(path: Path, objects: Sequence[tuple[int, dict[str, Any]]]) -> bool:
    """Whether the rows are image rows (`is_image_row`). A file is all image rows or all text rows.

    Mixing is refused naming the first row of the other kind: one decision
    trained on states of two kinds is not a recipe anything here was measured on.
    """
    first_line, first = objects[0]
    images = is_image_row(first)
    for lineno, obj in objects:
        if is_image_row(obj) is not images:
            this, that = ("a text row", "an image row")
            if not images:
                this, that = that, this
            raise PrepareError(
                f"{path}:{lineno}: this is {this}, and line {first_line} is {that}. A rows file "
                "is all image rows ('image') or all text rows ('prompt'); put them in two files"
            )
    return images


def _image_path(data: Path, value: str) -> Path:
    """A row's `image` or `audio` path: absolute as given, or relative to the rows file's
    directory."""
    given = Path(value)
    return given if given.is_absolute() else data.parent / given


def read_image_rows(
    path: Path, objects: Sequence[tuple[int, dict[str, Any]]], questions: Path | None
) -> tuple[Decision, str | None, list[tuple[int, Path, str, str | None]]]:
    """Image decision rows: the decision, its digest, and per row its line, file and answer.

    A row is `{"image": <path>, "label": <option id>}`, the path relative to the
    rows file's directory or absolute. Labels are read as a text decision row's
    are. The files are only located here; `image_rows` opens them.
    """
    located: list[tuple[int, Path, str | None]] = []
    for lineno, obj in objects:
        where = f"{path}:{lineno}"
        given = [key for key in ("completion", "target") if key in obj]
        if given:
            raise PrepareError(
                f"{where}: an image row is an 'image' and a 'label', and this one also gives "
                f"{given}. Its state is the picture alone, and its answer is the label"
            )
        _refuse_unlabelled(where, obj)
        _refuse_label_type(where, obj["label"])
        value = obj["image"]
        if not isinstance(value, str) or not value.strip():
            raise PrepareError(
                f"{where}: 'image' must be the path of an image file, relative to "
                f"{path.parent} or absolute; got {json.dumps(value)}"
            )
        file = _image_path(path, value)
        if not file.exists():
            raise PrepareError(f"{where}: the image {value!r} does not exist (read as {file})")
        if not file.is_file():
            raise PrepareError(
                f"{where}: the image {value!r} is not a regular file (read as {file})"
            )
        located.append((lineno, file, _row_group(path, lineno, obj)))
    try:
        decision, digest = _decision_for(objects, questions)
        answers = [decision.answer_for(obj["label"], f"{path}:{lineno}") for lineno, obj in objects]
    except DecisionError as exc:
        raise PrepareError(str(exc)) from exc
    return (
        decision,
        digest,
        [
            (lineno, file, answer, group)
            for (lineno, file, group), answer in zip(located, answers, strict=True)
        ],
    )


@dataclass
class ImageStats:
    """What the images of an image decision split are."""

    rows: int
    files: int
    duplicate_rows: int
    formats: dict[str, int]
    width: dict[str, int]
    height: dict[str, int]
    checker: dict[str, Any]
    # The split's images directory, once written.
    path: Path | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "rows": self.rows,
            "files": self.files,
            "duplicate_rows": self.duplicate_rows,
            "formats": dict(sorted(self.formats.items())),
            "width": self.width,
            "height": self.height,
            "checker": self.checker,
            "path": str(self.path) if self.path is not None else None,
        }


def _inspected(
    files: Sequence[Path], inspector: ImageInspector
) -> tuple[dict[Path, ImageFacts], dict[str, Any], str]:
    """What `inspector` made of each file, what checked them, and the decoder's name."""
    try:
        facts = inspector.inspect(files)
    except ImageCheckUnavailable as exc:
        raise PrepareError(
            f"the images could not be checked, so no split was written: {exc}"
        ) from exc
    if len(facts) != len(files):
        raise PrepareError(
            f"the image check answered for {len(facts)} of {len(files)} images; a split cannot "
            "be written from a partial answer"
        )
    checker = inspector.describe()
    decoder = f"Pillow {checker['pillow']}" if checker.get("pillow") else "Pillow"
    return dict(zip(files, facts, strict=True)), checker, decoder


def _checked_image(where: str, file: Path, found: ImageFacts, decoder: str) -> SplitImage:
    """The split's picture for one row, or a refusal naming the row.

    Refused: a file Pillow cannot decode or convert to RGB, one that is neither
    PNG nor JPEG, one of more than one frame, and one with no width or height.
    An MPO file of several frames is accepted as its first, and copied whole.
    """
    if found.error is not None:
        raise PrepareError(
            f"{where}: {file} is not an image {decoder} can decode: {found.error}. `tune` "
            "decodes it with the same Pillow"
        )
    if found.format not in IMAGE_FORMATS:
        raise PrepareError(
            f"{where}: {file} is {found.format!r} to {decoder}, not PNG or JPEG. LiteRT-LM "
            "decodes the picture an application gives it with stb_image, and an image row is "
            "a PNG or a JPEG file (an MPO as its first frame); save it as one of those, in "
            "the format the application will give"
        )
    # An MPO file's later frames are not the picture: its first is, the one
    # Pillow opens and `tune` trains on (`images.MULTI_FRAME_STILL`).
    still = found.format == MULTI_FRAME_STILL and found.frames is not None and found.frames > 1
    if found.frames != 1 and not still:
        raise PrepareError(
            f"{where}: {file} holds {found.frames} frames. An image row is one still "
            "picture; save the frame it means as a file of its own"
        )
    if not found.width or not found.height:
        raise PrepareError(
            f"{where}: {file} is {found.width}x{found.height} pixels, an image with nothing in it"
        )
    if found.sha256 is None or found.format is None:
        raise PrepareError(f"{where}: the image check gave {file} no digest or no format")
    return SplitImage(
        source=file,
        sha256=found.sha256,
        format=found.format,
        width=found.width,
        height=found.height,
        extension=found.extension,
    )


def _image_stats(rows: Sequence[Row], duplicates: int, checker: dict[str, Any]) -> ImageStats:
    unique = {row.image.sha256: row.image for row in rows if row.image is not None}
    formats: dict[str, int] = {}
    for image in unique.values():
        formats[image.format] = formats.get(image.format, 0) + 1
    widths = [image.width for image in unique.values()]
    heights = [image.height for image in unique.values()]
    return ImageStats(
        rows=len(rows),
        files=len(unique),
        duplicate_rows=duplicates,
        formats=formats,
        width={"min": min(widths), "max": max(widths)},
        height={"min": min(heights), "max": max(heights)},
        checker=checker,
    )


def image_rows(
    path: Path, located: Sequence[tuple[int, Path, str, str | None]], inspector: ImageInspector
) -> tuple[list[Row], ImageStats]:
    """Open every image of `located`, refuse what cannot be trained, and make the rows.

    Refused, naming the row: what `_checked_image` refuses, and the same bytes
    given two different labels. The same bytes with the same label is a row
    like any other, counted in `ImageStats.duplicate_rows`.
    """
    files = sorted({file for _, file, _, _ in located})
    by_file, checker, decoder = _inspected(files, inspector)
    first: dict[str, tuple[int, str]] = {}
    duplicates = 0
    rows: list[Row] = []
    for lineno, file, answer, group in located:
        where = f"{path}:{lineno}"
        image = _checked_image(where, file, by_file[file], decoder)
        seen = first.get(image.sha256)
        if seen is None:
            first[image.sha256] = (lineno, answer)
        elif seen[1] != answer:
            raise PrepareError(
                f"{where}: {file} has the same bytes (sha256 {image.sha256}) as line {seen[0]}, "
                f"which is labelled {seen[1]!r}, and this row is labelled {answer!r}. One "
                "picture with two answers teaches neither; keep the row that is right"
            )
        else:
            duplicates += 1
        rows.append(
            Row(
                lineno=lineno,
                prompt="",
                completion=answer,
                target=answer,
                rendered=True,
                image=image,
                group=group,
            )
        )
    return rows, _image_stats(rows, duplicates, checker)


# -- Gemma 4 rows that carry a picture (`llm_images`) ---------------------------

LLM_IMAGE_ROWS_FOR = (
    "rows with an 'image' are read as pictures for --base-model "
    f"{' or '.join(s.model for s in PICTURE_SPECS)} (with the "
    f"prompt and completion) and {EMBEDDING_MODEL} (in place of the prompt)"
)

# A row whose picture the named model does not read is refused, never trained as its text: the
# answer it teaches would be one to a picture the model never sees.
IMAGES_NOT_READ = (
    "{count} row(s) carry an 'image', and {model} is not a model litetune reads pictures for: "
    + LLM_IMAGE_ROWS_FOR
    + ". Trained as their text alone, the rows would teach answers to pictures the model never "
    "sees; drop the 'image' from those rows, or name one of those models"
)

IMAGES_WITHOUT_A_MODEL = (
    "{count} row(s) carry an 'image', and no --base-model was named. " + LLM_IMAGE_ROWS_FOR + ": "
    "pass --base-model, so that the pictures are read, or are left out by a choice that names "
    "the model"
)

# `{model}` is the id named, `{image_model}` the one of its family pictures are read for.
IMAGES_FOR_ANOTHER_ID_OF = (
    "{model} is of {image_model}'s family, and the rows carry an 'image'. litetune reads "
    "pictures for {image_model} itself only, the one checkpoint whose template, processor "
    "and budget this path was built and measured on; pass --base-model {image_model}"
)

IMAGES_FOR_ANOTHER_ID = IMAGES_FOR_ANOTHER_ID_OF.replace("{image_model}", IMAGE_MODEL)

# What a picture split's report says the `image` fields became, by the model read for;
# for one whose picture path came later, the release before it, which left them out
# as prepare then did for any model it did not read pictures for.
LLM_IMAGES_READ_SINCE = {
    "LiquidAI/LFM2.5-VL-450M": (
        "the rows' 'image' fields are read as pictures: for LiquidAI/LFM2.5-VL-450M litetune "
        "0.13.0 and earlier left them out and trained each row as its text"
    ),
    "HuggingFaceTB/SmolVLM2-500M-Video-Instruct": (
        "the rows' 'image' fields are read as pictures: for "
        "HuggingFaceTB/SmolVLM2-500M-Video-Instruct litetune 0.13.0 and earlier left them out "
        "and trained each row as its text"
    ),
    "OpenGVLab/InternVL3-1B-hf": (
        "the rows' 'image' fields are read as pictures: for OpenGVLab/InternVL3-1B-hf litetune "
        "0.13.0 and earlier left them out and trained each row as its text"
    ),
    **{
        model: (
            f"the rows' 'image' fields are read as pictures: for {model} litetune 0.13.2 and "
            "earlier left them out and trained each row as its text"
        )
        for model in (
            "google/gemma-4-E4B-it",
            "google/gemma-4-31B-it",
            "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16",
        )
    },
    # Bolt E2B's rows with a picture were refused, as of Gemma 4 E2B's family.
    "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16": (
        "the rows' 'image' fields are read as pictures: for "
        "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16 litetune 0.13.2 and earlier refused them"
    ),
}

LLM_IMAGES_READ = (
    "the rows' 'image' fields are read as pictures: for " + IMAGE_MODEL + " litetune 0.7.3 and "
    "earlier ignored them and trained each row as its text"
)

# `{picture_tokens}` and `{vision_tokens}` are the spec's, `{markers}` its marker count in
# words (`llm_image_lengths`).
LLM_IMAGE_LENGTHS_OF = (
    "each row with a picture is measured as its text plus {picture_tokens} tokens, the most a "
    "picture becomes ({vision_tokens} soft tokens and the {markers} markers around them); `tune` "
    "counts the real number with the processor and refuses a row over --max-seq-length"
)

_MARKER_WORDS = {2: "two", 3: "three"}

LLM_IMAGE_LENGTHS = LLM_IMAGE_LENGTHS_OF.format(
    picture_tokens=GEMMA4_E2B.picture_tokens,
    vision_tokens=GEMMA4_E2B.vision_tokens,
    markers=_MARKER_WORDS[GEMMA4_E2B.marker_tokens],
)


def llm_images_read(spec: PictureSpec) -> str:
    """The limitation a picture split's report says the `image` fields became."""
    return LLM_IMAGES_READ_SINCE.get(spec.model, LLM_IMAGES_READ)


def llm_image_lengths(spec: PictureSpec) -> str:
    """The limitation that says how a row with a picture is measured, for `spec`'s model."""
    return LLM_IMAGE_LENGTHS_OF.format(
        picture_tokens=spec.picture_tokens,
        vision_tokens=spec.vision_tokens,
        markers=_MARKER_WORDS[spec.marker_tokens],
    )


def llm_image_rows(
    path: Path,
    objects: Sequence[tuple[int, dict[str, Any]]],
    rows: Sequence[Row],
    inspector: ImageInspector,
    spec: PictureSpec = GEMMA4_E2B,
) -> tuple[list[Row], ImageStats]:
    """`locate_llm_images`, then `open_llm_images`: the rows with their pictures."""
    return open_llm_images(path, rows, locate_llm_images(path, objects, rows, spec), inspector)


def locate_llm_images(
    path: Path,
    objects: Sequence[tuple[int, dict[str, Any]]],
    rows: Sequence[Row],
    spec: PictureSpec = GEMMA4_E2B,
) -> list[Path]:
    """Gemma 4 rows with their pictures: each opened, refused if it cannot be trained.

    `rows` are `_rows_from(objects)`, in the same order. Refused, naming the row:
    a file mixing rows with a picture and rows without, an `image` that is not
    the path of one file (a list asks for several pictures, which this path does
    not train), a file that is not there, a row whose target is a tool call, and
    whatever `_checked_image` refuses. One picture under several rows is a row
    each, as the rows say.
    """
    with_image = [lineno for lineno, obj in objects if has_image(obj)]
    if len(with_image) != len(objects):
        without = next(lineno for lineno, obj in objects if not has_image(obj))
        raise PrepareError(
            f"{path}:{without}: this row gives no picture, and line {with_image[0]} does. A rows "
            "file for pictures gives one in every row; put the text rows in a file of their own"
        )
    located: list[Path] = []
    for (lineno, obj), row in zip(objects, rows, strict=True):
        where = f"{path}:{lineno}"
        value = obj["image"]
        if isinstance(value, list):
            raise PrepareError(
                f"{where}: 'image' gives {len(value)} pictures. A row here is one picture and "
                f"one text; litetune has not trained {spec.name} on several pictures in one turn"
            )
        if not isinstance(value, str) or not value.strip():
            raise PrepareError(
                f"{where}: 'image' must be the path of an image file, relative to "
                f"{path.parent} or absolute; got {json.dumps(value)}"
            )
        if isinstance(row.target, ToolCall):
            raise PrepareError(
                f"{where}: this row's target is a tool call, and it gives a picture. litetune "
                f"trains {spec.name} on pictures with text answers only"
            )
        file = _image_path(path, value)
        if not file.exists():
            raise PrepareError(f"{where}: the image {value!r} does not exist (read as {file})")
        if not file.is_file():
            raise PrepareError(
                f"{where}: the image {value!r} is not a regular file (read as {file})"
            )
        located.append(file)
    return located


def open_llm_images(
    path: Path, rows: Sequence[Row], located: Sequence[Path], inspector: ImageInspector
) -> tuple[list[Row], ImageStats]:
    """Open each located picture, refuse what `_checked_image` refuses, and give rows theirs.

    This is the step that provisions an environment, so it comes after every
    refusal the rows file alone can give (`locate_llm_images`) and the length
    check.
    """
    files = sorted(set(located))
    by_file, checker, decoder = _inspected(files, inspector)
    out = [
        replace(
            row,
            image=_checked_image(f"{path}:{row.lineno}", file, by_file[file], decoder),
            image_with_prompt=True,
        )
        for row, file in zip(rows, located, strict=True)
    ]
    return out, _image_stats(out, 0, checker)


# -- Gemma 4 rows that carry an audio clip (`llm_audio`) -----------------------

LLM_AUDIO_ROWS_FOR = "rows with an 'audio' are read as audio clips for --base-model " + " or ".join(
    s.model for s in AUDIO_SPECS
)

# As `IMAGES_NOT_READ`, for clips: every model, an embedding model's included.
AUDIO_NOT_READ = (
    "{count} row(s) carry an 'audio', and {model} is not a model litetune trains on audio "
    "clips: "
    + LLM_AUDIO_ROWS_FOR
    + ". Trained as their text alone, the rows would teach answers to clips the model never "
    "hears; drop the 'audio' from those rows, or name one of those models"
)

AUDIO_WITHOUT_A_MODEL = (
    "{count} row(s) carry an 'audio', and no --base-model was named. " + LLM_AUDIO_ROWS_FOR + ": "
    "pass --base-model, so that the clips are read, or are left out by a choice that names the "
    "model"
)

# `{model}` is the id named, `{audio_model}` the one of its family audio clips are read for.
AUDIO_FOR_ANOTHER_ID_OF = (
    "{model} is of {audio_model}'s family, and the rows carry an 'audio'. litetune reads "
    "audio clips for {audio_model} itself only, the one checkpoint whose template, "
    "processor and audio tower this path was built and measured on; pass --base-model "
    "{audio_model}"
)

AUDIO_FOR_ANOTHER_ID = AUDIO_FOR_ANOTHER_ID_OF.replace("{audio_model}", AUDIO_MODEL)


LLM_AUDIO_READ = (
    "the rows' 'audio' fields are read as audio clips: for " + AUDIO_MODEL + " litetune 0.10.4 "
    "and earlier ignored them and trained each row as its text"
)


def llm_audio_read(model: str) -> str:
    """The limitation an audio split's report says the `audio` fields became, for `model`'s
    spec: Gemma 4 E2B's since 0.10.5, the others' since 0.13.3."""
    if model.casefold() == AUDIO_MODEL.casefold():
        return LLM_AUDIO_READ
    if model.casefold() == "nvidia/nvidia-nemotron-3.5-bolt-e2b-bf16":
        # 0.13.2 and earlier refused Bolt E2B's audio rows (`AUDIO_FOR_ANOTHER_ID`): its family was
        # in the audio families, its model was not the audio model.
        return (
            f"the rows' 'audio' fields are read as audio clips: for {model} litetune 0.13.2 and "
            "earlier refused them"
        )
    return (
        f"the rows' 'audio' fields are read as audio clips: for {model} litetune 0.13.2 and "
        "earlier ignored them and trained each row as its text"
    )


LLM_AUDIO_LENGTHS = (
    f"each row with an audio clip is measured as its text plus {CLIP_TOKENS} tokens, the most a "
    f"clip becomes ({MAX_AUDIO_TOKENS} soft tokens and the two markers around them); `tune` "
    "counts the real number with the processor and refuses a row over --max-seq-length"
)

SOFT_TOKENS_DIFFER = (
    "{count} of the {files} clips are of a length at which the reference's processor and "
    "LiteRT-LM 0.20.0 give a different number of soft tokens, one apart, so the model is trained "
    "on one count and the bundle hears the clip as the other. Each side's count is read from its "
    "source (`llm_audio.reference_tokens`, `llm_audio.runtime_tokens`), not measured, and the "
    "runtime does not report its count"
)


@dataclass
class AudioStats:
    """What the audio clips of a Gemma 4 split are."""

    rows: int
    files: int
    seconds: dict[str, float]
    # Distinct clips whose soft-token count differs between the reference's
    # processor and LiteRT-LM (`llm_audio.reference_tokens`, `runtime_tokens`).
    soft_tokens_differ: int
    # The split's audio directory, once written.
    path: Path | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "rows": self.rows,
            "files": self.files,
            "seconds": self.seconds,
            "soft_tokens_differ": self.soft_tokens_differ,
            "reader": "Python wave",
            "path": str(self.path) if self.path is not None else None,
        }


def _audio_stats(rows: Sequence[Row]) -> AudioStats:
    unique = {row.audio.sha256: row.audio for row in rows if row.audio is not None}
    seconds = [clip.seconds for clip in unique.values()]
    return AudioStats(
        rows=len(rows),
        files=len(unique),
        seconds={"min": min(seconds), "max": max(seconds)},
        soft_tokens_differ=sum(
            1
            for clip in unique.values()
            if reference_tokens(clip.samples) != runtime_tokens(clip.samples)
        ),
    )


def refuse_mixed_media(path: Path, objects: Sequence[tuple[int, dict[str, Any]]]) -> None:
    """Refuse, naming the row, a row giving both a picture and a clip, or a file of both kinds.

    Called for the one model that reads both, before either is read, with the
    rule `llm_images.split_media` holds `tune` and `verify` to
    (`llm_images.media_mix_problem`).
    """
    mixed = media_mix_problem(objects, FAMILY_MEDIA)
    if mixed is not None:
        raise PrepareError(f"{path}:{mixed[0]}: {mixed[1]}")


def locate_llm_audio(
    path: Path,
    objects: Sequence[tuple[int, dict[str, Any]]],
    rows: Sequence[Row],
) -> list[SplitClip]:
    """Gemma 4 rows' audio clips, each read with `llm_audio.read_clip` and refused if it cannot
    be trained.

    `rows` are `_rows_from(objects)`, in the same order. Refused, naming the row:
    a file mixing rows with a clip and rows without, an `audio` that is not the
    path of one file (a list asks for several clips, which this path does not
    train), a file that is not there or not a regular file, a row whose target
    is a tool call, and whatever `read_clip` refuses. The clips are read here,
    with the standard library: nothing is provisioned for them. One clip under
    several rows is a row each, as the rows say, and one file in the split.
    """
    with_audio = [lineno for lineno, obj in objects if has_audio(obj)]
    if len(with_audio) != len(objects):
        without = next(lineno for lineno, obj in objects if not has_audio(obj))
        raise PrepareError(
            f"{path}:{without}: this row gives no audio clip, and line {with_audio[0]} does. A "
            "rows file for audio gives a clip in every row; put the text rows in a file of their "
            "own"
        )
    read: dict[Path, SplitClip] = {}
    located: list[SplitClip] = []
    for (lineno, obj), row in zip(objects, rows, strict=True):
        where = f"{path}:{lineno}"
        value = obj["audio"]
        if isinstance(value, list):
            raise PrepareError(
                f"{where}: 'audio' gives {len(value)} clips. A row here is one text and one clip; "
                "litetune has not trained Gemma 4 on several audio clips in one turn"
            )
        if not isinstance(value, str) or not value.strip():
            raise PrepareError(
                f"{where}: 'audio' must be the path of a WAV file, relative to {path.parent} or "
                f"absolute; got {json.dumps(value)}"
            )
        if isinstance(row.target, ToolCall):
            raise PrepareError(
                f"{where}: this row's target is a tool call, and it gives an audio clip. "
                "litetune trains Gemma 4 on audio clips with text answers only"
            )
        file = _image_path(path, value)
        if not file.exists():
            raise PrepareError(f"{where}: the audio {value!r} does not exist (read as {file})")
        if not file.is_file():
            raise PrepareError(
                f"{where}: the audio {value!r} is not a regular file (read as {file})"
            )
        if file not in read:
            try:
                facts = read_clip(file)
                digest = sha256_hex(file)
            except OSError as exc:
                raise PrepareError(f"{where}: {file} could not be read: {exc}") from exc
            if facts.error is not None:
                raise PrepareError(f"{where}: {file} is not a clip litetune trains: {facts.error}")
            if facts.samples is None or facts.sample_rate is None:
                raise PrepareError(f"{where}: reading {file} gave no length or no sampling rate")
            read[file] = SplitClip(file, digest, facts.samples, facts.sample_rate)
        located.append(read[file])
    return located


# -- rows that carry a video (`llm_video`) -------------------------------------

LLM_VIDEO_ROWS_FOR = "rows with a 'video' are read as videos for --base-model " + " or ".join(
    s.model for s in VIDEO_SPECS
)

# As `IMAGES_NOT_READ`, for videos.
VIDEO_NOT_READ = (
    "{count} row(s) carry a 'video', and {model} is not a model litetune reads videos for: "
    + LLM_VIDEO_ROWS_FOR
    + ". Trained as their text alone, the rows would teach answers to videos the model never "
    "sees; drop the 'video' from those rows, or name one of those models"
)

# For a family whose checkpoints take video and that litetune does not train on it, with why
# (`llm_video.VIDEO_NOT_BUILT`).
VIDEO_NOT_BUILT_FOR = (
    "{count} row(s) carry a 'video', and litetune does not train {model} on video: {reason}. "
    "Drop the 'video' from those rows, or name one of these: " + LLM_VIDEO_ROWS_FOR
)

VIDEO_WITHOUT_A_MODEL = (
    "{count} row(s) carry a 'video', and no --base-model was named. " + LLM_VIDEO_ROWS_FOR + ": "
    "pass --base-model, so that the videos are read, or are left out by a choice that names the "
    "model"
)

# What a video row's measured length is (`LengthStats.measures`).
VIDEO_LENGTH = (
    "the user turn as the checkpoint's own processor expands it (the video's frames and text, "
    "then the prompt), the completion as tune gives it, plus sequence_overhead_tokens"
)

VIDEO_OVER_BUDGET = (
    "{where}: this row is {total} tokens with its video, over the {cache} tokens "
    "{model}'s video is built for (`llm_video.VideoSpec.cache_length`, the cache a bundle holds "
    "it in): its {frames} frames and their text with the prompt are {user} tokens, the answer "
    "{completion}, and the ending tune appends {overhead} (`SEQUENCE_OVERHEAD_TOKENS`). "
    "Truncating it would drop the supervised span; ask about a shorter clip, or give a shorter "
    "answer{more}"
)

LLM_VIDEO_READ = (
    "the rows' 'video' fields are read as videos: each clip is decoded once with the "
    "checkpoint's own sampler and written as pictures with the text between them "
    "({recipe}, `llm_video.FRAMES_SCRIPT`), proved to give the input ids of the checkpoint's "
    "own video path"
)


@dataclass
class VideoStats:
    """What the videos of a split are."""

    rows: int
    clips: int
    frames: int
    seconds: dict[str, float]
    # The bytes of every manifest and frame the split holds under `video/`.
    bytes: int
    recipe: str
    decoder: dict[str, Any]
    # The largest pixel difference any clip's proof recorded.
    pixel_max_abs_diff: float
    # The split's video directory, once written.
    path: Path | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "rows": self.rows,
            "clips": self.clips,
            "frames": self.frames,
            "seconds": self.seconds,
            "bytes": self.bytes,
            "recipe": self.recipe,
            "decoder": self.decoder,
            "pixel_max_abs_diff": self.pixel_max_abs_diff,
            "path": str(self.path) if self.path is not None else None,
        }


def refuse_video_rows(model: str | None, objects: Sequence[tuple[int, dict[str, Any]]]) -> None:
    """Refuse rows with a video for a model without a `VideoSpec`, before anything else is read
    of them: `VIDEO_WITHOUT_A_MODEL`, `VIDEO_NOT_BUILT_FOR` for a family that table names, and
    otherwise `VIDEO_NOT_READ`."""
    count = sum(1 for _, obj in objects if has_video(obj))
    if not count or video_spec_for(model) is not None:
        return
    if model is None:
        raise PrepareError(VIDEO_WITHOUT_A_MODEL.format(count=count))
    family = _family_of(model)
    if family is not None and family in VIDEO_NOT_BUILT:
        raise PrepareError(
            VIDEO_NOT_BUILT_FOR.format(count=count, model=model, reason=VIDEO_NOT_BUILT[family])
        )
    raise PrepareError(VIDEO_NOT_READ.format(count=count, model=model))


def locate_llm_videos(
    path: Path,
    objects: Sequence[tuple[int, dict[str, Any]]],
    rows: Sequence[Row],
    spec: VideoSpec,
) -> list[Path]:
    """Each row's clip, located; refused, naming the row, if it cannot be trained.

    `rows` are `_rows_from(objects)`, in the same order. Refused: a file mixing rows with a
    video and rows without, a `video` that is not the path of one file (a list asks for
    several clips, which this path does not train), a row whose target is a tool call, and a
    file that is not there or not a regular file. The path is read as an `image`'s is.
    """
    name = spec.picture.name
    with_video = [lineno for lineno, obj in objects if has_video(obj)]
    if len(with_video) != len(objects):
        without = next(lineno for lineno, obj in objects if not has_video(obj))
        raise PrepareError(
            f"{path}:{without}: this row gives no video, and line {with_video[0]} does. A rows "
            "file for videos gives one in every row; put the text rows in a file of their own"
        )
    located: list[Path] = []
    for (lineno, obj), row in zip(objects, rows, strict=True):
        where = f"{path}:{lineno}"
        value = obj["video"]
        if isinstance(value, list):
            raise PrepareError(
                f"{where}: 'video' gives {len(value)} clips. A row here is one video and one "
                f"text; litetune has not trained {name} on several videos in one turn"
            )
        if not isinstance(value, str) or not value.strip():
            raise PrepareError(
                f"{where}: 'video' must be the path of a video file, relative to "
                f"{path.parent} or absolute; got {json.dumps(value)}"
            )
        if isinstance(row.target, ToolCall):
            raise PrepareError(
                f"{where}: this row's target is a tool call, and it gives a video. litetune "
                f"trains {name} on videos with text answers only"
            )
        file = _image_path(path, value)
        if not file.exists():
            raise PrepareError(f"{where}: the video {value!r} does not exist (read as {file})")
        if not file.is_file():
            raise PrepareError(
                f"{where}: the video {value!r} is not a regular file (read as {file})"
            )
        located.append(file)
    return located


def _clip_requests(
    path: Path, rows: Sequence[Row], located: Sequence[Path]
) -> tuple[list[ClipRequest], list[str], dict[str, int]]:
    """One request per distinct clip, by its bytes, with the turns its rows ask; per row its
    clip's sha256; and each clip's size. Two paths to the same bytes are one clip."""
    digests: dict[Path, str] = {}
    sizes: dict[str, int] = {}
    turns: dict[str, list[tuple[str, str]]] = {}
    sources: dict[str, Path] = {}
    first: dict[str, str] = {}
    per_row: list[str] = []
    for row, file in zip(rows, located, strict=True):
        if file not in digests:
            try:
                with file.open("rb") as handle:
                    head = handle.read(CONTAINER_HEAD)
                    size = file.stat().st_size
                digests[file] = sha256_hex(file)
                sizes[digests[file]] = size
            except OSError as exc:
                raise PrepareError(f"{path}:{row.lineno}: {file} could not be read: {exc}") from exc
            if (problem := container_problem(head, size)) is not None:
                raise PrepareError(f"{path}:{row.lineno}: the video {file} {problem}")
        sha = digests[file]
        sources.setdefault(sha, file)
        first.setdefault(sha, f"{path}:{row.lineno}")
        asked = turns.setdefault(sha, [])
        if (row.prompt, row.completion) not in asked:
            asked.append((row.prompt, row.completion))
        per_row.append(sha)
    requests = [
        ClipRequest(sources[sha], sha, tuple(asked), where=first[sha])
        for sha, asked in turns.items()
    ]
    return requests, per_row, sizes


def open_llm_videos(
    path: Path,
    rows: Sequence[Row],
    located: Sequence[Path],
    spec: VideoSpec,
    decoder: VideoDecoder,
    staging: Path,
) -> tuple[list[Row], VideoStats, list[str], list[tuple[int, int]]]:
    """Decode each distinct clip into `staging/video/`, refuse what cannot be trained, and give
    rows theirs.

    Refused, naming the first row of the clip: a clip the processor could not read (its own
    error), a proof whose input ids are unequal, whose pixel values differ by more than the
    spec allows or whose token count does not give the proof's ids, and a row over
    `VIDEO_OVER_BUDGET`. Returns the rows, the stats, the files written relative to the split,
    and per row its (user, completion) tokens.
    """
    requests, per_row, sizes = _clip_requests(path, rows, located)
    out = staging / VIDEO_DIR
    try:
        found = decoder.decode(requests, spec, out)
    except VideoCheckUnavailable as exc:
        raise PrepareError(
            f"the videos could not be decoded, so no split was written: {exc}"
        ) from exc
    if len(found) != len(requests):
        raise PrepareError(
            f"the video decoder answered for {len(found)} of {len(requests)} clips; a split "
            "cannot be written from a partial answer"
        )
    by_sha = {r.sha256: (r, f) for r, f in zip(requests, found, strict=True)}
    first_line: dict[str, int] = {}
    for row, sha in zip(rows, per_row, strict=True):
        first_line.setdefault(sha, row.lineno)
    for request, facts in zip(requests, found, strict=True):
        _refuse_unproven(f"{path}:{first_line[request.sha256]}", request, facts, spec)
    videos: dict[str, SplitVideo] = {}
    files: set[str] = set()
    for request, facts in zip(requests, found, strict=True):
        manifest = str(facts.manifest)
        files.add(f"{VIDEO_DIR}/{manifest}")
        files.update(f"{VIDEO_DIR}/{frame}" for frame in facts.frames)
        videos[request.sha256] = SplitVideo(
            source=request.source,
            source_sha256=request.sha256,
            source_bytes=sizes[request.sha256],
            manifest_sha256=str(facts.manifest_sha256),
            frames=tuple(f"{VIDEO_DIR}/{frame}" for frame in facts.frames),
            seconds=float(facts.seconds or 0.0),
        )
    tokens: list[tuple[int, int]] = []
    over: list[tuple[Row, str, int, int, int]] = []
    out_rows: list[Row] = []
    for row, sha in zip(rows, per_row, strict=True):
        request, facts = by_sha[sha]
        user, completion = facts.tokens[request.turns.index((row.prompt, row.completion))]
        tokens.append((user, completion))
        total = user + completion + SEQUENCE_OVERHEAD_TOKENS
        if total > spec.cache_length:
            over.append((row, sha, total, user, completion))
        out_rows.append(replace(row, video=videos[sha]))
    if over:
        row, sha, total, user, completion = over[0]
        more = f". {len(over) - 1} more row(s) are over it too" if len(over) > 1 else ""
        raise PrepareError(
            VIDEO_OVER_BUDGET.format(
                where=f"{path}:{row.lineno}",
                total=total,
                cache=spec.cache_length,
                model=spec.model,
                frames=len(videos[sha].frames),
                user=user,
                completion=completion,
                overhead=SEQUENCE_OVERHEAD_TOKENS,
                more=more,
            )
        )
    seconds = [v.seconds for v in videos.values()]
    stats = VideoStats(
        rows=len(out_rows),
        clips=len(videos),
        frames=sum(1 for f in files if f.startswith(f"{VIDEO_DIR}/frames/")),
        seconds={"min": min(seconds), "max": max(seconds), "total": sum(seconds)},
        bytes=sum((staging / f).stat().st_size for f in files),
        recipe=spec.recipe,
        decoder=decoder.describe(),
        pixel_max_abs_diff=max(float(f.proof.get("pixel_max_abs_diff") or 0.0) for f in found),
    )
    return out_rows, stats, sorted(files), tokens


def _refuse_unproven(where: str, request: ClipRequest, facts: ClipFacts, spec: VideoSpec) -> None:
    """Refuse a clip, naming its first row, that cannot be trained as frames: an error from the
    checkpoint's processor, or a proof that does not hold."""
    clip = request.source
    if facts.error is not None:
        raise PrepareError(
            f"{where}: {clip} could not be read by {spec.model}'s own processor: {facts.error}"
        )
    proof = facts.proof
    if not facts.proven:
        raise PrepareError(
            f"{where}: {clip}'s frames and text do not give the input ids of {spec.model}'s own "
            f"video path ({spec.recipe}), so training on them would not train what the "
            f"checkpoint sees of this video: {dict(proof)}"
        )
    diff = proof.get("pixel_max_abs_diff")
    # NaN compares false with any tolerance: a difference that is not a finite number is not
    # one within it.
    if (
        not isinstance(diff, int | float)
        or isinstance(diff, bool)
        or not math.isfinite(diff)
        or diff > spec.pixel_tolerance
    ):
        raise PrepareError(
            f"{where}: {clip}'s frames as pictures give pixel values that differ from "
            f"{spec.model}'s own video path by {diff!r}, more than the {spec.pixel_tolerance} "
            f"its spec allows ({spec.recipe}): {dict(proof)}"
        )
    if proof.get("counted_equal") is not True:
        raise PrepareError(
            f"{where}: {clip}'s turn, counted with the tokenizer alone, does not give the ids "
            f"of {spec.model}'s processor, so its rows' lengths cannot be read: {dict(proof)}"
        )


def video_lengths(
    rows: Sequence[Row],
    tokens: Sequence[tuple[int, int]],
    context_length: int,
    counter: dict[str, Any],
) -> LengthStats:
    """The video rows' lengths, as the checkpoint's processor counted them (`VIDEO_LENGTH`),
    against `context_length`."""
    prompts = [user for user, _ in tokens]
    completions = [completion for _, completion in tokens]
    totals = [p + c + SEQUENCE_OVERHEAD_TOKENS for p, c in tokens]
    return LengthStats(
        n=len(rows),
        context_length=context_length,
        counter=counter,
        prompt=_summary(prompts),
        completion=_summary(completions),
        total=_summary(totals),
        supervised_tokens=sum(completions),
        total_tokens=sum(totals),
        over_length=tuple(
            OverLength(lineno=row.lineno, tokens=total, prompt_tokens=p, completion_tokens=c)
            for row, total, (p, c) in zip(rows, totals, tokens, strict=True)
            if total > context_length
        ),
        measures=VIDEO_LENGTH,
    )


SPECIALS_UNCHECKED = (
    "the tokenizer could not be asked which special tokens the decision's prompts hold ({why}), "
    "so only litetune's own list of control text (`decisions.CONTROL_TEXT`) was checked, and a "
    "special token the tokenizer has beyond it would reach the model as a control id"
)


def refuse_tokenizer_specials(
    rows: Sequence[Row], path: Path, counter: TokenCounter, result: PrepareResult
) -> None:
    """Refuse a decision row whose prompt or answer holds one of the tokenizer's special tokens.

    The authoritative check, where a tokenizer is in hand: `decisions.CONTROL_TEXT`
    is a hand list, the fallback for `tune` and `verify` and for a `prepare` run
    without --tokenizer, and a tokenizer has specials it does not hold (Qwen
    3.5's `<|audio_start|>`, `<|audio_pad|>`, `<tts_pad>`: special in
    Qwen/Qwen3.5-0.8B's tokenizer_config.json at 2fc0636). A rendered decision
    prompt holds no special token of its own -- the chat template adds them
    later -- so one here came from a state, the question or an option, and
    would reach the model as a control id rather than as the text written.
    Records a limitation, rather than refusing, when the tokenizer cannot answer.
    """
    texts = [*(row.prompt for row in rows), *(row.completion for row in rows)]
    try:
        found = counter.first_special(texts)
    except TokenCountUnavailable as exc:
        logger.warning("could not ask the tokenizer for special tokens: %s", exc)
        result.limitation(SPECIALS_UNCHECKED.format(why=exc))
        return
    if len(found) != len(texts):
        raise PrepareError(
            f"the tokenizer answered for {len(found)} of {len(texts)} texts; which special "
            "tokens the decision's rows hold cannot be checked on a partial answer"
        )
    for i, token in enumerate(found):
        if token is None:
            continue
        row = rows[i % len(rows)]
        where = "prompt" if i < len(rows) else "answer"
        raise PrepareError(
            f"{path}:{row.lineno}: the decision {where} holds {token!r}, which the tokenizer "
            f"{counter.describe().get('tokenizer')!r} reads as a special token, so the model "
            "would be handed a control id where the text says something else. Remove it from "
            "the state, the question or the option"
        )


def _count_by_option(decision: Decision, rows: Sequence[Row]) -> dict[str, int]:
    counts = dict.fromkeys(decision.ids, 0)
    for row in rows:
        counts[row.completion] += 1
    return counts


@dataclass
class DecisionProfile:
    """What a decision split asks, and how its rows fall across the options."""

    decision: Decision
    # The `--questions` file and the digest of its bytes; both `None` when the
    # decision was inferred from the labels.
    questions: Path | None
    questions_sha256: str | None
    rows: dict[str, int]
    train: dict[str, int] | None = None
    calibration: dict[str, int] | None = None
    heldout: dict[str, int] | None = None
    # `decision.json`, once a split has been written beside it.
    path: Path | None = None

    @property
    def untrained(self) -> tuple[str, ...]:
        if self.train is None:
            return ()
        return tuple(option for option, n in self.train.items() if n == 0)

    def as_dict(self) -> dict[str, Any]:
        return {
            "source": "questions" if self.questions is not None else "labels",
            "questions": str(self.questions) if self.questions is not None else None,
            "questions_sha256": self.questions_sha256,
            "decision": self.decision.as_dict(),
            "decision_sha256": self.decision.digest(),
            "decision_path": str(self.path) if self.path is not None else None,
            "rows_per_option": {
                option: {
                    "all": n,
                    "train": self.train[option] if self.train is not None else None,
                    "calibration": (
                        self.calibration[option] if self.calibration is not None else None
                    ),
                    "heldout": self.heldout[option] if self.heldout is not None else None,
                }
                for option, n in self.rows.items()
            },
            "untrained_options": list(self.untrained),
        }


# ---------------------------------------------------------------------------
# The split, keyed by content
# ---------------------------------------------------------------------------


def _bare_digest(digest: str) -> str:
    """`sha256:<hex>` to `<hex>`, which is the form a spec field takes."""
    return digest.split(":", 1)[-1]


def split_seed(content_sha256: str, seed: int) -> int:
    """The permutation's seed: the data's content and the declared seed, nothing else.

    Derived explicitly rather than by handing a string to `random.seed`, so that
    the value in the report is reproducible from the two inputs by anyone
    holding this file, in any Python.
    """
    payload = f"{_bare_digest(content_sha256)}:{seed}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _permutation(n: int, seed: int) -> list[int]:
    """A Fisher-Yates shuffle over an explicit LCG.

    `random.Random` would do, and its string seeding is stable; this is spelled
    out because the split assignment is part of the result and a reader has to
    be able to reproduce it without trusting the standard library's internals to
    hold still across versions.
    """
    # glibc's constants. Any full-period LCG works here; the requirement is that
    # the recipe is written down, not that it is a good generator.
    modulus = 2**48
    state = seed % modulus
    order = list(range(n))
    for i in range(n - 1, 0, -1):
        state = (25214903917 * state + 11) % modulus
        j = (state >> 16) % (i + 1)
        order[i], order[j] = order[j], order[i]
    return order


def heldout_size_for(n: int, fraction: float, requested: int | None = None) -> int:
    """How many rows are held out. At least one, and never all of them."""
    size = requested if requested is not None else round(n * fraction)
    return max(1, min(int(size), n - 1)) if n >= 2 else 0


def split_rows(
    rows: Sequence[Row], content_sha256: str, seed: int, heldout: int
) -> tuple[list[Row], list[Row]]:
    """Split deterministically. Same content and seed, same two sets, any machine."""
    order = _permutation(len(rows), split_seed(content_sha256, seed))
    held = {order[i] for i in range(heldout)}
    return (
        [row for i, row in enumerate(rows) if i not in held],
        [row for i, row in enumerate(rows) if i in held],
    )


def calibration_size_for(
    n: int, heldout: int, fraction: float, requested: int | None = None
) -> int:
    """How many rows a decision split sets aside for calibration. At least one, never all."""
    size = requested if requested is not None else round(n * fraction)
    return max(1, min(int(size), n - heldout - 1)) if n - heldout >= 2 else 0


def split_calibration(
    rows: Sequence[Row], content_sha256: str, seed: int, heldout: int, calibration: int
) -> tuple[list[Row], list[Row]]:
    """The training rows `split_rows` leaves, divided into training and calibration.

    The calibration rows are the next `calibration` places of the same
    permutation, so the held-out set is the one `split_rows` gives for the same
    content, seed and size.
    """
    order = _permutation(len(rows), split_seed(content_sha256, seed))
    held = {order[i] for i in range(heldout)}
    aside = {order[i] for i in range(heldout, heldout + calibration)}
    return (
        [row for i, row in enumerate(rows) if i not in held and i not in aside],
        [row for i, row in enumerate(rows) if i in aside],
    )


def split_grouped(
    rows: Sequence[Row],
    groups: Sequence[str],
    content_sha256: str,
    seed: int,
    heldout: int,
    calibration: int,
) -> tuple[list[Row], list[Row], list[Row]] | None:
    """(training, calibration, held-out) rows, the rows of one group never in two of them.

    `groups[i]` is row i's group. The groups, in the order of their first row,
    are permuted as `split_rows` permutes rows; the held-out split takes whole
    groups from the front until it holds at least `heldout` rows, calibration
    the next ones until it holds `calibration`, and at least one group is left
    for training; past its first group, the held-out split stops short of the
    group calibration would need, so calibration gets one whenever there are
    three groups. When every group is one row this is the split `split_rows`
    and `split_calibration` give. `None` when there are fewer than two groups.
    """
    order_of: dict[str, int] = {}
    for group in groups:
        order_of.setdefault(group, len(order_of))
    if len(order_of) < 2:
        return None
    members: list[list[int]] = [[] for _ in order_of]
    for i, group in enumerate(groups):
        members[order_of[group]].append(i)
    order = _permutation(len(members), split_seed(content_sha256, seed))
    taken: list[set[int]] = []
    place = 0
    for wanted, spare in ((heldout, 1 if calibration else 0), (calibration, 0)):
        part: set[int] = set()
        # Training keeps a group; past its first, the held-out split also leaves
        # one for calibration when calibration rows are asked for.
        while len(part) < wanted and place < len(order) - 1 - (spare if part else 0):
            part.update(members[order[place]])
            place += 1
        taken.append(part)
    held, aside = taken
    return (
        [row for i, row in enumerate(rows) if i not in held and i not in aside],
        [row for i, row in enumerate(rows) if i in aside],
        [row for i, row in enumerate(rows) if i in held],
    )


def _group_key(row: Row) -> str:
    """What places a split group when groups are supplied: the row's own, not its file's."""
    if row.group is not None:
        return f"group:{row.group}"
    if row.image is not None:
        return f"picture:{row.image.sha256}"
    if row.audio is not None:
        return f"clip:{row.audio.sha256}"
    return f"row:{row.prompt}\x00{row.completion}"


def split_grouped_by_key(
    rows: Sequence[Row], groups: Sequence[str], seed: int, heldout: int, calibration: int
) -> tuple[list[Row], list[Row], list[Row], list[str]] | None:
    """(training, calibration, held-out) rows, each split group placed by its key and the seed,
    and the keys of the groups placed otherwise.

    `split_grouped` permutes the groups by the file's content, so a group two
    rows files share lands on either side in each. Here a group's place depends
    on its key alone -- the smallest supplied `group` among its rows, else the
    smallest picture digest, else the row itself (`_group_key`) -- so every
    rows file prepared with one seed puts a shared group in the same split,
    which `tune --tasks` requires. A group whose key draws below
    `heldout / len(rows)` is held out, below `(heldout + calibration) /
    len(rows)` set aside, otherwise trained on, so the sizes are near what was
    asked rather than exact. Training keeps the group that drew highest, and an
    empty requested split takes the lowest-drawing group another split can
    spare; those groups are placed by the other groups of this file, not by
    their key alone, so they are returned for the caller to say so. `None` when
    there are fewer than two groups.
    """
    key_of: dict[str, str] = {}
    for row, group in zip(rows, groups, strict=True):
        key = _group_key(row)
        if group not in key_of or key < key_of[group]:
            key_of[group] = key
    if len(key_of) < 2:
        return None

    def draw(group: str) -> float:
        payload = f"{key_of[group]}:{seed}".encode()
        return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") / 2**64

    order = sorted(key_of, key=lambda group: (draw(group), key_of[group]))
    held_below = heldout / len(rows)
    aside_below = (heldout + calibration) / len(rows)
    held = {group for group in order if draw(group) < held_below}
    aside = {group for group in order if held_below <= draw(group) < aside_below}
    natural = {group: "held" if group in held else "aside" if group in aside else "train"
               for group in order}  # fmt: skip
    held.discard(order[-1])
    aside.discard(order[-1])

    def spare(*sources: set[str]) -> str | None:
        # The lowest-drawing group, other than training's last, whose split keeps one.
        for group in order[:-1]:
            if group not in held | aside:
                return group
            for source in sources:
                if group in source and len(source) > 1:
                    return group
        return None

    if heldout and not held and (filler := spare(aside)) is not None:
        aside.discard(filler)
        held.add(filler)
    if calibration and not aside and (filler := spare(held)) is not None:
        held.discard(filler)
        aside.add(filler)
    placed = held | aside
    moved = sorted(
        key_of[group]
        for group in order
        if natural[group] != ("held" if group in held else "aside" if group in aside else "train")
    )
    return (
        [row for row, group in zip(rows, groups, strict=True) if group not in placed],
        [row for row, group in zip(rows, groups, strict=True) if group in aside],
        [row for row, group in zip(rows, groups, strict=True) if group in held],
        moved,
    )


def content_key(row: Row) -> str:
    """What makes two rows one example to a split: the prompt, and the picture or clip.

    The prompt with its whitespace collapsed, as the exact-text scorer compares
    text (`metrics.collapse_whitespace`): a row repeated with another space in
    it is the same question to the model, and one copy trained on and the other
    held out scores memory, not the task.
    """
    media = row.image.sha256 if row.image is not None else ""
    if row.audio is not None:
        media = row.audio.sha256
    if row.video is not None:
        media = row.video.sha256
    return f"{media}\x00{collapse_whitespace(row.prompt)}"


def _trained_answer(row: Row) -> str:
    """What `tune` trains for a row: its completion -- the target's rendering where the row
    gave none -- whitespace collapsed as the exact-text scorer compares text."""
    return collapse_whitespace(row.completion)


@dataclass(frozen=True)
class DuplicateProfile:
    """Rows that are one example to the split (`content_key`), and the ones that disagree.

    `rows` counts every row after the first of its prompt; `groups` the prompts
    given more than once. `contradicting` holds, per prompt trained toward
    answers that differ, the lines of its rows. What is trained is compared
    (`_trained_answer`), so a completion-only row is held to it as a labelled
    one is: two answers to one prompt train both, whether or not a target
    scores either.
    """

    rows: int
    groups: int
    contradicting: tuple[tuple[int, ...], ...] = ()
    # Per contradicting prompt, in the same order: each answer trained, whitespace
    # collapsed, with how many of its rows give it -- most given first, then by text.
    answers: tuple[tuple[tuple[str, int], ...], ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "rows": self.rows,
            "groups": self.groups,
            "contradicting_groups": len(self.contradicting),
            "contradicting_lines": [list(lines) for lines in self.contradicting],
            "conflicts": [
                {"lines": list(lines), "answers": [{"answer": a, "rows": n} for a, n in given]}
                for lines, given in zip(self.contradicting, self.answers, strict=True)
            ],
            "key": "the prompt with whitespace collapsed, and the picture or clip a row gives",
        }

    @property
    def contradicting_lines(self) -> frozenset[int]:
        """The lines of every row whose prompt is given more than one answer."""
        return frozenset(n for lines in self.contradicting for n in lines)


def duplicate_profile(rows: Sequence[Row]) -> DuplicateProfile:
    """Which rows repeat a prompt, and which of those give it two answers."""
    by_key: dict[str, list[Row]] = {}
    for row in rows:
        by_key.setdefault(content_key(row), []).append(row)
    repeated = [members for members in by_key.values() if len(members) > 1]
    conflicting = [
        members for members in repeated if len({_trained_answer(row) for row in members}) > 1
    ]
    answers = []
    for members in conflicting:
        counts: dict[str, int] = {}
        for row in members:
            counts[_trained_answer(row)] = counts.get(_trained_answer(row), 0) + 1
        answers.append(tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0]))))
    return DuplicateProfile(
        rows=sum(len(members) - 1 for members in repeated),
        groups=len(repeated),
        contradicting=tuple(tuple(row.lineno for row in members) for members in conflicting),
        answers=tuple(answers),
    )


def row_split_groups(rows: Sequence[Row], *, pictures: bool) -> list[str]:
    """One transitive split-group id per row.

    Explicit `group` values join rows, and so do rows that are one example to
    the split (`content_key`), whatever group each names: identical rows under
    two group names went to both sides. In an image split, identical picture
    digests join rows too, including rows whose named groups differ, and so do
    identical clip digests in an audio split (`pictures` covers both: a row
    carries one or the other). Rows joined by any of these relations therefore
    stay in the same component.
    """
    parent = list(range(len(rows)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        left, right = find(a), find(b)
        if left != right:
            parent[right] = left

    first: dict[tuple[str, str], int] = {}
    for i, row in enumerate(rows):
        keys: list[tuple[str, str]] = [("content", content_key(row))]
        if row.group is not None:
            keys.append(("group", row.group))
        if pictures and row.image is not None:
            keys.append(("picture", row.image.sha256))
        if pictures and row.audio is not None:
            keys.append(("clip", row.audio.sha256))
        if pictures and row.video is not None:
            keys.append(("video", row.video.sha256))
        for key in keys:
            if key in first:
                union(i, first[key])
            else:
                first[key] = i
    return [str(find(i)) for i in range(len(rows))]


# ---------------------------------------------------------------------------
# Token lengths
# ---------------------------------------------------------------------------


class TokenCounter(Protocol):
    """Counts tokens the way the training run will count them.

    A Protocol because the real one runs a tokenizer inside `envs.TRAIN` -- the
    parent process must not import transformers -- and the tests supply a plain
    object with the same shape instead.
    """

    @property
    def name(self) -> str:
        """What produced these counts. Travels with the report."""

    def describe(self) -> dict[str, Any]:
        """Tokenizer identity, so two length reports can be told apart."""

    def count(self, texts: Sequence[str]) -> list[int]:
        """One count per text, in order. Raises `TokenCountUnavailable` if it could not run."""

    def first_special(self, texts: Sequence[str]) -> list[str | None]:
        """Per text, the tokenizer's special token that occurs first in it, or `None`.

        Special: every token in `all_special_tokens` and every added token its
        `added_tokens_decoder` marks special. Raises `TokenCountUnavailable` if it
        could not run.
        """


# Runs inside envs.TRAIN. transformers only -- no torch import -- because the
# whole point of a separate environment is that the parent never loads either.
_TOKEN_COUNT_SCRIPT = r'''
"""Count tokens for a list of texts. Writes JSON: {"counts": [int, ...]}."""
import json
import sys
from pathlib import Path


def main() -> int:
    spec = json.loads(Path(sys.argv[1]).read_text())

    from transformers import AutoTokenizer

    kwargs = {"revision": spec["revision"]} if spec.get("revision") else {}
    tok = AutoTokenizer.from_pretrained(spec["model"], **kwargs)
    if spec.get("sequences") is not None:
        measured = sequences(tok, spec["sequences"])
        Path(spec["out"]).write_text(json.dumps(measured), encoding="utf-8")
        return 0
    if spec.get("specials"):
        found = [first_special(tok, text) for text in spec["texts"]]
        Path(spec["out"]).write_text(json.dumps({"specials": found}), encoding="utf-8")
        return 0
    specials = bool(spec.get("add_special_tokens"))
    counts = [len(tok(text, add_special_tokens=specials)["input_ids"]) for text in spec["texts"]]
    Path(spec["out"]).write_text(
        json.dumps({"counts": counts, "tokenizer": type(tok).__name__}), encoding="utf-8"
    )
    return 0


def sequences(tok, job):
    """Per row, the prompt's and the supervised tokens of the sequence `tune` trains.

    `build_examples` is `tune`'s own (`tune.EXAMPLES_SOURCE`, pasted in ahead of
    this script): the prompt rendered as training renders it, the completion,
    and the ending the chat template writes after it. `runtime_rendered` with
    no chat template is a sequence `tune` cannot build either, and is said as
    `template: False` rather than counted some other way.
    """
    runtime_rendered = bool(job["runtime_rendered"])
    if job.get("chat_template"):
        # The template `tune` trains these rows through, in place of the checkpoint's own.
        tok.chat_template = job["chat_template"]
    if runtime_rendered and not getattr(tok, "chat_template", None):
        return {"template": False, "counts": None}
    tools, probe, note = job.get("tools"), job.get("call_probe"), None
    thinking = job.get("enable_thinking")
    try:
        examples, _, _, ending = build_examples(
            tok, job["rows"], 1 << 62, runtime_rendered, tools, probe, thinking
        )
    except ValueError as exc:
        if probe is None:
            raise
        # `call_terminator`: the template does not end a call the way the
        # family's calls are written. `tune` stops there; the rows are still
        # measured, each call row with the text turn's ending.
        note = str(exc)[:400]
        examples, _, _, ending = build_examples(
            tok, job["rows"], 1 << 62, runtime_rendered, tools, None, thinking
        )
    counts = [
        [sum(1 for label in labels if label == IGNORE_INDEX),
         sum(1 for label in labels if label != IGNORE_INDEX)]
        for _, labels in examples
    ]
    return {
        "template": True,
        "counts": counts,
        "terminator": ending["source"],
        "call_ending_note": note,
    }


def special_ids(tok):
    """`all_special_ids`, and the id of every added token `added_tokens_decoder` marks special."""
    found = set(tok.all_special_ids)
    for token_id, added in (getattr(tok, "added_tokens_decoder", None) or {}).items():
        if getattr(added, "special", False):
            found.add(int(token_id))
    return found


def first_special(tok, text):
    """The first special token the tokenizer emits for `text`, as the tokenizer spells it.

    Read off the ids, not the spelling: an added token's `single_word` and the
    tokenizer's normalisation decide whether a substring becomes the special id,
    and only the ids say what the model is handed.
    """
    ids = tok(text, add_special_tokens=False)["input_ids"]
    special = special_ids(tok)
    hit = next((i for i in ids if i in special), None)
    return None if hit is None else str(tok.convert_ids_to_tokens(hit))


if __name__ == "__main__":
    sys.exit(main())
'''


def _token_count_script() -> str:
    """`_TOKEN_COUNT_SCRIPT` with training's rendering and `build_examples` ahead of it.

    `tune.EXAMPLES_SOURCE` and `prompt_mode.RENDERING_SOURCE`, the source
    `tune`'s script and `convert`'s GPTQ step paste in too, so a length here is
    the length of the sequence `tune` builds, not a second account of it.
    """
    from litetune.prompt_mode import RENDERING_SOURCE
    from litetune.tune import EXAMPLES_SOURCE

    return "\nIGNORE_INDEX = -100\n" + RENDERING_SOURCE + EXAMPLES_SOURCE + _TOKEN_COUNT_SCRIPT


def _thinking_for(model: str) -> bool | None:
    """The `enable_thinking` the family's rule renders `model` with, or `None`."""
    return trained_thinking(model)


@dataclass
class HuggingFaceTokenCounter:
    """The real counter: a tokenizer inside `envs.TRAIN`, one subprocess per call.

    Raises rather than returning an estimate. A guessed token count that turns
    out to be short is an over-length row reaching `tune`, whose training script
    refuses it only after the training environment is provisioned -- the late
    failure this check exists to bring forward.
    """

    model: str
    revision: str | None = None
    env: envs.StageEnv = envs.TRAIN
    timeout_s: int = TOKEN_COUNT_TIMEOUT_S
    auto_provision: bool = True
    # Count each text with the tokenizer's own special tokens, as a plain
    # `tokenizer(text)` call adds them. Off for the LLM path, which adds
    # `SEQUENCE_OVERHEAD_TOKENS` itself; on for the embedding path, which
    # measures one text per row.
    special_tokens: bool = False

    name = "transformers"

    def describe(self) -> dict[str, Any]:
        return {
            "tokenizer": self.model,
            "revision": self.revision,
            "environment": self.env.name,
            "requirements": envs.shown_requirements(self.env.requirements),
            "special_tokens": self.special_tokens,
        }

    def count(self, texts: Sequence[str]) -> list[int]:
        payload = self._run(texts, specials=False)
        counts = [int(c) for c in payload["counts"]]
        if len(counts) != len(texts):
            raise TokenCountUnavailable(
                f"the tokenizer returned {len(counts)} counts for {len(texts)} texts"
            )
        return counts

    def first_special(self, texts: Sequence[str]) -> list[str | None]:
        payload = self._run(texts, specials=True)
        found = payload.get("specials")
        if not isinstance(found, list) or len(found) != len(texts):
            raise TokenCountUnavailable(
                f"the tokenizer returned no special token per text for {len(texts)} texts"
            )
        return [None if f is None else str(f) for f in found]

    def count_sequences(
        self,
        records: Sequence[Mapping[str, Any]],
        runtime_rendered: bool,
        tools: list[Any] | None = None,
        call_probe: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """The sequences `tune` trains on these split records (`sequences` in the script).

        `{"template": False}` when the rows are `runtime_rendered` and the
        tokenizer carries no chat template; otherwise `counts`, one
        `[prompt_tokens, supervised_tokens]` per record, the supervised ones
        ending with the terminator `tune` appends.
        """
        payload = self._run(
            [],
            specials=False,
            sequences={
                "rows": [dict(record) for record in records],
                "runtime_rendered": runtime_rendered,
                "tools": tools,
                "call_probe": dict(call_probe) if call_probe is not None else None,
                # The template `tune` renders a run with declarations through, where the
                # family's rule names one (`ModelRules.declarations_train_template`).
                **(
                    {"chat_template": template}
                    if runtime_rendered
                    and tools is not None
                    and (template := declarations_train_template_text(self.model)) is not None
                    else {}
                ),
                # As `tune` renders the prompt (`ModelRules.enable_thinking`).
                "enable_thinking": _thinking_for(self.model) if runtime_rendered else None,
            },
        )
        if payload.get("template") is not True:
            return {"template": False, "counts": None}
        counts = payload.get("counts")
        if not isinstance(counts, list) or len(counts) != len(records):
            raise TokenCountUnavailable(
                f"the tokenizer returned no sequence lengths for {len(records)} rows"
            )
        return payload

    def _run(
        self, texts: Sequence[str], specials: bool, sequences: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        if self.auto_provision:
            try:
                self.env.provision()
            except (RuntimeError, OSError) as exc:
                logger.exception("could not provision environment %r", self.env.name)
                raise TokenCountUnavailable(
                    f"environment {self.env.name!r} unavailable: {exc}"
                ) from exc

        with tempfile.TemporaryDirectory(prefix="litetune-tokens-") as tmp:
            work = Path(tmp)
            script = work / "count_tokens.py"
            script.write_text(_token_count_script(), encoding="utf-8")
            out = work / "counts.json"
            config = work / "config.json"
            config.write_text(
                json.dumps(
                    {
                        "model": self.model,
                        "revision": self.revision,
                        "texts": list(texts),
                        "specials": specials,
                        "add_special_tokens": self.special_tokens,
                        "sequences": sequences,
                        "out": str(out),
                    }
                ),
                encoding="utf-8",
            )
            try:
                proc = self.env.run(["python", str(script), str(config)], timeout=self.timeout_s)
            except subprocess.TimeoutExpired as exc:
                logger.warning("tokenizer did not answer within %ss", self.timeout_s)
                raise TokenCountUnavailable(
                    f"the tokenizer did not answer within {self.timeout_s}s"
                ) from exc
            except OSError as exc:
                logger.exception("could not start the tokenizer script")
                raise TokenCountUnavailable(f"{type(exc).__name__}: {exc}") from exc

            # A non-zero exit is data about this machine, and it is handed to
            # the caller as an exception only because a *missing count* cannot
            # be represented as a number without inventing one. A *negative*
            # code is not an exit status at all -- see `litetune.exits` -- so it
            # is described as the kill it was.
            if proc.returncode != 0 or not out.is_file():
                reading = read_returncode(proc.returncode)
                raise TokenCountUnavailable(
                    f"the tokenizer was {reading.describe('the data')} without counts: "
                    f"{(proc.stderr or '').strip()[-300:] or 'no stderr'}"
                )
            payload: dict[str, Any] = json.loads(out.read_text(encoding="utf-8"))
        return payload


@dataclass(frozen=True)
class OverLength:
    """One row that cannot be trained on without losing part of itself."""

    lineno: int
    tokens: int
    prompt_tokens: int
    completion_tokens: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "source_line": self.lineno,
            "tokens": self.tokens,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
        }


def _summary(values: Sequence[int]) -> dict[str, int]:
    ordered = sorted(values)
    p95 = ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))]
    return {
        "min": ordered[0],
        "median": int(statistics.median(ordered)),
        "p95": p95,
        "max": ordered[-1],
    }


@dataclass(frozen=True)
class LengthStats:
    """Token lengths against the context window the artifact will be built with."""

    n: int
    context_length: int
    counter: dict[str, Any]
    prompt: dict[str, int]
    completion: dict[str, int]
    total: dict[str, int]
    supervised_tokens: int
    total_tokens: int
    over_length: tuple[OverLength, ...] = ()
    # The embedding path's lengths (`measure_embedded_lengths`): one text per
    # row, no completion and nothing supervised in the LLM sense.
    embedded: bool = False
    # What a row's length is: the sequence `tune` trains (`measure_trained_lengths`),
    # or the bare prompt and completion plus `overhead`.
    measures: str = UNRENDERED_LENGTH
    overhead: int = SEQUENCE_OVERHEAD_TOKENS

    @property
    def trained_sequence(self) -> bool:
        return self.measures == TRAINED_LENGTH

    @property
    def available(self) -> bool:
        return True

    @property
    def expected_supervised_fraction(self) -> float:
        """The share of tokens a completion-masked run should compute loss on.

        Reported here so that `tune`'s observed fraction has something measured
        to be compared against: on the data shape behind this tool the
        declarations are ~330 of ~350 tokens, and the expected value is ~0.07. A
        run reporting ~1.0 did not mask anything.
        """
        return self.supervised_tokens / self.total_tokens if self.total_tokens else 0.0

    def as_dict(self) -> dict[str, Any]:
        if self.embedded:
            return {
                "available": True,
                "n": self.n,
                "context_length": self.context_length,
                "counter": self.counter,
                "measures": "the decider's prefix and the state, with the tokenizer's specials",
                "embedded_tokens": self.total,
                "over_length": [o.as_dict() for o in self.over_length],
            }
        return {
            "available": True,
            "n": self.n,
            "context_length": self.context_length,
            "counter": self.counter,
            "prompt_tokens": self.prompt,
            "completion_tokens": self.completion,
            "total_tokens": self.total,
            "expected_supervised_token_fraction": round(self.expected_supervised_fraction, 6),
            "over_length": [o.as_dict() for o in self.over_length],
            "measures": self.measures,
            "sequence_overhead_tokens": self.overhead,
        }


def measure_lengths(
    rows: Sequence[Row], counter: TokenCounter, context_length: int, picture_tokens: int = 0
) -> LengthStats:
    """Token statistics for the split, and every row that will not fit.

    `picture_tokens` is added to each row's prompt: the most its picture or its
    audio clip becomes, for rows that carry one, counted before the pictures are
    opened (`llm_images.PICTURE_TOKENS`, `llm_audio.CLIP_TOKENS`).
    """
    prompts = [row.prompt for row in rows]
    completions = [row.completion for row in rows]
    # One call, not two: the real counter pays a process launch and a tokenizer
    # load per call.
    counts = counter.count([*prompts, *completions])
    # `counter` is a Protocol, so a short answer is a thing that can happen --
    # a truncated subprocess, a third-party implementation, a tokenizer that
    # dropped a row. Slicing and zipping a short list silently drops rows from
    # the over-length check, and catching over-length rows before a GPU is
    # rented is the whole reason this stage exists.
    if len(counts) != 2 * len(rows):
        raise PrepareError(
            f"the token counter returned {len(counts)} counts for {2 * len(rows)} texts; "
            "the over-length check cannot be performed on a partial answer"
        )
    # A row with a picture: its text, and the most the picture becomes.
    prompt_counts = [count + picture_tokens for count in counts[: len(rows)]]
    completion_counts = counts[len(rows) :]
    totals = [
        p + c + SEQUENCE_OVERHEAD_TOKENS
        for p, c in zip(prompt_counts, completion_counts, strict=True)
    ]

    over = tuple(
        OverLength(lineno=row.lineno, tokens=total, prompt_tokens=p, completion_tokens=c)
        for row, total, p, c in zip(rows, totals, prompt_counts, completion_counts, strict=True)
        if total > context_length
    )
    return LengthStats(
        n=len(rows),
        context_length=context_length,
        counter=counter.describe(),
        prompt=_summary(prompt_counts),
        completion=_summary(completion_counts),
        total=_summary(totals),
        supervised_tokens=sum(completion_counts),
        total_tokens=sum(totals),
        over_length=over,
    )


def measure_trained_lengths(
    rows: Sequence[Row],
    counter: TokenCounter,
    context_length: int,
    runtime_rendered: bool,
    tools: list[Any] | None = None,
    call_probe: Mapping[str, str] | None = None,
) -> tuple[LengthStats, list[str], str | None]:
    """The sequence `tune` trains for every row, what it could not do, and why `tune` would refuse.

    The counter's `count_sequences` builds it with `tune`'s own code
    (`HuggingFaceTokenCounter.count_sequences`): the prompt through the
    tokenizer's chat template where the prompts are bare, the completion, and
    the ending the template writes after an answer -- 520 tokens for a row the
    bare count put at 512. Where it cannot -- a counter without the method, a
    tokenizer without a chat template -- the bare count plus
    `SEQUENCE_OVERHEAD_TOKENS` is measured instead. For a counter without it
    the returned limitation says so with the margin; for a tokenizer without a
    template, and a template that will not end a call, the third value is the
    reason `tune` would refuse, which fails the length check.
    """
    notes: list[str] = []
    count = getattr(counter, "count_sequences", None)
    answer: Mapping[str, Any] | None = None
    if callable(count):
        answer = count([row.as_record() for row in rows], runtime_rendered, tools, call_probe)
    if answer is None or answer.get("template") is not True:
        stats = measure_lengths(rows, counter, context_length)
        if answer is not None:
            # `render_prompt` renders a bare prompt through the chat template,
            # so `tune` cannot build these rows at all.
            return (
                stats,
                notes,
                f"the prompts are bare, and the tokenizer "
                f"{counter.describe().get('tokenizer', counter.name)!r} has no chat template: "
                "`tune` renders every bare prompt through it, and cannot build these rows. "
                "Name a model whose tokenizer carries its chat template, or render the prompts",
            )
        notes.append(
            f"token lengths are the bare prompt and completion plus {SEQUENCE_OVERHEAD_TOKENS} "
            f"tokens: the token counter {counter.name!r} does not render the chat template, so "
            f"they undercount the sequence `tune` trains. The longest row is "
            f"{stats.total['max']} tokens, a margin of {context_length - stats.total['max']} "
            f"against the {context_length}-token window"
        )
        return stats, notes, None
    pairs = [(int(p), int(c)) for p, c in answer["counts"]]
    if len(pairs) != len(rows):
        raise PrepareError(
            f"the token counter returned {len(pairs)} sequence lengths for {len(rows)} rows; "
            "the over-length check cannot be performed on a partial answer"
        )
    refusal = (
        f"`tune` would refuse these rows: {answer['call_ending_note']}"
        if answer.get("call_ending_note")
        else None
    )
    if (
        call_probe is None
        and runtime_rendered
        and any(isinstance(row.target, ToolCall) for row in rows)
    ):
        notes.append(
            "call rows were measured with the ending a text answer gets: no --base-model names "
            "the call format, so the chat template was not asked how a call ends, and a call "
            "row may be a few tokens longer in `tune`"
        )
    totals = [p + c for p, c in pairs]
    return (
        LengthStats(
            n=len(rows),
            context_length=context_length,
            counter=counter.describe(),
            prompt=_summary([p for p, _ in pairs]),
            completion=_summary([c for _, c in pairs]),
            total=_summary(totals),
            supervised_tokens=sum(c for _, c in pairs),
            total_tokens=sum(totals),
            over_length=tuple(
                OverLength(lineno=row.lineno, tokens=p + c, prompt_tokens=p, completion_tokens=c)
                for row, (p, c) in zip(rows, pairs, strict=True)
                if p + c > context_length
            ),
            measures=TRAINED_LENGTH,
            overhead=0,
        ),
        notes,
        refusal,
    )


def measure_embedded_lengths(
    rows: Sequence[Row], decision: Decision, counter: TokenCounter, limit: int
) -> LengthStats:
    """Token lengths of what the embedding path embeds: `prefix + state`, one text a row.

    The state is the row's prompt with the decision's question and options cut
    off (`Decision.render` puts them after it); `tune` embeds it behind the
    decider's prefix. Counted with the tokenizer's specials when the counter
    adds them (`HuggingFaceTokenCounter.special_tokens`), and nothing is added
    here.
    """
    from litetune.embedding_tune import DECIDER_PREFIX

    suffix = decision.render("")
    texts = [DECIDER_PREFIX + row.prompt[: len(row.prompt) - len(suffix)] for row in rows]
    counts = counter.count(texts)
    if len(counts) != len(rows):
        raise PrepareError(
            f"the token counter returned {len(counts)} counts for {len(rows)} texts; "
            "the over-length check cannot be performed on a partial answer"
        )
    over = tuple(
        OverLength(lineno=row.lineno, tokens=n, prompt_tokens=n, completion_tokens=0)
        for row, n in zip(rows, counts, strict=True)
        if n > limit
    )
    summary = _summary(counts)
    return LengthStats(
        n=len(rows),
        context_length=limit,
        counter=counter.describe(),
        prompt=summary,
        completion=_summary([0]),
        total=summary,
        supervised_tokens=0,
        total_tokens=sum(counts),
        over_length=over,
        embedded=True,
    )


# ---------------------------------------------------------------------------
# Scoreability: can exact match say anything about this argument at all?
# ---------------------------------------------------------------------------


def _normalise(text: str) -> str:
    return " ".join(text.split()).casefold()


def is_extractive(value: str, prompt: str) -> bool:
    """Whether the label is a literal span of its own prompt.

    Whitespace-collapsed and case-folded, because a value quoted from a prompt
    across a line break is still quoted. An empty value is not extractive: `""
    in prompt` is true for every prompt, and counting it would report an
    unscoreable argument as perfectly quoted.

    A span of words, not of characters: where the value begins or ends with a
    letter, digit or underscore, the prompt may not continue it with another.
    As a substring, `00` was "quoted" from a ticket number made of digits, and
    `art` from "start".
    """
    cleaned = _normalise(value)
    if not cleaned:
        return False
    # ASCII letters and digits only: in Chinese or Japanese text, which has no
    # spaces, a quoted value sits between other word characters.
    before = r"(?<![A-Za-z0-9_])" if re.match(r"[A-Za-z0-9_]", cleaned) else ""
    after = r"(?![A-Za-z0-9_])" if re.search(r"[A-Za-z0-9_]$", cleaned) else ""
    return re.search(before + re.escape(cleaned) + after, _normalise(prompt)) is not None


@dataclass(frozen=True)
class ArgumentProfile:
    """One tool argument, and whether exact match on it can measure anything.

    Cardinality alone decides nothing. Google's `mobile-actions` has 2,270
    distinct values in 2,276 examples for one field and scores fine, because
    every value is a span of its own prompt -- the model copies rather than
    invents. The field that scored 0.00 for every model including the base had
    92 distinct values in 95 examples *and* almost none of them appeared in the
    prompt. It is the conjunction that is unscoreable.
    """

    tool: str
    argument: str
    n: int
    unique_values: int
    extractive: Proportion
    examples: tuple[str, ...] = ()

    @property
    def unique_share(self) -> float:
        return self.unique_values / self.n if self.n else 0.0

    @property
    def high_cardinality(self) -> bool:
        return self.unique_share >= HIGH_CARDINALITY_SHARE

    @property
    def scoreable(self) -> bool:
        return not (self.high_cardinality and self.extractive.value < MIN_EXTRACTIVE_SHARE)

    def limitation(self) -> str:
        return (
            f"{self.tool}.{self.argument} has {self.unique_values} distinct values in {self.n} "
            f"examples and only {self.extractive.value:.2f} of them appear verbatim in their own "
            "prompt: the label looks invented rather than quoted, and exact match on such an "
            "argument may not be able to tell models apart. A heuristic, not a measurement: one "
            "measured dataset of this shape (92 distinct values in 95 examples) read 0.00 for "
            "every model including the untuned base, while a field with 2,270 distinct values in "
            "2,276 examples scored normally because it was always a literal span of the prompt. "
            "Exact match still scores a model that gives the right value as right"
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "argument": self.argument,
            "n": self.n,
            "unique_values": self.unique_values,
            "unique_share": round(self.unique_share, 6),
            "extractive": self.extractive.as_dict(),
            "high_cardinality": self.high_cardinality,
            "scoreable": self.scoreable,
            "example_values": list(self.examples),
        }


def profile_arguments(rows: Iterable[Row]) -> tuple[ArgumentProfile, ...]:
    """Cardinality and extractiveness for every (tool, argument) pair."""
    seen: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for row in rows:
        # A string target has no arguments to profile: the answer is the whole
        # thing. Skipped rather than forced into a one-argument shape, which
        # would report cardinality for a field that does not exist.
        if not isinstance(row.target, ToolCall):
            continue
        for argument, value in row.target.args.items():
            seen.setdefault((row.target.name, argument), []).append((value, row.prompt))

    profiles: list[ArgumentProfile] = []
    for (tool, argument), pairs in sorted(seen.items()):
        values = [value for value, _ in pairs]
        quoted = sum(1 for value, prompt in pairs if is_extractive(value, prompt))
        profiles.append(
            ArgumentProfile(
                tool=tool,
                argument=argument,
                n=len(pairs),
                unique_values=len(set(values)),
                extractive=Proportion.of(quoted, len(pairs)),
                # Three is enough to recognise the shape of the field in a
                # report without reproducing the dataset in it.
                examples=tuple(values[:3]),
            )
        )
    return tuple(profiles)


# ---------------------------------------------------------------------------
# Headroom: the hook, deliberately not the measurement
# ---------------------------------------------------------------------------


class HeadroomProbe(Protocol):
    """Base-model accuracy per slice, measured elsewhere.

    Deliberately an injected Protocol and not an implementation. Measuring
    headroom means running the untuned base over the split, which is `evaluate`'s
    job and costs a generation pass; doing it here would make `prepare` -- the
    cheap step that runs before anyone books a GPU -- as expensive as the thing
    it is meant to prevent. When no probe is supplied the result records the
    headroom of every slice as `Unavailable` with the reason, which is the
    honest answer rather than an empty list that reads as "no problems found".
    """

    def base_accuracy(self, slice_name: str, rows: Sequence[Row]) -> Proportion | Unavailable:
        """The untuned base model's exact match on this slice."""


@dataclass(frozen=True)
class SliceProfile:
    """One slice of the data -- currently one tool -- and its base-model headroom."""

    name: str
    n: int
    base_accuracy: Proportion | Unavailable

    @property
    def has_headroom(self) -> bool | None:
        """True, False, or None for "not measured". Three values, as everywhere else."""
        if isinstance(self.base_accuracy, Unavailable):
            return None
        return self.base_accuracy.value < NO_HEADROOM_ABOVE

    def as_dict(self) -> dict[str, Any]:
        return {
            "slice": self.name,
            "n": self.n,
            "base_accuracy": self.base_accuracy.as_dict(),
            "has_headroom": self.has_headroom,
        }


def profile_slices(rows: Sequence[Row], probe: HeadroomProbe | None) -> tuple[SliceProfile, ...]:
    """One profile per tool. Without a probe every headroom is explicitly unmeasured."""
    by_tool: dict[str, list[Row]] = {}
    for row in rows:
        by_tool.setdefault(row.tool, []).append(row)

    profiles: list[SliceProfile] = []
    for name, slice_rows in sorted(by_tool.items()):
        if probe is None:
            accuracy: Proportion | Unavailable = Unavailable(NO_HEADROOM_MEASUREMENT)
        else:
            accuracy = probe.base_accuracy(name, slice_rows)
        profiles.append(SliceProfile(name=name, n=len(slice_rows), base_accuracy=accuracy))
    return tuple(profiles)


# ---------------------------------------------------------------------------
# The request and its result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PrepareRequest:
    """One ingestion. `context_length` is required for text rows and is the *binding*
    limit; image rows have no text to measure, and refuse one (`None` there).

    A sequence has to fit two windows, and they are declared in different
    sections of the spec: `export.context_length`, baked into the artifact and
    unchangeable afterwards, and `train.max_seq_length`. Pass the smaller of the
    two. `tune` re-checks against its own limit and refuses to truncate, so a
    caller who passes the wrong one gets a named row rather than a quietly
    shortened example -- but they pay for it after the model has loaded instead
    of before.
    """

    data: Path
    output_dir: Path
    context_length: int | None
    seed: int = 0
    heldout_fraction: float = DEFAULT_HELDOUT_FRACTION
    heldout_size: int | None = None
    min_heldout_examples: int = MIN_HELDOUT_EXAMPLES
    tokens: TokenCounter | None = None
    headroom: HeadroomProbe | None = None
    # The tool declarations this split's calls are made against, in the shape
    # `bundle` takes. Absent, no row is checked against a tool list.
    declarations: Path | None = None
    # What this split is for. A structured target has to be rendered in the
    # spelling that model's runtime reads, and litetune records that per family
    # rather than asking -- but it has to know which family, and this stage
    # carried no model reference at all. `--base-model`, the flag `convert` and
    # `bundle` already take, not `--tokenizer`: that one is declared as a
    # tokenizer, and making the wire format depend on it would tie the trained
    # format to whether the caller asked for length measurement.
    base_model: str | None = None
    # The decision the rows are rendered into: one question, its options and
    # their order (`decisions.read_questions`). Rows with labels and no answers
    # are decisions without it too, asked a generic question.
    questions: Path | None = None
    # Decision splits only: the calibration rows `verify` fits on. `None`
    # takes `DEFAULT_CALIBRATION_FRACTION`.
    calibration_fraction: float | None = None
    calibration_size: int | None = None
    # Image rows only: what opens the images. `None` takes `PillowImageInspector`,
    # the check inside `envs.EMBED_TRAIN`.
    images: ImageInspector | None = None
    # Video rows only: what turns the clips into frames. `None` takes
    # `TorchcodecVideoDecoder`, the checkpoint's own processor inside `envs.VIDEO_FRAMES`.
    videos: VideoDecoder | None = None
    # `--tokenizer-revision` as given. Text rows read it through `tokens` only,
    # and without `--tokenizer` it is ignored, as it always was; image rows
    # refuse it with the other text flags.
    tokenizer_revision: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "data", Path(self.data))
        object.__setattr__(self, "output_dir", output_root(self.output_dir))
        if self.context_length is not None and self.context_length < 1:
            raise PrepareError(f"context_length must be at least 1, got {self.context_length}")
        if not 0.0 < self.heldout_fraction < 1.0:
            raise PrepareError(
                f"heldout_fraction must be between 0 and 1 exclusive, got {self.heldout_fraction}"
            )
        if self.heldout_size is not None and self.heldout_size < 1:
            # A `PrepareError`, so the command line says so rather than print a
            # traceback for `--heldout-size 0`.
            raise PrepareError(
                f"--heldout-size must be at least 1, got {self.heldout_size}: a split with no "
                "held-out rows has nothing to measure on"
            )
        if self.calibration_fraction is not None and not 0.0 < self.calibration_fraction < 1.0:
            raise PrepareError(
                "calibration_fraction must be between 0 and 1 exclusive, got "
                f"{self.calibration_fraction}"
            )
        if self.calibration_size is not None and self.calibration_size < 1:
            raise PrepareError(f"calibration_size must be at least 1, got {self.calibration_size}")

    def as_dict(self) -> dict[str, Any]:
        # An image split has no window: it is not reported as one.
        window = {} if self.context_length is None else {"context_length": self.context_length}
        return {
            "data": str(self.data),
            "output_dir": str(self.output_dir),
            **window,
            "seed": self.seed,
            "heldout_fraction": self.heldout_fraction,
            "heldout_size": self.heldout_size,
            "min_heldout_examples": self.min_heldout_examples,
            "tokens": self.tokens.describe() if self.tokens is not None else None,
            "headroom_probe": type(self.headroom).__name__ if self.headroom else None,
            "base_model": self.base_model,
            "declarations": str(self.declarations) if self.declarations is not None else None,
            "questions": str(self.questions) if self.questions is not None else None,
            "calibration_fraction": self.calibration_fraction,
            "calibration_size": self.calibration_size,
        }


@dataclass(frozen=True)
class SplitFile:
    """One written split, identified by the content of what was written."""

    name: str
    path: Path
    n: int
    content_sha256: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "path": str(self.path),
            "n": self.n,
            "content_sha256": self.content_sha256,
        }


@dataclass
class PrepareResult:
    """What the dataset is, and every reason a measurement on it might not mean anything."""

    request: PrepareRequest
    checks: CheckSet
    content_sha256: str
    n_rows: int
    train: SplitFile | None = None
    heldout: SplitFile | None = None
    # Decision splits only: the rows `verify` fits the calibration on.
    calibration: SplitFile | None = None
    lengths: LengthStats | Unavailable = field(
        default_factory=lambda: Unavailable("token lengths were not measured")
    )
    arguments: tuple[ArgumentProfile, ...] = ()
    slices: tuple[SliceProfile, ...] = ()
    # Checks that were never in scope for this run, with the reason. Not a
    # fourth outcome: a reader must be able to tell that two checks ran rather
    # than assuming three did. Same construction as `liveness.LivenessResult`.
    # What the model was resolved to and from where, when one was named. A
    # reader has to be able to tell which spelling the completions are in
    # without re-running the resolution, and `ModelHint` already records
    # whether the answer came from the sidecar, the config or the name.
    identity: dict[str, Any] | None = None
    # The digest of the declarations the targets were checked against, the
    # same one `tune` records, so the split can be traced to its tool list.
    declarations_sha256: str | None = None
    # A structured-output split only: the schema its rows give, and its digest.
    structured_output: StructuredTarget | None = None
    decision: DecisionProfile | None = None
    # Image decision splits only: what the images are.
    images: ImageStats | None = None
    # Gemma 4 splits of rows with an audio clip only: what the clips are.
    audio: AudioStats | None = None
    # Splits of rows with a video only: what the videos are.
    video: VideoStats | None = None
    # Rows that repeat a prompt (`duplicate_profile`), and those that disagree.
    duplicates: DuplicateProfile = field(default_factory=lambda: DuplicateProfile(0, 0))
    # Caller-supplied split groups, before picture identity joins them.
    groups_used: bool = False
    groups_count: int = 0
    skipped: list[SkippedCheck] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    report_path: Path | None = None
    # What an earlier run left in --output-dir: the split files still there
    # when this run wrote none, and the ones this run's split replaced.
    files_from_an_earlier_run: list[str] = field(default_factory=list)
    removed_from_an_earlier_run: list[str] = field(default_factory=list)

    @property
    def outcome(self) -> Outcome:
        return self.checks.outcome

    @property
    def ok(self) -> bool:
        return self.outcome is Outcome.PASSED

    @property
    def unscoreable(self) -> tuple[ArgumentProfile, ...]:
        return tuple(p for p in self.arguments if not p.scoreable)

    def limitation(self, text: str) -> None:
        if text not in self.limitations:
            self.limitations.append(text)

    def spec_fragment(self) -> dict[str, Any]:
        """The `dataset` and `eval` sections this split would be declared with.

        `spec.Dataset.content_sha256` and `spec.EvalSpec.heldout_content_sha256`
        are required fields with no default, and they identify files that do not
        exist until this stage has run. So the hashes are emitted here, for a
        spec to be written against -- otherwise a job spec can only ever
        describe a split someone produced by hand.
        """
        return {
            "dataset": {
                "uri": str(self.train.path) if self.train else None,
                "content_sha256": _bare_digest(self.train.content_sha256) if self.train else None,
                "format": "jsonl",
            },
            "eval": {
                "heldout_uri": str(self.heldout.path) if self.heldout else None,
                "heldout_content_sha256": (
                    _bare_digest(self.heldout.content_sha256) if self.heldout else None
                ),
            },
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": PREPARE_SCHEMA,
            "outcome": self.outcome.value,
            "request": self.request.as_dict(),
            "source": {
                "path": str(self.request.data),
                "content_sha256": self.content_sha256,
                "rows": self.n_rows,
                # Without supplied groups the split is a function of these two
                # and nothing else, which makes it reproducible from the report
                # alone; with them, of each group's key and the request's seed
                # (`split_grouped_by_key`).
                "split_seed": split_seed(self.content_sha256, self.request.seed),
                "groups": {"used": self.groups_used, "count": self.groups_count},
            },
            "duplicates": self.duplicates.as_dict(),
            # Whether this run wrote the split beside this report. When it did
            # not, the split files named here are an earlier run's.
            "split_written": self.train is not None,
            "files_from_an_earlier_run": list(self.files_from_an_earlier_run),
            "removed_from_an_earlier_run": list(self.removed_from_an_earlier_run),
            "train": self.train.as_dict() if self.train else None,
            "heldout": self.heldout.as_dict() if self.heldout else None,
            "calibration": self.calibration.as_dict() if self.calibration else None,
            "lengths": self.lengths.as_dict(),
            "arguments": [a.as_dict() for a in self.arguments],
            "unscoreable_arguments": [f"{a.tool}.{a.argument}" for a in self.unscoreable],
            "slices": [s.as_dict() for s in self.slices],
            "model": self.identity,
            "declarations_sha256": self.declarations_sha256,
            # Only for a structured-output split, so every other report reads as
            # it always did.
            **(
                {
                    "structured_output": {
                        "schema_sha256": self.structured_output.schema_sha256,
                        "spelling": structured.COMPACT,
                        "scorer": structured.SCORER,
                    }
                }
                if self.structured_output is not None
                else {}
            ),
            "decision": self.decision.as_dict() if self.decision is not None else None,
            "modality": (
                "image"
                if self.images is not None
                else "audio"
                if self.audio is not None
                else "video"
                if self.video is not None
                else "text"
            ),
            "images": self.images.as_dict() if self.images is not None else None,
            # Only for a split of rows with an audio clip, so a text or picture
            # report reads as it always did.
            **({"audio": self.audio.as_dict()} if self.audio is not None else {}),
            # Only for a split of rows with a video, as for audio.
            **({"video": self.video.as_dict()} if self.video is not None else {}),
            "checks": self.checks.as_dict() | {"skipped": [s.as_dict() for s in self.skipped]},
            "limitations": list(self.limitations),
            "spec_fragment": self.spec_fragment(),
        }


# ---------------------------------------------------------------------------
# The stage
# ---------------------------------------------------------------------------


def _staged_split(staging: Path, output_dir: Path, name: str, rows: Sequence[Row]) -> SplitFile:
    """`_write_split` into `staging`, recorded under the path it is moved to."""
    staged = _write_split(staging / name, rows)
    return replace(staged, path=output_dir / name)


def _write_split(path: Path, rows: Sequence[Row]) -> SplitFile:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Sorted, as every split was written -- except a structured-output row: its
    # schema's `properties` order is the order its answers are written in
    # (`structured.render`) and part of the schema's digest, so sorting it would
    # hand `tune` and `verify` another schema than the one the rows gave.
    payload = "".join(
        json.dumps(row.as_record(), sort_keys=not isinstance(row.target, StructuredTarget)) + "\n"
        for row in rows
    )
    # `newline=""`: the digest below is taken over the bytes this writes, and a
    # platform that turns `\n` into `\r\n` would give the same rows a different
    # `content_sha256` -- the one a user pastes into a spec, and the one the
    # report says the split is a function of.
    path.write_text(payload, encoding="utf-8", newline="")
    return SplitFile(name=path.stem, path=path, n=len(rows), content_sha256=hash_file(path))


def _options_check(profile: DecisionProfile) -> Check:
    """Whether every option the decision lists has a row in the training split."""
    observed = {
        "train": profile.train,
        "calibration": profile.calibration,
        "heldout": profile.heldout,
    }
    untrained = profile.untrained
    if untrained:
        more = f" and {len(untrained) - 12} more" if len(untrained) > 12 else ""
        return Check.failed(
            OPTIONS_CHECK,
            f"{len(untrained)} of {len(profile.rows)} options have no training row: "
            f"{', '.join(repr(o) for o in untrained[:12])}{more}. The model is never taught to "
            "answer them, and the application lists and scores them all the same",
            observed=observed,
        )
    fewest = min(profile.train.values()) if profile.train else 0
    return Check.passed(
        OPTIONS_CHECK,
        f"all {len(profile.rows)} options have training rows; the fewest is {fewest}",
        observed=observed,
    )


def _calibration_rows_check(profile: DecisionProfile, available: int | None = None) -> Check:
    """Whether the calibration split holds what `verify`'s fit needs (`calibration.fit`).

    `verify` refuses a calibration file with no rows, and a fit with no in-scope
    row. A Choice decision whose calibration split has no out-of-scope row is held
    to the error budget, whose threshold is certified on the in-scope rows
    `certification_split` leaves after the temperature's share; with fewer there
    than `min_certifiable_rows`, no threshold can be certified whatever the model
    does, and `verify` fails. `available` is the most calibration rows the split can hold.
    """
    counts = profile.calibration or {}
    total = sum(counts.values())
    none_option = profile.decision.none_option
    out_of_scope = counts.get(none_option, 0) if none_option is not None else 0
    in_scope = total - out_of_scope
    observed: dict[str, Any] = {"rows": total, "in_scope": in_scope, "out_of_scope": out_of_scope}
    if total == 0:
        return Check.failed(
            CALIBRATION_ROWS_CHECK,
            "no row is left for the calibration split: the rows, or their groups, all went to "
            "training and the held-out split, and `verify` refuses a decision checkpoint "
            "without calibration rows. Add rows, or groups",
            observed=observed,
        )
    if in_scope == 0:
        return Check.failed(
            CALIBRATION_ROWS_CHECK,
            f"every calibration row is labelled {none_option!r}, and `verify` fits the "
            "temperature on in-scope rows. Add rows, or a larger --calibration-size",
            observed=observed,
        )
    if profile.decision.type == "choice" and out_of_scope == 0:
        need = min_certifiable_rows()
        certifying = len(certification_split(in_scope)[1])
        if certifying < need:
            enough = in_scope
            while len(certification_split(enough)[1]) < need:
                enough += 1
            more = (
                f"Give the calibration split at least {enough} in-scope rows "
                "(--calibration-size), or out-of-scope rows"
                if available is None or enough <= available
                else f"It needs at least {enough} in-scope rows, and the held-out split leaves "
                f"at most {available} for it: add rows, or out-of-scope rows"
            )
            return Check.failed(
                CALIBRATION_ROWS_CHECK,
                f"the calibration split holds {in_scope} in-scope row(s) and no out-of-scope "
                "row, so `verify` certifies the abstain threshold under the error budget on "
                f"the {certifying} of them the temperature is not fitted on, and no threshold "
                f"can be certified on fewer than {need}. {more}",
                observed={**observed, "certifying": certifying, "needed": need},
            )
    return Check.passed(
        CALIBRATION_ROWS_CHECK,
        f"{in_scope} in-scope and {out_of_scope} out-of-scope calibration row(s)",
        observed=observed,
    )


def _check_scoreability(result: PrepareResult, rows: Sequence[Row], events: EventStream) -> None:
    """Profile every argument, and record whether exact match can measure them."""
    result.arguments = profile_arguments(rows)
    unscoreable = result.unscoreable
    if not result.arguments:
        # Two reasons produce no argument profile, and they are not the same
        # news. String targets are a task with no arguments -- there is nothing
        # to warn about. Absent targets are a split nobody can score at all.
        labelled = sum(1 for row in rows if row.target is not None)
        calls = sum(1 for row in rows if isinstance(row.target, ToolCall))
        observed = {"rows": len(rows), "labelled": labelled}
        if calls == len(rows):
            # Calls that carry no arguments: profiled, and there is nothing in
            # them exact match could fail to measure but the operation name.
            scoreability = Check.passed(
                SCOREABILITY_CHECK,
                f"{calls} calls profiled, 0 arguments: tool-call scores each call on its "
                "operation name alone",
                observed=observed | {"calls": calls},
            )
        elif labelled == len(rows):
            # Every row labelled and not all calls: `_rows_from` refuses a file
            # that mixes kinds, so every target is a string or a schema's value.
            # The profile does not apply: skipped, not unchecked (see
            # NO_SCOREABILITY_FOR_STRINGS).
            result.skipped.append(
                SkippedCheck(
                    SCOREABILITY_CHECK,
                    NO_SCOREABILITY_FOR_SCHEMA
                    if result.structured_output is not None
                    else NO_SCOREABILITY_FOR_STRINGS,
                )
            )
            return
        elif labelled:
            # `verify` scores only labelled rows, so a partly labelled split may
            # hold far fewer scoreable held-out rows than it looks.
            scoreability = Check.unchecked(
                SCOREABILITY_CHECK,
                f"only {labelled} of {len(rows)} rows carry a 'target'; verify scores labelled "
                "rows alone, and this check cannot say whether the held-out half holds enough "
                "of them to measure anything",
                observed=observed,
            )
        else:
            scoreability = Check.unchecked(
                SCOREABILITY_CHECK,
                "no row carries a 'target', so there are no arguments to profile and "
                "nothing here can say whether exact match would measure anything",
                observed=observed,
            )
    elif len(unscoreable) == len(result.arguments):
        # Every argument looks invented rather than quoted: the shape the
        # measured 92-distinct-values-in-95-examples dataset had, which read
        # 0.00 for every model. A shape is not a measurement, though: exact
        # match scores a model that gives the right value as right, whatever
        # the prompt quotes. So it is said before a GPU is booked, as a
        # limitation, and the stage does not fail on it.
        scoreability = Check.passed(
            SCOREABILITY_CHECK,
            f"all {len(result.arguments)} profiled argument(s) are high-cardinality and "
            f"non-extractive ({', '.join(f'{a.tool}.{a.argument}' for a in unscoreable)}); a "
            "heuristic, not a measurement: exact match on such arguments may not tell models "
            "apart, which the limitations say",
            observed={"arguments": [a.as_dict() for a in unscoreable]},
        )
        for profile in unscoreable:
            result.limitation(profile.limitation())
    elif unscoreable:
        # Some, not all. The dataset may be exactly what the product needs and
        # the remaining arguments still carry signal, so this is a limitation on
        # what the numbers mean rather than a refusal to produce them --
        # `metrics.py` already reports operation name and argument accuracy
        # separately for the same reason.
        scoreability = Check.passed(
            SCOREABILITY_CHECK,
            f"{len(result.arguments) - len(unscoreable)} of {len(result.arguments)} arguments are "
            f"scoreable; {', '.join(f'{a.tool}.{a.argument}' for a in unscoreable)} "
            "look invented rather than quoted, and exact match on them may not tell models "
            "apart (a heuristic, which the limitations say)",
            observed={
                "scoreable": [f"{a.tool}.{a.argument}" for a in result.arguments if a.scoreable],
                "unscoreable": [a.as_dict() for a in unscoreable],
            },
        )
        for profile in unscoreable:
            result.limitation(profile.limitation())
    else:
        scoreability = Check.passed(
            SCOREABILITY_CHECK,
            f"{len(result.arguments)} argument(s) profiled; none is both high-cardinality and "
            "non-extractive",
            observed={"arguments": [a.as_dict() for a in result.arguments]},
        )
    result.checks.add(scoreability)
    events.check(scoreability)


def _check_lengths(
    request: PrepareRequest,
    context_length: int,
    result: PrepareResult,
    rows: Sequence[Row],
    decision: DecisionProfile | None,
    declarations_sha256: str | None,
    evidence: PromptMode | None,
    events: EventStream,
    picture_tokens: int = 0,
    measured_already: LengthStats | None = None,
    tools: list[Any] | None = None,
    call_probe: Mapping[str, str] | None = None,
    failed_already: TokenCountUnavailable | None = None,
) -> Check:
    """Measure every row against `context_length`, and record the check on `result`.

    `picture_tokens` is added to every row: the most a row's picture becomes.
    `measured_already` is that measurement when it was taken before, and is
    reported instead of a second one; `failed_already`, why it could not be. A
    text row without media is measured as the sequence `tune` trains
    (`measure_trained_lengths`), with `tools`, the
    declarations its template renders, and `call_probe`, the call whose ending
    the template is asked for.
    """
    embedding = is_embedding_model(request.base_model)
    measured: list[LengthStats] = []
    window = context_length
    if embedding:
        from litetune.embedding_tune import RECIPE

        window = min(window, RECIPE.max_seq_length)
        result.limitation(
            EMBEDDING_LENGTHS.format(model=request.base_model, max_seq=RECIPE.max_seq_length)
        )
    with guard(LENGTH_CHECK) as sink:
        if request.tokens is None and measured_already is None:
            sink.append(
                Check.unchecked(
                    LENGTH_CHECK,
                    "no tokenizer was supplied, so no example was measured against the "
                    f"{window}-token context window",
                    observed={"context_length": window},
                )
            )
        else:
            refusal: str | None = None
            if failed_already is not None:
                # The measurement taken before the media were opened could not
                # run; raised here so the guard records it as for text rows.
                raise failed_already
            counter = request.tokens
            if measured_already is not None:
                # A video split's, counted by the checkpoint's processor with or without a
                # tokenizer given.
                stats = measured_already
            elif counter is None:
                raise RuntimeError("the length check ran with no tokenizer and no measurement")
            elif embedding and decision is not None:
                stats = measure_embedded_lengths(rows, decision.decision, counter, window)
            elif picture_tokens == 0:
                stats, notes, refusal = measure_trained_lengths(
                    rows,
                    counter,
                    context_length,
                    evidence is not PromptMode.PRERENDERED,
                    tools,
                    call_probe,
                )
                for note in notes:
                    result.limitation(note)
            else:
                stats = measure_lengths(rows, counter, context_length, picture_tokens)
            measured.append(stats)
            if refusal is not None:
                sink.append(
                    Check.failed(LENGTH_CHECK, refusal, observed={"context_length": window})
                )
            elif stats.over_length:
                named = ", ".join(
                    f"line {o.lineno} ({o.tokens} tokens)" for o in stats.over_length[:10]
                )
                extra = len(stats.over_length) - 10
                more = f" and {extra} more" if extra > 0 else ""
                sink.append(
                    Check.failed(
                        LENGTH_CHECK,
                        f"{len(stats.over_length)}/{len(rows)} rows exceed the "
                        f"{window}-token context window: {named}{more}. They are "
                        "named rather than dropped: truncating an example removes its supervised "
                        "span, so the row still costs a training step and teaches nothing",
                        observed={
                            "over_length": [o.as_dict() for o in stats.over_length],
                            "context_length": window,
                        },
                    )
                )
            else:
                sink.append(
                    Check.passed(
                        LENGTH_CHECK,
                        f"longest example is {stats.total['max']} tokens against a "
                        f"{window}-token window",
                        observed=stats.as_dict(),
                    )
                )
    length_check = result.checks.add(sink[0])
    events.check(length_check)
    result.lengths = measured[0] if measured else Unavailable(length_check.detail)
    if isinstance(result.lengths, LengthStats) and not result.lengths.embedded:
        events.metric(
            "expected_supervised_token_fraction",
            round(result.lengths.expected_supervised_fraction, 6),
        )
        # Only where it is true: lengths were measured, the prompts are bare,
        # and the model's runtime is one litetune records as rendering a
        # declaration turn in front of them.
        if (
            declarations_sha256 is not None
            and not result.lengths.trained_sequence
            and evidence is PromptMode.RUNTIME_RENDERED
            and request.base_model is not None
            and renders_declarations_for(request.base_model)[0]
        ):
            result.limitation(DECLARATIONS_NOT_COUNTED)
    if not length_check.conclusive:
        result.limitation(
            f"token lengths were not measured ({length_check.detail}); whether every example fits "
            "the context window is unknown here. "
            + (
                "The embedding training script has no length check of its own: it sets "
                "sentence-transformers' max_seq_length and embeds what that leaves. Pass "
                f"--tokenizer {request.base_model} to measure the rows"
                if embedding
                else "`tune`'s training script measures the rendered sequence and refuses a row "
                "over max_seq_length rather than truncating it, after the training environment "
                "is provisioned"
            )
        )
    return length_check


def _split_pictures(
    result: PrepareResult,
    rows: Sequence[Row],
    content_sha256: str,
    seed: int,
    heldout: int,
    calibration: int,
    asked: int | None = None,
    *,
    by_key: bool = False,
    noun: str = "picture",
) -> tuple[tuple[list[Row], list[Row]] | None, list[Row]]:
    """An image split's (training, held-out) rows and its calibration rows, by picture.

    Rows that give the same bytes are one group (`split_grouped`), so no picture
    is both trained on and scored. `None` for the halves when the rows hold
    fewer than two pictures. A held-out or calibration split of another size
    than asked -- `asked`, the caller's --heldout-size, else `heldout` -- is one
    limitation, with the sizes the groups gave. `by_key` -- rows that supply
    groups -- places each group by its key (`split_grouped_by_key`). An audio
    split is split the same way, by clip; `noun` names what the rows give.
    """
    groups = row_split_groups(rows, pictures=True)
    grouped = (
        split_grouped_by_key(rows, groups, seed, heldout, calibration)
        if by_key
        else split_grouped(rows, groups, content_sha256, seed, heldout, calibration)
    )
    if grouped is None:
        return None, []
    train, aside, held, *moved = grouped
    if moved:
        _note_moved_groups(result, moved[0])
    wanted = heldout if asked is None else asked
    if (len(held), len(aside)) != (wanted, calibration):
        result.limitation(
            f"rows in the same group or giving the same {noun} are kept in one split, and "
            f"{len(rows)} rows are "
            f"available, so {len(held)} rows were held out, {len(aside)} set aside for "
            f"calibration and {len(train)} kept for training, where {wanted} and {calibration} "
            f"were asked. Every interval on this split is computed at n={len(held)}"
        )
    return (train, held), aside


def _note_moved_groups(result: PrepareResult, moved: Sequence[str]) -> None:
    """Say which groups `split_grouped_by_key` placed to fill a split rather than by key."""
    if moved:
        result.limitation(
            f"{len(moved)} split group(s) were placed so that no requested split is empty, not "
            f"by their key ({', '.join(map(repr, moved[:3]))}); a rows file prepared apart that "
            "shares them may put them on another side, which `tune --tasks` refuses"
        )


def _answers_check(profile: DuplicateProfile) -> Check:
    """Every prompt given more than once, and how many of them are given different answers.

    A prompt given two answers is label noise a real dataset carries, not a fault of
    the split: it passes, its rows stay on one side, and the limitation
    (`CONFLICTING_ANSWERS`) says what it costs."""
    observed = profile.as_dict()
    if profile.contradicting:
        named = "; ".join(
            "lines " + ", ".join(str(n) for n in lines[:5]) for lines in profile.contradicting[:5]
        )
        more = len(profile.contradicting) - 5
        return Check.passed(
            ANSWERS_CHECK,
            f"{profile.groups} prompt(s) are given more than once; "
            f"{len(profile.contradicting)} of them with different answers "
            f"({named}{f' and {more} more' if more > 0 else ''}), kept, each on one side",
            observed=observed,
        )
    return Check.passed(
        ANSWERS_CHECK,
        f"{profile.groups} prompt(s) are given more than once, each with one answer"
        if profile.groups
        else "no prompt is given twice",
        observed=observed,
    )


def _conflicting_answers_note(profile: DuplicateProfile, heldout: Sequence[Row] | None) -> str:
    """`CONFLICTING_ANSWERS`, with the held-out rows it touches when a split was made."""
    text = CONFLICTING_ANSWERS.format(n=len(profile.contradicting))
    if heldout is None:
        return text
    held = {row.lineno for row in heldout}
    affected = len(held & profile.contradicting_lines)
    prompts = sum(1 for lines in profile.contradicting if lines[0] in held)
    if not affected:
        return text + " None of them is in the held-out split"
    return text + (
        f" {prompts} of them are in the held-out split, as {affected} of its {len(heldout)} rows"
    )


def _note_repeated_prompt_sizes(
    result: PrepareResult,
    rows: Sequence[Row],
    train: Sequence[Row],
    heldout: Sequence[Row],
    asked: int,
) -> None:
    """Say when rows that repeat a prompt make the held-out split another size."""
    _note_supplied_group_sizes(
        result, rows, train, (), heldout, asked, 0, why="rows that repeat a prompt"
    )


def _note_supplied_group_sizes(
    result: PrepareResult,
    rows: Sequence[Row],
    train: Sequence[Row],
    calibration: Sequence[Row],
    heldout: Sequence[Row],
    asked_heldout: int,
    asked_calibration: int,
    why: str = "rows in the same supplied group",
) -> None:
    """Say when explicit text groups, or repeated prompts, make either split another size."""
    if (len(heldout), len(calibration)) != (asked_heldout, asked_calibration):
        result.limitation(
            f"{why} are kept in one split, and {len(rows)} rows are "
            f"available, so {len(heldout)} rows were held out, {len(calibration)} set aside for "
            f"calibration and {len(train)} kept for training, where {asked_heldout} and "
            f"{asked_calibration} were asked. Every interval on this split is computed at "
            f"n={len(heldout)}"
        )


def _call_probe(base_model: str | None, evidence: PromptMode | None) -> dict[str, str] | None:
    """The probe call `tune` asks the chat template to end, as `TuneRequest` builds it.

    Only for a family with a recorded call format, `runtime_rendered`; without
    a model there is no format to ask for, and a call row is measured with the
    text turn's ending.
    """
    if base_model is None or evidence is not PromptMode.RUNTIME_RENDERED:
        return None
    wire = wire_format_for(base_model)
    if not wire.known:
        return None
    from litetune.tune import CALL_PROBE_NAME

    return {"name": CALL_PROBE_NAME, "text": render_call(ToolCall(CALL_PROBE_NAME, {}), wire.name)}


def _context_length_for(request: PrepareRequest, image_mode: bool) -> int | None:
    """The window text rows are measured against; `None` for image rows, which
    refuse a window and a tokenizer rather than report ones never applied."""
    if image_mode:
        flags = [
            name
            for name, given in (
                ("--context-length", request.context_length is not None),
                ("--tokenizer (and --tokenizer-revision)", request.tokens is not None),
                (
                    "--tokenizer-revision",
                    request.tokens is None and request.tokenizer_revision is not None,
                ),
            )
            if given
        ]
        if flags:
            raise PrepareError(IMAGE_FLAGS_FOR_TEXT.format(flags=", ".join(flags)))
        return None
    if request.context_length is None:
        raise PrepareError(CONTEXT_LENGTH_REQUIRED)
    return request.context_length


def claim_output_dir(output_dir: Path, data: Path) -> OwnedFolder:
    """`output_dir` as this stage's folder (`owned.OwnedFolder`), or a refusal.

    Refused before a row is read: a folder that holds anything and no manifest
    of an earlier `prepare`; a stage file or a recorded picture or clip that is
    not the file that run wrote (`OwnedFolder.refuse_foreign`); an `images` or
    `audio` that is not a folder; and an `--output-dir` that holds `--data`
    under a name this stage writes.
    """
    try:
        folder = OwnedFolder.claim(
            output_dir,
            OWNER_MARKER,
            files=STAGE_FILES,
            folders=(IMAGES_DIR, AUDIO_DIR, VIDEO_DIR, f"{VIDEO_DIR}/{FRAMES_DIR}"),
        )
    except (RecordRefused, NotOurs) as exc:
        raise PrepareError(f"--output-dir: {exc}") from exc
    try:
        where, source = output_dir.resolve(), data.resolve()
        owned = (*STAGE_FILES, IMAGES_DIR, AUDIO_DIR, VIDEO_DIR, OWNER_MARKER)
        if (source.parent == where and source.name in owned) or any(
            source.is_relative_to(where / name) for name in (IMAGES_DIR, AUDIO_DIR, VIDEO_DIR)
        ):
            raise PrepareError(
                f"--output-dir {output_dir} would overwrite --data {data}: prepare writes "
                f"{', '.join(STAGE_FILES)} there. Name another folder, or move the data"
            )
        for media in (IMAGES_DIR, AUDIO_DIR, VIDEO_DIR, f"{VIDEO_DIR}/{FRAMES_DIR}"):
            path = output_dir / media
            if path.is_symlink() or (path.exists() and not path.is_dir()):
                raise PrepareError(
                    f"--output-dir: {path} is not a folder; prepare writes pictures and clips into "
                    "it. Move it away"
                )
        try:
            folder.refuse_foreign([*STAGE_FILES, *folder.previous])
        except (RecordRefused, NotOurs) as exc:
            raise PrepareError(f"--output-dir: {exc}") from exc
    except BaseException:
        # Refused after the claim: the folder is given back (`owned.hold`).
        folder.release()
        raise
    return folder


def _install_split(
    folder: OwnedFolder, staged: Sequence[str], remove: Sequence[str], result: PrepareResult
) -> None:
    """Move the staged split into place, remove the earlier run's leftovers, record both.

    In this order, the report afterwards (`_install_report`): the manifest that
    records the split is on disk before any report says it was written, so a
    failure at any step leaves a manifest of what is on disk -- written here, or
    by `_refusal_report` from `OwnedFolder.actual()` -- and never a success
    report beside a manifest that does not know this run's files.
    """
    try:
        folder.install(staged)
    except (RecordRefused, NotOurs) as exc:
        # Nothing was moved: a picture or clip this run writes is someone
        # else's file under the same name.
        raise PrepareError(f"--output-dir: {exc}") from exc
    _, left = folder.remove_owned(remove)
    result.removed_from_an_earlier_run = sorted(folder.removed)
    if left:
        result.limitation(
            f"{', '.join(left)} were left in place: an earlier run wrote them, and they changed "
            "since, so they are no longer this stage's to remove"
        )
    folder.record_files(folder.actual())


def _install_report(folder: OwnedFolder, result: PrepareResult) -> None:
    """The report, staged, moved into place and recorded, after everything it describes."""
    (folder.stage() / "prepare.json").write_text(
        json.dumps(result.as_dict(), indent=2, default=str), encoding="utf-8"
    )
    try:
        folder.install(["prepare.json"])
    except (RecordRefused, NotOurs) as exc:
        raise PrepareError(f"--output-dir: {exc}") from exc
    folder.record_files(folder.actual())


def _refusal_report(request: PrepareRequest, exc: BaseException, folder: OwnedFolder) -> None:
    """`prepare.json` for a run that refused or broke: the reason, and what of the split is its own.

    Decided against deleting an earlier run's split: a refusal is often a
    mistyped flag, and the split it would delete is the last good one. `tune`
    does not read this report, so the split files stay trainable; the report
    is where a reader learns they are another run's. When moving this run's
    split into place failed part way (`InstallError`), it names which files are
    this run's and which are not.
    """
    if not request.output_dir.is_dir():
        # Nothing was written, and a refusal leaves no folder behind.
        return
    # Exactly what this run moved into place, from the folder's own record.
    installed = sorted(rel for rel in folder.moved if rel != "prepare.json")
    missing = list(exc.missing) if isinstance(exc, InstallError) else []
    written = [rel for rel in installed if rel in SPLIT_FILES]
    report = {
        "schema": PREPARE_SCHEMA,
        # `refused`: the data or the request; `error`: anything else that ended
        # the run, which the command line reports as an error too.
        "outcome": "refused" if isinstance(exc, ValueError | DeclarationsError) else "error",
        "reason": str(exc),
        "request": request.as_dict(),
        "split_written": ("partly" if missing else True) if written else False,
        "installed": installed,
        "not_installed": missing,
        "removed_from_an_earlier_run": sorted(folder.removed),
        "files_from_an_earlier_run": [name for name in folder.previous if name in SPLIT_FILES],
    }
    try:
        folder.discard_staging()
        staging = folder.stage()
        (staging / "prepare.json").write_text(
            json.dumps(report, indent=2, default=str), encoding="utf-8"
        )
        folder.install(["prepare.json"])
    except (OSError, RecordRefused, NotOurs):
        # The refusal is what the caller must see; a report that could not
        # be written is logged and does not replace it.
        logger.exception("could not write the refusal to %s", request.output_dir)
    try:
        # What is on disk from this run, the report included when it was
        # moved, whatever failed before.
        folder.record_files(folder.actual())
    except OSError:
        logger.exception("could not record this run's files in %s", request.output_dir)
    finally:
        _discard_staging(folder)


def prepare(request: PrepareRequest, events: EventStream | None = None) -> PrepareResult:
    """Read, measure and split a dataset. Raises only if the file is not a dataset.

    Every other problem -- a row too long, a held-out set too small, an argument
    nothing can score -- is a recorded result, because those are facts about the
    data that a report has to carry rather than exceptions that lose them. A
    refusal is recorded in `prepare.json` too, and raised (`_refusal_report`).
    """
    folder = claim_output_dir(request.output_dir, request.data)
    try:
        # Begun before the refusal report can be written: a failure before that leaves an
        # earlier run's prepare.json as it was, and only gives the folder back.
        events = _started(request, events)
    except BaseException:
        folder.release()
        raise
    try:
        return _prepare(request, events, folder)
    except Exception as exc:
        _refusal_report(request, exc, folder)
        if isinstance(exc, InstallError):
            raise PrepareError(f"the split was not moved into place whole: {exc}") from exc
        raise
    finally:
        _discard_staging(folder)
        folder.release()


def _discard_staging(folder: OwnedFolder) -> None:
    """`folder.discard_staging()`, logged rather than raised: in a handler, an error
    removing the staging folder would replace the reason the run ended."""
    try:
        folder.discard_staging()
    except OSError:
        logger.exception("could not remove the staging folder in %s", folder.root)


def _started(request: PrepareRequest, events: EventStream | None) -> EventStream:
    # This run's own record of which host variables it dropped, so a second
    # run in one process -- a notebook, a service -- says what the first
    # one did instead of inheriting its silence.
    envs.forget_reported_drops()
    events = events or EventStream(echo_json=False)
    events.stage_started("prepare", data=str(request.data), seed=request.seed)
    return events


def _prepare(request: PrepareRequest, events: EventStream, folder: OwnedFolder) -> PrepareResult:
    # The family decides how a structured target is spelled, and it is read
    # from the model rather than asked of the caller. A run that named no
    # model gets `None`: FunctionGemma's format, and a limitation saying so.
    wire = wire_format_for(request.base_model) if request.base_model else None
    # google/embeddinggemma-2 is no LLM family: it has no rule, and its rows
    # are embedded, not scored (`embedding_tune`).
    embedding = is_embedding_model(request.base_model)
    # Image rows exist on two paths: EmbeddingGemma 2's, where the picture is
    # the row's state, and Gemma 4 E2B's, where it comes with the prompt
    # (`llm_images`). For every other model a row with an `image` is refused
    # (`IMAGES_NOT_READ`).
    objects = read_objects(request.data, images=embedding)
    if embedding:
        refuse_image_and_prompt(request.data, objects)
    image_mode = embedding and rows_are_images(request.data, objects)
    if image_mode and request.base_model != EMBEDDING_MODEL:
        raise PrepareError(
            f"{request.data} holds image rows, and {request.base_model} takes text only (its "
            f"config.json has no vision_config); {IMAGE_ROWS_FOR}"
        )
    # Video rows exist for the models with a `VideoSpec` (`llm_video`); for every other model a
    # row with a `video` is refused, with why where its family's checkpoints take video.
    refuse_video_rows(request.base_model, objects)
    video_spec = None if embedding else video_spec_for(request.base_model)
    llm_video = video_spec is not None and any(has_video(obj) for _, obj in objects)
    if llm_video:
        mixed = media_mix_problem(objects, VIDEO_MEDIA)
        if mixed is not None:
            raise PrepareError(f"{request.data}:{mixed[0]}: {mixed[1]}")
    picture_spec = picture_spec_for(request.base_model)
    llm_images = (
        not embedding and picture_spec is not None and any(has_image(obj) for _, obj in objects)
    )
    spec = picture_spec or GEMMA4_E2B
    ignored_images = (
        0 if embedding or llm_images else sum(1 for _, obj in objects if has_image(obj))
    )
    if ignored_images and request.base_model is None:
        raise PrepareError(IMAGES_WITHOUT_A_MODEL.format(count=ignored_images))
    if ignored_images and (kin := image_family_spec(request.base_model)) is not None:
        raise PrepareError(
            IMAGES_FOR_ANOTHER_ID_OF.format(model=request.base_model, image_model=kin.model)
        )
    if ignored_images:
        raise PrepareError(IMAGES_NOT_READ.format(count=ignored_images, model=request.base_model))
    # Audio rows exist on one path, Gemma 4's and Bolt's (`llm_audio`); for every other model a
    # row with an `audio` is refused (`AUDIO_NOT_READ`).
    llm_audio = (
        not embedding
        and is_audio_model(request.base_model)
        and any(has_audio(obj) for _, obj in objects)
    )
    ignored_audio = 0 if llm_audio else sum(1 for _, obj in objects if has_audio(obj))
    if ignored_audio and request.base_model is None:
        raise PrepareError(AUDIO_WITHOUT_A_MODEL.format(count=ignored_audio))
    if ignored_audio and (audio_kin := audio_family_spec(request.base_model)) is not None:
        raise PrepareError(
            AUDIO_FOR_ANOTHER_ID_OF.format(model=request.base_model, audio_model=audio_kin.model)
        )
    if ignored_audio:
        raise PrepareError(AUDIO_NOT_READ.format(count=ignored_audio, model=request.base_model))
    if llm_audio:
        refuse_mixed_media(request.data, objects)
    context_length = _context_length_for(request, image_mode)
    decision: DecisionProfile | None = None
    image_stats: ImageStats | None = None
    audio_stats: AudioStats | None = None
    video_stats: VideoStats | None = None
    # The files a video split's frames and manifests are, relative to --output-dir, written
    # into the staging folder as they are decoded.
    video_files: list[str] = []
    # The rows' lengths when they were measured before the pictures were opened,
    # or why they could not be.
    lengths: LengthStats | None = None
    length_failure: TokenCountUnavailable | None = None
    if llm_audio and is_decision_split(objects, request.questions):
        raise PrepareError(
            f"these rows give audio clips and are read as decisions (labels, or --questions). "
            f"litetune trains {request.base_model} on audio clips with a text answer per row: "
            "give each row a 'completion'"
        )
    if llm_audio and request.declarations is not None:
        raise PrepareError(
            "these rows give audio clips, and --declarations was given. litetune trains Gemma 4 "
            "on audio clips with text answers only, never with a tool list"
        )
    if llm_video and video_spec is not None:
        if is_decision_split(objects, request.questions):
            raise PrepareError(
                f"these rows give videos and are read as decisions (labels, or --questions). "
                f"litetune trains {video_spec.model} on videos with a text answer per row: give "
                "each row a 'completion'"
            )
        if request.declarations is not None:
            raise PrepareError(
                f"these rows give videos, and --declarations was given. litetune trains "
                f"{video_spec.picture.name} on videos with text answers only, never with a tool "
                "list"
            )
    if llm_images and is_decision_split(objects, request.questions):
        raise PrepareError(
            f"these rows give pictures and are read as decisions (labels, or --questions). "
            f"litetune trains {spec.model} on pictures with a text answer per row: give each row "
            "a 'completion', or train decisions on pictures with --base-model "
            f"{EMBEDDING_MODEL}"
        )
    if llm_images and request.declarations is not None:
        raise PrepareError(
            f"these rows give pictures, and --declarations was given. litetune trains {spec.name} "
            "on pictures with text answers only, never with a tool list"
        )
    if has_schema(objects):
        if image_mode or llm_images or llm_audio or llm_video:
            raise PrepareError(
                "these rows give a 'schema' and media. litetune trains structured output on "
                "text rows only"
            )
        if request.declarations is not None:
            raise PrepareError(
                "these rows give a 'schema', and --declarations was given. A structured-output "
                "model answers with a JSON value its schema describes, never with a tool call"
            )
        if is_decision_split(objects, request.questions) or any(
            "label" in obj for _, obj in objects
        ):
            raise PrepareError(
                "these rows give a 'schema' and are read as decisions (labels, or --questions). "
                "A structured-output row's answer is its 'target'"
            )
    if image_mode or is_decision_split(objects, request.questions):
        if request.declarations is not None:
            raise PrepareError(
                "these are decision rows, and --declarations was given. A decision model "
                "answers with the id of an option, never with a tool call, so there is nothing "
                "for a tool list to check"
            )
        refusal = (
            decision_model_refusal(request.base_model)
            if request.base_model and not embedding
            else None
        )
        if refusal is not None:
            raise PrepareError(refusal)
        if image_mode:
            asked, questions_sha256, located = read_image_rows(
                request.data, objects, request.questions
            )
        else:
            asked, questions_sha256, rows = read_decision_rows(
                request.data, objects, request.questions
            )
        if (
            embedding
            and request.base_model is not None
            and (refusal := embedding_decision_refusal(asked, request.base_model)) is not None
        ):
            raise PrepareError(refusal)
        if asked.mirror is not None and not image_mode:
            raise PrepareError(MIRROR_NEEDS_PICTURES.format(model=EMBEDDING_MODEL))
        if image_mode:
            # After every refusal the rows file alone can give: opening the
            # images provisions an environment.
            rows, image_stats = image_rows(
                request.data, located, request.images or PillowImageInspector()
            )
        decision = DecisionProfile(
            decision=asked,
            questions=request.questions,
            questions_sha256=questions_sha256,
            rows=_count_by_option(asked, rows),
        )
    else:
        if embedding:
            raise PrepareError(EMBEDDING_NOT_A_DECISION.format(model=request.base_model))
        if request.calibration_fraction is not None or request.calibration_size is not None:
            raise PrepareError(
                "a calibration split is set aside for decision rows only, and these rows are not "
                "decisions: they give completions or targets, and no --questions was given"
            )
        rows = _rows_from(request.data, objects, wire, preparing=True)
        # Before the media are located or opened: `tune` refuses such a split
        # before training, and with these words.
        family = _family_of(request.base_model)
        _refuse_mixed_prompt_modes(request.data, rows, family)
        if llm_images:
            if prompt_evidence([row.prompt for row in rows], family).mode is PromptMode.PRERENDERED:
                raise PrepareError(
                    "these rows give pictures, and their prompts already carry turn markers. A "
                    "picture goes into the prompt through the template the runtime renders, so "
                    "rows with pictures give the user's text alone"
                )
            # Every refusal the rows file alone can give, first; then the
            # lengths, the text and the most a picture becomes, when a tokenizer
            # was given; and only for rows that fit, opening the pictures, which
            # provisions an environment. The lengths are measured once and the
            # length check below reports this measurement.
            picture_files = locate_llm_images(request.data, objects, rows, spec)
            if request.tokens is not None and context_length is not None:
                try:
                    lengths = measure_lengths(
                        rows, request.tokens, context_length, spec.picture_tokens
                    )
                except TokenCountUnavailable as exc:
                    # Reported by the length check's guard, as for text rows.
                    length_failure = exc
            if lengths is None or not lengths.over_length:
                rows, image_stats = open_llm_images(
                    request.data,
                    rows,
                    picture_files,
                    request.images or PillowImageInspector(env=envs.TRAIN_VISION),
                )
        if llm_video and video_spec is not None:
            if prompt_evidence([row.prompt for row in rows], family).mode is PromptMode.PRERENDERED:
                raise PrepareError(
                    "these rows give videos, and their prompts already carry turn markers. A "
                    "video goes into the prompt through the template the runtime renders, so "
                    "rows with videos give the user's text alone"
                )
            # Every refusal the rows file alone can give, first; then the clips are decoded,
            # which provisions an environment, into the staging folder, and the lengths are
            # the processor's own count of each row.
            clip_files = locate_llm_videos(request.data, objects, rows, video_spec)
            rows, video_stats, video_files, video_tokens = open_llm_videos(
                request.data,
                rows,
                clip_files,
                video_spec,
                request.videos or TorchcodecVideoDecoder(),
                folder.stage(),
            )
            if context_length is not None:
                lengths = video_lengths(rows, video_tokens, context_length, video_stats.decoder)
        if llm_audio:
            if prompt_evidence([row.prompt for row in rows], family).mode is PromptMode.PRERENDERED:
                raise PrepareError(
                    "these rows give audio clips, and their prompts already carry turn markers. "
                    "A clip goes into the prompt through the template the runtime renders, so "
                    "rows with audio clips give the user's text alone"
                )
            # Read in this process with the standard library, which provisions
            # nothing, so the clips are read with the rows' other refusals, and
            # then the lengths are measured once, with the most a clip becomes.
            clips = locate_llm_audio(request.data, objects, rows)
            rows = [replace(row, audio=clip) for row, clip in zip(rows, clips, strict=True)]
            audio_stats = _audio_stats(rows)
            if request.tokens is not None and context_length is not None:
                try:
                    lengths = measure_lengths(rows, request.tokens, context_length, CLIP_TOKENS)
                except TokenCountUnavailable as exc:
                    length_failure = exc
    # Before anything is profiled or split: a row calling a tool the prompt will
    # never offer is a row that cannot be trained, and saying so after a split
    # has been written means the caller re-runs the stage to learn it.
    declarations_sha256 = None
    evidence = prompt_evidence([row.prompt for row in rows], _family_of(request.base_model)).mode
    tune_read_the_calls = False
    if request.base_model is not None and not embedding and evidence is not None:
        tune_read_the_calls = _refuse_what_tune_refuses(request, request.base_model, evidence, rows)
    # Compared as `verify` scores the family named: SmolVLM2's `<end_of_utterance>` ends an
    # answer there (`metrics.terminators_of`), and every other family's as it always was.
    with terminators_of(_family_of(request.base_model)):
        _refuse_disagreeing_answers(request.data, rows, calls_read=tune_read_the_calls)
    # The format the calls in a completion are read in: the family's, else
    # FunctionGemma's when no model was named, as the rows are rendered.
    calls_wire = wire.name if wire is not None else None
    # What the chat template renders ahead of a bare prompt, as `tune` hands it over.
    tools = (
        read_declarations(request.declarations, calls_wire)[0]
        if request.declarations is not None
        else None
    )
    if request.declarations is not None:
        declarations_sha256 = recorded_digest(
            refuse_undeclared_tools(
                rows,
                request.data,
                request.declarations,
                calls_wire,
                completions=wire is None or wire.known,
            ),
            request.declarations,
            evidence is PromptMode.PRERENDERED,
        )
    elif request.base_model is not None:
        refuse_calls_without_declarations(rows, request.base_model)
    content_sha256 = hash_file(request.data)
    result = PrepareResult(
        request=request,
        checks=CheckSet(name=f"prepare:{request.data.name}"),
        content_sha256=content_sha256,
        n_rows=len(rows),
        identity=_identity(request.base_model, wire),
        declarations_sha256=declarations_sha256,
        decision=decision,
        images=image_stats,
        audio=audio_stats,
        video=video_stats,
        groups_used=any(row.group is not None for row in rows),
        groups_count=len({row.group for row in rows if row.group is not None}),
        structured_output=structured.one_schema(row.target for row in rows),
        duplicates=duplicate_profile(rows),
    )
    # Only where a call was rendered: a row that gives its completion is trained
    # as written, in whatever format it is in.
    if wire is None and any(isinstance(row.target, ToolCall) and row.rendered for row in rows):
        result.limitation(ASSUMED_WIRE_FORMAT)
    if result.structured_output is not None and (
        note := structured.schema_note(result.structured_output.schema)
    ):
        result.limitation(note)
    if request.declarations is not None and wire is None and any(not r.rendered for r in rows):
        result.limitation(
            f"the completions this file gives were read against {request.declarations} in "
            "FunctionGemma's call format, because no --base-model was named; a call written in "
            "another family's format reads as no call there and was not checked"
        )
    if (
        request.declarations is not None
        and wire is not None
        and not wire.known
        and any(not row.rendered for row in rows)
    ):
        result.limitation(
            f"the completions this file gives were not read against {request.declarations}: "
            f"litetune records no call format for {request.base_model}, so it cannot read the "
            "calls in them. Only the targets were checked against the declarations"
        )
    if decision is not None:
        if embedding:
            result.limitation(EMBEDDING_CALIBRATION_UNUSED)
        elif request.base_model is None:
            result.limitation(DECISION_MODEL_UNNAMED)
        elif (unmeasured := decision_model_limitation(request.base_model)) is not None:
            result.limitation(unmeasured)
        if request.questions is None:
            result.limitation(DECISION_INFERRED.format(question=decision.decision.question))
        if decision.decision.type != "choice":
            kind = decision.decision.type
            result.limitation(
                DECISION_TYPE_LESS_MEASURED.format(kind=kind, measured=TYPE_MEASURED[kind])
            )
    events.metric("rows", len(rows), source=str(request.data))

    if decision is not None and request.tokens is not None and image_stats is None:
        refuse_tokenizer_specials(rows, request.data, request.tokens, result)
    if image_stats is not None and image_stats.duplicate_rows:
        result.limitation(IMAGE_DUPLICATES.format(count=image_stats.duplicate_rows))
    if llm_images:
        result.limitation(llm_images_read(spec))
        if request.tokens is not None:
            result.limitation(llm_image_lengths(spec))
    if video_stats is not None:
        result.limitation(LLM_VIDEO_READ.format(recipe=video_stats.recipe))
    if audio_stats is not None:
        audio_spec = audio_spec_for(request.base_model)
        result.limitation(llm_audio_read(audio_spec.model if audio_spec else AUDIO_MODEL))
        if request.tokens is not None:
            result.limitation(LLM_AUDIO_LENGTHS)
        if audio_stats.soft_tokens_differ:
            result.limitation(
                SOFT_TOKENS_DIFFER.format(
                    count=audio_stats.soft_tokens_differ, files=audio_stats.files
                )
            )

    # -- lengths -----------------------------------------------------------
    length_check: Check | None = None
    if context_length is None:  # image rows (`_context_length_for`)
        result.lengths = Unavailable(IMAGE_ROWS_NOT_COUNTED)
        result.skipped.append(SkippedCheck(LENGTH_CHECK, IMAGE_ROWS_NOT_COUNTED))
    else:
        length_check = _check_lengths(
            request,
            context_length,
            result,
            rows,
            decision,
            declarations_sha256,
            evidence,
            events,
            spec.picture_tokens if llm_images else CLIP_TOKENS if llm_audio else 0,
            lengths,
            tools,
            _call_probe(request.base_model, evidence),
            length_failure,
        )

    # -- scoreability, before anyone pays for a GPU -------------------------
    if decision is not None:
        result.skipped.append(SkippedCheck(SCOREABILITY_CHECK, NO_SCOREABILITY_FOR_DECISIONS))
    else:
        _check_scoreability(result, rows, events)

    # -- headroom: the hook, reported as unmeasured until a probe exists ----
    result.slices = profile_slices(rows, request.headroom)
    if request.headroom is None:
        result.limitation(NO_HEADROOM_MEASUREMENT)
    else:
        for slice_profile in result.slices:
            base = slice_profile.base_accuracy
            # `has_headroom is False` already implies a measured proportion --
            # it returns None when the accuracy is Unavailable. The isinstance
            # states that invariant where it is relied on, so a later change to
            # the property fails the type check instead of raising here.
            if slice_profile.has_headroom is False and isinstance(base, Proportion):
                result.limitation(
                    f"slice {slice_profile.name!r} ({slice_profile.n} examples): the untuned "
                    f"base already scores {base.value:.4f}, at or above "
                    f"{NO_HEADROOM_ABOVE}. "
                    "A fine-tune measured on this slice reports roughly zero whatever it did, so "
                    "the slice cannot show a gain and should not be read as evidence of one"
                )

    # -- one answer per prompt ---------------------------------------------
    answers_check = result.checks.add(_answers_check(result.duplicates))
    events.check(answers_check)
    if result.duplicates.rows:
        result.limitation(
            f"{result.duplicates.rows} row(s) repeat the prompt of an earlier row "
            f"({result.duplicates.groups} prompt(s) given more than once, whitespace collapsed). "
            "The rows of one prompt are kept in one split, so no held-out row asks what training "
            "already answered; each copy still weighs as a row of its own in training"
        )

    # -- the split ---------------------------------------------------------
    heldout_n = heldout_size_for(len(rows), request.heldout_fraction, request.heldout_size)
    asked_rows = len(rows) * request.heldout_fraction
    if request.heldout_size is None and not math.isclose(heldout_n, asked_rows, abs_tol=1e-9):
        result.limitation(
            f"--heldout-fraction {request.heldout_fraction} of {len(rows)} rows is "
            f"{asked_rows:g} rows; rounded, and with at least one row held out and one trained "
            f"on, {heldout_n} were held out: a share of {heldout_n / len(rows):.2f}"
        )
    # Rows split by picture report their sizes once, after the grouping
    # (`_split_pictures`), which may move them again; so do rows that repeat
    # a prompt (`content_key`).
    explicit_groups = result.groups_used
    grouped = (
        llm_images
        or llm_audio
        or llm_video
        or image_stats is not None
        or explicit_groups
        or result.duplicates.rows > 0
    )
    # The rows each split group holds, when the split is by group: whether a
    # failed split had only one.
    split_groups: list[str] = []
    if request.heldout_size is not None and heldout_n != request.heldout_size and not grouped:
        # Silently handing back 99 when 500 was asked for is the shape of every
        # failure in this codebase's history: the caller reads their own number
        # back out of the spec and never learns it was not honoured.
        result.limitation(
            f"a held-out split of {request.heldout_size} was requested but only {len(rows)} rows "
            f"are available, so {heldout_n} were held out and the training set has "
            f"{len(rows) - heldout_n}. Every interval on this split is computed at n={heldout_n}, "
            "not at the size that was asked for"
        )
    if llm_images and heldout_n >= 1:
        # By picture, as EmbeddingGemma 2's image rows are: rows that give the
        # same bytes go to one side, so no held-out row asks about a picture the
        # model was trained on.
        halves, _ = _split_pictures(
            result,
            rows,
            content_sha256,
            request.seed,
            heldout_n,
            0,
            request.heldout_size,
            by_key=explicit_groups,
        )
    elif llm_video and heldout_n >= 1:
        # By clip, as pictures are: rows asking about one video go to one side.
        halves, _ = _split_pictures(
            result,
            rows,
            content_sha256,
            request.seed,
            heldout_n,
            0,
            request.heldout_size,
            by_key=explicit_groups,
            noun="video",
        )
    elif llm_audio and heldout_n >= 1:
        # By clip, as pictures are: rows giving the same bytes go to one side.
        # Rows of one speaker stay on one side only when the file gives them
        # one `group`, which `_split_pictures` honours; nothing else here knows
        # who is speaking.
        halves, _ = _split_pictures(
            result,
            rows,
            content_sha256,
            request.seed,
            heldout_n,
            0,
            request.heldout_size,
            by_key=explicit_groups,
            noun="audio clip",
        )
    elif explicit_groups and image_stats is None and heldout_n >= 1:
        split_groups = row_split_groups(rows, pictures=False)
        grouped_rows = split_grouped_by_key(rows, split_groups, request.seed, heldout_n, 0)
        halves = (grouped_rows[0], grouped_rows[2]) if grouped_rows is not None else None
        if decision is None and grouped_rows is not None:
            _note_moved_groups(result, grouped_rows[3])
            _note_supplied_group_sizes(
                result,
                rows,
                grouped_rows[0],
                grouped_rows[1],
                grouped_rows[2],
                request.heldout_size if request.heldout_size is not None else heldout_n,
                0,
            )
    elif image_stats is not None:
        # EmbeddingGemma 2's image rows: split by picture once the calibration
        # size is known, below.
        halves = (
            split_rows(rows, content_sha256, request.seed, heldout_n) if heldout_n >= 1 else None
        )
    else:
        # Rows that repeat a prompt are one group (`row_split_groups`); with
        # none repeated every group is one row, and this is `split_rows`.
        split_groups = row_split_groups(rows, pictures=False)
        by_content = (
            split_grouped(rows, split_groups, content_sha256, request.seed, heldout_n, 0)
            if heldout_n >= 1
            else None
        )
        halves = (by_content[0], by_content[2]) if by_content is not None else None
        if decision is None and by_content is not None and result.duplicates.rows:
            _note_repeated_prompt_sizes(
                result, rows, by_content[0], by_content[2], request.heldout_size or heldout_n
            )
    calibration_rows: list[Row] = []
    # The files this run writes, relative to --output-dir, in the order they
    # are moved into place: media first, then the split, the report last.
    staged_files: list[str] = []
    options_check = None
    calibration_check = None
    if decision is not None and halves is not None:
        calibration_n = calibration_size_for(
            len(rows),
            heldout_n,
            request.calibration_fraction or DEFAULT_CALIBRATION_FRACTION,
            request.calibration_size,
        )
        if request.calibration_size is not None and calibration_n != request.calibration_size:
            result.limitation(
                f"a calibration split of {request.calibration_size} was requested but only "
                f"{len(rows) - heldout_n} rows are left after the held-out split, so "
                f"{calibration_n} were set aside"
            )
        if image_stats is None and not explicit_groups:
            # As `split_calibration` does, by the same groups as the rows above.
            by_content = split_grouped(
                rows, split_groups, content_sha256, request.seed, heldout_n, calibration_n
            )
            if by_content is None:
                halves = None
            else:
                train_part, calibration_rows, heldout_part = by_content
                halves = (train_part, heldout_part)
                if result.duplicates.rows:
                    _note_supplied_group_sizes(
                        result,
                        rows,
                        train_part,
                        calibration_rows,
                        heldout_part,
                        request.heldout_size if request.heldout_size is not None else heldout_n,
                        calibration_n,
                        why="rows that repeat a prompt",
                    )
        elif image_stats is not None:
            halves, calibration_rows = _split_pictures(
                result,
                rows,
                content_sha256,
                request.seed,
                heldout_n,
                calibration_n,
                request.heldout_size,
                by_key=explicit_groups,
            )
        else:
            grouped_rows = split_grouped_by_key(
                rows, split_groups, request.seed, heldout_n, calibration_n
            )
            if grouped_rows is None:
                halves = None
            else:
                train_part, calibration_rows, heldout_part, moved = grouped_rows
                halves = (train_part, heldout_part)
                _note_moved_groups(result, moved)
                _note_supplied_group_sizes(
                    result,
                    rows,
                    train_part,
                    calibration_rows,
                    heldout_part,
                    request.heldout_size if request.heldout_size is not None else heldout_n,
                    calibration_n,
                )
    if decision is not None and halves is not None:
        decision.train = _count_by_option(decision.decision, halves[0])
        decision.calibration = _count_by_option(decision.decision, calibration_rows)
        decision.heldout = _count_by_option(decision.decision, halves[1])
        options_check = result.checks.add(_options_check(decision))
        events.check(options_check)
        if not embedding and options_check.outcome is not Outcome.FAILED:
            # The embedding path reads no calibration split (EMBEDDING_CALIBRATION_UNUSED).
            calibration_check = result.checks.add(
                _calibration_rows_check(decision, max(len(rows) - heldout_n - 1, 0))
            )
            events.check(calibration_check)
        if embedding:
            # Lazy: embedding_verify imports this module.
            from litetune.embedding_verify import GATED_K

            if (note := thin_options_note(decision.train, GATED_K)) is not None:
                result.limitation(note)
        none_option = decision.decision.none_option
        if none_option is not None and (
            0 < (oos_rows := decision.calibration[none_option]) < THIN_CALIBRATION_OOS
        ):
            result.limitation(
                f"the calibration rows hold {oos_rows} out-of-scope row(s); with fewer than "
                f"{THIN_CALIBRATION_OOS}, the threshold rule lets none of them be answered, so a "
                "single confidently misread row sets the threshold. Give the calibration split "
                f"at least {THIN_CALIBRATION_OOS}"
            )
        if none_option is not None and decision.calibration[none_option] == 0:
            result.limitation(
                f"no calibration row is labelled {none_option!r}, so `verify` cannot set the "
                "threshold by out-of-scope rejection and falls back to the error budget, which "
                "does not reject out-of-scope inputs reliably. Add out-of-scope rows, or a larger "
                "calibration split"
            )
    if result.duplicates.contradicting:
        # After the split, so it can say which held-out rows a conflict reaches.
        written = halves is not None and not any(
            check is not None and check.outcome is Outcome.FAILED
            for check in (length_check, options_check, calibration_check)
        )
        result.limitation(
            _conflicting_answers_note(result.duplicates, halves[1] if written and halves else None)
        )
    if halves is None:
        pictures = f" of {image_stats.files} picture(s)" if image_stats is not None else ""
        if audio_stats is not None:
            pictures = f" of {audio_stats.files} audio clip(s)"
        if video_stats is not None:
            pictures = f" of {video_stats.clips} video(s)"
        unsplit = "cannot be split into a training set and a held-out set"
        if len(rows) >= 2:
            # Two rows or more give no split only when they are one group.
            unsplit = (
                "form only one group -- the rows of a supplied group, and rows that repeat a "
                f"prompt, a picture or a clip, stay in one split -- so they {unsplit}"
            )
        split_check = Check.failed(
            SPLIT_CHECK,
            f"{len(rows)} row(s){pictures} {unsplit}; with no held-out data nothing downstream "
            "can be measured at all",
            observed={"rows": len(rows), "groups": len(set(split_groups)) or None},
        )
        result.checks.add(split_check)
        events.check(split_check)
    elif length_check is not None and length_check.outcome is Outcome.FAILED:
        # Deliberate: no split is written when rows do not fit. Writing one
        # anyway would put the over-length rows into a file that the next stage
        # reads without ever seeing this check, and `tune` would refuse them
        # only once its training environment is provisioned.
        #
        # Recorded as *skipped* rather than as an UNCHECKED check, following
        # `liveness.liveness_tier`. The check was never in scope; that is a
        # different statement from "it could not be performed".
        result.skipped.append(
            SkippedCheck(
                SPLIT_CHECK,
                f"not reached: {LENGTH_CHECK} did not pass, so no split was written. Fix or "
                "remove the rows it named and run prepare again",
            )
        )
    elif options_check is not None and options_check.outcome is Outcome.FAILED:
        # As for rows that do not fit: a split is the next stage's input, and
        # one that trains a model never taught some of its options would reach
        # `tune` without this check.
        result.skipped.append(
            SkippedCheck(
                SPLIT_CHECK,
                f"not reached: {OPTIONS_CHECK} did not pass, so no split was written. Add "
                "training rows for the options it named, or leave them out of the decision, and "
                "run prepare again",
            )
        )
    elif calibration_check is not None and calibration_check.outcome is Outcome.FAILED:
        # As for an option with no training row: `verify` cannot fit on this
        # calibration split, so a split written now would pass here and fail there.
        result.skipped.append(
            SkippedCheck(
                SPLIT_CHECK,
                f"not reached: {CALIBRATION_ROWS_CHECK} did not pass, so no split was written. "
                "Do what it says and run prepare again",
            )
        )
    else:
        train_rows, heldout_rows = halves
        # Every file into this run's staging folder first; moved into place
        # together once the report is written (`_install`).
        staging = folder.stage()
        media: dict[str, tuple[Path, str]] = {}
        for row in rows:
            for item in (row.image, row.audio):
                if item is not None:
                    media[item.relative] = (item.source, item.sha256)
        try:
            for relative, (source, sha) in sorted(media.items()):
                (staging / relative).parent.mkdir(parents=True, exist_ok=True)
                copy_checked(source, staging / relative, sha)
        except ImageCopyError as exc:
            raise PrepareError(str(exc)) from exc
        staged_files.extend(sorted(media))
        # Already in the staging folder: the decoder wrote them there.
        staged_files.extend(video_files)
        if video_stats is not None:
            video_stats.path = request.output_dir / VIDEO_DIR
            events.artifact(str(video_stats.path), name=VIDEO_DIR, n=video_stats.clips)
        if image_stats is not None:
            image_stats.path = request.output_dir / IMAGES_DIR
            events.artifact(str(image_stats.path), name=IMAGES_DIR, n=image_stats.files)
        if audio_stats is not None:
            audio_stats.path = request.output_dir / AUDIO_DIR
            events.artifact(str(audio_stats.path), name=AUDIO_DIR, n=audio_stats.files)
        result.train = _staged_split(staging, request.output_dir, "train.jsonl", train_rows)
        result.heldout = _staged_split(staging, request.output_dir, "heldout.jsonl", heldout_rows)
        staged_files.extend(["train.jsonl", "heldout.jsonl"])
        if decision is not None:
            result.calibration = _staged_split(
                staging, request.output_dir, "calibration.jsonl", calibration_rows
            )
            staged_files.append("calibration.jsonl")
        for split in (result.train, result.calibration, result.heldout):
            if split is None:
                continue
            events.artifact(
                str(split.path), name=split.name, n=split.n, content_hash=split.content_sha256
            )
        aside = (
            f", {result.calibration.n} for calibration" if result.calibration is not None else ""
        )
        split_check = Check.passed(
            SPLIT_CHECK,
            f"{result.train.n} training{aside} and {result.heldout.n} held-out examples, split "
            + (
                f"by the keys of {result.groups_count} supplied groups and seed {request.seed}, "
                "so another rows file prepared with this seed puts a shared group on the same side"
                if result.groups_used
                else f"by content {_bare_digest(content_sha256)[:16]} and seed {request.seed}"
            ),
            observed={
                "train": result.train.as_dict(),
                "calibration": result.calibration.as_dict() if result.calibration else None,
                "heldout": result.heldout.as_dict(),
                "split_seed": split_seed(content_sha256, request.seed),
                "groups": {"used": result.groups_used, "count": result.groups_count},
            },
        )
        result.checks.add(split_check)
        events.check(split_check)
        events.metric("heldout_examples", result.heldout.n)
        if decision is not None:
            # Beside the split it was rendered with, so `verify` and `bundle`
            # work from the decision the model learned, inferred ones included.
            decision.path = request.output_dir / "decision.json"
            (staging / "decision.json").write_text(
                decision.decision.canonical_text(), encoding="utf-8", newline=""
            )
            staged_files.append("decision.json")
            events.artifact(
                str(decision.path), name="decision.json", content_hash=decision.decision.digest()
            )

        if not embedding:
            # No floor for a training split is measured in litetune, so this
            # is a limitation, not a refusal; the one number to point at is
            # `tune`'s default optimiser batch, which such a split does not fill.
            from litetune.tune import TuneRequest

            if result.train.n < TuneRequest.batch_size:
                result.limitation(
                    f"the training split has {result.train.n} row(s), fewer than one batch of "
                    f"`tune`'s default --batch-size {TuneRequest.batch_size}, so each epoch is one "
                    "optimiser step. litetune has measured no minimum training size, and nothing "
                    "here says a split this small can teach the task"
                )
        if result.heldout.n < request.min_heldout_examples:
            # A warning that travels with every number measured on this split,
            # not a refusal. See the module docstring: 0.172 at n=64 against
            # 0.024 at n=640, with three conclusions overturned in between.
            result.limitation(
                f"the held-out split has {result.heldout.n} examples, below "
                f"{request.min_heldout_examples}: at n=64 a recipe comparison read as 0.172 and "
                "at n=640 the same comparison was 0.024, and three conclusions drawn at the "
                "smaller size were overturned. Every difference measured on this split should be "
                "treated as unresolved unless its interval says otherwise"
            )
            events.note(
                f"held-out split is {result.heldout.n} examples, below "
                f"{request.min_heldout_examples}",
                n=result.heldout.n,
                minimum=request.min_heldout_examples,
            )
        if embedding and decision is not None:
            # Lazy: embedding_verify imports this module.
            from litetune.embedding_verify import DEFAULT_MAX_CONVERSION_COST

            need = rows_to_resolve(DEFAULT_MAX_CONVERSION_COST)
            if need is not None and result.heldout.n < need:
                result.limitation(
                    EMBEDDING_GATE_ROWS.format(
                        n=result.heldout.n, need=need, gate=DEFAULT_MAX_CONVERSION_COST
                    )
                )

    # -- the report --------------------------------------------------------
    # Written whatever the outcome: a prepare that failed is exactly the run
    # whose reasons someone needs to read.
    if result.train is not None:
        # This run's set is whole: a file an earlier run wrote and this one did
        # not -- a calibration split, a decision, a picture no row names any
        # more -- is removed, when it is still the one that run wrote, so the
        # folder holds one run's split.
        remove = sorted(set(folder.previous) - set(staged_files) - {"prepare.json"})
        _install_split(folder, staged_files, remove, result)
    else:
        result.files_from_an_earlier_run = [n for n in folder.previous if n in SPLIT_FILES]
    report_path = request.output_dir / "prepare.json"
    _install_report(folder, result)
    result.report_path = report_path
    events.artifact(str(report_path), name="prepare.json")

    events.stage_finished(
        result.outcome.value,
        rows=len(rows),
        heldout=result.heldout.n if result.heldout else 0,
        limitations=len(result.limitations),
    )
    return result
