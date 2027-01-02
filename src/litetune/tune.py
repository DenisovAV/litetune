"""`tune`: supervised fine-tuning, with the loss on the completion only.

The training itself runs inside `envs.TRAIN` as a generated script. This process
never imports torch -- that is the entire reason the per-stage environments
exist, since `torch`/`transformers` and `litert-torch`/`numpy<2.1` cannot share
an interpreter. Everything here writes a config, runs a subprocess, and reads
what it wrote back.

**The loss is masked to the completion.** In the data shape this tool was built
for the tool declarations are roughly 330 of roughly 350 tokens, so without
masking about 94% of the gradient goes into memorising a header that is already
sitting on the model's input. This is not a style preference. A LoRA run without
masking reached a *lower* training loss than a masked one -- 0.50 against 1.45 --
and scored **0.0625 against a 0.5625 base**: nine times worse than doing nothing
at all. The loss curve reported success from the first step to the last, and the
label-free liveness tier passed it too. The only instrument that caught it was
held-out measurement.

**So the mask is reported as a number, not assumed.** The script counts the
positions its `labels` mask and the tokens its prompts rendered to, and both
travel with the result beside `supervised_token_fraction`, which is near 0.07 on
this data shape. Fewer masked positions than prompt tokens means the mask
silently did not apply and the run is the failure above. That is a `failed`
check, and it is the one thing in this module that stops a pipeline. A corpus
whose completions are most of its tokens -- long generations -- masks every
prompt token as well, and passes.

**Learning rates are per method.** 1e-5 for a full fine-tune, 2e-4 for LoRA --
roughly the twentyfold difference the two methods are documented and measured to
need. A single shared rate starves one of them, and a comparison run that way
measures the rate rather than the method.

**Nothing here is verification.** A completed training run means the process
exited zero, not that the model is better. `TuneResult.verified` is a property
that returns False and is not a field, so no code path can set it otherwise --
the same construction `export.RecipeExport` uses, for the same reason.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, TypeVar

from litetune import devices, envs, jsonfile, llm_video, models, owned, structured
from litetune._version import __version__
from litetune.checks import Check, CheckSet, Outcome, guard
from litetune.decisions import Decision, DecisionError, read_questions, rendered_state_problem
from litetune.declarations import (
    DeclarationsError,
    entry_count,
    read_declarations,
    recorded_digest,
)
from litetune.events import EventStream
from litetune.exits import read_returncode
from litetune.llm_audio import (
    AUDIO_ATTENTION_SOURCE,
    AUDIO_CLIP_SOURCE,
    AUDIO_ORDER,
    AUDIO_SPECS,
    AUDIO_TOKEN,
    MAX_AUDIO_TOKENS,
    MICRO_BATCH,
    audio_family_spec,
    audio_models,
    audio_rows_in,
    audio_spec_for,
)
from litetune.llm_audio import record_problem as audio_record_problem
from litetune.llm_images import (
    FROZEN_PREFIXES,
    GEMMA4_E2B,
    PICTURE_SPECS,
    PROCESSOR_FILES,
    TEMPLATE_FILE,
    TEMPLATE_REVISION,
    TEMPLATE_SHA256,
    ImageRowError,
    MediaRef,
    PictureSpec,
    checkpoint_spec,
    frozen_problem,
    image_family_spec,
    picture_spec_for,
    split_media,
)
from litetune.llm_video import VIDEO_TURN_SOURCE, split_media_for
from litetune.lora import ADAPTER_RECORD
from litetune.metrics import (
    START_CALL,
    ToolCall,
    call_format,
    runtime_calls,
    text_after_the_calls,
)
from litetune.models import (
    PROVENANCE_NAME,
    identify,
    renders_declarations_for,
    wire_format_for,
)
from litetune.owned import OWNED as _OWNED
from litetune.owned import OWNED_PATHS_SOURCE, output_root
from litetune.picture_orientation import UPRIGHT_SOURCE
from litetune.prepare import (
    VIDEO_NOT_BUILT_FOR,
    VIDEO_NOT_READ,
    PrepareError,
    Row,
    control_text,
    control_text_held,
    decision_model_limitation,
    decision_model_refusal,
    read_objects,
    read_rows,
    refuse_undeclared_tools,
    render_call,
)
from litetune.progress import (
    PROGRESS_FILE_NAME,
    PROGRESS_SCRIPT_SOURCE,
    ProgressWatcher,
    fresh_progress_file,
)
from litetune.prompt_mode import (
    RENDERING_SOURCE,
    PromptMode,
    PromptModeDecision,
    prompt_evidence,
    rendered_markers,
)
from litetune.quantized_base import (
    AUTO,
    COMPUTE_DTYPE,
    NF4,
    NONE,
    QUANTIZATION,
    QUANTIZED_BASE_CHECK,
    QUANTIZED_BASE_FLAG,
    QUANTIZED_BASE_SOURCE,
    QuantizedBaseDecision,
    decide,
    merge_memory_warning,
    out_of_memory_advice,
    read_size,
)
from litetune.quantized_base import CHOICES as QUANTIZED_BASE_CHOICES
from litetune.storage import hash_file

logger = logging.getLogger(__name__)

TUNE_SCHEMA = "litetune.tune/1"

# The check the prompt-mode decision is recorded under, and the flag that keeps a
# declared mode the training prompts contradict. Library messages name the flag
# too: a refusal is read by whoever typed the command.
PROMPT_MODE_CHECK = "prompt mode"
DECLARATIONS_CHECK = "tool declarations"
DECISION_CHECK = "decision"
CALLS_CHECK = "calls are written as the runtime reads them"
COMPLETIONS_CHECK = "every row carries its completion"
IMAGES_CHECK = "rows with a picture"
AUDIO_CHECK = "rows with an audio clip"
DELIVERY_CHECK = "the adapter can be delivered at session level"
FROZEN_CHECK = "the towers and embeddings are the base's after the merge"
AUDIO_RECORD_CHECK = "the checkpoint records how its audio tower was trained"
VIDEO_CHECK = "rows with a video"
VIDEO_RECORD_CHECK = "the checkpoint records the video recipe it was trained by"

# A name no declaration could plausibly use, rendered only to ask the template how a call ends.
CALL_PROBE_NAME = "litetune_probe"


def _check_decision(
    request: TuneRequest, path: Path, mode: PromptMode, rows: Sequence[Row]
) -> tuple[Check, Decision | None]:
    """Whether every row is the decision rendered around a state, answered with one of its ids.

    Returns the check and, when it passed, the one decision it read, which is
    the one the run records: `decision.json` is read once.

    `prepare` renders decision rows this way; a split edited by hand, or one
    rendered with another `decision.json`, reaches this stage without that, and
    would train the model on a prompt the application never sends while the
    record said otherwise.
    """
    where = {"decision": str(path)}
    try:
        asked, _ = read_questions(path)
    except DecisionError as exc:
        return Check.failed(DECISION_CHECK, str(exc), observed=where), None
    if asked.mirror is not None:
        return (
            Check.failed(
                DECISION_CHECK,
                f"{path} declares 'mirror', mirrored training copies of pictures, which only "
                "google/embeddinggemma-2's image tune makes; this run would train without them",
                observed=where,
            ),
            None,
        )
    if request.declarations is not None:
        return (
            Check.failed(
                DECISION_CHECK,
                "--decision and --declarations: a decision model answers with the id of an option, "
                "never with a tool call",
                observed=where,
            ),
            None,
        )
    if mode is not PromptMode.RUNTIME_RENDERED:
        return (
            Check.failed(
                DECISION_CHECK,
                f"a decision model is trained runtime_rendered, as the application asks it through "
                f"the runtime's chat template; these prompts are {mode.value}",
                observed=where,
            ),
            None,
        )
    refusal = decision_model_refusal(request.model)
    if refusal is not None:
        return Check.failed(DECISION_CHECK, refusal, observed=where), None
    suffix = asked.render("")
    for row in rows:
        if not row.prompt.endswith(suffix) or len(row.prompt) == len(suffix):
            return (
                Check.failed(
                    DECISION_CHECK,
                    f"{request.data}:{row.lineno}: the prompt is not a state rendered with "
                    f"{path.name}: it does not end with that decision's question and "
                    "options. Render the rows with `prepare --questions` and train on its split",
                    observed=where,
                ),
                None,
            )
        problem = rendered_state_problem(row.prompt, asked)
        if problem is not None:
            return (
                Check.failed(
                    DECISION_CHECK, f"{request.data}:{row.lineno}: {problem}", observed=where
                ),
                None,
            )
        if row.completion not in asked.ids:
            return (
                Check.failed(
                    DECISION_CHECK,
                    f"{request.data}:{row.lineno}: the completion {row.completion!r} is not one of "
                    f"the decision's options",
                    observed=where,
                ),
                None,
            )
    return (
        Check.passed(
            DECISION_CHECK,
            f"every row asks {asked.type} question {asked.question!r} over {len(asked.ids)} "
            f"options, {asked.digest()[:23]}",
            observed=where | {"sha256": asked.digest()},
        ),
        asked,
    )


def _refuse_calls_without_declarations(
    request: TuneRequest, mode: PromptMode, rows: Sequence[Row]
) -> Check | None:
    """A structured target for a declaration-rendering family, with none supplied.

    `prepare` refuses the same thing, and this is not a duplicate: a split
    written by hand reaches `tune` without passing through that stage, and the
    defect it prevents -- training an answer to a prompt 730 characters shorter
    than the one the runtime sends -- is invisible in a loss curve.

    Only in `runtime_rendered`, because only there does the runtime render the
    declarations. In `prerendered` the application has already put them into
    the prompt -- flutter_gemma does that for FunctionGemma -- so the prompt is
    the declaration and there is nothing missing. The first version of this
    asked only the family, and refused the README's own walkthrough.
    """
    if request.declarations is not None or mode is not PromptMode.RUNTIME_RENDERED:
        return None
    renders, reason = renders_declarations_for(request.model)
    if not renders:
        return None
    if not any(isinstance(row.target, ToolCall) for row in rows):
        return None
    return Check.failed(
        DECLARATIONS_CHECK,
        f"this split trains tool calls for {request.model}, whose runtime renders the tool "
        "declarations into the prompt, and no declarations were given. Pass --declarations with "
        "the same JSON bundle takes; they cannot be derived from the targets, because the "
        f"descriptions, types and required lists are the application's contract. {reason}",
        observed={"model": request.model, "declarations": None},
    )


def _refuse_declarations_for_an_unrecorded_tool_channel(
    request: TuneRequest, mode: PromptMode
) -> Check | None:
    """Declarations for a `runtime_rendered` split of a family litetune records no tool channel for.

    Training renders the declarations into the prompt the way the family's
    runtime is recorded to; for a family with no such record -- one litetune
    has not measured, or one it cannot tell -- there is no measured prompt to
    train, and `verify` would measure the candidate on whatever the runtime
    sends instead. Refused rather than trained, as the prompt-mode disagreement
    is; a split whose application renders the tools itself is `prerendered`.
    """
    if request.declarations is None or mode is not PromptMode.RUNTIME_RENDERED:
        return None
    renders, _ = renders_declarations_for(request.model)
    if renders:
        return None
    rules = identify(request.model)
    # What litetune does not know, said as that: a runtime that does render
    # tools (Gemma 4's does) may be one litetune has simply not measured.
    unknown = (
        f"litetune cannot tell which model family {request.model} is"
        if rules is None or rules.config_only
        else f"litetune records no tool channel for {rules.family}"
    )
    return Check.failed(
        DECLARATIONS_CHECK,
        f"--declarations was given for a runtime_rendered split of {request.model}, and "
        f"{unknown}: it has not measured how that runtime renders tool declarations, so it "
        "cannot train the prompt the runtime sends. If your application renders the tools into "
        "the prompt itself, the split is prerendered",
        observed={"model": request.model, "declarations": str(request.declarations)},
    )


def _config_ambiguous(model: str) -> bool:
    """Whether `model` is a checkpoint whose config names two families.

    `gemma3_text` is FunctionGemma and Gemma 3 alike, and nothing in the config
    tells them apart; `litetune.json` beside it does. A model litetune has no
    entry for at all is another statement: its calls are the caller's text.
    """
    rules = identify(model)
    return rules is not None and rules.config_only


def _marks_calls(rows: Sequence[Row]) -> bool:
    """Whether a call row's completion carries FunctionGemma's call markers."""
    return any(isinstance(row.target, ToolCall) and START_CALL in row.completion for row in rows)


def _refuse_rows_without_a_completion(request: TuneRequest, rows: Sequence[Row]) -> Check | None:
    """A row that gives a target and no completion.

    The training script trains the completion a row carries -- `build_examples`
    reads `row["completion"]` from the file -- so such a row failed there, as a
    `KeyError`, after the training environment was provisioned. `prepare`
    writes the completion from the target.
    """
    bare = [row for row in rows if row.rendered]
    if not bare:
        return None
    return Check.failed(
        COMPLETIONS_CHECK,
        f"{request.data}:{bare[0].lineno}: the row gives a target and no completion, and `tune` "
        f"trains the completion a row carries ({len(bare)} row(s) like it). Run prepare on the "
        "file, which writes each completion from its target, and train the split it writes",
        observed={"data": str(request.data), "line": bare[0].lineno, "rows": len(bare)},
    )


def _refuse_calls_of_a_family_litetune_cannot_tell(
    request: TuneRequest, mode: PromptMode, rows: Sequence[Row]
) -> Check | None:
    """Marked calls, `runtime_rendered`, for a checkpoint whose config names two families.

    The calls say FunctionGemma and the config says FunctionGemma or Gemma 3;
    whether the runtime renders the declarations into the prompt, and how a
    call turn ends, are recorded per family. Trained with `--declarations` the
    prompt may carry a turn the runtime never sends, and trained without, it
    may lack one the runtime always sends. Refused either way, naming the
    record that settles it -- which does, for such a checkpoint.
    """
    if mode is not PromptMode.RUNTIME_RENDERED or not _config_ambiguous(request.model):
        return None
    if not _marks_calls(rows):
        return None
    return Check.failed(
        DECLARATIONS_CHECK,
        f"litetune cannot tell which model family {request.model} is, and this split's calls "
        "carry FunctionGemma's call markers. Whether a runtime renders the tool declarations "
        "into the prompt is recorded per family, so the prompt this run would train cannot be "
        "told from the one the runtime sends. Record which model the checkpoint is in "
        f"{PROVENANCE_NAME} beside its config.json, as a checkpoint litetune trained does "
        '(`{"base_model": "<model id>"}`)',
        observed={"model": request.model, "declarations": str(request.declarations)},
    )


def _refuse_calls_the_runtime_would_not_read(
    request: TuneRequest, mode: PromptMode, rows: Sequence[Row]
) -> Check | None:
    """A call row whose completion the runtime would not read as its target.

    The training script ends a call row with what the chat template puts after
    a call, and that ending is only right after a call. The runtime reads a
    reply's calls only between the family's call markers -- FunctionGemma's
    `<start_function_call>` and `<end_function_call>` -- each block one whole
    call (`parser_utils.cc`); a
    model trained on calls without the markers, closed by `<end_of_turn>`,
    returned no call on 5 of 5 prompts, and splits prepared by litetune 0.1.6
    or earlier carry none. So a completion has to read, the way
    `metrics.runtime_calls` reads a reply, as exactly its target's call, with
    the target's JSON types: an escaped `7` reaches an application as the
    string `"7"`. Spelling and argument order are free, as the runtime's parser
    leaves them free; only with constrained decoding on is the order held,
    which `prepare` settles for rows it renders.

    Only where the family records a call format (FunctionGemma's or Gemma 4's),
    in `runtime_rendered`, each read at its own markers. Every call row,
    including one whose target litetune could not render: its own completion is
    still what the runtime would read.

    Text *before* the call trains: the runtime hands it over as the reply's
    text beside the call, an application still gets the call, and the ending
    the template writes still comes right after the call. Two reviews have
    proposed refusing it; refusing would refuse a dataset whose answers say
    something before calling, which is a choice its author is entitled to.
    """
    wire = wire_format_for(request.model)
    if mode is not PromptMode.RUNTIME_RENDERED or not wire.known:
        return None
    # A format whose runtime types a value by the declarations (`regex`) is read
    # with them. Without readable ones this check waits for the refusal that says
    # so (`_refuse_calls_without_declarations`, the declarations check below).
    tools: list | None = None
    if call_format(wire.name).syntax == "regex":
        if request.declarations is None:
            return None
        try:
            tools = read_declarations(request.declarations, wire.name)[0]
        except DeclarationsError:
            return None
    for row in rows:
        calls = runtime_calls(row.completion, wire.name, tools)
        if not isinstance(row.target, ToolCall):
            if calls == []:
                continue
            return Check.failed(
                CALLS_CHECK,
                f"{request.data}:{row.lineno}: the row's target is not a call, and the runtime "
                f"would read its completion {row.completion[:160]!r} as "
                + ("no reply" if calls is None else f"{calls!r}")
                + ". A call trained on a row nothing checks is a call to anything",
                observed={"data": str(request.data), "line": row.lineno},
            )
        after = text_after_the_calls(row.completion, wire.name)
        held = control_text_held(row.target.raw, wire.name)
        if calls == [row.target] and not after and held is None:
            continue
        if calls == [row.target] and held is not None:
            why = f"a string in it holds {held!r}: {control_text(wire.name)[held]}"
        elif calls == [row.target]:
            why = (
                f"text follows the call ({after[:80]!r}), which the runtime hands over as the "
                "reply's text, and the call ending the template writes is right only right "
                "after a call"
            )
        elif calls is None:
            why = "the runtime would give no reply: a block between its markers is not one call"
        elif not calls:
            why = (
                "the runtime reads no call in it: it reads one only between the call markers -- "
                "splits prepared by litetune 0.1.6 or earlier carry none"
            )
        else:
            why = f"the runtime reads it as {calls!r}"
        try:
            advice = f"or write it as prepare does: {render_call(row.target, wire.name)[:160]!r}"
        except ValueError as exc:
            advice = f"though prepare cannot write this target either: {exc}"
        return Check.failed(
            CALLS_CHECK,
            f"{request.data}:{row.lineno}: the completion {row.completion[:160]!r} does not train "
            f"its target's call, {row.target!r}: {why}. Drop the row's completion and run "
            f"prepare, which writes it from the target, {advice}",
            observed={"data": str(request.data), "line": row.lineno},
        )
    return None


def rule_thinking(model: str) -> bool | None:
    """The `enable_thinking` `model` is rendered and served with (`models.trained_thinking`)."""
    return models.trained_thinking(model)


def bundle_template_repo(model: str) -> str | None:
    """The repository the family's export takes its chat template from, or `None`."""
    rules = models.identify(model)
    for flag in rules.required_flags if rules is not None else ():
        if flag.name == models.TEMPLATE_FLAG and not flag.value_unknown:
            return flag.value
    return None


def _video_not_read(model: str, count: int) -> str:
    """Why `count` rows with a video are refused for `model`, which has no video spec: the
    reason `llm_video.VIDEO_NOT_BUILT` gives its family, or that litetune reads no videos for
    it, in `prepare`'s words."""
    rules = models.identify(model)
    family = rules.family if rules is not None else None
    if family is not None and family in llm_video.VIDEO_NOT_BUILT:
        return VIDEO_NOT_BUILT_FOR.format(
            count=count, model=model, reason=llm_video.VIDEO_NOT_BUILT[family]
        )
    return VIDEO_NOT_READ.format(count=count, model=model)


def _videos_check(request: TuneRequest, videos: Sequence[MediaRef]) -> Check:
    """Whether every row's video is one the training script will read: each distinct manifest
    read as the script reads it (`llm_video.read_manifest`), its frames' bytes included, before
    the environment is provisioned."""
    spec = llm_video.video_spec_for(request.model)
    if spec is None:
        return Check.failed(VIDEO_CHECK, _video_not_read(request.model, len(videos)))
    frames: dict[str, int] = {}
    for ref in videos:
        if ref.sha256 in frames:
            continue
        try:
            manifest = llm_video.read_manifest(ref.file, ref.sha256, spec)
        except (ValueError, OSError) as exc:
            return Check.failed(
                VIDEO_CHECK,
                f"the video {ref.relative!r}: {exc}",
                observed={"data": str(request.data), "video": ref.relative},
            )
        frames[ref.sha256] = len(manifest["frame_paths"])
    length = replace(request, trains_video=True)
    return Check.passed(
        VIDEO_CHECK,
        f"{len(videos)} rows, {len(frames)} videos of {min(frames.values())} to "
        f"{max(frames.values())} frames, each frame the bytes `prepare` wrote; trained as "
        f"pictures at {spec.picture.vision_tokens} soft tokens a frame by recipe {spec.recipe}, "
        f"on the bundle's template, rows up to max_seq_length {length.seq_length} "
        f"({length.seq_length_source})",
        observed={
            "rows": len(videos),
            "videos": len(frames),
            "frames": {"min": min(frames.values()), "max": max(frames.values())},
            "recipe": spec.recipe,
            "frame_tokens": spec.picture.vision_tokens,
            "max_seq_length": length.seq_length,
            "max_seq_length_source": length.seq_length_source,
            "environment": request.vision_env.name,
        },
    )


def _refuse_pictures_here(
    request: TuneRequest, mode: PromptMode, noun: str = "a picture", check: str = IMAGES_CHECK
) -> Check | None:
    """Why rows with a picture cannot be trained by this request, or `None`. `noun` is what
    the rows carry, a picture or a video, whose frames train as pictures, and `check` the check
    the refusal is recorded under."""
    observed = {"model": request.model, "method": request.method, "prompt_mode": mode.value}
    reason = None
    spec = picture_spec_for(request.model)
    if spec is None:
        kin = image_family_spec(request.model)
        family = (
            f" It is of {kin.model}'s family, and only that checkpoint's template, processor "
            "and budget are the ones this path was built and measured on; name it as "
            f"--model {kin.model}"
            if kin is not None
            else ""
        )
        reason = (
            f"the split's rows carry {noun}, and {request.model} is not "
            f"{_picture_models()}, the "
            f"{'one model' if len(PICTURE_SPECS) == 1 else 'models'} litetune trains on "
            f"pictures with text answers.{family}"
        )
    elif spec is not GEMMA4_E2B and spec.model.casefold() != request.model.casefold():
        # A checkpoint of litetune's own, which its record names `spec.model` the base of. The
        # new checkpoint's record would name this one's path as its base, and every stage after
        # `tune` reads a picture checkpoint's model through one record only
        # (`llm_images.named_model`): `convert` would read it against Gemma 4 E2B's spec, with
        # Gemma 4's flags and no vision extension, and once the first checkpoint moved, its
        # record would not pass. Gemma 4 E2B, the spec a record without a model is read
        # against, trains from its own checkpoints as it did.
        reason = (
            f"the split's rows carry {noun}, and {request.model} is a checkpoint trained from "
            f"{spec.model}, not {spec.model} itself. litetune trains {spec.name} on pictures "
            f"from the base only, as the checkpoint it writes then records the base it was "
            f"trained from; train again from --model {spec.model}"
        )
    elif request.method != "lora":
        reason = (
            f"the split's rows carry {noun}, and --method {request.method} was asked. litetune "
            "trains pictures with LoRA on the text tower, the vision tower and embeddings left as "
            "the base's (the converted bundle's vision encoder is exported from them); pass "
            "--method lora"
        )
    elif mode is not PromptMode.RUNTIME_RENDERED:
        reason = (
            f"the split's rows carry {noun}, and the prompt mode is {mode.value}. A picture "
            "reaches the model through the template the runtime renders, so these rows train "
            f"{PromptMode.RUNTIME_RENDERED.value} only"
        )
    elif request.declarations is not None:
        reason = (
            f"the split's rows carry {noun}, and declarations were given. litetune trains "
            f"{spec.name} on pictures with text answers only, never with a tool list"
        )
    elif request.decision is not None:
        reason = (
            f"the split's rows carry {noun}, and a decision was given. Decisions on pictures are "
            "EmbeddingGemma 2's (`tune --model google/embeddinggemma-2`)"
        )
    elif bundle_template_repo(request.model) is None:
        reason = (
            f"{request.model}: litetune's export rule names no chat template repository for it, "
            "so there is no bundle template to train the pictures on"
        )
    if reason is None:
        return None
    return Check.failed(check, reason, observed=observed)


def picture_skip_modules(model: str) -> tuple[str, ...]:
    """What a run on pictures keeps out of the 4 bits: the modules under the spec's frozen
    prefixes that hold linear layers, by their full name (`model.vision_tower`,
    `model.embed_vision`, `model.audio_tower`, `model.embed_audio`; the token embeddings are
    no linear layer), and the output head, transformers' own default that naming any module
    replaces.

    Full names, because transformers matches a name it is given from the start of a module's
    full name or as its end (`should_convert_module`, quantizers/quantizers_utils.py in
    5.27.1): `vision_tower` alone matches neither `model.vision_tower.encoder.layers.0.mlp.
    down_proj.linear` nor any other layer of the tower, which went into the 4 bits."""
    spec = checkpoint_spec(model)
    names = [
        prefix.rstrip(".")
        for prefix in spec.frozen_prefixes
        if not prefix.rstrip(".").endswith(("embed_tokens", "embed_tokens_per_layer"))
    ]
    return (*names, "lm_head")


def _picture_models() -> str:
    """The models litetune trains on pictures, as a refusal names them."""
    names = [s.model for s in PICTURE_SPECS]
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} or {names[-1]}"


def _media_check_name(path: Path, media: tuple[str, ...]) -> str:
    """The check a refusal of `path`'s media is recorded under.

    `AUDIO_CHECK` when `media` reads audio clips and a row gives one and no
    picture, `IMAGES_CHECK` otherwise, as every such refusal was before audio
    rows. Only the name is
    decided here: the refusal itself is `split_media`'s, so a line that cannot
    be read as an object names nothing and is passed over.
    """
    if "video" in media:
        # A split for a model with a video spec: a row's video names its refusal, as an audio
        # clip does below.
        try:
            return VIDEO_CHECK if llm_video.video_rows_in(path) else IMAGES_CHECK
        except (OSError, UnicodeDecodeError):
            return IMAGES_CHECK
    if "audio" not in media:
        return IMAGES_CHECK
    try:
        lines = [line for _, line in jsonfile.jsonl_lines(jsonfile.jsonl_text(path))]
    except (OSError, UnicodeDecodeError):
        return IMAGES_CHECK
    for line in lines:
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get("audio") is not None and obj.get("image") is None:
            return AUDIO_CHECK
    return IMAGES_CHECK


def _refuse_audio_here(request: TuneRequest, mode: PromptMode) -> Check | None:
    """Why rows with an audio clip cannot be trained by this request, or `None`.

    What `_refuse_pictures_here` refuses for pictures, said of audio clips, and
    a declared micro-batch above `llm_audio.MICRO_BATCH`, the one the spike
    trained audio rows in and the only one measured.
    """
    observed = {
        "model": request.model,
        "method": request.method,
        "prompt_mode": mode.value,
        "micro_batch_size": request.micro_batch_size,
    }
    reason = None
    spec = audio_spec_for(request.model)
    if spec is None:
        kin = audio_family_spec(request.model)
        family = (
            f" It is of {kin.model}'s family, and only that checkpoint's template, processor "
            "and audio tower are the ones this path was built and measured on; name it as "
            f"--model {kin.model}"
            if kin is not None
            else ""
        )
        reason = (
            f"the split's rows carry an audio clip, and {request.model} is not "
            f"{audio_models()}, the "
            f"{'one model' if len(AUDIO_SPECS) == 1 else 'models'} litetune trains on audio "
            f"clips with text answers.{family}"
        )
    elif spec is not GEMMA4_E2B and spec.model.casefold() != request.model.casefold():
        # As for pictures (`_refuse_pictures_here`): a checkpoint's record names one base.
        reason = (
            f"the split's rows carry an audio clip, and {request.model} is a checkpoint trained "
            f"from {spec.model}, not {spec.model} itself. litetune trains {spec.name} on audio "
            f"clips from the base only, as the checkpoint it writes then records the base it "
            f"was trained from; train again from --model {spec.model}"
        )
    elif request.method != "lora":
        reason = (
            f"the split's rows carry an audio clip, and --method {request.method} was asked. "
            "litetune trains audio clips with LoRA on the text tower, the audio tower and "
            "embeddings left as the base's (the converted bundle's audio encoder is exported from "
            "them); pass --method lora"
        )
    elif mode is not PromptMode.RUNTIME_RENDERED:
        reason = (
            f"the split's rows carry an audio clip, and the prompt mode is {mode.value}. A clip "
            "reaches the model through the template the runtime renders, so these rows train "
            f"{PromptMode.RUNTIME_RENDERED.value} only"
        )
    elif request.micro_batch_size is not None and request.micro_batch_size > MICRO_BATCH:
        reason = (
            f"the split's rows carry an audio clip, and --micro-batch-size "
            f"{request.micro_batch_size} was asked. litetune trains audio clips {MICRO_BATCH} per "
            "forward, the one size measured; a clip's features have a length of their own"
        )
    elif request.declarations is not None:
        reason = (
            "the split's rows carry an audio clip, and declarations were given. litetune trains "
            "Gemma 4 on audio clips with text answers only, never with a tool list"
        )
    elif request.decision is not None:
        reason = (
            "the split's rows carry an audio clip, and a decision was given. litetune trains "
            "Gemma 4 on audio clips with a text answer per row"
        )
    elif bundle_template_repo(request.model) is None:
        reason = (
            f"{request.model}: litetune's export rule names no chat template repository for it, "
            "so there is no bundle template to train the audio clips on"
        )
    if reason is None:
        return None
    return Check.failed(AUDIO_CHECK, reason, observed=observed)


def _trained_on(families: tuple[str, ...], specs: tuple[PictureSpec, ...]) -> tuple[str, ...]:
    """Of `families`, whose base with LoRA slots keeps the encoder, those this path trains on
    that medium: the families of `specs`."""
    trained = {s.family for s in specs}
    return tuple(f for f in families if f in trained) or ("no family",)


def _refuse_adapter_delivery(
    request: TuneRequest, rules: models.ModelRules | None, pictures: bool, audio: bool = False
) -> Check | None:
    """Why this run's adapter could not be delivered at session level, or `None`.

    Asked before anything is provisioned: the adapter is only worth training if
    a base with LoRA slots can be exported for it and the file it becomes can be
    verified -- facts about the family, the target set and the rows, all known now.
    """
    if request.delivery != "adapter":
        return None
    observed = {"model": request.model, "delivery": request.delivery}
    if pictures and not (rules is not None and rules.lora_base_vision):
        # A base keeps a vision encoder only where the family's rule says so
        # (`ModelRules.lora_base_vision`): without one, a session sent a picture
        # has nothing to encode it with.
        reason = (
            "the split's rows carry a picture, and --delivery adapter was asked. litetune "
            "trains pictures for a base with LoRA slots and a vision encoder only for "
            f"{', '.join(_trained_on(models.lora_vision_base_families(), PICTURE_SPECS))}; "
            "train pictures with --delivery merged"
        )
    elif audio and not (rules is not None and rules.lora_base_audio):
        reason = (
            "the split's rows carry an audio clip, and --delivery adapter was asked. litetune "
            "trains audio clips for a base with LoRA slots and an audio encoder only for "
            f"{', '.join(_trained_on(models.lora_audio_base_families(), AUDIO_SPECS))}; "
            "train audio clips with --delivery merged"
        )
    elif (revision_refusal := _adapter_revision_refusal(request)) is not None:
        reason = revision_refusal
    elif rules is None or rules.lora_slots_exporter is None:
        family = rules.family if rules is not None else "no family litetune has a rule for"
        reason = (
            f"{request.model} ({family}): litetune can export a base with LoRA input slots only "
            f"for {', '.join(models.lora_slot_families())}; train with --delivery merged"
        )
    elif request.adapter_targets == "all" and rules.lora_mlp_refused:
        reason = f"{rules.lora_mlp_refused}; train with --adapter-targets attention"
    elif request.declarations is not None and rules.tool_path_template is not None:
        # The base with slots is one bundle for every adapter, exported without a
        # training record (`convert litertlm --lora-slots`), so it carries the
        # family's usual template, not the one a merged checkpoint trained with
        # declarations gets (`export._recorded_tool_template`) -- where the two
        # differ, as Gemma 4's do; LFM's are one file, and its LoRA file carrying
        # tool calls is unmeasured all the same.
        differs = rules.tool_path_template != rules.canonical_template
        reason = (
            f"{request.model} ({rules.family}) was given --declarations and --delivery adapter. "
            + (
                "The base a LoRA file runs on carries the family's usual chat template, which "
                "renders tool declarations otherwise than its tool path is trained; a checkpoint "
                f"trained with them gets {rules.tool_path_template} only when it is converted "
                "whole, and no"
                if differs
                else "No"
            )
            + " LoRA file of this family carrying tool calls has been measured. Train with "
            "--delivery merged"
        )
    else:
        return None
    return Check.failed(DELIVERY_CHECK, reason, observed=observed)


def _adapter_revision_refusal(request: TuneRequest) -> str | None:
    """Why an adapter trained from `request.model` would record no revision, or `None`.

    `convert litertlm --for-base` writes an adapter only for a base exported at the revision
    it was trained on, so the run records the one it loaded (the training script refuses one
    that resolved to none). A Hub id resolves to a commit, and a Hugging Face cache snapshot
    directory is one (`models.hub_snapshot`); any other directory names none, and transformers
    does not read `--revision` for a directory, so a recorded one would not be what was loaded.
    """
    if not Path(request.model).is_dir():
        return None
    snapshot = models.hub_snapshot(request.model)
    if snapshot is None:
        return (
            f"{request.model} is a local directory, which names no revision of its base "
            "(transformers loads a directory as it is and reads no --revision for it), and "
            "convert litertlm --for-base writes an adapter only for a base exported at the "
            "revision it was trained on. Train from the Hub id, with --revision to pin it, or "
            "from its Hugging Face cache snapshot directory (.../models--<org>--<name>/"
            "snapshots/<commit>); or train with --delivery merged"
        )
    if request.revision is not None and request.revision != snapshot[1]:
        return (
            f"{request.model} is the snapshot of {snapshot[0]} at {snapshot[1]}, and --revision "
            f"{request.revision} was given: leave out --revision, or train from that revision's "
            "snapshot directory"
        )
    return None


def _frozen_check(
    metrics: TrainingMetrics | None, audio: bool = False, spec: PictureSpec = GEMMA4_E2B
) -> Check:
    """Whether the run left every frozen tensor as the base's, from what the script compared.

    `audio`: the run trained audio clips, and its comparison is in the `audio`
    record rather than the `images` one. `spec`: the pictures' model, whose
    `frozen_prefixes` the comparison must cover.
    """
    record = (metrics.audio if audio else metrics.images) if metrics is not None else None
    frozen = record.get("frozen") if isinstance(record, Mapping) else None
    tower = "audio" if audio else "vision"
    if not isinstance(frozen, Mapping):
        return Check.unchecked(
            FROZEN_CHECK,
            "the run reported no comparison of the frozen tensors, so whether the merge left the "
            f"{tower} tower and the embeddings as the base's is unknown",
        )
    checked = frozen.get("checked")
    observed = {
        "checked": checked,
        "per_prefix": frozen.get("per_prefix"),
        "changed": list(frozen.get("changed") or [])[:20],
        "missing": list(frozen.get("missing") or [])[:20],
    }
    problem = frozen_problem(frozen, spec.frozen_prefixes)
    if problem is not None:
        return Check.failed(
            FROZEN_CHECK,
            f"the tensors that must be the base's after the merge are not shown to be: "
            f"{problem}. The bundle's {tower} encoder is exported from them",
            observed=observed,
        )
    frozen_parts = (
        "the vision and audio towers, their embedders and the token embeddings"
        if spec.takes_audio
        else "the vision tower, its embedder and the token embeddings"
        if spec.family.startswith("gemma-4")
        else "the vision tower, the projector and the token embeddings"
    )
    return Check.passed(
        FROZEN_CHECK,
        f"all {checked} tensors of {frozen_parts} hash the same in the model the merge started "
        "from (the training load, or with --delivery adapter the float32 base reloaded) and "
        "after the merge",
        observed=observed,
    )


def _audio_record_check(metrics: TrainingMetrics | None, spec: PictureSpec = GEMMA4_E2B) -> Check:
    """Whether the run's `audio` record is one `convert` and `verify` read.

    `llm_audio.record_problem` decides: the pinned template, the frozen tensors,
    the processor digests, and the attention fix and padding check the script
    ran on the audio tower.
    """
    record = metrics.audio if metrics is not None else None
    if record is None:
        return Check.unchecked(
            AUDIO_RECORD_CHECK,
            "the run reported no audio record, so whether the audio tower trained with a working "
            "attention mask is unknown",
        )
    problem = audio_record_problem(record, spec)
    attention = record.get("attention") if isinstance(record, Mapping) else None
    observed = {"attention": dict(attention) if isinstance(attention, Mapping) else attention}
    if problem is not None:
        return Check.failed(
            AUDIO_RECORD_CHECK,
            "the checkpoint's audio record is not one `convert litertlm` and `verify` read: "
            f"{problem}",
            observed=observed,
        )
    return Check.passed(
        AUDIO_RECORD_CHECK,
        "the audio tower trained with an attention mask that keeps padding out of its output, "
        "on the pinned template and the recorded processor",
        observed=observed,
    )


def _video_record_check(metrics: TrainingMetrics | None, spec: llm_video.VideoSpec) -> Check:
    """Whether the run's `video` record is one `verify`, the GPTQ of `--recipe int4` and `bundle`
    read as a run on `spec`'s video (`llm_video.record_problem`). A run that reported metrics
    without it is failed: its checkpoint would read as one trained on pictures alone."""
    if metrics is None:
        return Check.unchecked(
            VIDEO_RECORD_CHECK,
            "the run reported no metrics, so whether its checkpoint records the video recipe it "
            "was trained by is unknown",
        )
    record = metrics.video
    problem = (
        "the run wrote no video record beside its picture record, so its checkpoint reads as "
        "one trained on pictures alone"
        if record is None
        else llm_video.record_problem(record, spec)
    )
    observed = {"video": dict(record) if isinstance(record, Mapping) else record}
    if problem is not None:
        return Check.failed(
            VIDEO_RECORD_CHECK,
            "the checkpoint's video record is not one `verify`, the GPTQ of --recipe int4 and "
            f"`bundle` read: {problem}",
            observed=observed,
        )
    return Check.passed(
        VIDEO_RECORD_CHECK,
        f"the checkpoint records recipe {spec.recipe} at {spec.revision[:12]}, at most "
        f"{spec.max_frames} frames of {spec.picture.vision_tokens} soft tokens, for a cache of "
        f"{spec.cache_length}",
        observed=observed,
    )


STRUCTURED_CHECK = "structured-output rows"


def _structured_refusal(
    request: TuneRequest, result: TuneResult, pictures: Any, clips: Any
) -> Check | None:
    """Refuse what `prepare` refuses beside rows that give a schema, for a split made by hand.

    The same three refusals, in `prepare`'s words: a schema with media, with a
    tool list, or with a decision.
    """
    if result.structured_output_sha256 is None:
        return None
    if pictures is not None or clips is not None:
        said = (
            "these rows give a 'schema' and media. litetune trains structured output on text "
            "rows only"
        )
    elif request.declarations is not None:
        said = (
            "these rows give a 'schema', and --declarations was given. A structured-output model "
            "answers with a JSON value its schema describes, never with a tool call"
        )
    elif request.decision is not None:
        said = (
            "these rows give a 'schema', and a decision was given. A structured-output row's "
            "answer is its 'target'"
        )
    else:
        return None
    return Check.failed(STRUCTURED_CHECK, said, observed={"data": str(request.data)})


def _refused(result: TuneResult, events: EventStream, check: Check) -> TuneResult:
    """End the stage on a refusal made before anything was attempted."""
    result.checks.add(check)
    events.check(check)
    events.stage_finished(result.outcome.value, attempted=False)
    return result


FORCE_PROMPT_MODE_FLAG = "--force-prompt-mode"

METHODS = ("full", "lora")

# Per method, because they are not interchangeable. Measured and documented at
# roughly a twentyfold difference: an adapter sees gradient through a handful of
# low-rank matrices and needs a rate a full fine-tune would diverge at.
LEARNING_RATES: dict[str, float] = {"full": 1e-5, "lora": 2e-4}

# What a correctly masked run looks like on this data shape: declarations of
# ~330 tokens against a completion of ~20-25, so loss is computed on ~7% of the
# sequence. Reported for comparison, never enforced -- another dataset with
# shorter declarations legitimately sits higher.
EXPECTED_SUPERVISED_FRACTION = 0.07

# Eager attention, because every generative fine-tune in the README used it.
# The choice ends with training: `save_pretrained` does not write it into
# `config.json`, `verify`'s float reference loads eager whatever training used
# (`evaluate.HuggingFaceBackend`), and `export` builds the attention LiteRT
# runs. None of the families litetune supports softcaps its text attention,
# the step sdpa would leave out (Gemma 2 does; it is not supported). The
# choice is recorded with the run, in `litetune.json` and the metrics.
#
# bfloat16 is the training default for a different reason -- see the two
# limitations below, at the point a run actually trains in it or departs from
# it. Like attention, there is no pair here for it to match: evaluate.py's
# `_HF_GENERATE_SCRIPT` loads the float reference at an unconditional float32
# regardless of the training dtype, and export.py passes no dtype to the
# exporter at all.
DEFAULT_DTYPE = "bfloat16"
DEFAULT_ATTN_IMPLEMENTATION = "eager"

# The longest row a run trains when no --max-seq-length is given (`TuneRequest.seq_length`).
# A split whose rows carry a video trains up to its video spec's `cache_length` instead: the
# bundle's cache, which `prepare` already holds every such row to
# (`llm_video.VideoSpec.cache_length`), as a video of the checkpoint's own recipe is longer
# than this default.
DEFAULT_MAX_SEQ_LENGTH = 1024

# The projection set LoRA is applied to on Gemma-family checkpoints. Named
# rather than "all linear layers" so that two runs recorded as `lora` are
# comparable; an adapter over a different module set is a different method.
DEFAULT_LORA_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

# How the tuned weights reach a device. `merged`: the LoRA is merged into the
# checkpoint and `convert` exports it whole, one `.litertlm` per task.
# `adapter`: the base is exported once with LoRA input slots (`convert
# --lora-slots`) and this run's adapter is attached per session by LiteRT-LM
# v0.20.0 (`lora_export`). The runtime names LoRA inputs for attention q, k, v
# and o only -- `kLoRAInputNamePattern`, runtime/util/lora_util.cc at v0.20.0 and v0.21.0 --
# so `adapter_targets="attention"` adapts those four (`ADAPTER_LORA_TARGETS`).
# `adapter_targets="all"` adapts the seven projections, for a base whose MLP
# slots sit under attention names (`lora.MLP_SLOT_OFFSETS`, `convert litertlm
# --lora-slot-targets all`), which LiteRT-LM 0.20.0 binds by undocumented
# behaviour. Unset, it is the family's default (`default_adapter_targets`).
DELIVERIES = ("merged", "adapter")
ADAPTER_LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")


def default_adapter_targets(model: str) -> str:
    """`all` where the family's slotted base takes MLP slots, `attention` where it refuses them.

    The seven projections are the default because on an int8 base the runtime's
    answers met verify's agreement gate with them on all 12 emotion runs
    measured, against 10 of 12 with q, k, v and o (MEASUREMENTS.md, "Seven
    projections by default"). Gemma 4 E2B's base gets attention slots only
    (`models.ModelRules.lora_mlp_refused`), so its default is the set that base
    takes. A model litetune has no LoRA rule for is refused by
    `_refuse_adapter_delivery` whichever set is asked.
    """
    rules = models.identify(model)
    return "all" if rules is None or rules.lora_mlp_default else "attention"


# A 270M checkpoint over a few thousand examples. High enough that a slow CPU
# run is not cut off mid-epoch, low enough that a wedged run is a non-result the
# same day rather than an occupied runner overnight. This ceiling is exactly
# the run BFLOAT16_CPU_HINT describes: on the one CPU measured, bfloat16 was
# an order of magnitude slower than float32, and a run that crawls that way is
# a realistic way to spend most of the six hours below.
DEFAULT_TIMEOUT_S = 6 * 3600

# Resuming a stopped run (issue #133). The script keeps a checkpoint in
# `<output-dir>/checkpoint/` at every epoch end and every CHECKPOINT_EVERY
# optimiser steps between them, and `tune --resume` with the same arguments
# continues from it. The number is a choice, not a measurement: a stop loses
# at most that many steps, and a run writes about steps-per-epoch /
# CHECKPOINT_EVERY more checkpoints an epoch than the epoch end's one.
CHECKPOINT_DIR_NAME = "checkpoint"
CHECKPOINT_EVERY = 200
RESUME_FLAG = "--resume"
RESUME_CHECK = "resumable checkpoint"
CHECKPOINT_SCHEMA = "litetune.tune-checkpoint/1"
# The file in the checkpoint directory naming the snapshot to resume from
# (`CHECKPOINT_POINTER` in the script), and the files every snapshot holds.
_CHECKPOINT_POINTER = "LATEST"
_SNAPSHOT_FILES = ("weights.pt", "optimiser.pt", "rng.pt", "state.json", "manifest.json")
# What the script prints, at the start of a line on stderr, and exits with,
# when it refuses the checkpoint it was asked to continue from.
REFUSED_MARKER = "litetune-refused: "
REFUSED_EXIT = 3
# What the script prints, at the start of a line on stderr, when a
# checkpoint could not be written and it trains on without them.
CHECKPOINTS_STOPPED_MARKER = "litetune-checkpoints-stopped: "
# What the script prints, at the start of a line on stderr, when it stops on a
# fault of the run's own data or settings (`RunRefused`): the one non-zero exit
# the parent reads as a failed run rather than as unperformed.
RUN_REFUSED_MARKER = "litetune-run-refused: "
# Config keys that say where files go, what the parent observed about the
# machine, or how the checkpoint is kept, not what is trained: a resumed run
# may differ in these. The data is compared by its digest instead of its
# path, and the two `_source` keys only explain values compared themselves.
_NOT_IN_MANIFEST = frozenset(
    {
        "data",
        "model_dir",
        "adapter_dir",
        "metrics_out",
        "progress_out",
        "checkpoint",
        "device_probe",
        "host",
        "mps_memory",
        # The attempt on mps a CPU retry follows: what happened before this
        # run, not what it trains. Its dtype and micro-batch are compared
        # themselves, and the checkpoint's state records that it followed one.
        "mps_out_of_memory",
        "dtype_source",
        "micro_batch_size_source",
    }
)
# Manifest fields no argument can bring back into agreement: the checkpoint
# can only be removed, or continued by the litetune, script or split that
# wrote it.
_NOT_AN_ARGUMENT = {
    "litetune_version": "the litetune that wrote it",
    "script_sha256": "the litetune that wrote it",
    "schema": "the litetune that wrote it",
    "data_sha256": "the split it was written from",
}

# The default dtype stands, but a CPU run is told what it is paying and which
# flag buys it back -- before the wait when the device is known early enough,
# in the run's own detail text when it is not, and as a limitation for the
# record either way. See `envs.resolve_device`.
#
# What the flag costs is deliberately not asserted here. It is not the dtype
# mismatch with export and evaluation an earlier draft named: evaluate.py's
# float reference loads at an unconditional float32 and export.py passes no
# dtype at all, so float32 has nothing to mismatch. Nor is it comparability
# with the published numbers -- MEASUREMENTS.md records exactly one run's
# dtype, and that run trained in float32 for this reason. So the hint states
# the departure and leaves the cost to the limitation `run_tune` already
# records, which says the same thing at more length.
BFLOAT16_CPU_HINT = (
    "bfloat16 matmuls were single-threaded and roughly an order of magnitude slower than "
    "float32 on the one CPU measured; --dtype float32 trains on every core instead of one, and "
    "the report records the departure from the default dtype either way"
)

# The devices a run is on when it is not on the CPU. The bfloat16-on-the-CPU
# hint above is about the CPU; it is said wherever the device is the CPU or
# was never established -- the script's own fallback never picks mps -- and
# never on either of these.
ACCELERATORS = ("cuda", "mps")

# What the progress lines of a run retried on the CPU after an MPS
# out-of-memory ending start with (`run_tune`).
CPU_RETRY_PROGRESS_LABEL = "CPU retry"

# What `tune` trains in on mps when `--dtype` was not given: float32, the dtype
# the float reference loads at. Only that default has had a guarded MPS training
# run, and neither dtype has an MPS model-quality result, so this is not a
# finding that float32 is better there; it is the one dtype the rest of the
# pipeline already uses. bfloat16 is the default everywhere else. An explicit
# `--dtype bfloat16` on mps is honoured and recorded as declared.
MPS_DEFAULT_DTYPE = "float32"
MPS_DTYPE_SOURCE = (
    "default for mps: float32, the dtype the float reference loads at; only that default has "
    "had a guarded MPS training run, and neither dtype has an MPS quality result"
)
# A base held in 4 bits on mps trains in what it does on CUDA, where the 4-bit path
# was measured: bfloat16, the dtype its layers compute in (`quantized_base.QUANTIZATION`)
# and the merged checkpoint is written in.
QUANTIZED_MPS_DTYPE_SOURCE = (
    "default for a base held in 4 bits on mps: bfloat16, the dtype its 4-bit layers compute "
    "in, as on CUDA"
)
# A base `auto` found too large for mps in float32 and not in bfloat16
# (`quantized_base._lighter_plain`): bfloat16, the dtype a LoRA on mps was measured in.
LIGHTER_MPS_DTYPE_SOURCE = (
    "default on mps for a base whose float32 weights do not fit Metal's recommended working "
    "set and whose bfloat16 ones do: bfloat16, rather than 4 bits"
)

# Keep `batch_size` as the optimiser batch -- and therefore keep the recipe's
# update count and learning-rate meaning -- but feed that batch through MPS
# one example at a time to bound the logits and activation memory of a forward.
# CPU and CUDA keep one forward per optimiser batch, exactly as before. A
# caller can declare another value when it has measured the memory/speed
# trade-off on its own device.
MPS_DEFAULT_MICRO_BATCH_SIZE = 1
MPS_MICRO_BATCH_SOURCE = "default for mps: one example per forward to bound unified memory"


# What `dtype_source` says when no dtype was decided: the run stopped before
# the device -- which the default depends on -- was known, or was refused on
# mps before anything trained. `dtype` is null beside either, never the
# general default for a run that never reached one.
DTYPE_UNDECIDED = "undecided: the run stopped before the device was known"
DTYPE_UNDECIDED_MPS_REFUSED = "undecided: training was not attempted on mps"


@dataclass(frozen=True)
class DtypeDecision:
    """The dtype a run trains in, and whether it was declared or defaulted."""

    dtype: str
    source: str

    @property
    def declared(self) -> bool:
        return self.source == "declared"

    def as_dict(self) -> dict[str, Any]:
        return {"dtype": self.dtype, "source": self.source}


def decide_dtype(
    declared: str | None, device: str | None, quantized: bool = False, lighter: bool = False
) -> DtypeDecision:
    """The declared dtype, or the default for `device`. Pure.

    `device` is what the parent established before the run: the probe's
    answer, or `LITETUNE_DEVICE`'s. `None` -- no device established -- takes
    the general default, because the script's own fallback then picks cuda or
    the CPU and never mps. `quantized`: the base is held in 4 bits, which on mps
    takes bfloat16 as on CUDA rather than mps's float32. `lighter`: the base does
    not fit mps in float32 and does in bfloat16 (`quantized_base._lighter_plain`).
    """
    if declared is not None:
        return DtypeDecision(declared, "declared")
    if device == "mps" and quantized:
        return DtypeDecision(COMPUTE_DTYPE, QUANTIZED_MPS_DTYPE_SOURCE)
    if device == "mps" and lighter:
        return DtypeDecision(COMPUTE_DTYPE, LIGHTER_MPS_DTYPE_SOURCE)
    if device == "mps":
        return DtypeDecision(MPS_DEFAULT_DTYPE, MPS_DTYPE_SOURCE)
    return DtypeDecision(DEFAULT_DTYPE, "default")


@dataclass(frozen=True)
class MicroBatchDecision:
    """How many examples one forward receives, and who chose that number."""

    size: int
    source: str


IMAGE_MICRO_BATCH_SOURCE = (
    "default for rows with a picture: one example per forward, the shape Gemma 4 E2B was "
    "trained on pictures in by the spike this path follows"
)


AUDIO_MICRO_BATCH_SOURCE = (
    "default for rows with an audio clip: one clip per forward (`llm_audio.MICRO_BATCH`), the "
    "shape Gemma 4 E2B was trained on audio in by the spike this path follows"
)


def decide_micro_batch_size(
    declared: int | None,
    batch_size: int,
    device: str | None,
    pictures: bool = False,
    audio: bool = False,
) -> MicroBatchDecision:
    """Keep the old full-batch path everywhere except an undeclared MPS, picture or audio run.

    A declared size above `llm_audio.MICRO_BATCH` is refused for audio before
    this is asked (`_refuse_audio_here`).
    """
    if declared is not None:
        return MicroBatchDecision(declared, "declared")
    if audio:
        return MicroBatchDecision(MICRO_BATCH, AUDIO_MICRO_BATCH_SOURCE)
    if pictures:
        return MicroBatchDecision(1, IMAGE_MICRO_BATCH_SOURCE)
    if device == "mps":
        return MicroBatchDecision(MPS_DEFAULT_MICRO_BATCH_SIZE, MPS_MICRO_BATCH_SOURCE)
    return MicroBatchDecision(batch_size, "default: one forward per optimiser batch")


# Training stderr that names the accelerator rather than the method or the
# data. A `torch.OutOfMemoryError` exits 1 like any other uncaught exception,
# and `Check.failed` on that exit is a verdict about the recipe drawn from a
# fact about the machine -- the reading `litetune.exits` exists to forbid,
# reachable here only since the run stopped being pinned to the CPU. It is
# routed to `unchecked`, the way `evaluate.py` keeps a host failure out of the
# model's record.
#
# An enumeration, deliberately, and not the `CUDA error:` prefix. That prefix
# would be shorter and is wrong: `CUDA error: device-side assert triggered` is
# the GPU face of an out-of-range index -- a token id past the embedding table,
# a label past the vocabulary -- and on the CPU the identical defect raises
# `IndexError: index out of range in self` and is recorded, correctly, as a
# failed training run. Matching the prefix would make one bug in the data
# produce a verdict on a laptop and a shrug on a GPU box, with the words "says
# nothing about the method or the data" attached to the one case where it says
# exactly that. `CUDA error: an illegal memory access was encountered` is the
# same story. So each entry below is a fact about the machine on its own,
# whatever wrapper text arrives around it.
#
# `OutOfMemoryError` is the class name `torch.cuda.OutOfMemoryError` binds, so
# it matches whichever alias a traceback prints. The rest cover an allocation
# that could not be served, a device that was gone or never there when the run
# reached for it, a binary with no kernel for this architecture, a driver too
# old for the runtime, and -- since CPU training is a first-class destination
# here, not an edge case -- the host running out of RAM to give torch's
# CPU allocator. Consulted only on a non-zero exit, and only against stderr:
# nothing here can change what a clean run reports.
#
# `DefaultCPUAllocator: not enough memory`, `CUBLAS_STATUS_ALLOC_FAILED` and
# `CUDNN_STATUS_ALLOC_FAILED` are the exact wording each raises, not a broader
# prefix: the same reasoning that keeps `CUDA error: device-side assert
# triggered` off this list applies here too, and a bare `not enough memory`
# risks matching a message this list was never meant to speak for.
#
# `MPS backend out of memory` is how torch's MPS allocator opens the error it
# raises past the high watermark ("beyond that, the allocations would fail
# with OOM error", torch/include/ATen/mps/MPSAllocator.h); the string itself is
# in torch 2.15.0's libtorch_cpu, as `envs.TRAIN` pins it. With the memory
# policy in `devices` that watermark is set from what the Mac had available, or
# by the operator, so this is the ending of a run whose model needed more than
# the limit in force allowed.
#
# The other three MPS entries are this torch on this Mac, not the recipe, and
# every one of them is in that libtorch_cpu: an operator with no MPS kernel
# ("' is not currently implemented " and "for the MPS device." are two adjacent
# pieces of one message, joined when it is raised, so the phrase below is what
# stderr carries); and a high or low watermark ratio the
# allocator rejected. The way forward for each is the CPU, and never
# `PYTORCH_ENABLE_MPS_FALLBACK=1`, which torch's own message suggests: litetune
# writes 0 so that a run recorded as mps ran on MPS.
_MPS_DEVICE_FACTS = devices.MPS_DEVICE_FACTS
_GPU_FAILURE_RE = re.compile(
    r"(OutOfMemoryError"
    r"|CUDA out of memory"
    r"|HIP out of memory"
    r"|CUDA error: out of memory"
    r"|CUDA driver version is insufficient"
    r"|no kernel image is available for execution"
    r"|no CUDA-capable device is detected"
    r"|invalid device ordinal"
    r"|DefaultCPUAllocator: not enough memory"
    r"|CUBLAS_STATUS_ALLOC_FAILED"
    r"|CUDNN_STATUS_ALLOC_FAILED"
    r"|MPS backend out of memory"
    # A full disk (ENOSPC, worded by strerror), while saving the model or
    # anything else the script writes: the machine, not the method or data.
    r"|No space left on device"
    r"|" + "|".join(_MPS_DEVICE_FACTS) + ")",
    re.IGNORECASE,
)

# Which advice an MPS ending gets is its own search, not the classifier's
# leftmost match: `torch.OutOfMemoryError: MPS backend out of memory` matches
# `OutOfMemoryError` first, and reading the advice off that would drop it.
_MPS_OOM_RE = devices.MPS_OOM_RE
# The same for CUDA, worded the ways torch and its libraries raise it.
_CUDA_OOM_RE = re.compile(
    r"CUDA out of memory|CUDA error: out of memory|CUBLAS_STATUS_ALLOC_FAILED"
    r"|CUDNN_STATUS_ALLOC_FAILED",
    re.IGNORECASE,
)
_MPS_DEVICE_FACT_RE = devices.MPS_DEVICE_FACT_RE
MPS_DEVICE_ADVICE = f"set {devices.DEVICE_VARIABLE}=cpu to train on the CPU"

TRAINING_CHECK = "training run"
MASKING_CHECK = "loss is masked to the completion"
MERGE_CHECK = "merged checkpoint written"
ENV_CHECK = "training environment"
DEVICE_CHECK = "training device"

NOT_VERIFIED = (
    "training completed and nothing has been measured. A falling loss curve is not evidence: the "
    "run that scored 0.0625 against a 0.5625 base reached a lower training loss than the run that "
    "worked, and passed every label-free check afterwards. Quality is established by "
    "`litetune verify` on held-out data, and by nothing else."
)
# What the training script says when a step's loss is not finite; the parent
# reads it on stderr to advise against resuming into the same loss.
NON_FINITE_STOP = "not finite, so training stopped and no model was saved"

# `unverified_reason` of a run that left no checkpoint: NOT_VERIFIED says
# training completed, which such a run did not.
NOT_TRAINED = (
    "this run produced no trained model, so there is nothing to verify; the checks say why it "
    "stopped"
)

# Where a run that would write over another run's outputs is refused.
OUTPUT_DIR_CHECK = "output directory"
# The file a run writes first into an output directory it claims, holding a run
# id. A run writes only into a directory that is new, empty, or holds one.
OWNER_MARKER = owned.MARKER
# What a run writes into its output directory that a later reader takes as
# this run's: the checkpoint `convert` is pointed at, the adapter, and the metrics.
RUN_OUTPUTS = ("model", "adapter", "metrics.json")

_STDOUT_TAIL = 4000
_DETAIL_TAIL = 400


class TuneError(ValueError):
    """The training request is not runnable. Not a statement about any model."""


def _tail(text: str, limit: int = _DETAIL_TAIL) -> str:
    return envs.masked_tail(text, limit)


# ---------------------------------------------------------------------------
# The script that runs inside envs.TRAIN
# ---------------------------------------------------------------------------
#
# Written to a file rather than passed with `python -c` so that a traceback
# carries usable line numbers -- a training failure six hours in is diagnosed
# from this stderr and nothing else.
#
# It hand-rolls the loop instead of using `transformers.Trainer`, for two
# reasons. Trainer requires `accelerate`, which is deliberately not in
# `envs.TRAIN`'s pinned set, and every masking decision below has to be visible
# in one place: the entire finding this module exists for is that a training
# loop can look completely healthy while computing the loss on the wrong tokens.
#
# The schedule is a constant learning rate with no warmup. `batch_size` is the
# optimiser batch on every device; MPS may split it into smaller forwards and
# accumulate their token-weighted losses before the one optimiser step. That
# preserves the recipe's update count rather than solving memory pressure by
# silently changing its batch. Every parameter that varies is in the config
# file beside this script.

# How a row becomes training ids: its prompt rendered (`RENDERING_SOURCE`) and tokenized,
# its completion tokenized on its own and closed with the turn's terminator the chat template
# writes (or the call ending), the prompt masked out. Pasted as source into the training
# script and into `convert`'s GPTQ step (`int4_gptq`), whose calibration rows must be the
# sequences training saw. Uses `render_prompt` and `IGNORE_INDEX` from its host script.
EXAMPLES_SOURCE = r'''

class RunRefused(ValueError):
    """A fault of this run's data or settings, raised on purpose by this script.

    The training script ends on one with `RUN_REFUSED_MARKER`, which the parent
    reads as a failed run; any other error, unnamed, is read as unperformed.
    A `ValueError`, so a host that catches those still does.
    """

def turn_terminator(tok, runtime_rendered, template=None):
    """The token ids the serving convention puts after the model's answer.

    Training used to append `tok.eos_token_id` unconditionally. That is the
    terminator for a raw completion, but not necessarily the one a chat
    template closes the assistant turn with -- Gemma's `<end_of_turn>` and
    `<eos>` are different tokens, and a model trained to emit one while the
    runtime waits for the other never stops on its own.

    The consequence is not a lower score. It is a model that keeps generating:
    in a 40-generation sample taken while this was wrong,
    34 emitted more than one call -- the same call repeated up to eight times,
    or two alternating. On a phone every one of them fires.

    So derive it from the template rather than assume it: render an assistant
    turn around a probe string and take whatever the template appends after it.
    Falls back to the tokenizer's EOS when there is no template to ask, and the
    choice is recorded either way -- a terminator picked silently is one nobody
    can check.

    `template` is a chat template to ask in place of the tokenizer's own: the
    bundle's, for rows with a picture (`build_image_examples`).
    """
    probe = "\u0000LITETUNE_ANSWER\u0000"
    if runtime_rendered:
        own = {} if template is None else {"chat_template": template}
        try:
            rendered = tok.apply_chat_template(
                [{"role": "user", "content": "x"},
                 {"role": "assistant", "content": probe}],
                tokenize=False, add_generation_prompt=False, **own,
            )
            tail = rendered.split(probe)[-1]
            ids = tok(tail, add_special_tokens=False)["input_ids"]
            if ids:
                return list(ids), "chat_template"
        except Exception as exc:  # noqa: BLE001 - a template that will not
            # render an assistant turn is a fact about the model, not a failure
            # here. But the fallback guards the most expensive failure this
            # module documents, so the reason it was taken is recorded rather
            # than discarded.
            probe_error = f"{type(exc).__name__}: {exc}"[:200]
            return ([tok.eos_token_id] if tok.eos_token_id is not None else [],
                    f"tokenizer_eos (chat template probe failed: {probe_error})")
    if tok.eos_token_id is not None:
        return [tok.eos_token_id], "tokenizer_eos"
    return [], "none"


def is_call_row(row):
    """A row whose target is a tool call, as `prepare` writes one.

    A row that gives a `schema` is structured output: its target is a JSON
    value, which may have a `name` of its own, and it is answered as text.
    """
    target = row.get("target")
    return isinstance(target, dict) and "name" in target and "schema" not in row


def call_terminator(tok, runtime_rendered, probe):
    """What the chat template puts after a tool call, or `None` where it is not asked.

    A text answer and a call end differently. FunctionGemma's templates -- the
    published one and the one bundled with LiteRT-LM -- close a text turn with
    `<end_of_turn>` and a call turn with `<end_function_call>` followed by
    `<start_function_response>`, where the model stops and the application
    runs the tool. Measured 2026-09-17: a model trained with every completion
    closed by the text ending, and no call markers, returned no call from the
    runtime on 5 of 5 prompts and had nothing refused -- the runtime read plain
    text.

    So this asks the template, the way `turn_terminator` does for a text turn:
    render an assistant turn carrying a probe call and take what follows it.
    `probe` is the call `prepare` renders for the same probe, passed in by the
    parent because this script cannot import litetune. If the template does not
    render that exact text, the completions this run trains are not calls the
    runtime would read, and training stops rather than proceeds.

    Only in `runtime_rendered`: in `prerendered` the application builds the
    prompt and reads the reply, and flutter_gemma delimits a reply by
    `<end_of_turn>`, so the text ending stands.
    """
    if not runtime_rendered or not probe:
        return None
    import jinja2

    try:
        rendered = tok.apply_chat_template(
            [{"role": "user", "content": "x"},
             {"role": "assistant", "tool_calls": [
                 {"type": "function", "function": {"name": probe["name"], "arguments": {}}}]}],
            tokenize=False, add_generation_prompt=False,
        )
    except (jinja2.exceptions.TemplateError, ValueError) as exc:
        # What a template refuses with: its own `raise_exception` raises a jinja2
        # TemplateError, and transformers raises ValueError for a tokenizer with
        # no chat template. Anything else -- out of memory, a defect in the
        # tokenizer -- is not about the template, and is not a refusal.
        raise RunRefused(
            "the chat template could not render a tool call, so there is no ending to train a "
            f"call with: {type(exc).__name__}: {exc}"[:400]
        ) from exc
    if probe["text"] not in rendered:
        raise RunRefused(
            "the chat template renders a tool call differently from the completions this run "
            f"trains: prepare wrote {probe['text']!r}, and the template rendered "
            f"{rendered[-200:]!r}. Training on the first teaches a call the runtime would not read"
        )
    tail = rendered.split(probe["text"])[-1]
    ids = tok(tail, add_special_tokens=False)["input_ids"]
    if not ids:
        raise RunRefused(
            "the chat template puts nothing after a tool call, so a trained call would never stop"
        )
    return {"ids": list(ids), "source": "chat_template_call", "text": tok.decode(ids)}


def build_examples(
    tok, rows, max_seq_length, runtime_rendered, tools=None, call_probe=None, enable_thinking=None
):
    """One (input_ids, labels) pair per row, with the prompt masked out."""
    examples = []
    supervised = 0
    total = 0
    terminator, terminator_source = turn_terminator(tok, runtime_rendered)
    # Asked only when some row is a call: a family with no tool channel has a
    # template that cannot render one, and a text split has no reason to try.
    call = (
        call_terminator(tok, runtime_rendered, call_probe)
        if any(is_call_row(row) for row in rows)
        else None
    )
    for row in rows:
        prompt_text, add_special = render_prompt(
            tok, row["prompt"], runtime_rendered, tools, enable_thinking
        )
        prompt_ids = tok(prompt_text, add_special_tokens=add_special)["input_ids"]
        completion_ids = tok(row["completion"], add_special_tokens=False)["input_ids"]
        ending = call["ids"] if call is not None and is_call_row(row) else terminator
        completion_ids = list(completion_ids) + list(ending)
        input_ids = list(prompt_ids) + list(completion_ids)
        if len(input_ids) > max_seq_length:
            # Never truncate. Cutting the sequence removes the end of the
            # completion -- the answer -- and the row then costs a full training
            # step while teaching nothing, with no sign of it in the loss.
            raise RunRefused(
                "row on source line %s is %d tokens, over max_seq_length %d. Truncating it would "
                "drop the supervised span; fix the row or raise the limit"
                % (row.get("source_line", "?"), len(input_ids), max_seq_length)
            )
        labels = [IGNORE_INDEX] * len(prompt_ids) + list(completion_ids)
        supervised += len(completion_ids)
        total += len(input_ids)
        examples.append((input_ids, labels))
    return examples, supervised, total, {
        "ids": list(terminator),
        "source": terminator_source,
        "text": tok.decode(terminator) if terminator else "",
        # How a call row ended, when one was trained and the template was asked.
        "call": call,
    }
'''

# How many optimiser steps each epoch of a run trains. Pasted as source into the
# training script, and run here (`epoch_schedule`) so a run is planned before
# its environment is provisioned. Imports nothing.
EPOCH_SCHEDULE_SOURCE = r'''

def epoch_schedule(epochs, n_examples, batch_size):
    """[(number, portion, steps)] for a possibly fractional number of epochs.

    A fractional `epochs` is a real request over a large corpus, and rounding it
    down would train for two thirds of what the spec says while the manifest
    records the spec's figure. So a part of an epoch is rounded up to whole
    optimiser steps, and is at least one: `--epochs 1.5` over one step an epoch
    is two steps, where rounding half to even made it one. The product is
    rounded to nine places first: `--epochs 1.3` over ten steps an epoch leaves
    0.30000000000000004 of an epoch, 3.0000000000000004 steps, which is three
    steps, not four. `portion` is the part asked for;
    the steps are what trains.
    """
    steps_per_epoch = -(-n_examples // batch_size)
    whole = int(epochs)
    schedule = [(index + 1, 1.0, steps_per_epoch) for index in range(whole)]
    portion = epochs - whole
    if portion > 0 and steps_per_epoch > 0:
        wanted = round(portion * steps_per_epoch, 9)
        tail_steps = min(steps_per_epoch, max(1, -int(-wanted // 1)))
        schedule.append((whole + 1, portion, tail_steps))
    if not schedule or not all(steps > 0 for _, _, steps in schedule):
        raise RunRefused(
            "epochs %s over %d examples in batches of %d schedules no training steps at all"
            % (epochs, n_examples, batch_size)
        )
    return schedule
'''


# In this process a schedule that trains nothing is a plain `ValueError`; in
# the training script, `RunRefused` is the script's own (`EXAMPLES_SOURCE`).
_SCHEDULE: dict[str, Any] = {"RunRefused": ValueError}
exec(compile(EPOCH_SCHEDULE_SOURCE, "litetune epoch schedule", "exec"), _SCHEDULE)  # noqa: S102


def epoch_schedule(epochs: float, n_examples: int, batch_size: int) -> list[tuple[int, float, int]]:
    """The training script's schedule (`EPOCH_SCHEDULE_SOURCE`), planned in this process."""
    schedule: list[tuple[int, float, int]] = _SCHEDULE["epoch_schedule"](
        epochs, n_examples, batch_size
    )
    return schedule


def audio_script_spec(model: str) -> dict[str, Any]:
    """What a script needs to render rows with an audio clip of `model` as `tune` trains them
    (`TuneRequest.audio_spec`, and the GPTQ step's calibration, `int4_gptq.checkpoint_audio`):
    the spec of `model`'s audio family, Gemma 4 E2B's where it names none."""
    spec = audio_spec_for(model) or GEMMA4_E2B
    return {
        "max_audio_tokens": MAX_AUDIO_TOKENS,
        "order": AUDIO_ORDER,
        "audio_token": AUDIO_TOKEN,
        "template_repo": spec.template_source or bundle_template_repo(model),
        # Only where the spec carries the template itself, as `picture_spec` gives it.
        **({"template_text": spec.template_text} if spec.template_text is not None else {}),
        # Gemma 4 E2B's are the module constants, as they always were.
        "template_revision": TEMPLATE_REVISION if spec is GEMMA4_E2B else spec.template_revision,
        "template_sha256": TEMPLATE_SHA256 if spec is GEMMA4_E2B else spec.template_sha256,
        "template_file": TEMPLATE_FILE,
        "processor_files": list(PROCESSOR_FILES),
        "frozen_prefixes": list(FROZEN_PREFIXES if spec is GEMMA4_E2B else spec.frozen_prefixes),
    }


# Rendering a row with an audio clip as training does, shared with the GPTQ step and the
# int4 tune (`int4_gptq.gptq_script`, `int4_tune`), which calibrate on the rows `tune` trained on.
# Needs `PICTURE_EXAMPLES_SOURCE` and `llm_audio.AUDIO_CLIP_SOURCE` before it.
AUDIO_EXAMPLES_SOURCE = r'''

def build_audio_examples(tok, processor, rows, data_dir, max_seq_length, template, audio):
    """One (input_ids, labels, inputs) per row: the prompt and the clip masked, the answer not.

    The prompt is one user turn whose content is the text and then the clip,
    rendered with `template` -- the bundle's -- and expanded by the processor,
    which replaces the template's audio placeholder with the clip's soft tokens
    between its markers. `inputs` holds what else the processor returned for
    the model (`input_features`, `input_features_mask`, `mm_token_type_ids`).
    The clip is read from the bytes `prepare` copied, checked against the
    row's digest and the format `prepare` accepts (`clip_samples`,
    `llm_audio.AUDIO_CLIP_SOURCE`).
    """
    terminator, terminator_source = picture_terminator(tok, template)
    audio_id = tok.convert_tokens_to_ids(audio["audio_token"])
    examples = []
    soft = []
    supervised = 0
    total = 0
    for row in rows:
        line = row.get("source_line", "?")
        try:
            samples = clip_samples(Path(data_dir) / row["audio"], row["audio_sha256"])
        except ValueError as exc:
            raise RunRefused("the row on source line %s: %s" % (line, exc)) from exc
        text = tok.apply_chat_template(
            audio_turn(row["prompt"]), chat_template=template, tokenize=False,
            add_generation_prompt=True,
        )
        enc = processor(
            text=text, audio=[samples], return_tensors="pt", add_special_tokens=False
        )
        prompt_ids = [int(i) for i in enc["input_ids"][0].tolist()]
        count = prompt_ids.count(audio_id)
        if not 0 < count <= audio["max_audio_tokens"]:
            raise RunRefused(
                "the row on source line %s became %d audio tokens, where a clip is between one "
                "and %d" % (line, count, audio["max_audio_tokens"])
            )
        soft.append(count)
        completion_ids = list(tok(row["completion"], add_special_tokens=False)["input_ids"])
        completion_ids += list(terminator)
        input_ids = prompt_ids + completion_ids
        if len(input_ids) > max_seq_length:
            raise RunRefused(
                "row on source line %s is %d tokens with its audio clip %s, over max_seq_length "
                "%d. Truncating it would drop the supervised span; fix the row or raise the limit"
                % (line, len(input_ids), row["audio"], max_seq_length)
            )
        inputs = {}
        for key, value in enc.items():
            if key in ("input_ids", "attention_mask"):
                continue
            if key in TOKEN_TYPE_KEYS:
                # The prompt's; `image_inputs` pads it with zeros (a text token)
                # to the batch's width, the completion included.
                inputs[key] = [int(v) for v in value[0].tolist()]
            else:
                inputs[key] = value
        supervised += len(completion_ids)
        total += len(input_ids)
        examples.append((input_ids, [IGNORE_INDEX] * len(prompt_ids) + completion_ids, inputs))
    return examples, supervised, total, {
        "ids": list(terminator),
        "source": terminator_source,
        "text": tok.decode(terminator) if terminator else "",
        "call": None,
    }, soft

'''


# Rendering a row with a picture as training does (`build_image_examples`), shared with the
# GPTQ step (`int4_gptq.gptq_script`), which calibrates on the rows `tune` trained on. A row
# with a video is a row of pictures, its frames, read by `llm_video.VIDEO_TURN_SOURCE`, which
# goes first so that every script that renders pictures reads a video's manifest as `prepare`
# wrote it.
PICTURE_EXAMPLES_SOURCE = (
    VIDEO_TURN_SOURCE
    # `upright`, which `picture_image` turns every picture with.
    + UPRIGHT_SOURCE
    + r'''

# The processor's outputs that run along the token sequence, padded with zeros
# (a text token) over the completion and the batch's padding.
TOKEN_TYPE_KEYS = ("mm_token_type_ids", "token_type_ids")


def sha256_of(data):
    import hashlib

    return hashlib.sha256(data).hexdigest()


def bundle_template(images, media="pictures"):
    """The template the converted bundle carries: its bytes, their sha256, their revision.

    `chat_template.jinja` of the repository the family's export rule names, at
    the pinned revision, refused unless its bytes hash to the pinned sha256. Kept
    beside the checkpoint, where `convert` hands the exporter the file itself.
    `images` is the spec's `images` or `audio`, and `media` what its rows give. A spec that
    carries the template's text (`template_text`, `llm_images.PictureSpec`) is given it, and
    nothing is fetched; its bytes are held to the same sha256.
    """
    if images.get("template_text") is not None:
        raw = images["template_text"].encode("utf-8")
    else:
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(
            repo_id=images["template_repo"], filename="chat_template.jinja",
            revision=images["template_revision"],
        ))
        raw = path.read_bytes()
    if sha256_of(raw) != images["template_sha256"]:
        raise RunRefused(
            "%s at %s hashes to %s, not the %s this litetune trains %s with"
            % (images["template_repo"], images["template_revision"], sha256_of(raw),
               images["template_sha256"], media)
        )
    return raw, sha256_of(raw), images["template_revision"]


def picture_terminator(tok, template):
    """What the bundle template puts after an answer, refused unless the probe shows it.

    `turn_terminator` falls back to the tokenizer's EOS when the probe cannot be
    rendered, and takes everything after the probe's last occurrence -- the
    whole rendering, when the probe is not in it. For rows with a picture or an
    audio clip both are refusals: the runtime renders this template and nothing
    else.
    """
    probe = "\u0000LITETUNE_ANSWER\u0000"
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": "x"}, {"role": "assistant", "content": probe}],
        chat_template=template, tokenize=False, add_generation_prompt=False,
    )
    if rendered.count(probe) == 0:
        # A template that renders typed content only, as LiteRT-LM sends it (the one packaged
        # for Gemma 4 31B, whose `format_content` walks a list of parts): a string answer
        # renders nothing there, so the probe is asked again as one text part.
        rendered = tok.apply_chat_template(
            [
                {"role": "user", "content": [{"type": "text", "text": "x"}]},
                {"role": "assistant", "content": [{"type": "text", "text": probe}]},
            ],
            chat_template=template, tokenize=False, add_generation_prompt=False,
        )
    if rendered.count(probe) != 1:
        raise RunRefused(
            "the bundle template renders an answer %d times where once was asked, so what it "
            "puts after one cannot be read off it" % rendered.count(probe)
        )
    ids = list(tok(rendered.split(probe)[-1], add_special_tokens=False)["input_ids"])
    if not ids:
        raise RunRefused("the bundle template puts nothing after an answer, so none would stop")
    return ids, "chat_template"


def build_image_examples(
    tok, processor, rows, data_dir, max_seq_length, template, vision_tokens, images=None
):
    """One (input_ids, labels, inputs) per row: the picture and the prompt masked, the answer not.

    The prompt is one user turn whose content is the picture and then the text,
    rendered with `template` -- the bundle's -- and expanded by the processor,
    which replaces the template's image placeholder with the picture's soft
    tokens. `inputs` holds what else the processor returned for the model
    (`pixel_values`, `image_position_ids`, `mm_token_type_ids`). The picture is
    decoded from the bytes `prepare` copied, checked against the row's digest,
    and resized to the spec's `picture_size` where `images` names one
    (`picture_image`).

    A row with a video, for a spec whose `images` names its `video`, is its
    frames as pictures: the turn is `video_turn`'s, the manifest's text with
    each frame an image part and then the text, read by `video_manifest`
    against the row's digest; each frame is decoded and resized as a picture,
    and the processor is given them all for the one turn. Its frames must
    become exactly `vision_tokens` soft tokens each.
    """
    images = images or {}
    video = images.get("video")
    terminator, terminator_source = picture_terminator(tok, template)
    prefix = picture_answer_prefix(tok, template, images.get("answer_prefix", ""))
    image_id = tok.convert_tokens_to_ids(images.get("image_token", "<|image|>"))
    examples = []
    soft = []
    supervised = 0
    total = 0
    for row in rows:
        line = row.get("source_line", "?")
        if row.get("video") is not None:
            if not video:
                raise RunRefused(
                    "the row on source line %s gives a video, and the spec these rows are "
                    "rendered with trains no video" % line
                )
            try:
                # Held to the spec's checkpoint, revision, recipe, sampling and most frames
                # (`llm_video.script_spec`, which carries `manifest_terms`' keys).
                manifest = video_manifest(
                    str(Path(data_dir) / row["video"]), row["video_sha256"], video
                )
                content, files = video_turn(row["prompt"], manifest, video["order"])
            except ValueError as exc:
                raise RunRefused("the row on source line %s: %s" % (line, exc)) from exc
            # `video_manifest` checked each frame's bytes against the manifest's digest.
            pictures = [
                picture_image(Path(file).read_bytes(), images.get("picture_size"))
                for file in files
            ]
            given = [pictures]
            noun = "its video of %d frames" % len(pictures)
        else:
            data = (Path(data_dir) / row["image"]).read_bytes()
            if sha256_of(data) != row["image_sha256"]:
                raise RunRefused(
                    "the picture of the row on source line %s hashes to %s, not the %s the row "
                    "names; it changed after prepare wrote the split" % (
                        line, sha256_of(data), row["image_sha256"])
                )
            pictures = [picture_image(data, images.get("picture_size"))]
            content = [{"type": "image"}, {"type": "text", "text": row["prompt"]}]
            given = pictures
            noun = "its picture"
        messages = [{"role": "user", "content": content}]
        text = processor_text(tok.apply_chat_template(
            messages, chat_template=template, tokenize=False, add_generation_prompt=True
        ), images, len(pictures))
        enc = processor(text=text, images=given, return_tensors="pt", add_special_tokens=False)
        prompt_ids = [int(i) for i in enc["input_ids"][0].tolist()]
        count = prompt_ids.count(image_id)
        if row.get("video") is not None:
            if count != len(pictures) * vision_tokens:
                raise RunRefused(
                    "the row on source line %s became %d image tokens, where its %d frames are "
                    "%d each, %d" % (line, count, len(pictures), vision_tokens,
                                     len(pictures) * vision_tokens)
                )
        elif not 0 < count <= vision_tokens:
            raise RunRefused(
                "the row on source line %s became %d image tokens, where a picture is between "
                "one and %d" % (line, count, vision_tokens)
            )
        soft.append(count)
        completion_ids = list(
            tok(prefix + row["completion"], add_special_tokens=False)["input_ids"]
        )
        completion_ids += list(terminator)
        input_ids = prompt_ids + completion_ids
        if len(input_ids) > max_seq_length:
            raise RunRefused(
                "row on source line %s is %d tokens with %s, over max_seq_length %d. "
                "Truncating it would drop the supervised span; fix the row or raise the limit"
                % (line, len(input_ids), noun, max_seq_length)
            )
        inputs = {}
        for key, value in enc.items():
            if key in ("input_ids", "attention_mask"):
                continue
            if key in TOKEN_TYPE_KEYS:
                # The prompt's; `image_inputs` pads it with zeros (a text token)
                # to the batch's width, the completion included.
                inputs[key] = [int(v) for v in value[0].tolist()]
            else:
                inputs[key] = value
        supervised += len(completion_ids)
        total += len(input_ids)
        examples.append((input_ids, [IGNORE_INDEX] * len(prompt_ids) + completion_ids, inputs))
    return examples, supervised, total, {
        "ids": list(terminator),
        "source": terminator_source,
        "text": tok.decode(terminator) if terminator else "",
        "call": None,
    }, soft


def processor_text(text, images, pictures=1):
    """The template's rendering as the processor is given it: where the spec names the text
    the template writes for an image part (`template_image`), that text replaced by the
    processor's placeholder, which it expands into the same markers around the soft tokens
    (`llm_images.SMOLVLM2_500M`). Refused unless the rendering holds it exactly once for each
    of the turn's `pictures`: one, or a video's frames."""
    written = images.get("template_image")
    if not written:
        return text
    if text.count(written) != pictures:
        raise RunRefused(
            "the bundle template wrote an image part %d times as %r, where %d %s given"
            % (text.count(written), written, pictures,
               "picture was" if pictures == 1 else "pictures were")
        )
    return text.replace(written, images["image_token"])


def picture_answer_prefix(tok, template, prefix):
    """What the bundle template writes between its generation prompt and an answer, as the
    spec names it (`answer_prefix`); refused unless the template writes exactly that.

    Empty for a spec that names none, and then nothing is asked of the template.
    """
    if not prefix:
        return ""
    probe = "\u0000LITETUNE_ANSWER\u0000"
    asked = tok.apply_chat_template(
        [{"role": "user", "content": "x"}],
        chat_template=template, tokenize=False, add_generation_prompt=True,
    )
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": "x"}, {"role": "assistant", "content": probe}],
        chat_template=template, tokenize=False, add_generation_prompt=False,
    )
    if not rendered.startswith(asked + prefix + probe):
        raise RunRefused(
            "the bundle template does not write %r between its generation prompt and an answer: "
            "it renders %r after %r" % (prefix, rendered[len(asked):][:80], asked[-80:])
        )
    return prefix


def picture_image(data, size=None):
    """A picture's bytes decoded, turned upright by its EXIF Orientation (`upright`) and
    converted to RGB; resized straight to `size` (`[width, height]`), bilinear, where one is
    given -- what LiteRT-LM's image preprocessor does to a picture for a bundle whose metadata
    fixes its size (`llm_images.LFM25_VL_450M`), which also turns it before it resizes."""
    import io

    from PIL import Image

    picture = Image.open(io.BytesIO(data))
    picture.load()
    picture = upright(picture, data).convert("RGB")
    if size:
        picture = picture.resize((int(size[0]), int(size[1])), Image.BILINEAR)
    return picture


def set_processor(processor, settings):
    """Set each of `settings` on the image processor, refused where it does not keep one."""
    for name, value in settings.items():
        setattr(processor.image_processor, name, value)
        kept = getattr(processor.image_processor, name)
        if kept != value:
            raise RunRefused("the processor kept %s %r where %r was set" % (name, kept, value))


def auto_model_class(spec):
    """The transformers auto class the run loads its model with: `AutoModelForCausalLM`
    unless the spec names another (`ModelRules.auto_model`,
    `llm_images.PictureSpec.script`)."""
    import transformers

    return getattr(transformers, spec.get("auto_model") or "AutoModelForCausalLM")


def image_inputs(chunk, width, torch, dtype):
    """The processor's inputs for a batch of picture or audio examples, padded to `width`; `{}`
    for text."""
    if len(chunk[0]) < 3:
        return {}
    out = {}
    for key in chunk[0][2]:
        if key in TOKEN_TYPE_KEYS:
            out[key] = torch.tensor(
                [ex[2][key] + [0] * (width - len(ex[2][key])) for ex in chunk], dtype=torch.long
            )
        else:
            value = torch.cat([ex[2][key] for ex in chunk], dim=0)
            out[key] = value.to(dtype) if value.is_floating_point() else value
    return out
'''
)


_TRAIN_SCRIPT = (
    r'''
"""Supervised fine-tuning with the loss masked to the completion.

Reads a config JSON, writes a metrics JSON. Prints nothing: the parent turns the
metrics file into events, and the progress records appended to the config's
`progress_out` while the loop runs into progress lines. With the config's
`checkpoint`, it also keeps a resumable checkpoint of the loop under that
directory, and with `checkpoint.resume` it starts from that checkpoint
(`save_checkpoint`, `load_checkpoint`).
"""
import json
import math
import os
import random
import re
import shutil
import stat
import sys
import tempfile
from pathlib import Path

# torch's own ignore index. Positions set to this contribute no gradient, and
# they are the whole mechanism by which the prompt is excluded from the loss.
IGNORE_INDEX = -100

# On mps each batch is padded up to a multiple of this, so a run sees at most
# one batch width per 32 tokens of length instead of one per distinct longest
# row. The intent is that torch's MPS allocator and graph cache meet the same
# shapes again; the effect is not measured here. The padding is masked out of
# the loss like any other, and the width never passes `max_seq_length`: where
# rounding up would, the width is `max_seq_length` itself, which no row
# exceeds (`build_examples` refuses one that does). On cuda and the CPU
# nothing changes.
PAD_MULTIPLE_ON_MPS = 32

# Gradient checkpointing for a model of at least this many parameters. A
# choice, not a measured boundary: the 270M models train without it, Qwen2.5-0.5B,
# Qwen3-0.6B and everything larger with it.
CHECKPOINT_FROM_PARAMETERS = 400_000_000

# Where each step reads torch's MPS counters on mps (`sample_mps_memory`).
MPS_SAMPLE_POINTS = ("after forward", "after backward", "after optimiser step")
'''
    # The line and exit code a refused checkpoint ends the script with, which
    # the parent reads as a refusal (`_script_refusal`).
    + f"\nREFUSED_MARKER = {REFUSED_MARKER!r}\nREFUSED_EXIT = {REFUSED_EXIT!r}\n"
    + f"CHECKPOINTS_STOPPED_MARKER = {CHECKPOINTS_STOPPED_MARKER!r}\n"
    + f"RUN_REFUSED_MARKER = {RUN_REFUSED_MARKER!r}\n"
    + f"ADAPTER_RECORD = {ADAPTER_RECORD!r}\n"
    + OWNED_PATHS_SOURCE
    + RENDERING_SOURCE
    + devices.MPS_SCRIPT_SOURCE
    + PROGRESS_SCRIPT_SOURCE
    # The 4-bit load and the merge that goes with it (`quantized_base`).
    + QUANTIZED_BASE_SOURCE
    # `check_audio_padding`, which the training load of Gemma 4 for audio rows
    # runs, and the clip reader `verify`'s reference
    # shares (`llm_audio`).
    + AUDIO_ATTENTION_SOURCE
    + AUDIO_CLIP_SOURCE
    + r'''


def training_device(torch, given=None):
    """Where the run happens: what the parent already resolved, or CUDA-if-any.

    `given` is `envs.resolve_device`'s answer, asked once by the parent process
    before this script was even started, and taken here rather than decided
    again -- so the parent knows the device while it can still act on it,
    instead of reading it back out of the metrics file this run writes at the
    end. Falls back to asking `torch` directly only when the parent could not
    answer or never asked (`given is None`): a probe that could not run must
    not stop a training run that otherwise would. Recorded in the metrics
    either way, so a GPU box that trained on the CPU says so rather than
    looking exactly like a laptop.

    The fallback never chooses mps, even on a Mac where it would answer: the
    parent sets the MPS memory policy before it starts a child that will use
    mps (`devices.prepare_mps`), and a child that picked mps for itself would
    run without one.
    """
    if given is not None:
        return given
    return "cuda" if torch.cuda.is_available() else "cpu"
'''
    + EXAMPLES_SOURCE
    + PICTURE_EXAMPLES_SOURCE
    + AUDIO_EXAMPLES_SOURCE
    + r'''

def per_prefix(names, prefixes):
    """How many of `names` sit under each of `prefixes`."""
    return {prefix: sum(1 for n in names if n.startswith(prefix)) for prefix in prefixes}


def processor_file_digest(path):
    """`llm_images.processor_file_digest`, which this script cannot import.

    A file's sha256; `tokenizer_config.json`'s without `vocab_file`, the path the
    exporter's repair rewrites when a checkpoint moves.
    """
    raw = Path(path).read_bytes()
    if Path(path).name != "tokenizer_config.json":
        return sha256_of(raw)
    data = json.loads(raw.decode("utf-8"))
    data.pop("vocab_file", None)
    return sha256_of(json.dumps(data, sort_keys=True, ensure_ascii=False).encode("utf-8"))


def frozen_digests(model, prefixes, torch):
    """The sha256 of every tensor under `prefixes`, by name: what the merge must leave alone."""
    import hashlib

    out = {}
    for name, tensor in model.state_dict().items():
        if name.startswith(tuple(prefixes)):
            flat = tensor.detach().to("cpu").contiguous().reshape(-1).view(torch.uint8)
            out[name] = hashlib.sha256(flat.numpy()).hexdigest()
    return out


'''
    + EPOCH_SCHEDULE_SOURCE
    + r'''

def batches(examples, size, pad_id, torch, pad_to_multiple_of=None, max_length=None):
    """Pad to the longest member of each batch. Padding is masked out of the loss.

    With `pad_to_multiple_of`, the width is rounded up to the next multiple of
    it -- `PAD_MULTIPLE_ON_MPS` on mps, `None` everywhere else -- and then
    capped at `max_length`, so the rounding never makes a batch wider than
    the run's `max_seq_length`.
    """
    for start in range(0, len(examples), size):
        chunk = examples[start : start + size]
        width = max(len(example[0]) for example in chunk)
        if pad_to_multiple_of:
            width = -(-width // pad_to_multiple_of) * pad_to_multiple_of
            if max_length is not None:
                width = min(width, max_length)
        input_ids = [ex[0] + [pad_id] * (width - len(ex[0])) for ex in chunk]
        labels = [ex[1] + [IGNORE_INDEX] * (width - len(ex[1])) for ex in chunk]
        attention = [[1] * len(ex[0]) + [0] * (width - len(ex[0])) for ex in chunk]
        yield (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(attention, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
        )


def supervised_shifted_tokens(examples):
    """Targets transformers' causal loss averages over for these examples.

    The model shifts labels left before cross-entropy, so position zero never
    contributes even when it is not masked. Padding is added later and is
    always IGNORE_INDEX, therefore counting the unpadded labels here gives the
    same denominator without allocating a full device batch.
    """
    return sum(label != IGNORE_INDEX for example in examples for label in example[1][1:])


def scored_targets(rows):
    """The positions whose next token is supervised in any row, and each row's targets there.

    `rows` are a batch's padded labels. The logits and the loss are computed at
    these positions only: every other position's target is IGNORE_INDEX, so
    the loss and its gradient are the ones the full sequence gives, without a
    vocabulary-wide logit row for every prompt token.
    """
    keep = [p for p in range(len(rows[0]) - 1) if any(r[p + 1] != IGNORE_INDEX for r in rows)]
    return keep, [[r[p + 1] for p in keep] for r in rows]


def micro_batches(examples, size):
    """Yield microbatches and their share of the effective batch's token loss."""
    total = supervised_shifted_tokens(examples)
    if total <= 0:
        raise RunRefused("an optimiser batch has no supervised shifted tokens")
    for start in range(0, len(examples), size):
        chunk = examples[start : start + size]
        yield chunk, supervised_shifted_tokens(chunk) / total


# The checkpoint directory holds complete snapshots, one per name, and this
# file naming the one to resume from. A snapshot is written in full under a
# `.partial` name, renamed, and only then named here, so a run stopped at any
# moment leaves this pointing at a whole snapshot or not written at all.
CHECKPOINT_POINTER = "LATEST"
PARTIAL_SUFFIX = ".partial"


def snapshot_name(step):
    return "step-%08d" % step


def durable_write(path, write):
    """Write a file through `write(handle)` and flush it to the disk before returning."""
    with open(path, "wb") as handle:
        write(handle)
        handle.flush()
        os.fsync(handle.fileno())


def sync_directory(path):
    """Flush a directory's entries, so a rename inside it survives a power cut.

    POSIX only: Windows cannot open a directory as a file, and its renames are
    not made durable this way.
    """
    if os.name == "nt":
        return
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def python_random_state():
    version, internal, gauss = random.getstate()
    return [version, list(internal), gauss]


class CheckpointRefused(Exception):
    """A checkpoint this run must not continue from. The parent reports it as a refusal."""


def rng_states(torch, device):
    """torch's generators: the CPU one, and the training device's where it has one."""
    return {
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if str(device).startswith("cuda") else None,
        "mps": torch.mps.get_rng_state() if device == "mps" else None,
    }


def trainable_weights(model):
    """What the optimiser changes, by name: a LoRA run's adapter, a full run's every weight.

    Detached, where they are, not copied to the CPU here: `torch.save` moves
    each storage off the device as it writes it (`torch.serialization._save`),
    so a full fine-tune on mps is not held twice in unified memory at once.
    Loading maps them to the CPU.
    """
    return {
        name: parameter.detach()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


def file_sha256(path):
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_within(path, others):
    """Whether `path` is one of `others` or inside one, comparing absolute paths."""
    path = Path(os.path.abspath(path))
    return any(path == other or other in path.parents for other in others)


def base_identity(model, model_id, outputs):
    """What the base this run loaded resolved to, for a resume to compare.

    A Hub id: the commit transformers loaded (`config._commit_hash`), which a
    branch such as `main` can move away from between a stop and a resume. A
    local directory: the sha256 of every file in it, by relative path, which
    reads the whole directory once per run -- except the files and directories
    in `outputs`, what this run writes, which may sit inside it and change as
    it trains. Only those: an output directory that contains the base (the
    base in `<output-dir>/base`) excludes nothing of the base's own.
    """
    local = Path(model_id)
    if local.is_dir():
        written = [Path(os.path.abspath(p)) for p in outputs]
        files = sorted(p for p in local.rglob("*") if p.is_file() and not is_within(p, written))
        return {
            "local_files_sha256": {
                str(p.relative_to(local).as_posix()): file_sha256(p) for p in files
            }
        }
    return {"commit": getattr(getattr(model, "config", None), "_commit_hash", None)}


def first_difference(saved, current, path=""):
    """The first path at which two JSON values differ, and the two values there."""
    if isinstance(saved, dict) and isinstance(current, dict):
        for key in sorted(set(saved) | set(current)):
            if saved.get(key) != current.get(key):
                return first_difference(saved.get(key), current.get(key), path + "/" + str(key))
    return path or "/", saved, current


def save_checkpoint(root, step, manifest, state, model, optimiser, torch, device):
    """Replace the checkpoint under `root` with one taken now, between optimiser steps.

    `state` is the loop's position and running totals (JSON); the weights the
    optimiser trains, its state and torch's generators are saved beside it
    with `torch.save`. Every file is flushed to the disk before the snapshot
    is renamed into place and named in CHECKPOINT_POINTER, and the snapshots
    it replaces are removed only after that: they are this run's own.
    """
    root = Path(root)
    # The checkpoint directory is the output directory's (`checkpoint_dir`),
    # and nothing under it is written through a link.
    owner = root.parent
    run_id = snapshot_run_id(manifest)
    make_owned_dir(owner, root)
    name = snapshot_name(step)
    work = None
    try:
        # A directory of a name no one else holds: a partial one left by a run
        # killed while writing it is never this run's to remove.
        work = Path(tempfile.mkdtemp(prefix=name + PARTIAL_SUFFIX + "-", dir=str(root)))
        durable_write(
            work / "weights.pt", lambda handle: torch.save(trainable_weights(model), handle)
        )
        durable_write(
            work / "optimiser.pt", lambda handle: torch.save(optimiser.state_dict(), handle)
        )
        durable_write(
            work / "rng.pt", lambda handle: torch.save(rng_states(torch, device), handle)
        )
        durable_write(
            work / "state.json", lambda handle: handle.write(json.dumps(state).encode("utf-8"))
        )
        durable_write(
            work / "manifest.json",
            lambda handle: handle.write(json.dumps(manifest, indent=2).encode("utf-8")),
        )
        sync_directory(work)
        final = root / name
        if os.path.lexists(final):
            # Only a snapshot this run wrote is removed (`own_snapshot`);
            # anything else under its name stops checkpointing instead.
            if not own_snapshot(final, run_id):
                raise OSError("%s is not a snapshot this run wrote; left in place" % final)
            remove_snapshot(final)
        os.replace(work, final)
        work = None
        sync_directory(root)
        write_owned(owner, root / CHECKPOINT_POINTER, name.encode("utf-8"))
        sync_directory(root)
    except OSError:
        # The disk filled, or the directory went away. What this call made and
        # half wrote goes; the error is the caller's to report, and the
        # snapshot the pointer names, if any, is still whole.
        if work is not None:
            shutil.rmtree(work, ignore_errors=True)
        raise
    # The snapshots this one replaces; anything else in the directory stays.
    remove_own_checkpoints(root, run_id, keep=name)


SNAPSHOT_FILES = ("weights.pt", "optimiser.pt", "rng.pt", "state.json", "manifest.json")


def json_file(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def torch_file(torch):
    def read(path):
        return torch.load(str(path), map_location="cpu", weights_only=True)

    return read


def is_out_of_memory(exc):
    """torch's out-of-memory errors, on any device or the host: never the file's fault."""
    text = str(exc).lower()
    return (
        isinstance(exc, MemoryError)
        or "OutOfMemory" in type(exc).__name__
        or "out of memory" in text
        or "not enough memory" in text
    )


def resource_errnos():
    """Errnos that say the machine ran short, not that a file is bad: no memory,
    no space, an I/O error, too many open files."""
    import errno

    return {errno.ENOMEM, errno.ENOSPC, errno.EIO, errno.ENFILE, errno.EMFILE}


def is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def python_random_ok(value):
    return (
        isinstance(value, list)
        and len(value) == 3
        and is_int(value[0])
        and isinstance(value[1], list)
        and len(value[1]) == len(random.getstate()[1])
        and all(is_int(v) for v in value[1])
        and (value[2] is None or isinstance(value[2], float))
    )


EPOCH_KEYS = {"epoch", "portion", "loss", "steps"}
MPS_SAMPLE_KEYS = {"current_allocated_bytes", "driver_allocated_bytes", "samples", "sampled_at"}


def state_problem(state, n_examples, n_epochs, total_steps):
    """What is wrong with a checkpoint's state for this run, or None: every key the
    loop reads, with the type and range it needs."""
    if not isinstance(state, dict):
        return "it is not a JSON object"
    rules = (
        ("step", lambda v: is_int(v) and 0 <= v <= total_steps),
        ("steps", lambda v: v == total_steps),
        ("epoch_index", lambda v: is_int(v) and 0 <= v <= n_epochs),
        ("shuffled", lambda v: isinstance(v, bool)),
        (
            "order",
            lambda v: isinstance(v, list)
            and all(is_int(i) for i in v)
            and sorted(v) == list(range(n_examples)),
        ),
        ("running", is_number),
        ("epoch_steps", lambda v: is_int(v) and v >= 0),
        (
            "epochs",
            lambda v: isinstance(v, list)
            and all(isinstance(e, dict) and EPOCH_KEYS <= set(e) for e in v),
        ),
        ("resumes", lambda v: isinstance(v, list) and all(is_int(i) for i in v)),
        ("device", lambda v: v is None or isinstance(v, str)),
        ("python_random", python_random_ok),
        ("mps_samples", lambda v: v is None or (isinstance(v, dict) and MPS_SAMPLE_KEYS <= set(v))),
        ("cpu_after_mps_oom", lambda v: isinstance(v, bool)),
    )
    for key, ok in rules:
        if key not in state:
            return "it has no %r" % key
        if not ok(state[key]):
            return "its %r is not one this run can continue from" % key
    return None


def optimiser_problem(saved, optimiser):
    """What is wrong with a saved optimiser state for `optimiser`, or None."""
    if not isinstance(saved, dict) or not isinstance(saved.get("state"), dict):
        return "it is not an optimiser's state"
    groups = saved.get("param_groups")
    if not isinstance(groups, list) or not all(
        isinstance(g, dict) and isinstance(g.get("params"), list) for g in groups
    ):
        return "it has no parameter groups"
    if [len(g["params"]) for g in groups] != [len(g["params"]) for g in optimiser.param_groups]:
        return "its parameter groups are not this optimiser's"
    return None


def generators_problem(saved):
    """What is wrong with saved generator states, or None."""
    if not isinstance(saved, dict) or not {"cpu", "cuda", "mps"} <= set(saved):
        return "it does not hold the cpu, cuda and mps generators"
    if saved["cpu"] is None:
        return "it holds no CPU generator"
    return None


def read_snapshot_file(path, read, remove):
    """`read(path)`, onto the CPU, or `CheckpointRefused` when the file cannot be read.

    An unreadable, truncated or foreign file -- what `pickle`, torch's archive
    reader and `json` raise for one -- is the checkpoint's fault. Running out
    of memory is not, nor is an operating-system error about the machine's
    resources (`resource_errnos`, by errno): those are raised as they are.
    """
    import pickle

    try:
        return read(path)
    except (
        pickle.UnpicklingError,
        EOFError,
        ValueError,
        KeyError,
        AttributeError,
        OSError,
        RuntimeError,
    ) as exc:
        if is_out_of_memory(exc) or getattr(exc, "errno", None) in resource_errnos():
            raise
        raise CheckpointRefused(
            "%s could not be read (%s: %s)%s" % (path, type(exc).__name__, exc, remove)
        ) from exc


def load_checkpoint(root, manifest, base, model, optimiser, torch, device, shape):
    """Put the run back where the checkpoint under `root` left it; returns the loop's state.

    Raises `CheckpointRefused` for a checkpoint this run must not continue: one
    missing a file, one with a file that cannot be read or does not hold what
    the loop reads (`state_problem`, `optimiser_problem`, `generators_problem`;
    `shape` is this run's examples, epochs and optimiser steps), one whose
    manifest is not `manifest` (the parent compares them field by field before
    it starts this script, so this is the last line, not the message), one
    taken on another device -- which the parent cannot compare when its probe
    had no answer -- and one whose base resolved to something other than `base`
    (`base_identity`), or to no files at all. torch's generators are restored
    last, after everything that building the model drew from them.
    """
    root = Path(root)
    remove = "; remove %s to start from the beginning" % root
    pointer = root / CHECKPOINT_POINTER
    if not pointer.is_file():
        raise CheckpointRefused("there is no checkpoint to resume from in %s" % root)
    snapshot = root / pointer.read_text(encoding="utf-8").strip()
    missing = [n for n in SNAPSHOT_FILES if not (snapshot / n).is_file()]
    if missing:
        raise CheckpointRefused(
            "the checkpoint in %s is missing %s%s" % (snapshot, ", ".join(missing), remove)
        )
    # Everything is read, onto the CPU, before anything reaches the device:
    # a file that cannot be read is the checkpoint's fault and refused, while
    # whatever goes wrong putting it on the device below (out of memory, a
    # device error) propagates as it would in training.
    saved = read_snapshot_file(snapshot / "manifest.json", json_file, remove)
    state = read_snapshot_file(snapshot / "state.json", json_file, remove)
    weights = read_snapshot_file(snapshot / "weights.pt", torch_file(torch), remove)
    optimiser_state = read_snapshot_file(snapshot / "optimiser.pt", torch_file(torch), remove)
    generators = read_snapshot_file(snapshot / "rng.pt", torch_file(torch), remove)
    if saved != manifest:
        raise CheckpointRefused(
            "the checkpoint in %s was written by a run with other settings than this one%s"
            % (snapshot, remove)
        )
    for name, problem in (
        ("state.json", state_problem(state, *shape)),
        ("optimiser.pt", optimiser_problem(optimiser_state, optimiser)),
        ("rng.pt", generators_problem(generators)),
    ):
        if problem is not None:
            raise CheckpointRefused(
                "%s is not a checkpoint this run can continue: %s%s"
                % (snapshot / name, problem, remove)
            )
    if base is not None and base.get("local_files_sha256") == {}:
        # Nothing to compare would compare equal to anything.
        raise CheckpointRefused(
            "the local base has no files to compare once this run's own outputs are left "
            "out, so whether it changed since the checkpoint cannot be told%s" % remove
        )
    if state["device"] != device:
        raise CheckpointRefused(
            "the checkpoint in %s was taken on %s and this run is on %s, which would not "
            "continue the same arithmetic%s" % (snapshot, state["device"], device, remove)
        )
    if state.get("base") != base:
        where, was, now = first_difference(state.get("base"), base)
        raise CheckpointRefused(
            "the base model has changed since the checkpoint in %s was written: %s was %s and "
            "is %s now, so continuing would train a different model%s"
            % (snapshot, where, json.dumps(was), json.dumps(now), remove)
        )
    parameters = {
        name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad
    }
    if not isinstance(weights, dict) or sorted(weights) != sorted(parameters):
        raise CheckpointRefused(
            "the checkpoint in %s holds other trained weights than the %d this model trains%s"
            % (snapshot, len(parameters), remove)
        )
    with torch.no_grad():
        for name, parameter in parameters.items():
            parameter.copy_(weights[name])
    optimiser.load_state_dict(optimiser_state)
    version, internal, gauss = state["python_random"]
    random.setstate((version, tuple(internal), gauss))
    torch.set_rng_state(generators["cpu"])
    if generators.get("cuda") is not None:
        torch.cuda.set_rng_state(generators["cuda"], device)
    if generators.get("mps") is not None:
        torch.mps.set_rng_state(generators["mps"])
    return state


def carry_back_sentencepiece(tok, model_dir, model_id, revision):
    """Put `tokenizer.model` back beside the checkpoint. Returns what happened, as a string.

    `transformers` 5.x `save_pretrained` no longer writes `tokenizer.model`, and
    the tokenizer classes no longer expose `vocab_file`. The exporter's
    SentencePiece branch tests for exactly those, so without this every bundle
    silently gets an HF tokenizer section instead of `SP_Tokenizer` -- and
    through LiteRT-LM 0.20.0 its FST-constrained decoding was SentencePiece-only,
    so the artifact ran, scored the same, passed every liveness check, and could
    not do constrained tool-calling. Nothing observable failed. From 0.21.0 the
    Gemma readers build that grammar through LLGuidance from either tokenizer
    (`gemma3_data_processor.cc:121-127`).

    The measurement harness has carried the file back since 2026-09-02 and its
    bundles read `Data Type: SP_Tokenizer`; the package did not, so every number
    this project published came from an artifact shaped unlike the one a user
    would get.

    A model with no `tokenizer.model` at all -- Qwen's tokenizer is BPE -- is not
    a failure. It is reported as such and the bundle records an HF tokenizer
    section honestly.
    """
    import shutil

    destination = Path(model_dir) / "tokenizer.model"
    if destination.exists():
        return "already present"

    source = None
    local = Path(getattr(tok, "name_or_path", "") or "")
    if local.is_dir() and (local / "tokenizer.model").exists():
        source = local / "tokenizer.model"
    else:
        try:
            from huggingface_hub import hf_hub_download

            source = Path(
                hf_hub_download(
                    repo_id=model_id,
                    filename="tokenizer.model",
                    **({"revision": revision} if revision else {}),
                )
            )
        except Exception as exc:  # noqa: BLE001 -- any failure here is "no file"
            return f"unavailable: {type(exc).__name__}"

    try:
        shutil.copyfile(source, destination)
    except OSError as exc:
        return f"could not copy: {exc}"

    # The exporter reads `vocab_file` from the config, and an absolute path is
    # what the harness declared; a bare filename is not resolved from there.
    config = Path(model_dir) / "tokenizer_config.json"
    try:
        data = json.loads(config.read_text(encoding="utf-8")) if config.exists() else {}
        data["vocab_file"] = str(destination.resolve())
        config.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except (OSError, ValueError) as exc:
        return f"copied, but tokenizer_config.json was not updated: {exc}"
    return "carried back"


def main() -> int:
    spec = json.loads(Path(sys.argv[1]).read_text())

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(spec["seed"])
    torch.manual_seed(spec["seed"])

    rows = [
        json.loads(line)
        # On `\n` alone, as the parent reads them (`jsonfile.jsonl_lines`):
        # splitlines() also cuts at U+2028, U+2029 and U+0085, which a row may
        # hold inside a string, and read_text() at a bare `\r`.
        for line in Path(spec["data"]).read_bytes().decode("utf-8").split("\n")
        if line.strip()
    ]
    if not rows:
        raise RunRefused("the training split is empty")

    from_kwargs = {"revision": spec["revision"]} if spec.get("revision") else {}
    images = spec.get("images")
    audio = spec.get("audio")
    # The spec of whichever the rows carry: both give the frozen prefixes.
    media = images or audio
    processor = None
    if audio:
        # The checkpoint's own processor, whose feature extractor turns a
        # clip's samples into features and whose tokenizer expands the audio
        # placeholder by the clip's frame count (`processing_gemma4.py:192-203`
        # in transformers 5.16.1).
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(spec["model"], **from_kwargs)
        tok = processor.tokenizer
    elif images:
        # The checkpoint's own processor, at the budget the bundle and the app
        # use, and its tokenizer: the one that expands the image placeholder.
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(spec["model"], **from_kwargs)
        set_processor(
            processor,
            images.get("processor_settings") or {"max_soft_tokens": images["vision_tokens"]},
        )
        tok = processor.tokenizer
    else:
        tok = AutoTokenizer.from_pretrained(spec["model"], **from_kwargs)
        if spec.get("chat_template"):
            # The template the family's rows with declarations train through, in place of
            # the checkpoint's own (`ModelRules.declarations_train_template`); the
            # checkpoint written below carries it as its own.
            tok.chat_template = spec["chat_template"]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    if pad_id is None:
        raise RunRefused("the tokenizer has neither a pad token nor an eos token to pad with")

    mode = spec["prompt_mode"]
    if mode not in ("prerendered", "runtime_rendered"):
        raise RunRefused(
            f"prompt_mode {mode!r} is not a mode this script can train. The parent decides it "
            "and writes it here; a missing one is not a default, because prerendered and "
            "runtime_rendered train different prompts."
        )
    runtime_rendered = mode == "runtime_rendered"
    soft = None
    if images:
        template_raw, template_sha256, template_revision = bundle_template(images)
        examples, supervised, total, terminator, soft = build_image_examples(
            tok, processor, rows, Path(spec["data"]).parent, spec["max_seq_length"],
            template_raw.decode("utf-8"), images["vision_tokens"], images,
        )
    elif audio:
        template_raw, template_sha256, template_revision = bundle_template(audio, "audio clips")
        examples, supervised, total, terminator, soft = build_audio_examples(
            tok, processor, rows, Path(spec["data"]).parent, spec["max_seq_length"],
            template_raw.decode("utf-8"), audio,
        )
    else:
        examples, supervised, total, terminator = build_examples(
            tok, rows, spec["max_seq_length"], runtime_rendered, spec.get("tools"),
            spec.get("call_probe"), spec.get("enable_thinking"),
        )
    # The tokens the prompts rendered to, and the positions the labels actually
    # mask, counted from the labels themselves: the parent fails a run whose
    # labels mask fewer positions than its prompts have tokens, which is a
    # prompt the loss was computed on.
    prompt_tokens = total - supervised
    masked = sum(1 for example in examples for label in example[1] if label == IGNORE_INDEX)

    quantized = bool(spec.get("quantization"))
    model_class = auto_model_class(spec)
    if quantized:
        model = load_quantized_base(model_class, spec, torch, **from_kwargs)
    else:
        model = model_class.from_pretrained(
            spec["model"],
            dtype=getattr(torch, spec["dtype"]),
            attn_implementation=spec["attn_implementation"],
            **from_kwargs
        )
    model.config.use_cache = False
    # The revision the base was loaded at, which the records name: the commit transformers
    # resolved a Hub id or a cache snapshot directory to, else the one asked for. An adapter
    # is written only for a base exported at the revision it was trained on, so one that
    # resolved to none is refused before anything trains.
    resolved_revision = getattr(model.config, "_commit_hash", None) or spec.get("revision")
    if spec.get("delivery") == "adapter" and not resolved_revision:
        raise RunRefused(
            "%s loaded at no revision transformers could name, and an adapter is written only "
            "for a base exported at the revision it was trained on: train from the Hub id or "
            "its Hugging Face cache snapshot directory" % spec["model"]
        )
    # What the base resolved to, which a checkpoint records and a resume compares.
    # Everything this run writes, which a local base's digest leaves out: the
    # checkpoint, the model and adapter, the metrics and progress files, this
    # script and its config, and the report the parent writes beside them.
    written = [
        p
        for p in (
            spec["model_dir"],
            spec.get("adapter_dir"),
            spec["checkpoint"]["dir"] if spec.get("checkpoint") else None,
            spec["metrics_out"],
            spec.get("progress_out"),
            sys.argv[0],
            sys.argv[1],
            Path(spec["model_dir"]).parent / "tune.json",
        )
        if p
    ]
    base = base_identity(model, spec["model"], written) if spec.get("checkpoint") else None
    # The module the spec names the vision tower (`vision_module`, SmolVLM2's `vision_model`),
    # `vision_tower` where it names none.
    tower = images.get("vision_module", "vision_tower") if images else None
    if images and getattr(getattr(model, "model", None), tower, None) is None:
        raise RunRefused(
            "%s loaded as %s, which has no vision tower: the rows' pictures would reach nothing"
            % (spec["model"], type(model).__name__)
        )
    if audio and getattr(getattr(model, "model", None), "audio_tower", None) is None:
        raise RunRefused(
            "%s loaded as %s, which has no audio tower: the rows' audio clips would reach nothing"
            % (spec["model"], type(model).__name__)
        )
    # Read before anything can move them: the merge must leave every one as it is.
    frozen_before = frozen_digests(model, media["frozen_prefixes"], torch) if media else None
    audio_attention = None
    if audio:
        # The audio tower's mask shown to keep padding out on the first row's
        # clip; it raises otherwise and the run stops. After the
        # digests above, so that the padding check's float32 round trip of the
        # tower would show in the merge's comparison if it moved a weight.
        audio_attention = {
            "padding": check_audio_padding(
                model,
                examples[0][2]["input_features"],
                examples[0][2]["input_features_mask"],
                torch,
            )
        }
    # From CHECKPOINT_FROM_PARAMETERS up, each layer's activations are
    # recomputed in the backward pass instead of kept from the forward one, so
    # a long row fits where it otherwise would not, whatever the attention or
    # the device. The loss is the same; a step takes longer, which a small
    # model, whose activations fit anyway, is not made to pay.
    # A 4-bit weight holds two parameters in each element it counts.
    parameters = sum(
        p.numel() * (2 if type(p).__name__ == "Params4bit" else 1) for p in model.parameters()
    )
    # Always on for a 4-bit base, where `load_quantized_base` turned it on.
    checkpointing = quantized or parameters >= CHECKPOINT_FROM_PARAMETERS
    if checkpointing and not quantized:
        model.gradient_checkpointing_enable()
    device = training_device(torch, spec.get("device"))
    on_cuda = str(device).startswith("cuda")
    if not quantized:
        # A 4-bit model was placed on its GPU as it loaded (`device_map`).
        model.to(device)

    # A 4-bit base arrives frozen, so what it would train is not what it has.
    trainable_before = (
        parameters
        if quantized
        else sum(p.numel() for p in model.parameters() if p.requires_grad)
    )
    target_modules = list(spec["lora_targets"])
    container = spec.get("lora_container")
    if container:
        # peft matches a list of names by suffix, and on a multimodal
        # checkpoint the same projection names occur in the vision and audio
        # towers. A regex is the only shape `target_modules` has that says
        # "these projections, and only under this container". The container has
        # to be a whole path segment: `.*language_model\.` also matches a
        # sibling named `xlanguage_model`, because `.*` absorbs the prefix, so
        # what precedes it is either nothing or something ending in a dot.
        target_modules = r"(?:.*\.)?%s\..*\.(%s)" % (
            re.escape(container),
            "|".join(re.escape(name) for name in target_modules),
        )
    elif spec.get("lora_attention_scoped"):
        # An adapter on a family whose attention output shares its name with
        # another layer's (LFM2's `out_proj`, in its short convolutions too):
        # only the projections under `self_attn` have slots in the base, so only
        # they are adapted (`lora.ATTENTION_SCOPED_TARGETS_RE` reads this back).
        target_modules = r"(?:.*\.)?self_attn\.(%s)" % "|".join(
            re.escape(name) for name in target_modules
        )
    matched_modules: list[str] | None = None
    match_note = None
    if spec["method"] == "lora":
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(
            model,
            LoraConfig(
                r=spec["lora_rank"],
                lora_alpha=spec["lora_alpha"],
                lora_dropout=spec["lora_dropout"],
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=target_modules,
            ),
        )
        # What peft matched, not what it was asked for. peft raises when a
        # target matches nothing at all, so a zero match is already loud -- but
        # it says nothing about a partial one, and a run that adapted six of
        # thirty layers writes the same request string, the same limitation and
        # the same `passed` as a run that adapted all thirty. peft keeps the
        # matched names on the tuner and never persists them: `adapter_config`
        # stores the request. Read them here or they are gone.
        #
        # `or []` was wrong here and the mistake is worth naming. `base_model`
        # on a transformers model is a property that falls back to `self`, and
        # peft's tuner forwards every missing attribute to the model it wraps,
        # so a renamed or absent `targeted_module_names` does not raise -- it
        # arrives as None. Collapsing that to an empty list wrote "matched
        # nothing" for "could not read", and since peft raises on a real zero
        # match, zero was the one value that could only mean the readback
        # broke. Absent is absent.
        tuner = getattr(model, "base_model", model)
        names = getattr(tuner, "targeted_module_names", None)
        if names is None:
            match_note = (
                "peft exposed no `targeted_module_names` on "
                f"{type(tuner).__name__}, so what this run adapted was not recorded; "
                "the target below is what peft was asked for, not what it matched"
            )
        else:
            matched_modules = sorted(names)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    model.train()
    optimiser = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=spec["learning_rate"]
    )

    schedule = epoch_schedule(spec["epochs"], len(examples), spec["batch_size"])
    on_mps = device == "mps"
    pad_multiple = PAD_MULTIPLE_ON_MPS if on_mps else None
    # The largest of torch's two MPS counters over the samples taken at
    # `MPS_SAMPLE_POINTS` in every step. `None` off mps, where neither
    # exists, and when no step ran.
    mps_samples = new_mps_samples(MPS_SAMPLE_POINTS) if on_mps else None

    batches_per_epoch = -(-len(examples) // spec["batch_size"])
    total_steps = sum(min(limit, batches_per_epoch) for _, _, limit in schedule)

    # Each epoch reshuffles `order` in place, and the epoch's batches are the
    # examples in that order. `random.shuffle` draws the same permutation for
    # any list of one length, so this is the order shuffling `examples` itself
    # gave -- and an order a checkpoint can hold.
    order = list(range(len(examples)))
    epochs = []
    done = 0
    # The optimiser step each resume of this run started after, carried from
    # checkpoint to checkpoint into the metrics.
    resumes = []
    position = None
    # Whether this run's checkpoints are taken on the CPU because an attempt
    # on mps ran out of memory: the parent reads it to tell a resume on a Mac
    # how to continue one (LITETUNE_DEVICE=cpu). Carried across resumes.
    after_mps_oom = spec.get("mps_out_of_memory") is not None
    checkpoint = spec.get("checkpoint")
    if checkpoint and checkpoint.get("resume"):
        # Refuses a checkpoint that is not this run's or cannot be read;
        # anything else -- out of memory putting it on the device -- is raised
        # as it would be in training.
        position = load_checkpoint(
            checkpoint["dir"],
            checkpoint.get("manifest"),
            base,
            model,
            optimiser,
            torch,
            device,
            (len(examples), len(schedule), total_steps),
        )
        order = position["order"]
        epochs = position["epochs"]
        done = position["step"]
        resumes = position["resumes"] + [done]
        after_mps_oom = after_mps_oom or position["cpu_after_mps_oom"]
        if on_mps and position.get("mps_samples") is not None:
            mps_samples = position["mps_samples"]

    # Why checkpoints stopped, if they did: a checkpoint that cannot be written
    # (a full disk) never fails a run that would otherwise finish.
    unkept = {"error": None}

    def save(epoch_index, shuffled, running, steps):
        # Only ever between optimiser steps, where the gradients were just
        # zeroed: no microbatch's gradient is part-way through accumulation in
        # a checkpoint, and resuming redoes any step that was interrupted.
        if unkept["error"] is not None:
            return
        try:
            write_checkpoint(epoch_index, shuffled, running, steps)
        except OSError as exc:
            unkept["error"] = "%s: %s" % (type(exc).__name__, exc)
            # Marked, for the parent to read from stderr on a run that then
            # stops or times out before its metrics are written.
            print(
                "%scheckpoint not written at step %d: %s; training goes on without checkpoints"
                % (CHECKPOINTS_STOPPED_MARKER, done, unkept["error"]),
                file=sys.stderr,
                flush=True,
            )

    def write_checkpoint(epoch_index, shuffled, running, steps):
        save_checkpoint(
            checkpoint["dir"],
            done,
            checkpoint.get("manifest"),
            {
                "step": done,
                "steps": total_steps,
                "epoch_index": epoch_index,
                # Whether `order` is already this epoch's: false at an epoch
                # end, where the next epoch shuffles it first.
                "shuffled": shuffled,
                "order": order,
                # The epoch's running loss and step count, and every finished
                # epoch's entry, so metrics cover the whole run.
                "running": running,
                "epoch_steps": steps,
                "epochs": epochs,
                "resumes": resumes,
                "device": device,
                # What the base resolved to (`base_identity`), compared on resume.
                "base": base,
                "cpu_after_mps_oom": after_mps_oom,
                "python_random": python_random_state(),
                "mps_samples": mps_samples,
            },
            model,
            optimiser,
            torch,
            device,
        )

    progress = Progress(
        spec.get("progress_out"),
        # As requested, so 2.5 reads "epoch 3/2.5" and not "epoch 3/3".
        spec["epochs"],
        total_steps,
        done,
    )

    for index, (number, portion, limit) in enumerate(schedule):
        if position is not None and index < position["epoch_index"]:
            continue
        if position is not None and index == position["epoch_index"] and position["shuffled"]:
            running = position["running"]
            steps = position["epoch_steps"]
        else:
            random.shuffle(order)
            running = 0.0
            steps = 0
        shuffled = [examples[i] for i in order]
        for batch_start in range(steps * spec["batch_size"], len(shuffled), spec["batch_size"]):
            if steps >= limit:
                break
            effective_batch = shuffled[batch_start : batch_start + spec["batch_size"]]
            batch_loss = 0.0
            for micro_batch, loss_weight in micro_batches(
                effective_batch, spec["micro_batch_size"]
            ):
                ((input_ids, attention, labels),) = batches(
                    micro_batch,
                    len(micro_batch),
                    pad_id,
                    torch,
                    pad_multiple,
                    spec["max_seq_length"],
                )
                # The mask is applied here and nowhere else: the loss is the mean
                # cross-entropy over the supervised targets, the shifted one
                # transformers computes, taken only at the positions that have one
                # (`scored_targets`), so the prompt contributes no gradient. A split
                # batch has to weight each mean by its share of those tokens;
                # averaging microbatch means would give a short completion the same
                # vote as a long one.
                keep, targets = scored_targets(labels.tolist())
                # The picture's or the clip's inputs, for rows that carry one;
                # nothing for text.
                pictures = (
                    image_inputs(
                        micro_batch, input_ids.shape[1], torch, getattr(torch, spec["dtype"])
                    )
                    if len(micro_batch[0]) > 2
                    else {}
                )
                out = model(
                    input_ids=input_ids.to(device),
                    attention_mask=attention.to(device),
                    logits_to_keep=torch.tensor(keep, dtype=torch.long).to(device),
                    **{key: value.to(device) for key, value in pictures.items()},
                )
                logits = out.logits.float()
                loss = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    torch.tensor(targets, dtype=torch.long).to(device).reshape(-1),
                    ignore_index=IGNORE_INDEX,
                )
                if mps_samples is not None:
                    sample_mps_memory(torch, mps_samples)
                batch_loss += float(loss.detach()) * loss_weight
                if len(micro_batch) == len(effective_batch):
                    # The old CPU/CUDA path: do not insert even a multiply by one
                    # into an unchanged run.
                    loss.backward()
                else:
                    (loss * loss_weight).backward()
                if mps_samples is not None:
                    sample_mps_memory(torch, mps_samples)
                # Do not keep this microbatch's logits alive while the next one
                # allocates its own -- that is the memory peak this split removes.
                del out, logits, loss
            if not math.isfinite(batch_loss):
                # Before the step and before anything is saved: a step taken from
                # a loss that is not finite makes the weights not finite. This
                # reads the loss only; gradients are not checked.
                raise RunRefused(
                    "the training loss is %s at step %d of %d (epoch %s): not finite, so "
                    "training stopped and no model was saved. A learning rate too high for "
                    "this run is one way to get there"
                    % (batch_loss, done + 1, total_steps, number)
                )
            optimiser.step()
            if mps_samples is not None:
                sample_mps_memory(torch, mps_samples)
            optimiser.zero_grad(set_to_none=True)
            running += batch_loss
            steps += 1
            done += 1
            # The epoch's mean loss so far, the number its metrics entry ends on.
            progress.step(number, done, running / steps)
            ends_epoch = steps >= limit or batch_start + spec["batch_size"] >= len(shuffled)
            # Not on the epoch's last step: the epoch end saves one just below.
            every = checkpoint["every"] if checkpoint else 0
            if every and done % every == 0 and not ends_epoch:
                save(index, True, running, steps)
        epochs.append(
            {
                "epoch": number,
                "portion": portion,
                "loss": running / steps if steps else None,
                "steps": steps,
            }
        )
        progress.epoch_end(number, done, epochs[-1]["loss"])
        if checkpoint:
            save(index + 1, False, 0.0, 0)

    if on_mps:
        # What the allocator cached for the loop goes back before the merge and
        # the save allocate theirs.
        torch.mps.empty_cache()

    model_dir = Path(spec["model_dir"])
    adapter_dir = Path(spec["adapter_dir"]) if spec.get("adapter_dir") else None
    adapter_sha256 = None
    quantization_record = None
    if spec["method"] == "lora":
        # The adapter is saved before the merge, as an artifact of its own. A
        # merged checkpoint cannot be un-merged, and an adapter that lived only
        # in a temp directory is a rank-16 delta nobody can inspect, re-apply to
        # a different base, or ship on its own.
        save_dir(Path(model_dir).parent, adapter_dir)
        model.save_pretrained(str(adapter_dir))
        # Before the merge, which may be killed for its memory and the parent with it.
        record_saved(Path(model_dir).parent, adapter_dir)
        if spec.get("delivery") == "adapter":
            # Which adapter this reference merges, by the digest of the file
            # `convert litertlm --for-base` reads: `verify --lora-file` refuses a LoRA
            # file written from any other.
            import hashlib

            adapter_digest = hashlib.sha256()
            with open(Path(adapter_dir) / "adapter_model.safetensors", "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 24), b""):
                    adapter_digest.update(chunk)
            adapter_sha256 = "sha256:" + adapter_digest.hexdigest()
            # The float reference for an adapter delivered at session level is
            # the function the slotted base computes with it attached: the
            # base's own weights and the adapter, both in float32. Merging the
            # model trained above would round W + BA to the training dtype --
            # bfloat16 by default, which rounds each weight by up to 2^-8 of
            # its value (a step of 2^-7) -- and `verify` would then calibrate
            # against a model nobody ships. So the base is loaded again from
            # its checkpoint in float32, the saved adapter applied, and merged
            # in float32.
            from peft import PeftModel

            del model
            if on_mps:
                torch.mps.empty_cache()
            # At the commit the training load resolved to and the records name: a Hub id
            # loaded again by `main` could have moved since.
            base = model_class.from_pretrained(
                spec["model"],
                dtype=torch.float32,
                attn_implementation=spec["attn_implementation"],
                **{**from_kwargs, "revision": resolved_revision}
            )
            if frozen_before is not None:
                # The merge is checked against the model it merges into: this float32
                # base, not the training model, whose frozen tensors were loaded in the
                # training dtype and would all differ from these by their type alone.
                frozen_before = frozen_digests(base, media["frozen_prefixes"], torch)
            merged = PeftModel.from_pretrained(base, str(adapter_dir)).float().merge_and_unload()
            merge_dtype = "float32"
        elif quantized:
            # The optimiser's state goes first; the 4-bit model stays until its
            # weights are read back out of it.
            del optimiser
            # The revision trained on, as above: a Hub id's `main` may have moved since.
            # The frozen tensors are checked against the base the adapter merges into, as
            # for the float32 merge above: the training load holds them in float32
            # (`prepare_model_for_kbit_training`), the merge in the training dtype.
            read_before = {}
            merged, quantization_record = merge_into_dequantized_base(
                model_class,
                spec,
                model,
                adapter_dir,
                container,
                torch,
                before=(
                    (lambda b: read_before.update(
                        digests=frozen_digests(b, media["frozen_prefixes"], torch)
                    ))
                    if frozen_before is not None
                    else None
                ),
                **(
                    {**from_kwargs, "revision": resolved_revision}
                    if resolved_revision
                    else from_kwargs
                )
            )
            if frozen_before is not None:
                frozen_before = read_before["digests"]
            merge_dtype = spec["dtype"]
        else:
            merged = model.merge_and_unload()
            merge_dtype = spec["dtype"]
        frozen = None
        if frozen_before is not None:
            frozen_after = frozen_digests(merged, media["frozen_prefixes"], torch)
            frozen = {
                "checked": len(frozen_before),
                "per_prefix": per_prefix(frozen_before, media["frozen_prefixes"]),
                "changed": sorted(
                    n for n in frozen_before
                    if n in frozen_after and frozen_after[n] != frozen_before[n]
                ),
                "missing": sorted(n for n in frozen_before if n not in frozen_after),
            }
        save_dir(Path(model_dir).parent, model_dir)
        merged.save_pretrained(str(model_dir))
    else:
        frozen = None
        merge_dtype = None
        save_dir(Path(model_dir).parent, model_dir)
        model.save_pretrained(str(model_dir))
    tok.save_pretrained(str(model_dir))
    if processor is not None:
        processor.save_pretrained(str(model_dir))
    sentencepiece = carry_back_sentencepiece(tok, model_dir, spec["model"], spec.get("revision"))
    image_record = None
    if images:
        # The template the pictures were trained on, byte for byte, where
        # `convert` hands it to the exporter; and the processor files `verify`'s
        # reference reads, by digest, after everything above has written them.
        write_owned(Path(model_dir).parent, Path(model_dir) / images["template_file"], template_raw)
        image_record = {
            "vision_tokens": images["vision_tokens"],
            "template_repo": images["template_repo"],
            "template_revision": template_revision,
            "template_file": images["template_file"],
            "template_sha256": template_sha256,
            "processor_sha256": {
                name: (
                    processor_file_digest(Path(model_dir) / name)
                    if (Path(model_dir) / name).is_file()
                    else None
                )
                for name in images["processor_files"]
            },
            "image_processor": type(processor.image_processor).__name__,
            "soft_tokens": {"min": min(soft), "max": max(soft), "rows": len(soft)},
            "frozen": frozen,
        }
    video_record = None
    if images and images.get("video"):
        # Rows with a video (`llm_video.RECORD_KEY`): the recipe the frames were sampled and
        # written by, as the spec gives it, and how many frames the rows' videos were, each
        # exactly `vision_tokens` soft tokens a frame (`build_image_examples`); a split's rows
        # are all of one kind (`split_media`), so every row's are a video's.
        frames = [count // images["vision_tokens"] for count in soft]
        video_record = dict(images["video"])
        video_record["frames"] = {"min": min(frames), "max": max(frames), "rows": len(frames)}
    audio_checkpoint_record = None
    if audio:
        # As for pictures: the template kept beside the checkpoint for
        # `convert`, and what `llm_audio.record_problem` asks of the record --
        # the template, the processor files by digest, the frozen tensors, and
        # what the attention fix and the padding check saw on the tower.
        write_owned(Path(model_dir).parent, Path(model_dir) / audio["template_file"], template_raw)
        audio_checkpoint_record = {
            "max_audio_tokens": audio["max_audio_tokens"],
            "order": audio["order"],
            "template_repo": audio["template_repo"],
            "template_revision": template_revision,
            "template_file": audio["template_file"],
            "template_sha256": template_sha256,
            "processor_sha256": {
                name: (
                    processor_file_digest(Path(model_dir) / name)
                    if (Path(model_dir) / name).is_file()
                    else None
                )
                for name in audio["processor_files"]
            },
            "feature_extractor": type(processor.feature_extractor).__name__,
            "soft_tokens": {"min": min(soft), "max": max(soft), "rows": len(soft)},
            "attention": audio_attention,
            "frozen": frozen,
        }

    # Beside the checkpoint, because a directory names nothing. `convert` keys
    # the per-family export flags on the model's name, and `config.json` no
    # longer carries one: transformers 5.x deletes `_name_or_path` on save. A
    # checkpoint that cannot say what it came from is exported without the flags
    # its family requires -- and the export succeeds, so nothing says otherwise.
    write_owned(
        Path(model_dir).parent,
        Path(model_dir) / "litetune.json",
        json.dumps(
            {
                "base_model": spec["model"],
                "base_model_revision": resolved_revision,
                "prompt_mode": spec["prompt_mode"],
                "prompt_mode_decision": spec.get("prompt_mode_decision"),
                "declarations_sha256": spec.get("declarations_sha256"),
                "structured_output_sha256": spec.get("structured_output_sha256"),
                "structured_output_spelling": spec.get("structured_output_spelling"),
                "turn_terminator": terminator,
                # What the chat template was handed as `enable_thinking`, where the
                # family's rule set one: `convert` and `verify` render with it
                # (`models.trained_thinking`); a record without it trained on none.
                **(
                    {"enable_thinking": spec["enable_thinking"]}
                    if spec.get("enable_thinking") is not None
                    else {}
                ),
                "sentencepiece": sentencepiece,
                # The decision this checkpoint answers, whole: `convert`,
                # `verify` and `bundle` read it from here rather than being
                # handed a file that could be another one.
                "decision": spec.get("decision"),
                "decision_sha256": spec.get("decision_sha256"),
                # Recorded, not used downstream: the checkpoint's config does
                # not carry it, and nothing after training reads it.
                "attn_implementation": spec["attn_implementation"],
                # How the tuned weights are meant to reach a device, and the
                # dtype the merge into this checkpoint ran in (`None` for a
                # full fine-tune, which merges nothing). `convert litertlm --for-base`
                # reads this record beside the adapter (`<output>/model/`) and
                # refuses the adapter when its delivery is not `adapter`.
                "delivery": spec.get("delivery", "merged"),
                "merge_dtype": merge_dtype,
                # Only on a run whose base trained in 4 bits: how it was quantized
                # and what the adapter was merged into. `verify` says so beside
                # the reference this checkpoint is.
                **({"quantized_base": quantization_record} if quantization_record else {}),
                # With delivery `adapter`: the digest of the adapter merged
                # here, which a LoRA file carries as `source_sha256`.
                "adapter_sha256": adapter_sha256,
                # Rows with a picture only: the budget, the bundle template and
                # the processor `convert` and `verify` must use (`llm_images`).
                **({"images": image_record} if image_record is not None else {}),
                # Rows with a video only, beside `images` (`llm_video.video_record` reads it).
                **({"video": video_record} if video_record is not None else {}),
                # Rows with an audio clip only (`llm_audio.audio_record` reads it).
                **(
                    {"audio": audio_checkpoint_record}
                    if audio_checkpoint_record is not None
                    else {}
                ),
            },
            indent=2,
        ).encode("utf-8"),
    )

    if adapter_sha256 is not None:
        # The record the adapter carries, so that it says what it was trained on wherever it
        # is moved: `convert litertlm --for-base` reads it before `model/litetune.json`.
        write_owned(
            Path(model_dir).parent,
            Path(adapter_dir) / ADAPTER_RECORD,
            json.dumps(
                {
                    "base_model": spec["model"],
                    "base_model_revision": resolved_revision,
                    "delivery": "adapter",
                    "merge_dtype": merge_dtype,
                    "adapter_sha256": adapter_sha256,
                },
                indent=2,
            ).encode("utf-8"),
        )

    write_owned(
        Path(spec["metrics_out"]).parent,
        Path(spec["metrics_out"]),
        json.dumps(
            {
                # What this was trained from. Recorded because the checkpoint
                # this run produces is a directory, and a directory carries no
                # identity: `convert` keys its per-family export flags on the
                # model's name, and without this it has nothing to key on --
                # `config.json` cannot serve, since FunctionGemma and plain
                # Gemma 3 declare the same `model_type` and need different
                # overrides.
                "base_model": spec["model"],
                "base_model_revision": resolved_revision,
                "method": spec["method"],
                "learning_rate": spec["learning_rate"],
                # `batch_size` is the optimiser batch. On MPS it is split into
                # the recorded microbatches so the recipe keeps the same update
                # count without putting every example's logits in unified
                # memory at once.
                "batch_size": spec["batch_size"],
                "micro_batch_size": spec["micro_batch_size"],
                "micro_batch_size_source": spec.get("micro_batch_size_source"),
                "gradient_accumulation_steps": spec["gradient_accumulation_steps"],
                "dtype": spec["dtype"],
                # Whether that dtype was asked for or is the default for this
                # device, which on mps is not the default anywhere else.
                "dtype_source": spec.get("dtype_source"),
                "attn_implementation": spec["attn_implementation"],
                **({"quantized_base": quantization_record} if quantization_record else {}),
                # Where it ran. A CUDA box and a laptop produce the same
                # checkpoint; they do not take the same time, and a report
                # that cannot say which it was cannot explain the difference.
                "device": device,
                # What the parent found before this started, and who chose the
                # device: the probe, or LITETUNE_DEVICE. `None` when the parent
                # had no answer to give and `training_device` fell back.
                "device_probe": spec.get("device_probe"),
                # Operating system, version, machine and chip, read by the parent.
                "host": spec.get("host"),
                # The MPS memory policy this run started under -- budget, the
                # recommended working set, both watermark ratios and who set
                # them, the memory reading and swap use at the start. `None`
                # off mps.
                "mps_memory": spec.get("mps_memory"),
                # On a run retried on the CPU: the attempt on mps that ran out
                # of memory first. `None` on every other run.
                "mps_out_of_memory": spec.get("mps_out_of_memory"),
                "pad_to_multiple_of": pad_multiple,
                "mps_memory_sampled_max": finished_mps_samples(mps_samples),
                # torch's own CUDA peaks over the run, in bytes: allocated by
                # tensors, and reserved by its caching allocator. `None` off cuda.
                "cuda_max_memory_allocated": (
                    torch.cuda.max_memory_allocated(device) if on_cuda else None
                ),
                "cuda_max_memory_reserved": (
                    torch.cuda.max_memory_reserved(device) if on_cuda else None
                ),
                # The three MPS variables as this process read them, for the
                # parent to compare with what it sent and passed on.
                "mps_environment": environment_seen(),
                # Whether the SentencePiece model made it back beside the
                # checkpoint. Recorded, not assumed: the difference between
                # `SP_Tokenizer` and an HF section is invisible in every
                # measurement and decides whether constrained decoding works.
                "sentencepiece": sentencepiece,
                # What the model now expects at serving time. The bundle's
                # contract has to state this, and this is where it is observed
                # rather than asserted.
                "prompt_mode": spec["prompt_mode"],
                # How that mode was decided, and on what evidence: declared,
                # inferred from these prompts, or declared against them on purpose.
                "prompt_mode_decision": spec.get("prompt_mode_decision"),
                # Which tool declarations these calls were trained against.
                "declarations_sha256": spec.get("declarations_sha256"),
                # Which schema a structured-output split's rows gave.
                "structured_output_sha256": spec.get("structured_output_sha256"),
                # How their completions were spelled.
                "structured_output_spelling": spec.get("structured_output_spelling"),
                # Which decision these rows were rendered with.
                "decision_sha256": spec.get("decision_sha256"),
                "n_examples": len(examples),
                "supervised_tokens": supervised,
                "total_tokens": total,
                "supervised_token_fraction": (supervised / total) if total else None,
                # Counted from the labels; `prompt_tokens` from the prompts'
                # token ids. Equal when every prompt token was masked.
                "masked_tokens": masked,
                "prompt_tokens": prompt_tokens,
                # Which terminator the model was trained to emit, and where it
                # came from. A model trained on one terminator while the runtime
                # waits for another does not stop -- and that shows up as extra
                # tool calls firing on the device, not as a lower score.
                "turn_terminator": terminator,
                "trainable_parameters": trainable,
                "base_parameters": trainable_before,
                # Whether each layer's activations were recomputed in the
                # backward pass, and the parameter count that decided it.
                "gradient_checkpointing": checkpointing,
                "model_parameters": parameters,
                # What peft was actually given: the projection list, or the
                # regex that restricts it to one container. Recorded because
                # two runs called `lora` are only the same method if this is
                # the same, and on a multimodal checkpoint it is not derivable
                # from the model id.
                "delivery": spec.get("delivery", "merged"),
                "merge_dtype": merge_dtype,
                "lora_target_modules": target_modules if spec["method"] == "lora" else None,
                # And what that request actually matched, which is the fact the
                # name above sounds like and is not. `None` throughout means no
                # adapter was built or the matched names could not be read --
                # `lora_match_note` says which -- and never "matched nothing",
                # which peft refuses before it gets here.
                #
                # The paths go in whole rather than as leaf names. A scoped run
                # and a run that adapted every tower have the *same* leaf set:
                # only the prefix says which tower a module sat in, so a record
                # that keeps leaves alone cannot answer the question the scope
                # limitation sends a reader here to ask. The count alone cannot
                # either, having no denominator.
                "lora_modules_matched": (None if matched_modules is None else len(matched_modules)),
                "lora_modules": matched_modules,
                "lora_match_note": match_note,
                # Every epoch of the run, those trained before a resume included.
                "epochs": epochs,
                # The optimiser steps the run trained, and the epochs of this
                # split they make: a part of an epoch is whole steps.
                "steps_trained": done,
                "epochs_trained": round(done / batches_per_epoch, 6) if batches_per_epoch else None,
                # The optimiser step each resume started after; empty for a
                # run that went through in one go. `None` without checkpoints.
                "resumed_at_steps": resumes if checkpoint else None,
                "checkpoint_every": checkpoint["every"] if checkpoint else None,
                # Why checkpoints stopped part way, when one could not be
                # written; `None` when every one was.
                "checkpoint_error": unkept["error"],
                "model_dir": str(model_dir),
                "adapter_dir": str(adapter_dir) if adapter_dir else None,
                # Rows with a picture: what `litetune.json` records, the frozen
                # tensors' comparison included. `None` for text.
                "images": image_record,
                # Rows with a video: what `litetune.json` records. Absent for
                # every other run.
                **({"video": video_record} if video_record is not None else {}),
                # Rows with an audio clip: what `litetune.json` records. Absent
                # for text and pictures.
                **(
                    {"audio": audio_checkpoint_record}
                    if audio_checkpoint_record is not None
                    else {}
                ),
            },
            indent=2,
        ).encode("utf-8"),
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except CheckpointRefused as exc:
        # One line the parent recognises (`REFUSED_MARKER`) and reports as a
        # refusal with this reason, not as a training failure.
        print(REFUSED_MARKER + str(exc), file=sys.stderr, flush=True)
        sys.exit(REFUSED_EXIT)
    except RunRefused as exc:
        # One line the parent reads as a failed run (`_run_refusal`), with this
        # reason. Any other exception ends the script with its traceback, and
        # the parent reads that run as unperformed.
        print(RUN_REFUSED_MARKER + " ".join(str(exc).split()), file=sys.stderr, flush=True)
        sys.exit(1)
'''
)


# ---------------------------------------------------------------------------
# The request
# ---------------------------------------------------------------------------


def _mixed_split_fix(
    prompts: Sequence[str], where: Sequence[str] | None, family: str | None = None
) -> str:
    """How to make a split that mixes rendered and bare prompts one convention, naming rows.

    `where` names each prompt's row (`path:line`); without it the rows are
    counted from one.
    """
    names = list(where) if where is not None else [f"row {i}" for i in range(1, len(prompts) + 1)]
    rendered = [names[i] for i, p in enumerate(prompts) if rendered_markers(p, family)]
    bare = [names[i] for i, p in enumerate(prompts) if not rendered_markers(p, family)]
    return (
        f"{len(rendered)} prompt(s) carry control tokens, the first at {rendered[0]}, and "
        f"{len(bare)} do not, the first at {bare[0]}. Render every prompt the same way: take the "
        "chat template out of the rendered ones, so that every prompt is bare text and trains "
        "runtime_rendered, or render the bare ones with the model's chat template, so that "
        "every prompt carries it and trains prerendered"
    )


def decide_prompt_mode(
    prompts: Sequence[str],
    declared: PromptMode | None,
    force: bool = False,
    where: Sequence[str] | None = None,
    family: str | None = None,
) -> PromptModeDecision:
    """Which convention this run trains under. Raises `TuneError` rather than guess.

    `verify` measures a split whose prompts disagree with each other verbatim,
    because something has to run and a measurement costs minutes. Here a wrong
    guess costs a training run and leaves a checkpoint that expects a prompt no
    caller sends, so a split is refused when any of its rows contradicts the
    mode it would train in, declared or inferred, however few -- `verify`'s 10%
    and 90% bounds are a measurement's, not a training run's -- and so is a
    declared mode the prompts contradict, unless `force` says the contradiction
    is deliberate. Under one mode a mixed split's other rows train wrong:
    runtime_rendered wraps the rendered ones in the template a second time. The
    check reads turn markers in the prompts (`rendered_markers`); it cannot see
    how an application will call the model, which is what `force` is for.
    `where` names each prompt's row in a refusal (`path:line`). `family` is the
    model's, whose own turn openings are read too (`prompt_mode.FAMILY_TURN_OPENINGS`).
    """
    evidence = prompt_evidence(prompts, family)
    found = ", ".join(evidence.markers) if evidence.markers else "none"
    observed = (
        f"{evidence.share:.0%} of {evidence.count} training prompts contain control tokens "
        f"({found})"
    )

    # Row by row, not by share: one rendered prompt among nine bare ones trains
    # twice-wrapped under runtime_rendered all the same.
    rendered_rows = sum(1 for prompt in prompts if rendered_markers(prompt, family))
    mixed_split = 0 < rendered_rows < len(prompts)
    unanimous = PromptMode.PRERENDERED if rendered_rows else PromptMode.RUNTIME_RENDERED

    def decided(mode: PromptMode, source: str, reason: str) -> PromptModeDecision:
        return PromptModeDecision(
            mode=mode,
            source=source,
            evidence=f"{observed}; {reason}",
            marker_share=evidence.share,
            markers=evidence.markers,
        )

    if evidence.count == 0:
        if declared is None:
            raise TuneError(
                "the training split has no prompts to infer a prompt mode from; pass --prompt-mode"
            )
        return decided(declared, "declared", "there are no prompts to check it against")
    if declared is None:
        if mixed_split:
            raise TuneError(
                f"{observed}: the split mixes rendered prompts and bare text, so no single prompt "
                "mode fits it and litetune will not guess one for a training run. "
                f"{_mixed_split_fix(prompts, where, family)}"
            )
        if unanimous is PromptMode.PRERENDERED:
            reason = "they were rendered before training, so the runtime must not template them"
        else:
            reason = (
                "they are bare text, so training renders the model's chat template around them "
                "the way the runtime will"
            )
        return decided(unanimous, "inferred", f"{reason}. No mode was declared")
    if mixed_split:
        if declared is PromptMode.RUNTIME_RENDERED:
            mixed = "training under the chat template would wrap the rendered ones a second time"
        else:
            mixed = (
                "the bare ones would train as text with no turn around them, beside rendered ones "
                "that carry one"
            )
        if not force:
            raise TuneError(
                f"{declared.value} was declared, but {observed}: the split mixes rendered prompts "
                f"and bare text, and {mixed}. {_mixed_split_fix(prompts, where, family)}. Pass "
                f"{FORCE_PROMPT_MODE_FLAG} only if the application really sends both"
            )
        return decided(
            declared,
            "overridden",
            f"the split mixes both conventions and {mixed}; {FORCE_PROMPT_MODE_FLAG} kept the "
            "declared mode",
        )
    if unanimous is declared:
        return decided(declared, "declared", "the prompts agree with the declared mode")
    if declared is PromptMode.PRERENDERED:
        conflict = (
            "these prompts are bare text, and a runtime that applies its own chat template would "
            "present them inside a turn this training never showed the model"
        )
    else:
        conflict = (
            "these prompts were already rendered, and training under the chat template would "
            "wrap them a second time"
        )
    if not force:
        raise TuneError(
            f"{declared.value} was declared, but {observed}: {conflict}. Leave out --prompt-mode "
            f"to train in the mode the prompts show, or pass {FORCE_PROMPT_MODE_FLAG} if the "
            "application really calls the model this way"
        )
    return decided(
        declared, "overridden", f"{conflict}; {FORCE_PROMPT_MODE_FLAG} kept the declared mode"
    )


@dataclass(frozen=True)
class TuneRequest:
    """One training run.

    `attn_implementation` defaults to eager, the attention every generative
    fine-tune in the README used. It does not travel past training: the float reference
    loads eager and the export builds LiteRT's own attention. `dtype` has no
    pair to default to either -- `evaluate.py`'s float reference loads at an
    unconditional `float32` regardless of the training dtype, and
    `export.py` passes no dtype to the exporter at all -- so the `bfloat16`
    default matches nothing downstream and is not derived from anything here.
    It is stated, and `run_tune` records it as a limitation whether a run
    takes it or departs from it, because this repo establishes no winner
    between `bfloat16` and `float32`. Both fields are recorded on every run
    for the same underlying reason: a mismatch here produces output that
    looks fine and is not.

    `dtype` is `None` when the caller did not choose one, and the default is
    then decided per device once the device is known (`decide_dtype`):
    `bfloat16`, except on mps, where it is `float32`.
    """

    model: str
    data: Path
    output_dir: Path
    method: str = "full"
    revision: str | None = None
    # None means "the rate for this method" -- see `LEARNING_RATES`. A shared
    # default here is how a full-against-LoRA comparison ends up measuring the
    # learning rate instead of the method.
    learning_rate: float | None = None
    epochs: float = 1.0
    batch_size: int = 8
    # The optimiser batch above stays the recipe's batch. `None` preserves one
    # forward per batch on CPU/CUDA and selects the bounded default of
    # one example per forward on MPS; see `decide_micro_batch_size`.
    micro_batch_size: int | None = None
    # `None` is "not declared": the length is then `seq_length`'s, decided once the split's
    # media are known.
    max_seq_length: int | None = None
    seed: int = 0
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_targets: Sequence[str] = DEFAULT_LORA_TARGETS
    # `None` is "not declared", as with `learning_rate`: the dtype is then the
    # default for the device the run lands on, which is not known until the
    # probe has answered -- see `decide_dtype`.
    dtype: str | None = None
    attn_implementation: str = DEFAULT_ATTN_IMPLEMENTATION
    # Which of the two prompt conventions this run trains the model into, and
    # the *only* place the answer is decided. It is a training parameter, not a
    # serving one: a model trained on prompts that already contain the
    # declarations has learned a different input distribution from one trained
    # under the runtime's own chat template. From here it travels into
    # `bundle.Contract.prompt_mode` and back out through
    # `prompt_mode.resolve_prompt_mode`, so nothing downstream has to guess.
    #
    # `--no-template` on the serving side is right for a hand-rendered wire
    # format and wrong for anything else, and it was carried everywhere by
    # habit once.
    # Keyword-only, and `None` means "not declared", never a default: `run_tune`
    # then reads the training prompts and decides from their control tokens,
    # refusing a split that mixes the two conventions (`decide_prompt_mode`). A
    # declared mode the prompts contradict is refused too, unless
    # `force_prompt_mode` says the contradiction is deliberate. Guessing wrong
    # trains the model on a prompt the runtime never sends -- silently, with a
    # loss curve that looks fine. The decided mode is `TuneResult.prompt_mode`;
    # this field is only what the caller said.
    prompt_mode: PromptMode | None = field(default=None, kw_only=True)
    force_prompt_mode: bool = field(default=False, kw_only=True)
    # The tool declarations the run trains against, in the shape `bundle` takes.
    # Their digest is recorded beside the checkpoint, where `verify` reads it
    # back rather than being told it. Absent, no declaration turn is rendered.
    declarations: Path | None = field(default=None, kw_only=True)
    # The decision the rows were rendered with: `prepare`'s `decision.json`.
    # Every row is checked against it, and it is recorded beside the checkpoint
    # whole, for `convert`, `verify` and `bundle` to read back.
    decision: Path | None = field(default=None, kw_only=True)
    timeout_s: int = DEFAULT_TIMEOUT_S
    env: envs.StageEnv = envs.TRAIN
    auto_provision: bool = True
    # Where a split whose rows carry a picture trains: TRAIN plus Gemma 4's image
    # processor (`envs.TRAIN_VISION`). `run_tune` swaps it in for `env` and sets
    # `trains_pictures` when it finds one; the caller does not choose either.
    vision_env: envs.StageEnv = field(default=envs.TRAIN_VISION, kw_only=True)
    trains_pictures: bool = field(default=False, kw_only=True)
    # The same for a split whose rows carry an audio clip (`envs.TRAIN_AUDIO`),
    # set by `run_tune` in the same way.
    audio_env: envs.StageEnv = field(default=envs.TRAIN_AUDIO, kw_only=True)
    trains_audio: bool = field(default=False, kw_only=True)
    # A split whose rows carry a video, set by `run_tune` beside `trains_pictures`: its rows
    # train as their frames' pictures (`llm_video`), in the pictures' environment.
    trains_video: bool = field(default=False, kw_only=True)
    # See `DELIVERIES`. `adapter` sets the projection set from `adapter_targets`
    # (`ADAPTER_LORA_TARGETS`, or all seven) and writes the float reference
    # `verify` needs: the base in float32 with the adapter merged in float32,
    # the function the slotted base computes with this adapter attached.
    delivery: str = field(default="merged", kw_only=True)
    # With `delivery="adapter"`: `attention` adapts q, k, v and o (the slots
    # LiteRT-LM names); `all` the seven projections, for a base with MLP slots.
    # `None`, the default, is the family's own: `default_adapter_targets`.
    adapter_targets: str | None = field(default=None, kw_only=True)
    # Whether a LoRA run's base is held in 4 bits: `auto` only where its bfloat16
    # weights do not fit the GPU, `nf4` always, `none` never (`quantized_base`).
    quantized_base: str = field(default=AUTO, kw_only=True)
    # Where it then trains: TRAIN plus bitsandbytes. `run_tune` swaps it in for `env`.
    qlora_env: envs.StageEnv = field(default=envs.TRAIN_QLORA, kw_only=True)
    # The environment a run on pictures trains in when its base goes into 4 bits.
    vision_qlora_env: envs.StageEnv = field(default=envs.TRAIN_VISION_QLORA, kw_only=True)
    # Continue from the checkpoint a stopped run left in `checkpoint_dir`,
    # given the same arguments as that run (`checkpoint_manifest`). Without
    # it, a checkpoint there is refused rather than overwritten or resumed.
    resume: bool = field(default=False, kw_only=True)

    @property
    def attention_scoped(self) -> bool:
        """Whether the adapter is scoped to `self_attn`: on a family whose attention
        names are another layer's too (`models.ModelRules.lora_attention_names`)."""
        rules = models.identify(self.model) if self.delivery == "adapter" else None
        return bool(
            rules is not None
            and rules.lora_attention_names
            and tuple(self.lora_targets) == rules.lora_attention_names
        )

    @property
    def resolved_adapter_targets(self) -> str:
        """The adapter's target set: the one asked for, else the family's default."""
        return self.adapter_targets or default_adapter_targets(self.model)

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise TuneError(f"method must be one of {list(METHODS)}, got {self.method!r}")
        if self.delivery not in DELIVERIES:
            raise TuneError(f"delivery must be one of {list(DELIVERIES)}, got {self.delivery!r}")
        if self.quantized_base not in QUANTIZED_BASE_CHOICES:
            raise TuneError(
                f"quantized_base must be one of {list(QUANTIZED_BASE_CHOICES)}, "
                f"got {self.quantized_base!r}"
            )
        if self.quantized_base == NF4:
            if self.method != "lora":
                raise TuneError(
                    f"{QUANTIZED_BASE_FLAG} nf4 freezes the base in 4 bits and trains a LoRA "
                    f"adapter on it, and --method {self.method} trains every weight; pass "
                    "--method lora"
                )
            if self.delivery == "adapter":
                raise TuneError(
                    f"{QUANTIZED_BASE_FLAG} nf4 trains the adapter against 4-bit weights, and "
                    "--delivery adapter attaches it to a base exported from the checkpoint's own: "
                    "that pairing has not been measured. Leave out one of the two"
                )
            if self.dtype not in (None, COMPUTE_DTYPE):
                raise TuneError(
                    f"{QUANTIZED_BASE_FLAG} nf4 computes in {COMPUTE_DTYPE}, the one dtype it was "
                    f"run in; leave out --dtype {self.dtype}"
                )
        if self.delivery == "adapter":
            if self.method != "lora":
                raise TuneError(
                    f"--delivery adapter ships a LoRA adapter, and --method {self.method} trains "
                    "none; pass --method lora"
                )
            family = models.identify(self.model)
            own = (family.lora_attention_names,) if family and family.lora_attention_names else ()
            if tuple(self.lora_targets) not in (DEFAULT_LORA_TARGETS, ADAPTER_LORA_TARGETS, *own):
                raise TuneError(
                    "--delivery adapter adapts "
                    f"{', '.join(ADAPTER_LORA_TARGETS)} (--adapter-targets attention) or all "
                    "seven projections (--adapter-targets all), the two sets a base exported "
                    f"with LoRA slots has inputs for; {list(self.lora_targets)} was asked"
                )
            if self.adapter_targets not in (None, "attention", "all"):
                raise TuneError(
                    f"adapter_targets must be attention or all, got {self.adapter_targets!r}"
                )
            object.__setattr__(
                self,
                "lora_targets",
                (
                    DEFAULT_LORA_TARGETS
                    if self.resolved_adapter_targets == "all"
                    else ADAPTER_LORA_TARGETS
                ),
            )
            rules = models.identify(self.model)
            if (
                self.resolved_adapter_targets == "attention"
                and rules is not None
                and rules.lora_attention_names
            ):
                # The base's q, k, v and o slots under this family's own names
                # (`models.ModelRules.lora_attention_names`).
                object.__setattr__(self, "lora_targets", rules.lora_attention_names)
        elif self.adapter_targets not in (None, "attention"):
            # `attention` alone passes: it was the default until the seven
            # projections became one, and a merged run's command line may carry it.
            raise TuneError("--adapter-targets is read only with --delivery adapter")
        elif tuple(self.lora_targets) == DEFAULT_LORA_TARGETS:
            # A family whose layers are not named as the seven projections are
            # (`models.ModelRules.lora_targets`) is adapted under its own names, or
            # the run would adapt a fraction of the model and say it adapted the set.
            rules = models.identify(self.model)
            if rules is not None and rules.lora_targets:
                object.__setattr__(self, "lora_targets", rules.lora_targets)
        if self.prompt_mode is not None and not isinstance(self.prompt_mode, PromptMode):
            raise TuneError(
                f"prompt_mode must be a PromptMode, got {self.prompt_mode!r}. The two conventions "
                "are mutually exclusive and a model trained under one cannot be served under the "
                f"other; known modes: {[m.value for m in PromptMode]}"
            )
        if self.force_prompt_mode and self.prompt_mode is None:
            raise TuneError(
                f"{FORCE_PROMPT_MODE_FLAG} keeps a declared prompt mode the training prompts "
                "contradict, and no mode was declared; pass --prompt-mode with it"
            )
        # `isfinite` as well as the sign: `nan <= 0` is false, so a NaN rate or
        # epoch count passed this check and failed inside the training script,
        # after the environment was provisioned.
        if self.learning_rate is not None and not (
            math.isfinite(self.learning_rate) and self.learning_rate > 0
        ):
            raise TuneError(
                f"learning_rate must be a finite positive number, got {self.learning_rate}"
            )
        if not (math.isfinite(self.epochs) and self.epochs > 0):
            raise TuneError(f"epochs must be a finite positive number, got {self.epochs}")
        if self.batch_size < 1:
            raise TuneError(f"batch_size must be at least 1, got {self.batch_size}")
        if self.micro_batch_size is not None:
            if self.micro_batch_size < 1:
                raise TuneError(f"micro_batch_size must be at least 1, got {self.micro_batch_size}")
            if self.micro_batch_size > self.batch_size:
                raise TuneError(
                    f"micro_batch_size {self.micro_batch_size} exceeds optimiser batch_size "
                    f"{self.batch_size}; it cannot split that batch"
                )
        if self.max_seq_length is not None and self.max_seq_length < 1:
            raise TuneError(f"max_seq_length must be at least 1, got {self.max_seq_length}")
        object.__setattr__(self, "data", Path(self.data))
        object.__setattr__(self, "output_dir", output_root(self.output_dir))
        object.__setattr__(self, "lora_targets", tuple(self.lora_targets))

    @property
    def seq_length(self) -> int:
        """The longest row this run trains: the declared one; for a run on rows with a video,
        the video spec's `cache_length`; otherwise `DEFAULT_MAX_SEQ_LENGTH`."""
        if self.max_seq_length is not None:
            return self.max_seq_length
        spec = llm_video.video_spec_for(self.model) if self.trains_video else None
        return spec.cache_length if spec is not None else DEFAULT_MAX_SEQ_LENGTH

    @property
    def seq_length_source(self) -> str:
        """Where `seq_length` came from, as the record says it."""
        if self.max_seq_length is not None:
            return "declared"
        if self.trains_video and llm_video.video_spec_for(self.model) is not None:
            return "the video spec's cache_length"
        return "default"

    @property
    def rate(self) -> float:
        """The rate this run uses: the declared one, or the method's default."""
        return self.learning_rate if self.learning_rate is not None else LEARNING_RATES[self.method]

    @property
    def rate_is_default(self) -> bool:
        return self.learning_rate is None

    @property
    def model_dir(self) -> Path:
        """The merged, exportable checkpoint. What `convert` is pointed at."""
        return self.output_dir / "model"

    @property
    def adapter_dir(self) -> Path | None:
        """Where the adapter is kept. An artifact, not scratch -- see the script."""
        return self.output_dir / "adapter" if self.method == "lora" else None

    @property
    def checkpoint_dir(self) -> Path:
        """Where the script keeps its resumable checkpoint while it trains. Removed on success."""
        return self.output_dir / CHECKPOINT_DIR_NAME

    def config(
        self,
        metrics_out: Path,
        device: str | None = None,
        decision: PromptModeDecision | None = None,
        declarations_sha256: str | None = None,
        declarations: list | None = None,
        trained_decision: Decision | None = None,
        structured_output_sha256: str | None = None,
        structured_output_spelling: str | None = None,
        lora_container: str | None = None,
        device_probe: Mapping[str, Any] | None = None,
        host: Mapping[str, Any] | None = None,
        mps_memory: Mapping[str, Any] | None = None,
        mps_out_of_memory: Mapping[str, Any] | None = None,
        dtype_decision: DtypeDecision | None = None,
        micro_batch_decision: MicroBatchDecision | None = None,
        quantization: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Everything the generated script needs. Also what the report records.

        `device` is what `envs.resolve_device` found before this config was
        written, asked once in the parent rather than left for the script to
        decide on its own -- see `tune.training_device`. `None` covers both
        "the probe was asked and could not answer" and "no probe was run", and
        the script falls back to asking itself in either case. Which of the two
        it was is in `envs.DeviceProbe.detail`, and reaches the report as a
        limitation rather than as a device.

        `decision` is the mode `run_tune` settled on. Without one the declared
        mode is written, which is `None` when nothing was declared.

        `declarations_sha256` is computed in this process, not in the script:
        the training environment has no litetune to compute it with, and the
        digest has to be the one `bundle` compares its contract against.

        The dtype is decided here from `device`, by `decide_dtype`, so the
        script and the report are given the same one. `device_probe`, `host`
        and `mps_memory` are what the parent found and set before the run;
        the script copies them into `metrics.json` unchanged, and
        `mps_out_of_memory` too: on a run retried on the CPU, the attempt on
        mps that ran out of memory (`MpsOutOfMemory`), `None` on every other.
        `dtype_decision` and `micro_batch_decision`, when given, replace what
        `device` would decide: the CPU run after that attempt keeps its.
        """
        mode = decision.mode if decision is not None else self.prompt_mode
        dtype = dtype_decision or decide_dtype(self.dtype, device)
        micro_batch = micro_batch_decision or decide_micro_batch_size(
            self.micro_batch_size, self.batch_size, device, self.trains_pictures, self.trains_audio
        )
        audio_spec = self.audio_spec()
        return {
            "model": self.model,
            "revision": self.revision,
            # Absolute, so a later reader (`convert`'s GPTQ step, `int4_gptq`) finds the
            # same file whatever directory it runs from.
            "data": str(Path(self.data).absolute()),
            "method": self.method,
            "learning_rate": self.rate,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "micro_batch_size": micro_batch.size,
            "micro_batch_size_source": micro_batch.source,
            "gradient_accumulation_steps": -(-self.batch_size // micro_batch.size),
            "max_seq_length": self.seq_length,
            "seed": self.seed,
            "lora_rank": self.lora_rank,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": self.lora_dropout,
            "lora_targets": list(self.lora_targets),
            "delivery": self.delivery,
            # Which container those projections are restricted to, from the
            # family's rules -- decided in the parent, like the device and the
            # prompt mode, so a run says what it is about to adapt while there
            # is still something to do about it.
            "lora_container": lora_container,
            **({"lora_attention_scoped": True} if self.attention_scoped else {}),
            # The auto class the family's checkpoint loads with, where it is not
            # AutoModelForCausalLM (`ModelRules.auto_model`). Absent for every other
            # family, whose spec and checkpoint manifest stay what they were.
            **({"auto_model": auto_model} if (auto_model := self.auto_model) else {}),
            "dtype": dtype.dtype,
            "dtype_source": dtype.source,
            "attn_implementation": self.attn_implementation,
            # How the base is held in 4 bits while it trains. Absent for every
            # other run, whose spec and checkpoint manifest stay what they were.
            **({"quantization": dict(quantization)} if quantization else {}),
            "prompt_mode": mode.value if mode is not None else None,
            # How the mode was decided and on what evidence. The script writes it
            # beside the checkpoint, so the decision outlives this process.
            "prompt_mode_decision": decision.as_dict() if decision is not None else None,
            # What the calls in this split were trained against. The script
            # writes it beside the checkpoint, where `verify` reads it back
            # instead of being told which declarations a checkpoint knows.
            "declarations_sha256": declarations_sha256,
            # The schema a structured-output split's rows give, by digest; the
            # script writes it beside the checkpoint for `verify` to compare.
            "structured_output_sha256": structured_output_sha256,
            # How those rows' completions are spelled (`structured.render`), for the
            # contract to state (`structured.answer_rule`).
            "structured_output_spelling": structured_output_spelling,
            # `tools`, not `declarations`: the file is the declarations, and
            # this is what the chat template's `tools=` receives. One key per
            # meaning, because the request record already carries the path
            # under the other name and a reader must not have to work out
            # which of two `declarations` a report means.
            "tools": declarations,
            # The decision whole, and its digest, for the script to write
            # beside the checkpoint. The script cannot import litetune.
            "decision": trained_decision.as_dict() if trained_decision is not None else None,
            "decision_sha256": trained_decision.digest() if trained_decision is not None else None,
            # The call `prepare` renders for a probe, so the script can ask the
            # chat template what ends a call turn and check that the template
            # writes a call the way `render_call` does. The script cannot import
            # litetune, so the text travels in the spec. Only where the family
            # records FunctionGemma's call format and the runtime renders the
            # prompt: any other family's call rows are the caller's own text,
            # and in `prerendered` every row ends the way the application reads
            # a reply, so the script would not ask.
            "call_probe": (
                {
                    "name": CALL_PROBE_NAME,
                    "text": render_call(
                        ToolCall(CALL_PROBE_NAME, {}), wire_format_for(self.model).name
                    ),
                }
                if wire_format_for(self.model).known
                and decision is not None
                and decision.mode is PromptMode.RUNTIME_RENDERED
                else None
            ),
            # The template a run with declarations renders its rows through, where the
            # family's rule names one in place of the checkpoint's own
            # (`ModelRules.declarations_train_template`). Absent for every other run.
            **(
                {"chat_template": chat_template}
                if (
                    declarations is not None
                    and decision is not None
                    and decision.mode is PromptMode.RUNTIME_RENDERED
                    and (chat_template := models.declarations_train_template_text(self.model))
                    is not None
                )
                else {}
            ),
            # What the chat template is handed as `enable_thinking` when it renders
            # a prompt, where the family's rule sets one (`ModelRules.enable_thinking`):
            # the serving runtime is asked for the same. Only in `runtime_rendered`,
            # where the template renders the prompt at all.
            # Absent for every other family, whose config is as it was.
            **(
                {"enable_thinking": thinking}
                if (
                    decision is not None
                    and decision.mode is PromptMode.RUNTIME_RENDERED
                    and (thinking := rule_thinking(self.model)) is not None
                )
                else {}
            ),
            "model_dir": str(self.model_dir),
            "adapter_dir": str(self.adapter_dir) if self.adapter_dir else None,
            # Rows with a picture: the budget, where the bundle template comes
            # from and where it is kept, the processor files to record and the
            # tensors the merge must leave alone (`llm_images`). `None` for text.
            "images": self.picture_spec(),
            # Rows with an audio clip: the same, for clips (`llm_audio`). Absent
            # for text and pictures, whose spec and report stay what they were.
            **({"audio": audio_spec} if audio_spec is not None else {}),
            # Where the script keeps its checkpoint, how often, and whether
            # it starts from one. `run_tune` adds the manifest the checkpoint
            # carries (`checkpoint_manifest`), which is computed from this
            # config and so cannot be in it.
            "checkpoint": {
                "dir": str(self.checkpoint_dir),
                "every": CHECKPOINT_EVERY,
                "resume": self.resume,
            },
            "metrics_out": str(metrics_out),
            "device": device,
            "device_probe": dict(device_probe) if device_probe is not None else None,
            "host": dict(host) if host is not None else None,
            "mps_memory": dict(mps_memory) if mps_memory is not None else None,
            "mps_out_of_memory": dict(mps_out_of_memory) if mps_out_of_memory is not None else None,
        }

    @property
    def auto_model(self) -> str | None:
        """The family's `ModelRules.auto_model`, or `None`."""
        rules = models.identify(self.model)
        return rules.auto_model if rules is not None else None

    def picture_spec(self) -> dict[str, Any] | None:
        """What the script needs to train rows with a picture; `None` for a text run.

        The model's `llm_images.PictureSpec`, and its `script` settings where it
        has any: a Gemma 4 E2B run's is what it always was.
        """
        if not self.trains_pictures:
            return None
        spec = checkpoint_spec(self.model)
        return {
            "vision_tokens": spec.vision_tokens,
            "template_repo": spec.template_source or bundle_template_repo(self.model),
            # Only where the spec carries the template itself, so that the other specs are
            # what they were.
            **({"template_text": spec.template_text} if spec.template_text is not None else {}),
            "template_revision": spec.template_revision,
            # Gemma 4 E2B's is `TEMPLATE_SHA256`, the constant `audio_spec` gives too.
            "template_sha256": TEMPLATE_SHA256 if spec is GEMMA4_E2B else spec.template_sha256,
            "template_file": TEMPLATE_FILE,
            "processor_files": list(PROCESSOR_FILES),
            "frozen_prefixes": list(spec.frozen_prefixes),
            **{key: value for key, value in spec.script.items()},
            # Rows with a video: how `video_manifest` and `video_turn` read them, and the
            # record the script writes (`llm_video.script_spec`). Absent for pictures.
            **({"video": video} if (video := self.video_spec()) is not None else {}),
        }

    def video_spec(self) -> dict[str, Any] | None:
        """What the script needs of the model's `llm_video.VideoSpec` to train rows with a
        video; `None` for any other run."""
        if not self.trains_video:
            return None
        spec = llm_video.video_spec_for(self.model)
        if spec is None:
            raise TuneError(f"{self.model} trains on video and has no llm_video.VideoSpec")
        return llm_video.script_spec(spec)

    def audio_spec(self) -> dict[str, Any] | None:
        """What the script needs to train rows with an audio clip; `None` for any other run.

        The picture spec's template, processor files and frozen prefixes; the
        most soft tokens a clip of one encoder window gives; and the order of
        the turn's parts, the text and then the clip (`llm_audio.AUDIO_ORDER`).
        The clip format is the script's own `llm_audio.AUDIO_CLIP_SOURCE`.
        """
        if not self.trains_audio:
            return None
        return audio_script_spec(self.model)

    def as_dict(
        self,
        device: str | None = None,
        dtype: DtypeDecision | None = None,
        dtype_undecided: str = DTYPE_UNDECIDED,
        micro_batch: MicroBatchDecision | None = None,
    ) -> dict[str, Any]:
        # `micro_batch` is the result's, when the run decided one other than
        # the device's default: the CPU run after an MPS out-of-memory.
        record = self.config(
            self.output_dir / "metrics.json", device=device, micro_batch_decision=micro_batch
        )
        # The request records what the caller said, with two exceptions it is
        # handed rather than recomputes. The dtype is the result's decision,
        # which depends on the device: `dtype` and `dtype_source` are that
        # decision, or null and why there was none, and what the caller said is
        # `dtype_declared` (`None` for not declared). Recomputed here from a
        # device of `None`, a run refused before its probe recorded the
        # general default as though it had trained in it.
        record["dtype_declared"] = self.dtype
        # `lora_targets` is what trains; this is what the caller asked, `None`
        # where the family's default chose (`default_adapter_targets`).
        record["adapter_targets_declared"] = self.adapter_targets
        record["dtype"] = dtype.dtype if dtype is not None else None
        record["dtype_source"] = dtype.source if dtype is not None else dtype_undecided
        record["micro_batch_size_declared"] = self.micro_batch_size
        # What the caller asked, `None` for not declared; `max_seq_length` is what trains.
        record["max_seq_length_declared"] = self.max_seq_length
        record["max_seq_length_source"] = self.seq_length_source
        # What the caller asked; what was decided is `quantized_base_decision`.
        record["quantized_base_asked"] = self.quantized_base
        # The mode decision is the result's too, and is reported at the top
        # level of `TuneResult.as_dict`.
        record.pop("prompt_mode_decision")
        # Same division: the request says which file the caller named, and the
        # digest of what was in it belongs to the result. Leaving it here would
        # write `None` into `request` on every report, beside the real digest at
        # the top level -- two fields in one record disagreeing about one fact.
        record.pop("declarations_sha256")
        record.pop("structured_output_sha256")
        record.pop("structured_output_spelling")
        # The decision is the file's content, and the result's to report.
        record.pop("decision")
        record.pop("decision_sha256")
        # And the probe, which the run decides from the split as well as the
        # family: recomputed here from the family alone, it disagreed with the
        # one the script was given (`train_config.json`).
        record.pop("call_probe")
        # And the container, for the same reason and with a sharper edge: the
        # caller never names it, `config()` defaults it to `None`, and the real
        # value only ever reaches `train_config.json`. Left here it printed
        # `lora_container: null` on a run that was scoped -- not a missing
        # field a reader skips, but a positive claim that the run adapted
        # every tower. It is the result's fact and is reported at the top
        # level of `TuneResult.as_dict`.
        record.pop("lora_container", None)
        # What the parent found and set before the run: the result's, reported
        # at the top level of `TuneResult.as_dict`, like the container.
        record.pop("device_probe")
        record.pop("host")
        record.pop("mps_memory")
        record.pop("mps_out_of_memory")
        record["declarations"] = str(self.declarations) if self.declarations else None
        record["decision"] = str(self.decision) if self.decision else None
        record["force_prompt_mode"] = self.force_prompt_mode
        record["learning_rate_source"] = (
            f"default for method {self.method!r}" if self.rate_is_default else "declared"
        )
        record["environment"] = {
            "name": self.env.name,
            "identity": self.env.identity,
            "requirements": envs.shown_requirements(self.env.requirements),
        }
        return record


# ---------------------------------------------------------------------------
# What the run reported about itself
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EpochMetrics:
    """One epoch, or the fraction of one a non-integer `epochs` asked for."""

    epoch: int
    loss: float | None
    steps: int
    portion: float = 1.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "loss": self.loss,
            "steps": self.steps,
            "portion": self.portion,
        }


@dataclass(frozen=True)
class TrainingMetrics:
    """What the training script measured about its own run.

    `supervised_token_fraction` is the field this class exists for. Everything
    else here is provenance; that one is the observable that separates a working
    run from the one that scored nine times worse than its own base while
    reporting a better loss.
    """

    n_examples: int
    supervised_tokens: int
    total_tokens: int
    masked_tokens: int
    supervised_token_fraction: float | None
    epochs: tuple[EpochMetrics, ...]
    batch_size: int | None = None
    micro_batch_size: int | None = None
    micro_batch_size_source: str | None = None
    gradient_accumulation_steps: int | None = None
    trainable_parameters: int | None = None
    base_parameters: int | None = None
    # What peft was asked for, and what that request matched. `None` on a full
    # fine-tune and on a script that predates the fields. The pair is the point:
    # the request alone cannot tell a partial match from a whole one, and
    # `trainable_parameters` is an integer with no expected value beside it.
    lora_target_modules: str | list[str] | None = None
    lora_modules_matched: int | None = None
    lora_modules: tuple[str, ...] | None = None
    # Why the two above are `None` on a run that did use LoRA. `None` here and
    # a set count is the ordinary case.
    lora_match_note: str | None = None
    # `None` when the script predates the field. Absent is absent, not "cpu".
    device: str | None = None
    # The dtype the script loaded the model in, and whether it was declared or
    # the default for the device. `None` from a script that predates them.
    dtype: str | None = None
    dtype_source: str | None = None
    # The batch-width multiple the script padded to: 32 on mps, `None`
    # elsewhere and from a script that predates the field.
    pad_to_multiple_of: int | None = None
    # The largest of torch's two MPS counters, in bytes, over the samples
    # taken after the forward pass, the backward pass and the optimiser step
    # of every step, with `sampled_at` naming those points and `samples`
    # counting them -- not a peak, which nothing between samples observed.
    # `None` off mps and when no step ran.
    mps_memory_sampled_max: Mapping[str, Any] | None = None
    # Whether the run recomputed activations in the backward pass, and the
    # model's parameter count that decided it. `None` from a script that
    # predates the fields.
    gradient_checkpointing: bool | None = None
    model_parameters: int | None = None
    # torch's CUDA peaks over the run, in bytes. `None` off cuda and from a
    # script that predates the fields.
    cuda_max_memory_allocated: int | None = None
    cuda_max_memory_reserved: int | None = None
    # The three MPS variables as the script read them (`None` for one unset),
    # for the parent to compare with what it sent. `None` from a script that
    # predates the field.
    mps_environment: Mapping[str, str | None] | None = None
    # Rows with a picture: the budget, template, processor digests, soft-token
    # counts and the frozen tensors' comparison. `None` for text and from a
    # script that predates the field.
    images: Mapping[str, Any] | None = None
    # Rows with an audio clip: what `litetune.json` records under `audio`, the
    # attention fix and the frozen tensors' comparison included. `None` for
    # text and pictures and from a script that predates the field.
    audio: Mapping[str, Any] | None = None
    # Rows with a video: what `litetune.json` records under `video` beside `images`
    # (`llm_video.RECORD_KEY`). `None` for every other run.
    video: Mapping[str, Any] | None = None
    # The optimiser step each `--resume` of this run started after: empty for
    # a run that went through in one go, `None` from a script that kept no
    # checkpoints or predates the field.
    resumed_at_steps: tuple[int, ...] | None = None
    # The tokens the prompts rendered to; `masked_tokens` beside it is counted
    # from the labels, and fewer of those than of these is an unmasked prompt
    # (`masking_check`). `None` from a script that predates the field.
    prompt_tokens: int | None = None
    # The optimiser steps the run trained and the epochs of the split they
    # make; `None` from a script that predates the fields.
    steps_trained: int | None = None
    epochs_trained: float | None = None
    raw: Mapping[str, Any] = field(default_factory=dict)

    @property
    def final_loss(self) -> float | None:
        return self.epochs[-1].loss if self.epochs else None

    @property
    def non_finite_losses(self) -> tuple[EpochMetrics, ...]:
        """The epochs whose loss is NaN or infinite."""
        return tuple(e for e in self.epochs if e.loss is not None and not math.isfinite(e.loss))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TrainingMetrics:
        """Parse the script's metrics file. Raises `KeyError`/`TypeError` if it is not one."""
        epochs = tuple(
            EpochMetrics(
                epoch=int(e["epoch"]),
                loss=None if e.get("loss") is None else float(e["loss"]),
                steps=int(e.get("steps", 0)),
                portion=float(e.get("portion", 1.0)),
            )
            for e in data["epochs"]
        )
        fraction = data["supervised_token_fraction"]
        return cls(
            n_examples=int(data["n_examples"]),
            supervised_tokens=int(data["supervised_tokens"]),
            total_tokens=int(data["total_tokens"]),
            masked_tokens=int(data["masked_tokens"]),
            supervised_token_fraction=None if fraction is None else float(fraction),
            epochs=epochs,
            batch_size=data.get("batch_size"),
            micro_batch_size=data.get("micro_batch_size"),
            micro_batch_size_source=data.get("micro_batch_size_source"),
            gradient_accumulation_steps=data.get("gradient_accumulation_steps"),
            trainable_parameters=data.get("trainable_parameters"),
            base_parameters=data.get("base_parameters"),
            lora_target_modules=data.get("lora_target_modules"),
            lora_modules_matched=data.get("lora_modules_matched"),
            lora_modules=(
                None if data.get("lora_modules") is None else tuple(data["lora_modules"])
            ),
            lora_match_note=data.get("lora_match_note"),
            device=data.get("device"),
            dtype=data.get("dtype"),
            dtype_source=data.get("dtype_source"),
            pad_to_multiple_of=data.get("pad_to_multiple_of"),
            mps_memory_sampled_max=data.get("mps_memory_sampled_max"),
            gradient_checkpointing=data.get("gradient_checkpointing"),
            model_parameters=data.get("model_parameters"),
            cuda_max_memory_allocated=data.get("cuda_max_memory_allocated"),
            cuda_max_memory_reserved=data.get("cuda_max_memory_reserved"),
            mps_environment=data.get("mps_environment"),
            images=data.get("images"),
            audio=data.get("audio"),
            video=data.get("video"),
            resumed_at_steps=(
                None
                if data.get("resumed_at_steps") is None
                else tuple(int(step) for step in data["resumed_at_steps"])
            ),
            prompt_tokens=(
                None if data.get("prompt_tokens") is None else int(data["prompt_tokens"])
            ),
            steps_trained=(
                None if data.get("steps_trained") is None else int(data["steps_trained"])
            ),
            epochs_trained=(
                None if data.get("epochs_trained") is None else float(data["epochs_trained"])
            ),
            raw=dict(data),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "n_examples": self.n_examples,
            "supervised_tokens": self.supervised_tokens,
            "masked_tokens": self.masked_tokens,
            "prompt_tokens": self.prompt_tokens,
            "total_tokens": self.total_tokens,
            "supervised_token_fraction": self.supervised_token_fraction,
            "expected_supervised_token_fraction": EXPECTED_SUPERVISED_FRACTION,
            "batch_size": self.batch_size,
            "micro_batch_size": self.micro_batch_size,
            "micro_batch_size_source": self.micro_batch_size_source,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "trainable_parameters": self.trainable_parameters,
            "base_parameters": self.base_parameters,
            "lora_target_modules": self.lora_target_modules,
            "lora_modules_matched": self.lora_modules_matched,
            "lora_modules": (None if self.lora_modules is None else list(self.lora_modules)),
            "lora_match_note": self.lora_match_note,
            "device": self.device,
            "dtype": self.dtype,
            "dtype_source": self.dtype_source,
            "pad_to_multiple_of": self.pad_to_multiple_of,
            "mps_memory_sampled_max": (
                dict(self.mps_memory_sampled_max)
                if self.mps_memory_sampled_max is not None
                else None
            ),
            "gradient_checkpointing": self.gradient_checkpointing,
            "model_parameters": self.model_parameters,
            "cuda_max_memory_allocated": self.cuda_max_memory_allocated,
            "cuda_max_memory_reserved": self.cuda_max_memory_reserved,
            "mps_environment": (
                dict(self.mps_environment) if self.mps_environment is not None else None
            ),
            "images": dict(self.images) if self.images is not None else None,
            # Only for rows with an audio clip, so a text or picture run's
            # metrics read as they always did.
            **({"audio": dict(self.audio)} if self.audio is not None else {}),
            # Only for rows with a video, likewise.
            **({"video": dict(self.video)} if self.video is not None else {}),
            "resumed_at_steps": (
                None if self.resumed_at_steps is None else list(self.resumed_at_steps)
            ),
            "epochs": [e.as_dict() for e in self.epochs],
            "final_loss": self.final_loss,
            "steps_trained": self.steps_trained,
            "epochs_trained": self.epochs_trained,
        }


def read_metrics(path: Path) -> TrainingMetrics:
    """Read the script's metrics file. Raises if it is absent or not what it claims."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    return TrainingMetrics.from_dict(payload)


def masking_check(metrics: TrainingMetrics | None, detail_if_missing: str) -> Check:
    """The one check in this module that can stop a pipeline.

    Fewer masked label positions than prompt tokens means some of the prompt
    was never masked, and the run is the measured failure in the module
    docstring: lower training loss, 0.0625 exact match against a 0.5625 base,
    every label-free check green. The share of tokens the loss covers is
    reported, not judged: a corpus of long completions legitimately covers
    most of its tokens, and the 0.95 bound this replaced failed one that had
    masked every prompt token.
    """
    if metrics is None or metrics.supervised_token_fraction is None:
        # No number means the masking was not observed. That is not evidence
        # that it worked, and it is not evidence that it did not.
        return Check.unchecked(MASKING_CHECK, detail_if_missing)

    fraction = metrics.supervised_token_fraction
    observed = {
        "supervised_token_fraction": round(fraction, 6),
        "expected": EXPECTED_SUPERVISED_FRACTION,
        "supervised_tokens": metrics.supervised_tokens,
        "masked_tokens": metrics.masked_tokens,
        "prompt_tokens": metrics.prompt_tokens,
        "total_tokens": metrics.total_tokens,
    }
    prompt = metrics.prompt_tokens
    # Zero masked positions is conclusive with or without a prompt count.
    if metrics.masked_tokens <= 0 or (prompt is not None and metrics.masked_tokens < prompt):
        return Check.failed(
            MASKING_CHECK,
            f"{metrics.masked_tokens} of {prompt if prompt is not None else 'the'} prompt tokens "
            f"were masked out of the loss, which was computed on {fraction:.4f} of tokens "
            f"({metrics.supervised_tokens} of {metrics.total_tokens}): the prompt was not masked. "
            "On the tool-calling data this was written for the declarations are ~330 of ~350 "
            "tokens, so an unmasked run spends ~94% of its gradient memorising a header the "
            "model already has on its input. The measured outcome was a *lower* training loss "
            "(0.50 against 1.45) and 0.0625 exact match against a 0.5625 base -- nine times "
            "worse than not training",
            observed=observed,
        )
    if prompt is None:
        return Check.unchecked(
            MASKING_CHECK,
            "the run reported no prompt token count, so whether every prompt token was masked "
            "out of the loss is unknown",
            observed=observed,
        )
    return Check.passed(
        MASKING_CHECK,
        f"loss was computed on {fraction:.4f} of tokens ({metrics.supervised_tokens} of "
        f"{metrics.total_tokens}); the labels mask {metrics.masked_tokens} positions for "
        f"{metrics.prompt_tokens} prompt tokens (~{EXPECTED_SUPERVISED_FRACTION} is typical of "
        "tool-calling data, where the declarations are most of the prompt)",
        observed=observed,
    )


# ---------------------------------------------------------------------------
# The result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MpsOutOfMemory:
    """A training attempt on mps that ended in torch's MPS out-of-memory error.

    What `run_tune` keeps of it when it runs the training again on the CPU:
    the attempt's ending, the memory policy it ran under, the dtype and
    micro-batch it trained with (which the CPU run keeps), and the files and
    directories it created or changed that were removed before the CPU run
    started.
    """

    returncode: int
    seconds: float
    # What `_GPU_FAILURE_RE` matched first, as the accelerator check reports it.
    matched: str
    stderr_tail: str
    # `devices.mps_oom_advice` for the memory policy the attempt ran under.
    advice: str
    mps_memory: Mapping[str, Any] | None
    mps_limitations: tuple[str, ...]
    removed: tuple[str, ...]
    dtype: DtypeDecision
    micro_batch: MicroBatchDecision

    def as_dict(self) -> dict[str, Any]:
        return {
            "returncode": self.returncode,
            "seconds": round(self.seconds, 3),
            "matched": self.matched,
            "stderr_tail": self.stderr_tail,
            "advice": self.advice,
            "mps_memory": dict(self.mps_memory) if self.mps_memory is not None else None,
            "mps_limitations": list(self.mps_limitations),
            "removed": list(self.removed),
            "dtype": self.dtype.as_dict(),
            "micro_batch_size": self.micro_batch.size,
            "micro_batch_size_source": self.micro_batch.source,
            "retried_on": "cpu",
        }

    def limitation(self) -> str:
        return (
            f"training on mps ran out of memory after {self.seconds:.1f}s ({self.matched}) and "
            "was run again from the start on the CPU, in the attempt's dtype "
            f"({self.dtype.dtype}) and micro-batch ({self.micro_batch.size}); the checkpoint, the "
            f"metrics and the checks in this report are the CPU run's. On mps: {self.advice}"
        )


@dataclass
class TuneResult:
    """What the run produced, and what none of it has been shown to be."""

    request: TuneRequest
    checks: CheckSet
    metrics: TrainingMetrics | None = None
    model_dir: Path | None = None
    adapter_dir: Path | None = None
    returncode: int | None = None
    seconds: float | None = None
    stderr: str = ""
    stdout_tail: str = ""
    limitations: list[str] = field(default_factory=list)
    # What `envs.resolve_device` answered, asked once before the run started --
    # not what `metrics.device` reports after one. The two agree whenever the
    # run used what it was told; `None` means no device was established before
    # the run, whether because the probe could not answer or because none ran,
    # and is never "cpu" (see `TrainingMetrics.device`, "absent is absent").
    # Which of the two it was is recorded as a limitation, not here.
    device: str | None = None
    # How the mode was settled, before the environment was touched. `None` only
    # when the run was refused before a mode could be decided.
    prompt_mode_decision: PromptModeDecision | None = None
    # The digest of the declarations this run trained against, read before the
    # environment was touched. `None` when none were supplied, which is every
    # run that trains plain text.
    declarations_sha256: str | None = None
    # The digest of the schema a structured-output split's rows give
    # (`structured.schema_digest`), recorded beside the checkpoint so `verify`
    # can refuse held-out rows that give another. `None` for every other split.
    structured_output_sha256: str | None = None
    # How that split's completions are spelled: `read_rows` refuses any other spelling.
    structured_output_spelling: str | None = None
    # The decision this run's rows were rendered with, read and checked before
    # the environment was touched. `None` for every run that is not a decision.
    trained_decision: Decision | None = None
    # The container this run's LoRA was restricted to, as the family's rules
    # gave it. `None` on a full fine-tune, on a text-only family, and on a
    # checkpoint litetune has no rules for -- which are three different things,
    # and the limitations say which.
    lora_container: str | None = None
    # The probe's whole answer, with `LITETUNE_DEVICE` applied: `device` above
    # is its one actionable field, and this is where the report says who chose
    # it and what torch said about MPS. `None` when the run stopped before the
    # probe.
    device_probe: envs.DeviceProbe | None = None
    # Operating system, version, machine and chip (`devices.host_record`).
    host: dict[str, Any] | None = None
    # The MPS memory policy the run started under (`devices.MpsMemory`), or
    # `None` when the run was not on mps.
    mps_memory: devices.MpsMemory | None = None
    # The dtype this run trains in, decided once the device is known and the
    # run is going ahead. `None` before that, with `dtype_undecided` saying why.
    dtype: DtypeDecision | None = None
    dtype_undecided: str = DTYPE_UNDECIDED
    # Set when the run on mps ran out of memory and was run again on the CPU;
    # `device` is then "cpu", and `device_probe` still what the probe said.
    mps_out_of_memory: MpsOutOfMemory | None = None
    # The micro-batch the run trained with, decided with the dtype. `None`
    # before that; the request record then decides it from `device`.
    micro_batch: MicroBatchDecision | None = None
    # Whether the base is held in 4 bits, and on what numbers (`quantized_base`).
    # `None` where the question does not arise and the base loads as it always did: a
    # full fine-tune, a run off CUDA, rows with pictures or audio, an adapter
    # delivered on its own, a declared dtype other than bfloat16. Reported as
    # `quantized_base_decision`: `quantized_base` is the record a checkpoint trained
    # in 4 bits carries, and is absent from every other.
    quantized_base: QuantizedBaseDecision | None = None
    # The optimiser steps the schedule plans for this split (`epoch_schedule`),
    # planned before the environment. `None` when the run stopped before that.
    steps_planned: int | None = None
    # The id in the output directory's `OWNER_MARKER`, read or written when
    # the run claimed the directory. `None` when it was refused it: then
    # nothing, the report included, is written there.
    run_id: str | None = None

    @property
    def outcome(self) -> Outcome:
        return self.checks.outcome

    @property
    def ok(self) -> bool:
        return self.outcome is Outcome.PASSED

    @property
    def refused_over_another_run(self) -> bool:
        """Whether this run stopped before training in a directory another run wrote into.

        Its outputs, its checkpoint or its `tune.json`: that report is then
        its record, and this one, which trained nothing, is not written over it.
        """
        if self.returncode is not None or self.seconds is not None:
            return False
        out = self.request.output_dir
        return (out / "tune.json").is_file() and (
            any(check.name == OUTPUT_DIR_CHECK for check in self.checks.checks)
            or any((out / name).exists() for name in (*RUN_OUTPUTS, CHECKPOINT_DIR_NAME))
        )

    @property
    def verified(self) -> bool:
        """Always False. A property, not a field, so nothing can set it True.

        Training can establish that a process finished and wrote a checkpoint.
        Establishing that the checkpoint is better than what it started from
        takes held-out data, and this module has none.
        """
        return False

    @property
    def prompt_mode(self) -> PromptMode | None:
        """The convention this checkpoint now expects at serving time.

        Surfaced here because `bundle.Contract` requires it and refuses to
        default it: this is the stage that decided it, so this is where a bundle
        should read it from rather than a human retyping it. `None` only for a
        run refused before a mode was decided.
        """
        if self.prompt_mode_decision is not None:
            return self.prompt_mode_decision.mode
        return self.request.prompt_mode

    def limitation(self, text: str) -> None:
        if text not in self.limitations:
            self.limitations.append(text)

    def as_dict(self) -> dict[str, Any]:
        mode = self.prompt_mode
        decision = self.prompt_mode_decision
        return {
            "schema": TUNE_SCHEMA,
            "verified": False,
            "unverified_reason": NOT_VERIFIED if self.model_dir is not None else NOT_TRAINED,
            "outcome": self.outcome.value,
            # Top-level as well as inside `request`: this is the field a bundle's
            # contract is built from, and it must not be something a reader has
            # to go looking for.
            "prompt_mode": mode.value if mode is not None else None,
            "prompt_mode_decision": decision.as_dict() if decision is not None else None,
            # Top-level for the same reason as the mode: a bundle's contract is
            # built from this, and a reader must not have to go looking for it.
            "declarations_sha256": self.declarations_sha256,
            **(
                {
                    "structured_output_sha256": self.structured_output_sha256,
                    "structured_output_spelling": self.structured_output_spelling,
                }
                if self.structured_output_sha256 is not None
                else {}
            ),
            "decision": (
                self.trained_decision.as_dict() if self.trained_decision is not None else None
            ),
            "decision_sha256": (
                self.trained_decision.digest() if self.trained_decision is not None else None
            ),
            # Top-level because `request` cannot hold it: the caller does not
            # choose it, the family's rules do. See the pop in
            # `TuneRequest.as_dict`.
            "lora_container": self.lora_container,
            "quantized_base_decision": (
                self.quantized_base.as_dict() if self.quantized_base else None
            ),
            # Top-level for the reason the container is: the parent found
            # these, the caller did not choose them.
            "device_probe": self.device_probe.as_dict() if self.device_probe else None,
            "host": self.host,
            "mps_memory": self.mps_memory.as_dict() if self.mps_memory else None,
            "mps_out_of_memory": (
                self.mps_out_of_memory.as_dict() if self.mps_out_of_memory else None
            ),
            "request": self.request.as_dict(
                device=self.device,
                dtype=self.dtype,
                dtype_undecided=self.dtype_undecided,
                micro_batch=self.micro_batch,
            ),
            "metrics": self.metrics.as_dict() if self.metrics else None,
            "model_dir": str(self.model_dir) if self.model_dir else None,
            "adapter_dir": str(self.adapter_dir) if self.adapter_dir else None,
            "returncode": self.returncode,
            "seconds": round(self.seconds, 3) if self.seconds is not None else None,
            "steps_planned": self.steps_planned,
            "run_id": self.run_id,
            "checks": self.checks.as_dict(),
            "stderr": self.stderr,
            "stdout_tail": self.stdout_tail,
            "limitations": list(self.limitations),
        }


# ---------------------------------------------------------------------------
# The stage
# ---------------------------------------------------------------------------


def _emit_epochs(events: EventStream, metrics: TrainingMetrics) -> None:
    """Per-epoch numbers into the event stream.

    Emitted after the fact rather than streamed, because `StageEnv.run` captures
    a subprocess's output and returns it whole. The alternative -- a live pipe --
    would put a second way for a stage to report progress into the codebase, and
    the reason events exist at all is that there was previously more than one.
    """
    for epoch in metrics.epochs:
        if epoch.loss is None:
            events.note(f"epoch {epoch.epoch}: no steps ran", epoch=epoch.epoch)
            continue
        events.metric("train.loss", epoch.loss, epoch=epoch.epoch, steps=epoch.steps)
    if metrics.supervised_token_fraction is not None:
        events.metric(
            "supervised_token_fraction",
            round(metrics.supervised_token_fraction, 6),
            expected=EXPECTED_SUPERVISED_FRACTION,
        )


def _dtype_limitations(result: TuneResult, dtype: DtypeDecision) -> None:
    """What the report says about the dtype, once the device has decided it.

    After the probe rather than at the top of `run_tune`, where these used to
    be: an undeclared dtype is not known until the device is (`decide_dtype`).
    """
    if dtype.dtype == DEFAULT_DTYPE:
        # Named because it is a real cost of the bfloat16 default: the
        # parameters are bfloat16, so AdamW's moments are bfloat16 too. A
        # mixed-precision setup would keep an fp32 master copy and update more
        # precisely. bfloat16 over float16 *is* decided, in this repo:
        # spec.py's `DTYPES` excludes float16 because a fine-tune in it
        # overflows where bfloat16 does not, and cli.py's `--dtype` argument
        # (`choices=sorted(DTYPES)`) pins the same choice to a 270M model
        # whose loss goes to NaN in float16 while bfloat16 holds.
        # bfloat16 versus float32, the other member of `DTYPES`, is not
        # decided the same way -- what is established is that neither
        # downstream path is known to match this default: evaluate.py's
        # float reference loads with `torch_dtype=torch.float32` regardless
        # of what trained the checkpoint under test, and export.py passes no
        # dtype to the exporter at all, so what dtype the exported
        # checkpoint actually loads in is not established here either.
        result.limitation(
            "training runs with bfloat16 parameters, so the optimiser's moments are bfloat16 as "
            "well; updates are coarser than a mixed-precision run with an fp32 master copy. "
            "bfloat16 over float16 is decided, not a guess: a fine-tune in float16 overflows "
            "where bfloat16 does not, and a 270M model's loss goes to NaN in float16 while "
            "bfloat16 holds. bfloat16 versus float32, the other dtype this tool supports, is not "
            "established the same way: evaluation's float reference loads at an unconditional "
            "float32 regardless of the training dtype, so a run at the default dtype still "
            "carries a dtype difference against the reference it is scored on; export passes no "
            "dtype to the exporter at all, so what dtype the exported checkpoint actually loads "
            "in is not established here either"
        )
    if dtype.declared and dtype.dtype != DEFAULT_DTYPE:
        # Unlike attention, there is no pair here for a non-default dtype to
        # match or miss: evaluate.py's float reference always loads at
        # float32, and export.py passes no dtype at all. So this limitation
        # states the departure and stops there. What it must not claim is
        # which dtype the published numbers were taken at: MEASUREMENTS.md
        # gives a dtype for exactly one of them -- the second-family
        # banking77 run, trained in float32 "because bfloat16 on this CPU
        # runs on a single core" -- and says nothing about the dtype of the
        # headline table.
        result.limitation(
            f"this run trains with dtype {dtype.dtype!r}, not the {DEFAULT_DTYPE!r} default. "
            "evaluate.py's float reference loads at an unconditional float32 regardless of the "
            "training dtype, and export.py passes no dtype to the exporter at all, so there is "
            "no single dtype the export and evaluation paths are known to use for this run to "
            "match or miss. Which dtype a published number was taken at is recorded per run in "
            "MEASUREMENTS.md and is not a property of this default"
        )
    if dtype.source == MPS_DTYPE_SOURCE:
        result.limitation(
            f"this run trains in {MPS_DEFAULT_DTYPE} because it is on mps and no --dtype was "
            f"given: the dtype evaluation's float reference loads at. The default elsewhere is "
            f"{DEFAULT_DTYPE!r}. Only the float32 default has had a guarded MPS training run, "
            "and neither dtype has an MPS model-quality result. --dtype bfloat16 trains in it "
            "on mps and is recorded as declared"
        )


def _cuda_oom_advice(
    stderr: str,
    request: TuneRequest,
    micro_batch_size: int,
    quantized_base: QuantizedBaseDecision | None = None,
) -> str:
    """ " (what the run used, and what lowers it)" for a CUDA out-of-memory
    ending in `stderr`, or "" for any other ending.

    Memory follows the longest row a step holds, not `max_seq_length`: a batch
    is padded to its own longest row, and a row over the limit is refused, not
    cut, so lowering the limit only refuses rows.
    """
    if not _CUDA_OOM_RE.search(stderr or ""):
        return ""
    smaller = " or a smaller --micro-batch-size" if micro_batch_size > 1 else ""
    four_bits = out_of_memory_advice(quantized_base)
    return (
        f" (micro-batch {micro_batch_size}, max_seq_length {request.seq_length}: the longest "
        f"training row needs more memory than this GPU has; shorter rows{smaller} or a GPU with "
        f"more memory. Shorter rows{smaller} make a different run, which cannot continue this "
        f"one's checkpoint: remove {request.checkpoint_dir} before training again{four_bits})"
    )


def _mps_advice(
    stderr: str,
    memory: devices.MpsMemory | None,
    cpu_helps: bool = True,
    quantized_base: QuantizedBaseDecision | None = None,
) -> str:
    """ " (what to do)" for an MPS ending in `stderr`, or "" for any other ending.

    `cpu_helps` False: the base was held in 4 bits, and the CPU is not offered. A run
    whose base could have gone into 4 bits and did not is offered them, as on CUDA
    (`out_of_memory_advice`)."""
    if _MPS_OOM_RE.search(stderr or ""):
        four_bits = out_of_memory_advice(quantized_base)
        return f" ({devices.mps_oom_advice(memory, cpu_helps=cpu_helps)}{four_bits})"
    if _MPS_DEVICE_FACT_RE.search(stderr or ""):
        return f" ({MPS_DEVICE_ADVICE})"
    return ""


def _directory_is_populated(path: Path) -> bool:
    return path.is_dir() and any(path.iterdir())


# ---------------------------------------------------------------------------
# Resuming a stopped run
# ---------------------------------------------------------------------------


class CheckpointError(ValueError):
    """A checkpoint directory that cannot be resumed from, and why."""


# What a `--resume` on the CPU of a checkpoint a CPU retry took says about the
# dtype and micro-batch it trains in: the checkpoint's, which the retry kept
# from mps, rather than the CPU's own defaults, which the manifest would refuse.
CPU_RESUME_KEPT_SOURCE = (
    "kept from the checkpoint, taken on the CPU after the attempt on mps ran out of memory"
)


@dataclass(frozen=True)
class SavedCheckpoint:
    """The snapshot a checkpoint directory names, as the parent reads it."""

    snapshot: Path
    manifest: dict[str, Any]
    # Optimiser steps done, of the run's total.
    step: int
    steps: int
    # The 1-based epoch the run continues in: the next one when the snapshot
    # was taken at an epoch end. `None` from a state that does not say.
    epoch: int | None = None
    # Taken on the CPU by a run started again there after its attempt on mps
    # ran out of memory (`run_tune`'s CPU retry).
    cpu_after_mps_oom: bool = False

    @property
    def kept_decisions(self) -> tuple[DtypeDecision, MicroBatchDecision] | None:
        """The dtype and micro-batch a CPU retry kept from mps, for a resume on the CPU.

        `None` unless this checkpoint was taken by such a run and records both.
        """
        spec = self.manifest.get("spec") or {}
        dtype, size = spec.get("dtype"), spec.get("micro_batch_size")
        if not self.cpu_after_mps_oom or not isinstance(dtype, str) or not isinstance(size, int):
            return None
        return (
            DtypeDecision(dtype, CPU_RESUME_KEPT_SOURCE),
            MicroBatchDecision(size, CPU_RESUME_KEPT_SOURCE),
        )

    def describe(self) -> str:
        if self.step >= self.steps:
            # Taken at the last epoch's end: what is left is the save.
            return f"step {self.step} of {self.steps}, after the last epoch"
        if self.epoch is None:
            return f"step {self.step} of {self.steps}"
        return f"epoch {self.epoch} step {self.step} of {self.steps}"


def checkpoint_manifest(config: Mapping[str, Any], data_sha256: str) -> dict[str, Any]:
    """What a checkpoint must agree with to be resumed: the run's identity, from its config.

    Every key of the script's config except `_NOT_IN_MANIFEST` -- the model,
    its revision, the method, the device, the dtype and every hyperparameter --
    plus the split's digest, the litetune version and the digest of the
    training script, whose loop the checkpoint's position belongs to.
    """
    trained = json.loads(
        json.dumps({key: value for key, value in config.items() if key not in _NOT_IN_MANIFEST})
    )
    canonical = json.dumps(trained, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "schema": CHECKPOINT_SCHEMA,
        "litetune_version": __version__,
        "script_sha256": "sha256:" + hashlib.sha256(_TRAIN_SCRIPT.encode("utf-8")).hexdigest(),
        "data_sha256": data_sha256,
        "model": trained.get("model"),
        "revision": trained.get("revision"),
        "method": trained.get("method"),
        "device": trained.get("device"),
        "dtype": trained.get("dtype"),
        "spec_sha256": "sha256:" + hashlib.sha256(canonical).hexdigest(),
        "spec": trained,
    }


# How much of a value a mismatch message shows.
_SHOWN = 80


def _shown(value: object) -> str:
    text = json.dumps(value, sort_keys=True)
    return text if len(text) <= _SHOWN else text[: _SHOWN - 3] + "..."


def _first_difference(saved: object, current: object, path: str = "") -> tuple[str, object, object]:
    """The first sub-path at which two JSON values differ, and the two values there."""
    if isinstance(saved, dict) and isinstance(current, dict):
        for key in sorted(set(saved) | set(current), key=str):
            if saved.get(key) != current.get(key):
                return _first_difference(saved.get(key), current.get(key), f"{path}/{key}")
    if isinstance(saved, list) and isinstance(current, list) and len(saved) == len(current):
        for index, (one, other) in enumerate(zip(saved, current, strict=True)):
            if one != other:
                return _first_difference(one, other, f"{path}/{index}")
    return path, saved, current


def _differing_fields(
    saved: Mapping[str, Any], current: Mapping[str, Any]
) -> list[tuple[str, object, object]]:
    out = []
    spec_saved = saved.get("spec") or {}
    spec_current = current.get("spec") or {}
    # The spec's own fields are named one by one below; its digest says nothing more.
    skip = {"spec", "spec_sha256"}
    for key in sorted((set(saved) | set(current)) - skip):
        if saved.get(key) != current.get(key):
            out.append((key, saved.get(key), current.get(key)))
    for key in sorted(set(spec_saved) | set(spec_current)):
        # The model, method, device and dtype are named once, above.
        if key in saved or key in current:
            continue
        if spec_saved.get(key) != spec_current.get(key):
            out.append((key, spec_saved.get(key), spec_current.get(key)))
    return out


def manifest_differences(saved: Mapping[str, Any], current: Mapping[str, Any]) -> list[str]:
    """Each field the two manifests disagree on, as 'name: X in the checkpoint, Y now'.

    A dict or list value is shown at the first sub-path that differs
    ('tools/0/name: ...'). A field no argument can change says so.
    """
    return [_difference(key, one, other) for key, one, other in _differing_fields(saved, current)]


def _difference(key: str, saved: object, current: object) -> str:
    where, one, other = _first_difference(saved, current)
    text = f"{key}{where}: {_shown(one)} in the checkpoint, {_shown(other)} now"
    if key in _NOT_AN_ARGUMENT:
        text += (
            " (no argument changes this: the checkpoint can only be removed, or continued with "
            f"{_NOT_AN_ARGUMENT[key]})"
        )
    return text


def read_checkpoint(root: Path) -> SavedCheckpoint | None:
    """The checkpoint in `root`; `None` when there is none. Raises `CheckpointError`.

    No directory, or an empty one, is no checkpoint. A directory with anything
    in it and no complete snapshot named by its pointer is refused rather than
    treated as empty: it is either a run stopped during its first checkpoint
    or not litetune's, and neither is to be overwritten or removed unasked.
    """
    if not _directory_is_populated(root):
        return None
    pointer = root / _CHECKPOINT_POINTER
    if not pointer.is_file():
        raise CheckpointError(
            f"{root} holds no complete checkpoint (no {_CHECKPOINT_POINTER} file): a run stopped "
            "while writing its first one leaves this, and so does a directory litetune did not "
            "write. Remove it to start the run from the beginning"
        )
    remove = f"Remove {root} to start the run from the beginning"
    try:
        name = pointer.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError) as exc:
        logger.exception("could not read %s", pointer)
        raise CheckpointError(
            f"{pointer} could not be read ({type(exc).__name__}: {exc}). {remove}"
        ) from exc
    snapshot = root / name
    # A bare name in this directory: not `..`, not a path that leaves it.
    if not name or name in (".", "..") or Path(name).name != name or not snapshot.is_dir():
        raise CheckpointError(
            f"{pointer} names {name!r}, which is not a snapshot in {root}. {remove}"
        )
    empty = [
        n
        for n in _SNAPSHOT_FILES
        if not (snapshot / n).is_file() or not (snapshot / n).stat().st_size
    ]
    if empty:
        raise CheckpointError(
            f"the checkpoint in {snapshot} is missing {', '.join(empty)} or has them empty. "
            f"{remove}"
        )
    try:
        manifest = json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))
        state = json.loads((snapshot / "state.json").read_text(encoding="utf-8"))
        step, steps = int(state["step"]), int(state["steps"])
        index = state.get("epoch_index")
        epoch = None if index is None else int(index) + 1
        after_mps_oom = state.get("cpu_after_mps_oom") is True
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.exception("could not read the checkpoint in %s", root)
        raise CheckpointError(
            f"the checkpoint in {root} could not be read ({type(exc).__name__}: {exc}). {remove}"
        ) from exc
    if not isinstance(manifest, dict) or not isinstance(manifest.get("spec", {}), dict):
        raise CheckpointError(
            f"{snapshot / 'manifest.json'} is not a checkpoint manifest. {remove}"
        )
    return SavedCheckpoint(
        snapshot=snapshot,
        manifest=manifest,
        step=step,
        steps=steps,
        epoch=epoch,
        cpu_after_mps_oom=after_mps_oom,
    )


def _checkpoint_refusal(request: TuneRequest) -> Check | None:
    """Whether the checkpoint directory allows this run to start: `None` when it does."""
    root = request.checkpoint_dir
    try:
        saved = read_checkpoint(root)
    except CheckpointError as exc:
        return Check.failed(RESUME_CHECK, str(exc), observed={"checkpoint": str(root)})
    if request.resume and saved is None:
        return Check.failed(
            RESUME_CHECK,
            f"{RESUME_FLAG} continues from the checkpoint a stopped run left in {root}, and "
            "there is none: run without it to start from the beginning",
            observed={"checkpoint": str(root), "resume": True},
        )
    if not request.resume and saved is not None:
        return Check.failed(
            RESUME_CHECK,
            f"{root} holds a checkpoint at {saved.describe()} from a run that did not finish. "
            f"Run the same command with {RESUME_FLAG} to continue it, or remove {root} to start "
            "from the beginning",
            observed={"checkpoint": str(saved.snapshot), "step": saved.step, "resume": False},
        )
    return None


# What a run writes at the top of its output directory.
_WRITTEN_NAMES = (
    "model",
    "adapter",
    CHECKPOINT_DIR_NAME,
    "train_script.py",
    "train_config.json",
    PROGRESS_FILE_NAME,
    "metrics.json",
    "tune.json",
)


def _claim_output_dir(request: TuneRequest) -> tuple[str | None, Check | None]:
    """The run id the output directory is this run's under, or the refusal (`owned.claim`)."""
    out = request.output_dir

    def refused(said: str, **observed: Any) -> tuple[None, Check]:
        return None, Check.unchecked(
            OUTPUT_DIR_CHECK,
            f"training was not attempted: {said}",
            observed={"output_dir": str(out), **observed},
        )

    inside = _base_inside_outputs(request)
    if inside is not None:
        return refused(
            f"--model {request.model} is inside {inside}, where this run writes its own "
            "outputs, so training would write over the base it trains from. Pass another "
            "--output-dir, or train from a copy of the base kept elsewhere",
            model=request.model,
        )
    run_id, why = owned.claim(
        out,
        _WRITTEN_NAMES,
        resume=request.resume,
        also=(lambda run_id: _left_by_a_stopped_run(out, run_id)) if request.resume else None,
    )
    if why is not None:
        return refused(why)
    return run_id, None


def _left_by_a_stopped_run(out: Path, run_id: str) -> Callable[[Path], bool]:
    """What a run of `run_id` writes while it trains, before its parent can record it,
    vouched for by the snapshot rule (`own_snapshot`) rather than the record: so a
    run whose parent was killed after a snapshot can be resumed. The checkpoint
    directory, its complete snapshots of this run and their files, its pointer, what
    a kill while writing a snapshot leaves (never removed), and the progress file the
    script appends to. Nothing else: a model or metrics the record does not list
    still refuse the resume."""
    checkpoint = out / CHECKPOINT_DIR_NAME

    def vouched(path: Path) -> bool:
        if path == checkpoint:
            return path.is_dir()
        if path == out / PROGRESS_FILE_NAME:
            return path.is_file()
        if path.parent == checkpoint:
            if path.name == _OWNED["OWN_POINTER"]:
                return bool(_OWNED["own_pointer"](path))
            if bool(_OWNED["own_snapshot"](path, run_id)):
                return True
            # A kill while a snapshot or the pointer was written; left in place.
            return (path.name.startswith(".litetune-") and path.is_file()) or (
                ".partial-" in path.name and path.is_dir()
            )
        if path.parent.parent == checkpoint:
            return bool(_OWNED["own_snapshot"](path.parent, run_id)) or (
                ".partial-" in path.parent.name and path.is_file()
            )
        return False

    return vouched


def _write_marker(request: TuneRequest, run_id: str) -> None:
    owned.write_marker(request.output_dir, run_id)


def _record_outputs(out: Path, run_id: str) -> None:
    owned.record_outputs(out, _WRITTEN_NAMES, run_id=run_id)


def _base_inside_outputs(request: TuneRequest) -> Path | None:
    """The run's `model/` or `adapter/` when the local base `--model` names is inside it."""
    base = Path(request.model)
    if not base.exists():
        return None
    resolved = base.resolve()
    for name in ("model", "adapter"):
        target = (request.output_dir / name).resolve()
        if resolved == target or target in resolved.parents:
            return request.output_dir / name
    return None


# JSON's names for what a prompt that is not a string was.
_JSON_TYPES = {type(None): "null", bool: "a boolean", int: "a number", float: "a number"}


def _refuse_prompts_that_are_not_text(path: Path) -> None:
    """Raise `TuneError` naming the first row whose prompt is not a JSON string.

    `read_rows` reads such a prompt through `str()`, so the checks here saw
    "12345" or "None", while the training script reads each row's JSON itself:
    a list reached the chat template there, which raised after the environment
    was provisioned.
    """
    for lineno, obj in read_objects(path):
        prompt = obj.get("prompt")
        if not isinstance(prompt, str):
            kind = _JSON_TYPES.get(
                type(prompt), "an array" if isinstance(prompt, list) else "an object"
            )
            raise TuneError(
                f"{path}:{lineno}: the prompt is {kind}, not a string. A prompt is the text the "
                "model is sent; write it as a JSON string"
            )


def _resume_check(request: TuneRequest, manifest: Mapping[str, Any]) -> Check:
    """Whether the checkpoint was written by this run: passed, or failed naming each difference.

    The arguments are the original run's, given again; nothing is read back
    from the checkpoint to fill them in. So a resume is the run the command
    line says, or it is refused.
    """
    root = request.checkpoint_dir
    try:
        saved = read_checkpoint(root)
    except CheckpointError as exc:
        return Check.failed(RESUME_CHECK, str(exc), observed={"checkpoint": str(root)})
    if saved is None:
        return Check.failed(
            RESUME_CHECK,
            f"{RESUME_FLAG}: the checkpoint in {root} is gone",
            observed={"checkpoint": str(root)},
        )
    fields = _differing_fields(saved.manifest, manifest)
    if fields:
        differences = [_difference(key, one, other) for key, one, other in fields]
        if all(key in _NOT_AN_ARGUMENT for key, _, _ in fields):
            advice = f"Remove {root} to start from the beginning"
        else:
            advice = (
                f"Pass the stopped run's arguments again where one differs, or remove {root} to "
                "start from the beginning"
            )
        if (
            saved.cpu_after_mps_oom
            and saved.manifest.get("device") == "cpu"
            and manifest.get("device") != "cpu"
        ):
            # The run had moved to the CPU because mps ran out of memory, and
            # this one would train where the probe points again.
            advice = (
                "The checkpoint was taken on the CPU, where the run started again after mps "
                f"ran out of memory: run the same command with {devices.DEVICE_VARIABLE}=cpu "
                f"and {RESUME_FLAG} to continue it there. {advice}"
            )
        return Check.failed(
            RESUME_CHECK,
            f"the checkpoint in {root} was written by a run that differs from this one, so "
            f"continuing it would train neither: {'; '.join(differences)}. {advice}",
            observed={"checkpoint": str(saved.snapshot), "differences": differences},
        )
    return Check.passed(
        RESUME_CHECK,
        f"resuming from {saved.describe()}: the checkpoint in {root} was written by a run "
        "with this run's settings, split, litetune version and training script",
        observed={"checkpoint": str(saved.snapshot), "step": saved.step, "steps": saved.steps},
    )


def _marked(stderr: str, marker: str) -> str | None:
    """What follows `marker` on the first stderr line that starts with it, or `None`."""
    for line in (stderr or "").splitlines():
        if line.startswith(marker):
            return line[len(marker) :]
    return None


def _script_refusal(stderr: str) -> str | None:
    """The reason the script refused its checkpoint (`REFUSED_MARKER`), or `None`."""
    return _marked(stderr, REFUSED_MARKER)


def _unmarked(stderr: str, marker: str) -> str:
    """`stderr` without the lines that start with `marker`."""
    return "\n".join(line for line in (stderr or "").splitlines() if not line.startswith(marker))


def _run_refusal(stderr: str) -> str | None:
    """The fault of the run's data or settings the script stopped on (`RUN_REFUSED_MARKER`)."""
    return _marked(stderr, RUN_REFUSED_MARKER)


def _point_at_checkpoint(result: TuneResult, events: EventStream) -> None:
    """On a run that did not finish: say where its checkpoint is and how to continue.

    And whether checkpointing had stopped before the run did, which the
    script says on stderr (`CHECKPOINTS_STOPPED_MARKER`) when it happens: a
    run that then times out or is killed writes no metrics to say it.
    """
    stopped = _marked(result.stderr, CHECKPOINTS_STOPPED_MARKER)
    if stopped is not None:
        result.limitation(
            f"checkpointing stopped before the run did ({stopped}): any checkpoint kept is "
            "from before that step, and what was trained after it is lost"
        )
    try:
        saved = read_checkpoint(result.request.checkpoint_dir)
    except CheckpointError as exc:
        result.limitation(f"the run's checkpoint cannot be resumed: {exc}")
        return
    if saved is None:
        result.limitation(
            f"the run stopped before its first checkpoint: no checkpoint was written, so "
            f"{RESUME_FLAG} has nothing to continue"
        )
        return
    if NON_FINITE_STOP in (result.stderr or ""):
        # A resume trains on at the same rate, and a run with another rate
        # differs from the checkpoint's, which --resume refuses.
        text = (
            f"a checkpoint at {saved.describe()} is kept in {result.request.checkpoint_dir}, "
            f"but the loss stopped being finite after it, and {RESUME_FLAG} continues with the "
            f"same arguments. Remove {result.request.checkpoint_dir} to train again, with a "
            "lower --learning-rate for one"
        )
    else:
        text = (
            f"a checkpoint at {saved.describe()} is kept in {result.request.checkpoint_dir}: run "
            f"the same command with {RESUME_FLAG} to continue from it"
        )
    result.limitation(text)
    events.note(text, checkpoint=str(saved.snapshot), step=saved.step)


def _remove_checkpoint(result: TuneResult) -> None:
    """Remove the finished run's snapshots and pointer, then the directory if that empties it.

    Only what a run writes there goes (`own_snapshot`, `remove_own_checkpoints`),
    never through a link: a matching checkpoint does not prove the rest of the
    directory is the run's. What is left, or could not be removed, is said; it
    does not change the run's outcome.
    """
    root = result.request.checkpoint_dir
    if not os.path.lexists(root):
        return
    if root.is_symlink():
        result.limitation(
            f"the finished run's checkpoint directory {root} is a link, so nothing was removed "
            "through it; remove its snapshots by hand: until they are gone, the next run into "
            "this directory is refused"
        )
        return
    try:
        left = _OWNED["remove_own_checkpoints"](root, result.run_id)
        if not left:
            root.rmdir()
    except OSError as exc:
        logger.exception("could not remove the finished run's checkpoint from %s", root)
        result.limitation(
            f"the finished run's checkpoint could not be removed from {root} "
            f"({type(exc).__name__}: {exc}); remove it by hand: until it is gone, the next run "
            "into this directory is refused"
        )
        return
    if left:
        logger.warning("%d entr(ies) under %s are not the run's and were left", len(left), root)
        result.limitation(
            f"the finished run's snapshots were removed from {root}, and "
            f"{', '.join(str(p) for p in left)} left in place: litetune did not write them. "
            "Until the directory is empty, the next run into it is refused"
        )


def _exc_text(info: object) -> str:
    """`onerror`'s third argument, the `sys.exc_info()` triple, as 'Type: message'."""
    error = info[1] if isinstance(info, tuple) and len(info) > 1 else info
    return f"{type(error).__name__}: {error}"


def run_tune(request: TuneRequest, events: EventStream | None = None) -> TuneResult:
    """Fine-tune inside `envs.TRAIN`. A non-zero exit is recorded, never raised.

    Whatever the run wrote into its output directory is recorded in
    `OWNER_MARKER` as it ends (`_record_outputs`), so the next run there
    overwrites or removes only that.
    """
    out = request.output_dir
    claimed: list[str] = []
    try:
        result = _run_tune(request, events, claimed)
        if result.run_id is not None and os.path.isfile(out / OWNER_MARKER):
            try:
                _record_outputs(out, result.run_id)
            except (OSError, ValueError) as exc:
                logger.exception("could not record what the run wrote into %s", out)
                result.limitation(
                    f"what this run wrote into {out} could not be recorded in {OWNER_MARKER} "
                    f"({type(exc).__name__}: {exc}); the next run there refuses what is "
                    "unrecorded"
                )
    except BaseException:
        # From the claim (`_claim_output_dir` fills `claimed`) to the last record: a run that
        # stops anywhere in between gives its folder back (`owned.hold`), its mark with it, so
        # one interrupted without the lock can be resumed. The report gives it back otherwise.
        for run_id in claimed:
            owned.release(out, run_id)
        raise
    return result


def _provisioned(request: TuneRequest, result: TuneResult, events: EventStream) -> bool:
    """Whether `request.env` is ready, recorded; a run it stops is finished here."""
    with guard(ENV_CHECK) as sink:
        if request.auto_provision:
            request.env.provision(events=events)
        if request.env.ready:
            sink.append(
                Check.passed(
                    ENV_CHECK,
                    f"{request.env.name} ({request.env.identity}) ready at {request.env.path}",
                    observed={
                        "name": request.env.name,
                        "identity": request.env.identity,
                        "requirements": envs.shown_requirements(request.env.requirements),
                    },
                )
            )
        else:
            sink.append(
                Check.unchecked(
                    ENV_CHECK,
                    f"environment {request.env.name!r} {request.env.unready_detail}",
                    observed={"name": request.env.name, "identity": request.env.identity},
                )
            )
    environment = result.checks.add(sink[0])
    events.check(environment)
    if not environment.conclusive:
        # Nothing was attempted, so nothing failed. Recording a training failure
        # here would be a verdict about the model drawn from a fact about this
        # machine.
        result.limitation(f"training was not attempted: {environment.detail}")
        events.stage_finished(result.outcome.value, attempted=False)
        return False
    return True


def _needs_a_gpu(device: str | None) -> Check:
    return Check.unchecked(
        QUANTIZED_BASE_CHECK,
        f"training was not attempted: {QUANTIZED_BASE_FLAG} nf4 needs CUDA or Apple's GPU (mps), "
        f"and this run's device is {device or 'not established'}",
        observed={"asked": NF4, "device": device},
    )


def _four_bits_past_the_budget(decision: QuantizedBaseDecision | None, budget: int) -> str | None:
    """Said before anything is downloaded: a 4-bit base larger than the budget litetune gave
    this run on mps, from the memory the Mac had available, not Metal's whole working set."""
    if decision is None or not decision.quantized or decision.size is None:
        return None
    needed = decision.size.needed_in_nf4
    if needed <= budget:
        return None
    return (
        f"the base in 4 bits needs about {needed / 2**30:.1f} GiB on the GPU, and this run was "
        f"given {budget / 2**30:.1f} GiB, from the memory this Mac had available when it "
        "started: it may run out of memory. Quit what is holding memory and run again"
    )


def _no_pictures_in_4_bits_here() -> Check:
    return Check.unchecked(
        QUANTIZED_BASE_CHECK,
        f"training was not attempted: {QUANTIZED_BASE_FLAG} nf4 on rows with a picture needs "
        "CUDA. On a Mac's GPU a picture checkpoint's base is not held in 4 bits: leave "
        f"{QUANTIZED_BASE_FLAG} out to train it as it loads",
        observed={"asked": NF4, "pictures": True},
    )


def _may_go_into_4_bits(request: TuneRequest, audio: bool) -> bool:
    """Whether this run is one 4 bits are chosen for: merged LoRA on text or on pictures, in
    their dtype. Not on audio clips: every checkpoint litetune trains on them fits an A100
    40GB in bfloat16, and none was trained in 4 bits."""
    return (
        request.method == "lora"
        and request.delivery == "merged"
        and not audio
        and request.dtype in (None, COMPUTE_DTYPE)
    )


def _decide_quantized_base(
    request: TuneRequest,
    result: TuneResult,
    events: EventStream,
    device: str | None,
    audio: bool,
) -> Check | None:
    """Settle `result.quantized_base` before anything is downloaded, or say why the run stops.

    Asked only of a LoRA run on text or pictures that will be merged, on CUDA or mps, in
    the dtype the 4-bit path computes in or mps's own default: everywhere else the run is
    what it was before this. Against the dtype the run would otherwise train in, which on mps
    is float32 unless declared (`decide_dtype`).
    """
    asked = request.quantized_base
    if asked == NF4 and device not in ACCELERATORS:
        return _needs_a_gpu(device)
    if device not in ACCELERATORS or not _may_go_into_4_bits(request, audio=audio):
        return None
    if device == "mps" and request.trains_pictures:
        # Pictures on a 4-bit base are CUDA's: on mps neither a picture run's 4-bit
        # load nor its tower handling has run. `auto` loads such a base as before.
        return _no_pictures_in_4_bits_here() if asked == NF4 else None
    # What the training script keeps out of the 4 bits is held whole, and counted so.
    skipped = picture_skip_modules(request.model) if request.trains_pictures else ()
    # Built with the class the run loads it with, which a vision-language checkpoint needs.
    size, unknown = (
        (None, "")
        if asked == NONE
        else read_size(
            request.env,
            request.model,
            request.revision,
            skip_modules=skipped,
            auto_model=request.auto_model,
        )
    )
    resumed = _resumed_in_4_bits(request)
    plain = decide_dtype(request.dtype, device).dtype
    if resumed is False and request.dtype is None:
        # The base the checkpoint trained on, read from it, never decided afresh.
        plain = _resumed_dtype(request) or plain
    decision = decide(asked, size, unknown, resumed, plain)
    result.quantized_base = decision
    if decision.refusal is not None:
        return Check.unchecked(
            QUANTIZED_BASE_CHECK,
            f"training was not attempted: {decision.refusal}",
            observed=decision.as_dict(),
        )
    if not decision.quantized:
        if asked == AUTO and size is None and resumed is None:
            events.note(decision.reason, model=request.model)
            result.limitation(f"whether the base fits the GPU was not checked: {decision.reason}")
        return None
    check = Check.passed(
        QUANTIZED_BASE_CHECK,
        f"the base is held in 4 bits (NF4) while the adapter trains: {decision.reason}",
        observed=decision.as_dict(),
    )
    result.checks.add(check)
    events.check(check)
    if (warning := merge_memory_warning(size)) is not None:
        # In the stream as well as the report: a run killed there may leave no report.
        events.note(warning, model=request.model)
        result.limitation(warning)
    return None


QUANTIZED_LIMITATION = (
    "this LoRA trained on a 4-bit base (QLoRA) and was merged into those weights, dequantized. "
    "Where the base also fitted in bfloat16 that scored lower: Qwen3-1.7B on banking77, five "
    "seeds, 0.0233 below LoRA on the bfloat16 base on average. Not measured on rows with a "
    "picture, declarations, decisions or structured output"
)


def _resumed_in_4_bits(request: TuneRequest) -> bool | None:
    """Whether the checkpoint a `--resume` run continues trained on a 4-bit base.

    `None` without `--resume`, and for a checkpoint that cannot be read, which
    `_resume_check` refuses with its own reason.
    """
    if not request.resume:
        return None
    try:
        saved = read_checkpoint(request.checkpoint_dir)
    except CheckpointError:
        return None
    return None if saved is None else bool((saved.manifest.get("spec") or {}).get("quantization"))


def _resumed_dtype(request: TuneRequest) -> str | None:
    """The dtype the checkpoint a `--resume` run continues trained in, from its manifest;
    `None` without one. What `tune` would choose afresh is not what it trained in: on mps
    `auto` may have held a float32-sized base in bfloat16 (`quantized_base._lighter_plain`)."""
    if not request.resume:
        return None
    try:
        saved = read_checkpoint(request.checkpoint_dir)
    except CheckpointError:
        return None
    dtype = None if saved is None else (saved.manifest.get("spec") or {}).get("dtype")
    return dtype if isinstance(dtype, str) else None


def _run_tune(
    request: TuneRequest, events: EventStream | None = None, claimed: list[str] | None = None
) -> TuneResult:
    """`run_tune`'s run, before what it wrote is recorded."""
    # This run's own record of which host variables it dropped, so a second
    # run in one process -- a notebook, a service -- says what the first
    # one did instead of inheriting its silence.
    envs.forget_reported_drops()
    events = events or EventStream(echo_json=False)
    events.stage_started(
        "train",
        model=request.model,
        method=request.method,
        learning_rate=request.rate,
    )
    result = TuneResult(request=request, checks=CheckSet(name=f"train:{request.model}"))
    # Resolved here, not where it is first used: six of the returns below write
    # a report, and every one of them ran before this was set. A refused run on
    # a scoped family reported `lora_container: null` -- which does not read as
    # "the run stopped before this mattered", it reads as "every tower was
    # adapted". `identify` is a lookup on the model id; it needs no environment
    # and no checkpoint.
    rules = models.identify(request.model)
    lora_container = rules.lora_container if rules is not None else None
    # Only on a LoRA run. A full fine-tune adapts everything, so naming a
    # container there describes a restriction that did not happen -- the
    # docstring on the field said `None` for it before the code did.
    result.lora_container = lora_container if request.method == "lora" else None
    # NOT_VERIFIED says training completed; it is added where a run's training
    # check passes (`_train`), so a run refused or failed does not carry it.
    if request.attn_implementation != DEFAULT_ATTN_IMPLEMENTATION:
        result.limitation(
            f"this run trains with attention {request.attn_implementation!r}, not "
            f"{DEFAULT_ATTN_IMPLEMENTATION!r}, which every generative fine-tune in the README "
            "used. "
            "The choice ends with training: verify's float reference loads eager and the "
            "export builds LiteRT's own attention"
        )
    if request.rate_is_default:
        events.note(
            f"learning rate {request.rate} (default for method {request.method!r})",
            learning_rate=request.rate,
            method=request.method,
        )

    # -- is the output directory this run's? --------------------------------
    # Claimed before anything is read or written: a directory litetune did not
    # claim gets nothing from this run, not even its report.
    run_id, claim_refusal = _claim_output_dir(request)
    if claim_refusal is not None:
        return _refused(result, events, claim_refusal)
    if claimed is not None and run_id is not None:
        claimed.append(run_id)
    result.run_id = run_id
    # A checkpoint left by a run that stopped is continued only when asked
    # for, and never overwritten; `--resume` with none to continue is refused.
    # Whether it is this run's to continue is decided once the device and
    # dtype are known, below.
    checkpoint_refusal = _checkpoint_refusal(request)
    if checkpoint_refusal is not None:
        return _refused(result, events, checkpoint_refusal)

    # -- is there a split, and which convention does it train? -------------
    # Before the environment, so a refusal costs nothing: provisioning installs
    # torch and transformers, and the device probe starts an interpreter in it.
    if not request.data.is_file():
        # A check, not an exception: "the split is not there" is an observation
        # about this run, and the report has to carry it.
        return _refused(
            result,
            events,
            Check.failed(
                TRAINING_CHECK,
                f"the training split {request.data} does not exist, so nothing was trained",
                observed={"data": str(request.data)},
            ),
        )

    try:
        _refuse_prompts_that_are_not_text(request.data)
        rows = read_rows(request.data)
        prompts = [row.prompt for row in rows]
        # `read_rows` has refused a split with two schemas, or schema rows beside others.
        contract = structured.one_schema(row.target for row in rows)
        result.structured_output_sha256 = contract.schema_sha256 if contract else None
        result.structured_output_spelling = structured.COMPACT if contract else None
        schema_note = structured.schema_note(contract.schema) if contract else None
        decision = decide_prompt_mode(
            prompts,
            request.prompt_mode,
            force=request.force_prompt_mode,
            where=[f"{request.data}:{row.lineno}" for row in rows],
            family=rules.family if (rules := identify(request.model)) is not None else None,
        )
    except (TuneError, PrepareError, OSError) as exc:
        # Unchecked, as the output directory's refusal is: litetune refused to
        # run this request, which `--help` gives exit 4, could not check.
        return _refused(
            result,
            events,
            Check.unchecked(
                PROMPT_MODE_CHECK,
                f"training was not attempted: {exc}",
                observed={
                    "declared": (
                        request.prompt_mode.value if request.prompt_mode is not None else None
                    ),
                    "force_prompt_mode": request.force_prompt_mode,
                },
            ),
        )
    result.prompt_mode_decision = decision
    decided = Check.passed(
        PROMPT_MODE_CHECK,
        f"{decision.mode.value} ({decision.source}): {decision.evidence}",
        observed=decision.as_dict(),
    )
    result.checks.add(decided)
    events.check(decided)
    if schema_note is not None:
        events.note(schema_note, data=str(request.data))

    # -- how many steps, and is the base one convert can name? ---------------
    # Before the environment: the script trains this same schedule
    # (`EPOCH_SCHEDULE_SOURCE`) over one example per row.
    try:
        schedule = epoch_schedule(request.epochs, len(rows), request.batch_size)
    except ValueError as exc:
        return _refused(
            result,
            events,
            Check.unchecked(
                TRAINING_CHECK,
                f"training was not attempted: {exc}",
                observed={"epochs": request.epochs, "rows": len(rows)},
            ),
        )
    result.steps_planned = sum(steps for _, _, steps in schedule)
    per_epoch = -(-len(rows) // request.batch_size)
    if not math.isclose(result.steps_planned, request.epochs * per_epoch, abs_tol=1e-9):
        # Said before the run, where the reports said 1.5 for a run that trained 1.
        result.limitation(
            f"--epochs {request.epochs:g} over {len(rows)} rows in batches of "
            f"{request.batch_size} is {request.epochs * per_epoch:g} optimiser steps; a part of "
            f"an epoch is rounded up to whole steps, so this run trains {result.steps_planned} "
            f"optimiser step(s), {result.steps_planned / per_epoch:g} epoch(s) of this split"
        )
    trained_from = models.identify_trained_from(request.model)
    if trained_from is not None and trained_from.config_only:
        # Not refused: `convert --base-model` takes the checkpoint as it is. But
        # the run records the directory's path as its base, and neither that
        # path nor the config names the family.
        unnamed = (
            f"litetune cannot tell which model family the checkpoint trained from "
            f"{request.model} is: its config.json declares a model type more than one family "
            "shares, and this run records the directory's path as its base, which names none. "
            "`convert` refuses the checkpoint until it is told which model it is: pass "
            "`convert --base-model <model id>`, or train from the model id (with --revision to "
            "pin it)"
        )
        result.limitation(unnamed)
        events.note(unnamed, model=request.model)

    # -- do the rows carry a picture? ----------------------------------------
    # Before the environment, like the mode: which environment to provision is
    # the answer, and a picture that changed since `prepare` is a refusal that
    # costs nothing to find.
    # A split's media is its pictures or its audio clips, never both
    # (`split_media`); the audio path is the picture path with a clip in place
    # of the picture. Audio clips are read for the models that take them
    # (`llm_audio.split_media_for`): for any other model a row with an `audio`
    # is refused.
    readable = split_media_for(request.model)
    try:
        media = split_media(request.data, media=readable)
    except (ImageRowError, OSError, UnicodeDecodeError) as exc:
        return _refused(
            result,
            events,
            Check.failed(
                _media_check_name(request.data, readable),
                str(exc),
                observed={"data": str(request.data)},
            ),
        )
    if "audio" not in readable:
        # A row's clip this model does not hear is refused, not trained as the row's text: the
        # answer it teaches would be one to a clip the model never hears.
        try:
            unheard = audio_rows_in(request.data)
        except (OSError, UnicodeDecodeError) as exc:
            return _refused(
                result,
                events,
                Check.failed(AUDIO_CHECK, str(exc), observed={"data": str(request.data)}),
            )
        if unheard:
            return _refused(
                result,
                events,
                Check.failed(
                    AUDIO_CHECK,
                    f"{unheard} of the split's rows carry an audio clip, and {request.model} is "
                    f"not {audio_models()}, the models litetune trains on audio clips. Trained "
                    "as their text alone, the rows would teach answers to clips the model never "
                    "hears; drop the 'audio' from those rows, or name one of those models",
                    observed={"data": str(request.data), "rows": unheard},
                ),
            )
    if "video" not in readable:
        # As for an audio clip: a row's video this model does not see is refused, not trained
        # as the row's text.
        try:
            unseen = llm_video.video_rows_in(request.data)
        except (OSError, UnicodeDecodeError) as exc:
            return _refused(
                result,
                events,
                Check.failed(VIDEO_CHECK, str(exc), observed={"data": str(request.data)}),
            )
        if unseen:
            return _refused(
                result,
                events,
                Check.failed(
                    VIDEO_CHECK,
                    _video_not_read(request.model, unseen),
                    observed={"data": str(request.data), "rows": unseen},
                ),
            )
    pictures = media if media is not None and media[0].kind == "image" else None
    clips = media if media is not None and media[0].kind == "audio" else None
    videos = media if media is not None and media[0].kind == "video" else None
    if (refusal := _structured_refusal(request, result, pictures or videos, clips)) is not None:
        return _refused(result, events, refusal)
    delivery_refusal = _refuse_adapter_delivery(
        request, rules, pictures is not None or videos is not None, clips is not None
    )
    if delivery_refusal is not None:
        return _refused(result, events, delivery_refusal)
    if request.delivery == "adapter" and request.adapter_targets is None:
        # A note, not a check: which projections are trained is the run's to
        # report before it starts, and the base the file is written for must
        # carry slots for every one of them (`convert litertlm --for-base`).
        targets = request.resolved_adapter_targets
        events.note(
            (
                "adapter targets all (the seven projections), the default for a base with MLP "
                "slots, which convert litertlm --lora-slots exports by default; a base exported "
                "with attention slots only takes --adapter-targets attention"
            )
            if targets == "all"
            else (
                "adapter targets attention (q, k, v and o), the default for this family, whose "
                "base gets attention slots only"
            ),
            adapter_targets=targets,
        )
    if clips is not None:
        refusal = _refuse_audio_here(request, decision.mode)
        if refusal is not None:
            return _refused(result, events, refusal)
        request = replace(request, env=request.audio_env, trains_audio=True)
        result.request = request
        seen = Check.passed(
            AUDIO_CHECK,
            f"{len(clips)} rows, {len({c.sha256 for c in clips})} audio clips, each the bytes "
            f"`prepare` copied; trained in {request.env.name} at up to {MAX_AUDIO_TOKENS} soft "
            "tokens per clip, after the row's text, on the bundle's template. The text comes "
            "first as the app sends it, the order measured on Speech Commands on 2026-12-07; "
            "the audio spike before it trained the clip first",
            observed={
                "rows": len(clips),
                "clips": len({c.sha256 for c in clips}),
                "max_audio_tokens": MAX_AUDIO_TOKENS,
                "environment": request.env.name,
            },
        )
        result.checks.add(seen)
        events.check(seen)
    if pictures is not None:
        refusal = _refuse_pictures_here(request, decision.mode)
        if refusal is not None:
            return _refused(result, events, refusal)
        request = replace(request, env=request.vision_env, trains_pictures=True)
        result.request = request
        tokens = checkpoint_spec(request.model).vision_tokens
        seen = Check.passed(
            IMAGES_CHECK,
            f"{len(pictures)} rows, {len({p.sha256 for p in pictures})} pictures, each the bytes "
            f"`prepare` copied; trained in {request.env.name} at {tokens} soft tokens per "
            "picture, on the bundle's template",
            observed={
                "rows": len(pictures),
                "pictures": len({p.sha256 for p in pictures}),
                "vision_tokens": tokens,
                "environment": request.env.name,
            },
        )
        result.checks.add(seen)
        events.check(seen)
    if videos is not None:
        refusal = _refuse_pictures_here(request, decision.mode, "a video", VIDEO_CHECK)
        if refusal is not None:
            return _refused(result, events, refusal)
        checked = _videos_check(request, videos)
        if checked.outcome is not Outcome.PASSED:
            return _refused(result, events, checked)
        request = replace(request, env=request.vision_env, trains_pictures=True, trains_video=True)
        result.request = request
        result.checks.add(checked)
        events.check(checked)

    # A decision split is checked first: its refusals name the decision, where
    # the generic ones below would name a tool channel it never had.
    if request.decision is not None:
        checked, asked = _check_decision(request, request.decision, decision.mode, rows)
        if checked.outcome is not Outcome.PASSED or asked is None:
            return _refused(result, events, checked)
        result.trained_decision = asked
        # The same limitation `prepare` records for a split made for another model:
        # another family, or a Gemma 3 text model that is not the measured one.
        if (unmeasured := decision_model_limitation(request.model)) is not None:
            result.limitation(unmeasured)
        result.checks.add(checked)
        events.check(checked)

    # Before the environment, like the mode above: each of these is a fact about
    # the request, and finding it out after provisioning costs minutes and a
    # download to say so. A family whose runtime renders declarations trains a
    # prompt that carries them -- refused here as well as in `prepare`, because
    # a hand-written split reaches this stage without passing through that one,
    # and by the time the loss curve is available it looks fine.
    for refusal in (
        _refuse_rows_without_a_completion(request, rows),
        _refuse_calls_of_a_family_litetune_cannot_tell(request, decision.mode, rows),
        _refuse_calls_without_declarations(request, decision.mode, rows),
        _refuse_calls_the_runtime_would_not_read(request, decision.mode, rows),
        _refuse_declarations_for_an_unrecorded_tool_channel(request, decision.mode),
    ):
        if refusal is not None:
            return _refused(result, events, refusal)
    # Bound before the branch: the script's spec is built further down on every
    # path, including the one where no declarations were supplied.
    declarations: list | None = None
    if request.declarations is not None:
        try:
            declarations, digest = read_declarations(
                request.declarations, wire_format_for(request.model).name
            )
        except DeclarationsError as exc:
            return _refused(
                result,
                events,
                Check.failed(
                    DECLARATIONS_CHECK,
                    str(exc),
                    observed={"declarations": str(request.declarations)},
                ),
            )
        # `prepare` refuses these too; a split written by hand reaches this
        # stage without it, and would train calls the prompt never offers.
        try:
            refuse_undeclared_tools(
                rows, request.data, request.declarations, wire_format_for(request.model).name
            )
        except PrepareError as exc:
            return _refused(
                result,
                events,
                Check.failed(
                    DECLARATIONS_CHECK,
                    str(exc),
                    observed={"declarations": str(request.declarations)},
                ),
            )
        # The digest recorded for this run, which `verify` and `bundle` compare
        # with: the tool list's where the runtime renders them, the file's
        # bytes where the application does -- see `recorded_digest`.
        digest = recorded_digest(
            digest, request.declarations, decision.mode is PromptMode.PRERENDERED
        )
        result.declarations_sha256 = digest
        count = entry_count(declarations)
        read = Check.passed(
            DECLARATIONS_CHECK,
            f"{count if count is not None else 'the'} declaration(s) from "
            f"{request.declarations.name}, {digest[:23]}",
            observed={"declarations": str(request.declarations), "sha256": digest},
        )
        result.checks.add(read)
        events.check(read)

    # -- did the operator ask for a device litetune knows? ---------------------
    # Before the environment, like the refusals above: a misspelt
    # LITETUNE_DEVICE is a fact about this invocation, and reading it as
    # "auto" would put the run on the accelerator it was set to avoid. Not a
    # verdict on the method or the data, so not checked rather than failed.
    try:
        setting = devices.device_setting(os.environ)
    except devices.DeviceSettingError as exc:
        return _refused(
            result,
            events,
            Check.unchecked(
                DEVICE_CHECK,
                f"training was not attempted: {exc}",
                observed={devices.DEVICE_VARIABLE: os.environ.get(devices.DEVICE_VARIABLE)},
            ),
        )

    # A base asked for in 4 bits trains in the environment that can load one, which
    # also answers everything asked before the run; `auto` finds out below.
    # The environment a 4-bit base trains in: the picture one with bitsandbytes for a run on
    # pictures, `qlora_env` for text.
    qlora_env = (
        request.vision_qlora_env
        if pictures is not None or videos is not None
        else request.qlora_env
    )
    if request.quantized_base == NF4:
        if clips is not None:
            return _refused(
                result,
                events,
                Check.failed(
                    QUANTIZED_BASE_CHECK,
                    f"{QUANTIZED_BASE_FLAG} nf4 takes text rows and rows with a picture, and "
                    "this split's rows carry audio clips; leave it out",
                    observed={"asked": NF4},
                ),
            )
        if setting == "cpu":
            # Before the environment is built: no environment makes this device a GPU.
            return _refused(result, events, _needs_a_gpu("cpu"))
        request = replace(request, env=qlora_env)
        result.request = request
    elif (
        request.quantized_base == AUTO
        and setting != "cpu"
        and _may_go_into_4_bits(request, audio=clips is not None)
        and _resumed_in_4_bits(request)
    ):
        # The checkpoint already answers `auto`: one environment to build, not two.
        request = replace(request, env=qlora_env)
        result.request = request

    # -- can this run at all? ---------------------------------------------
    if not _provisioned(request, result, events):
        return result

    # -- does this environment's transformers support this model? -----------
    # Cheap, and it is checked here because the alternative is an
    # `AttributeError: 'list' object has no attribute 'keys'` from inside a
    # tokenizer load -- which arrives after the environment has been built and
    # the checkpoint downloaded, and reads as a litetune bug rather than a
    # version requirement.
    if rules is None and request.method == "lora":
        # `identify` returning None is "litetune has no entry for this", not
        # "no rules apply" -- its own docstring says the difference is reported
        # by every caller, and this caller used to swallow it. A mirror of a
        # multimodal checkpoint under a name the patterns miss gets the plain
        # projection list, which peft matches by suffix, so every tower is
        # adapted and the report looks exactly like a scoped run's.
        result.limitation(
            "litetune has no per-model rules for this checkpoint, so this LoRA run was not "
            "scoped to any container. On a multimodal checkpoint the projection names repeat "
            "across the towers, so a name-suffix match reaches them too -- and peft then either "
            "adapts them, which makes `lora` mean something other than it does elsewhere, or "
            "refuses the whole run, depending on how that checkpoint defines those modules. On "
            "Gemma 4 it refuses. If the run reaches the end, `metrics.json` records the module "
            "paths peft matched, which is where to look"
        )
    if rules is not None and rules.min_transformers:
        version_check = models.transformers_check(
            request.model,
            rules,
            models.declared_version(request.env.requirements),
            f"the {request.env.name} environment",
            unknown_reason="its requirements pin no transformers version",
        )
        events.check(version_check)
        if version_check.conclusive:
            result.checks.add(version_check)
        else:
            result.limitation(version_check.detail)
        if version_check.outcome is Outcome.FAILED:
            result.limitation(f"training was not attempted: {version_check.detail}")
            events.stage_finished(result.outcome.value, attempted=False)
            return result

    if lora_container and request.method == "lora" and rules is not None:
        # Said out loud rather than applied quietly: this is the difference
        # between adapting a text tower and adapting a whole multimodal
        # checkpoint, and the artifact it produces looks identical either way.
        #
        # Below the version gate, not above it: stated earlier it was appended
        # to reports whose run was refused before `get_peft_model` was ever
        # called, so "LoRA was restricted to ..." sat next to "training was not
        # attempted" in one report. It is still written from the rules rather
        # than from the run -- what the run matched is in `metrics.json`, which
        # does not exist yet here.
        result.limitation(
            f"LoRA was restricted to modules under `{lora_container}`: "
            f"{rules.lora_container_reason}. The projection set is unchanged, so this run is "
            f"comparable with the other families here; an unscoped run on this checkpoint would "
            f"not be"
        )
    if (
        request.method == "lora"
        and rules is not None
        and rules.lora_targets
        and tuple(request.lora_targets) == rules.lora_targets
    ):
        result.limitation(
            f"LoRA adapted {', '.join(rules.lora_targets)}, this family's own names, not the "
            f"seven projections the other families are adapted under: {rules.lora_targets_reason}"
        )

    # -- where will this run? -----------------------------------------------
    # Asked once, here, in the parent, before the training script starts,
    # rather than left to the fallback inside it: that is what lets this run
    # say where it is about to train while there is still something to do
    # about it, instead of reading the device back out of a metrics file six
    # hours later.
    #
    # Not gated on `auto_provision`. The probe provisions nothing, so
    # readiness is its real precondition -- and the environment check above
    # has already returned when the environment is not ready. Gating it on
    # provisioning made `litetune tune --no-provision` (cli.py's flag) over an
    # environment that was already there report no device at all for a run
    # that had one.
    probe = devices.apply_device_setting(envs.resolve_device(request.env, events=events), setting)
    device = probe.device
    result.device = device
    result.device_probe = probe
    if not probe.answered:
        # `logging` alone reaches nothing the report carries, and a `None`
        # device with nothing beside it is indistinguishable from a device
        # nobody asked about.
        result.limitation(
            f"{probe.detail}, so this run's device was not established before it started. The "
            "training script decided for itself and reports what it chose in its metrics"
        )
    elif probe.cuda_build_without_a_device or probe.cpu_on_macos:
        result.limitation(probe.detail)
    if probe.source == devices.DEVICE_VARIABLE:
        # The operator's override is on the record as well as in the stream:
        # a run that skipped an accelerator the probe found reads differently
        # from one on a machine without any, and `device_probe.detail` keeps
        # what the probe said either way.
        result.limitation(probe.detail)
        events.note(probe.detail, device=device, source=probe.source)
    result.host = devices.host_record(probe)

    # -- does the base fit this GPU? -----------------------------------------
    refusal = _decide_quantized_base(request, result, events, device, audio=clips is not None)
    if refusal is not None:
        return _refused(result, events, refusal)
    if (
        result.quantized_base is not None
        and result.quantized_base.quantized
        and request.env != qlora_env
    ):
        # `auto`, decided in the environment the run would otherwise train in.
        request = replace(request, env=qlora_env)
        result.request = request
        if not _provisioned(request, result, events):
            if not request.auto_provision:
                result.limitation(
                    f"this run needs {request.env.name} because its base goes into 4 bits; run it "
                    "once without --no-provision to build that environment"
                )
            return result

    # -- how much of this Mac may the run take? -----------------------------
    # Set here, in the parent, because the watermarks reach torch's MPS
    # allocator through the child's environment (`devices`, "The MPS memory
    # policy"). A run that cannot be given a budget is not started on mps with
    # the allocator's defaults instead; it is refused with the two ways forward.
    child_env: dict[str, str] | None = None
    if device == "mps":
        try:
            result.mps_memory = devices.prepare_mps(probe, os.environ)
        except devices.MpsMemoryRefused as exc:
            refused = Check.unchecked(
                DEVICE_CHECK,
                f"training was not attempted on mps: {exc}",
                observed={"device": device, "host": result.host},
            )
            result.checks.add(refused)
            events.check(refused)
            result.limitation(f"training was not attempted: {exc}")
            # Nothing trained, so no dtype did either: float32 on record here
            # would read as the dtype of a run that never ran.
            result.dtype_undecided = DTYPE_UNDECIDED_MPS_REFUSED
            events.stage_finished(result.outcome.value, attempted=False)
            return result
        child_env = result.mps_memory.child_env
        tight = _four_bits_past_the_budget(result.quantized_base, result.mps_memory.budget)
        if tight is not None:
            result.limitation(tight)
            events.note(tight)
        # What the memory policy says a report must carry: the operator's
        # settings that change what `device: mps` can be read as, the pressure
        # level at warn, and a margin narrower than the full headroom.
        for text in result.mps_memory.limitations:
            result.limitation(text)
        events.note(
            result.mps_memory.summary(),
            **{k: v for k, v in result.mps_memory.variables.items() if v is not None},
        )

    # -- the run, and the CPU after an MPS out-of-memory --------------------
    # A run placed on mps that ends in torch's MPS out-of-memory error says
    # nothing about the method or the data; the report that asked for this
    # (#132) says running it again with LITETUNE_DEVICE=cpu worked. So it is
    # run again, once, from the start, on the CPU, and the run says so before
    # the retry and in its report -- unless what the attempt writes cannot be
    # told apart from what was there: `model/` or `adapter/` is or holds a
    # symlink -- a write through one changes nothing the listing sees -- or
    # its files could not be listed before the run or removed after it. Only
    # out of memory, and only on mps: a CUDA out-of-memory ending keeps its
    # advice and is not retried here, and neither is an MPS device fact (an
    # operator MPS does not implement and the like).
    retry_from: _Outputs | None = None
    # Not a `--resume` run: its checkpoint was taken on mps, and a run on the
    # CPU cannot continue it (`load_checkpoint` refuses another device), nor
    # may a retry's cleanup touch a checkpoint the attempt did not write.
    # `_train` says so if it runs out of memory.
    # Nor a run whose base is held in 4 bits: litetune has not run bitsandbytes' 4-bit
    # layers on the CPU, and the retry would be that run.
    quantized = result.quantized_base is not None and result.quantized_base.quantized
    if device == "mps" and not request.resume and not quantized:
        linked = [d for d in _attempt_dirs(request) if d.is_symlink()]
        if not linked:
            try:
                listed = _list_outputs(_attempt_dirs(request))
            except OSError as exc:
                logger.exception("could not list what the training run writes before it started")
                result.limitation(
                    "an MPS out-of-memory ending would not have been run again on the CPU: the "
                    f"files under {request.output_dir} could not be listed before the run, so what "
                    f"it wrote could not be told from what was there ({type(exc).__name__}: {exc})"
                )
            else:
                linked = _symlinks(listed)
                retry_from = None if linked else listed
        if linked:
            result.limitation(_symlink_limitation(linked))
    # Where a CPU retry rolls the limitations back to: what the MPS attempt
    # added after this point describes that attempt. It adds no check on the
    # path that returns it (`_train`), so there are none to roll back.
    limitations_before = list(result.limitations)
    kept_dtype, kept_micro_batch = _resumed_on_the_cpu(request, device)
    out_of_memory = _train(
        request,
        result,
        events,
        device=device,
        probe=probe,
        child_env=child_env,
        declarations=declarations,
        lora_container=lora_container,
        retry_from=retry_from,
        dtype_decision=kept_dtype,
        micro_batch_decision=kept_micro_batch,
    )
    if out_of_memory is None:
        return result

    # The memory policy's own limitations describe the attempt on mps; they
    # are kept in its record, with the policy.
    result.limitations[:] = [
        text for text in limitations_before if text not in out_of_memory.mps_limitations
    ]
    result.metrics = None
    result.returncode = None
    result.seconds = None
    result.stderr = ""
    result.stdout_tail = ""
    result.mps_memory = None
    result.device = "cpu"
    result.mps_out_of_memory = out_of_memory
    result.limitation(out_of_memory.limitation())
    logger.warning(
        "training on mps ran out of memory (%s); running it again on the CPU",
        out_of_memory.matched,
    )
    events.note(
        f"MPS ran out of memory ({out_of_memory.matched}); starting again on the CPU from the "
        f"beginning, in {out_of_memory.dtype.dtype} with micro-batch "
        f"{out_of_memory.micro_batch.size} as on mps",
        device="cpu",
        retried_from="mps",
    )
    # The attempt's dtype and micro-batch, not the CPU's defaults: bfloat16
    # and the whole optimiser batch per forward would change the numerics
    # and put back the memory the attempt ran out of.
    _train(
        request,
        result,
        events,
        device="cpu",
        probe=probe,
        child_env=None,
        declarations=declarations,
        lora_container=lora_container,
        retry_from=None,
        dtype_decision=_kept(out_of_memory.dtype),
        micro_batch_decision=_kept(out_of_memory.micro_batch),
    )
    return result


def _resumed_on_the_cpu(
    request: TuneRequest, device: str | None
) -> tuple[DtypeDecision | None, MicroBatchDecision | None]:
    """The dtype and micro-batch a `--resume` on the CPU keeps from its checkpoint.

    Only for a checkpoint a CPU retry took (`SavedCheckpoint.kept_decisions`):
    that run trained on the CPU in what it kept from mps, and the CPU's own
    defaults -- bfloat16, the whole batch per forward -- would not match its
    manifest. What the caller declared stands, and is compared as declared.
    `(None, None)` for every other run; a checkpoint that cannot be read is
    `_resume_check`'s to refuse.
    """
    if not request.resume or device != "cpu":
        return None, None
    try:
        saved = read_checkpoint(request.checkpoint_dir)
    except CheckpointError:
        logger.warning("could not read the checkpoint before resuming; it is refused later")
        return None, None
    kept = saved.kept_decisions if saved is not None else None
    if kept is None:
        return None, None
    dtype, micro_batch = kept
    return (
        dtype if request.dtype is None else None,
        micro_batch if request.micro_batch_size is None else None,
    )


# What a decision the CPU run keeps from the attempt on mps says it is.
CPU_RETRY_KEPT_SOURCE = "kept from the attempt on mps that ran out of memory: {source}"

_D = TypeVar("_D", DtypeDecision, MicroBatchDecision)


def _kept(decision: _D) -> _D:
    """`decision` for the CPU run: a declared one as it is, a default marked as kept."""
    if decision.source == "declared":
        return decision
    return replace(decision, source=CPU_RETRY_KEPT_SOURCE.format(source=decision.source))


# Every file and directory under the directories a training run writes, by
# path: (mtime_ns, size) for a file or a symlink, `None` for a directory.
_Outputs = dict[Path, tuple[int, int] | None]


def _attempt_dirs(request: TuneRequest) -> list[Path]:
    """The directories the training script writes the model, adapter and resumable
    checkpoint into.

    The checkpoint directory is among them so that a CPU retry starts clean:
    the attempt on mps may have written checkpoints before it ran out of
    memory, and they are its outputs like the rest. A checkpoint that was there
    before the attempt is never removed with them -- only a `--resume` run
    starts with one, and it is not retried (`run_tune`) -- and an unchanged
    file is never removed anyway (`_remove_attempt_outputs`).
    """
    return [
        d for d in (request.model_dir, request.adapter_dir, request.checkpoint_dir) if d is not None
    ]


def _raise(exc: OSError) -> None:
    # `os.walk` skips a directory it cannot read unless told otherwise, and a
    # skipped directory would be a list of outputs with a hole in it.
    raise exc


def _list_outputs(roots: Sequence[Path]) -> _Outputs:
    """What is under `roots` now. Symlinks are listed, never followed."""
    found: _Outputs = {}
    for root in roots:
        if not os.path.lexists(root):
            continue
        if root.is_symlink() or not root.is_dir():
            stat = root.lstat()
            found[root] = (stat.st_mtime_ns, stat.st_size)
            continue
        found[root] = None
        for parent, dirnames, filenames in os.walk(root, onerror=_raise):
            for name in (*dirnames, *filenames):
                path = Path(parent) / name
                if name in dirnames and not path.is_symlink():
                    found[path] = None
                else:
                    stat = path.lstat()
                    found[path] = (stat.st_mtime_ns, stat.st_size)
    return found


class SymlinkInOutputs(OSError):
    """A symlink under the checkpoint or adapter directory after a training attempt."""


def _symlinks(outputs: _Outputs) -> list[Path]:
    """The symlinks among `outputs`, the roots included."""
    return [path for path in outputs if path.is_symlink()]


def _symlink_limitation(linked: Sequence[Path]) -> str:
    return (
        "an MPS out-of-memory ending would not have been run again on the CPU: "
        f"{', '.join(str(p) for p in linked)} is a symlink, and litetune does not remove files "
        "through one, so what the attempt wrote could not be cleaned up"
    )


def _remove_attempt_outputs(roots: Sequence[Path], before: _Outputs, removed: list[Path]) -> None:
    """Remove what a failed attempt wrote under `roots`, appending each path to `removed`.

    A file is the attempt's when it is new or changed since `before` was
    listed -- a changed one is removed, not restored; a directory is when it
    is new and nothing is left in it. Files that were there and are unchanged
    stay, and nothing is removed recursively. On an `OSError` part-way,
    `removed` holds what went before it. A symlink anywhere under `roots`
    raises `SymlinkInOutputs` before anything is removed.
    """
    after = _list_outputs(roots)
    linked = _symlinks(after)
    if linked:
        # A write through a symlink leaves the link's own listing unchanged,
        # so what the attempt wrote cannot be found from here: nothing is
        # removed, and the caller does not retry.
        raise SymlinkInOutputs(_symlink_limitation(linked))
    for path, state in after.items():
        if state is not None and before.get(path) != state:
            path.unlink()
            removed.append(path)
    new_dirs = [
        path
        for path, state in after.items()
        if state is None and (path not in before or before[path] is not None)
    ]
    for path in sorted(new_dirs, key=lambda p: len(p.parts), reverse=True):
        if not any(path.iterdir()):
            path.rmdir()
            removed.append(path)


def _train(
    request: TuneRequest,
    result: TuneResult,
    events: EventStream,
    *,
    device: str | None,
    probe: envs.DeviceProbe,
    child_env: dict[str, str] | None,
    declarations: list | None,
    lora_container: str | None,
    retry_from: _Outputs | None,
    dtype_decision: DtypeDecision | None = None,
    micro_batch_decision: MicroBatchDecision | None = None,
) -> MpsOutOfMemory | None:
    """Run the training script once on `device` and record how it ended in `result`.

    Returns `None` once `result` holds the run's ending. Returns the attempt
    instead when it ran on mps, ended in torch's MPS out-of-memory error,
    `retry_from` was given, and what the attempt wrote under the checkpoint
    and adapter directories -- the files new or changed since `retry_from`
    was listed -- has been removed: the caller runs it again on the CPU. No
    check is recorded for that attempt; `returncode`, `stderr`, `seconds`,
    the dtype's limitations and the rest it set are the caller's to clear.

    `dtype_decision` and `micro_batch_decision` replace what `device` would
    decide; the CPU run passes the attempt's.
    """
    # -- what will it train in? --------------------------------------------
    # Decided here, once the device is known and nothing is left to refuse
    # the run before it starts: the dtype's limitations describe a run that
    # trains, and a run refused on mps above does not.
    quantized = result.quantized_base is not None and result.quantized_base.quantized
    lighter = (
        result.quantized_base is not None
        and not quantized
        and result.quantized_base.plain_dtype == COMPUTE_DTYPE
    )
    dtype = dtype_decision or decide_dtype(request.dtype, device, quantized, lighter)
    result.dtype = dtype
    _dtype_limitations(result, dtype)
    if dtype.source in (MPS_DTYPE_SOURCE, LIGHTER_MPS_DTYPE_SOURCE):
        events.note(f"training in {dtype.dtype} on mps: {dtype.source}", dtype=dtype.dtype)

    micro_batch = micro_batch_decision or decide_micro_batch_size(
        request.micro_batch_size,
        request.batch_size,
        device,
        request.trains_pictures,
        request.trains_audio,
    )
    result.micro_batch = micro_batch
    if micro_batch.size < request.batch_size:
        events.note(
            f"optimiser batch {request.batch_size} as microbatches of {micro_batch.size}: "
            f"{micro_batch.source}",
            batch_size=request.batch_size,
            micro_batch_size=micro_batch.size,
            gradient_accumulation_steps=-(-request.batch_size // micro_batch.size),
        )

    if dtype.dtype == DEFAULT_DTYPE and device not in ACCELERATORS:
        # Before the wait, not after it: DEFAULT_TIMEOUT_S is sized for
        # exactly the run this combination produces, and the operator who set
        # it running should not have to wait to hear why.
        #
        # Off `ACCELERATORS` rather than `== "cpu"`: an unanswered probe is precisely
        # the run that has nothing else to explain its six hours with, and the
        # script's own fallback resolves to cpu on every machine without a
        # reachable GPU. The wording says which of the two this is, because
        # "will" and "may" are different claims.
        where = (
            "training will run bfloat16 on the CPU"
            if device == "cpu"
            else "training may run bfloat16 on the CPU: its device is not established yet"
        )
        events.note(
            f"{where}: {BFLOAT16_CPU_HINT}",
            device=device,
            dtype=dtype.dtype,
        )

    # -- run it ------------------------------------------------------------
    # The generated script and its config are written beside the checkpoint and
    # kept. They are the record of exactly what ran: a checkpoint whose training
    # script is gone is a checkpoint nobody can reproduce or diff against the
    # next one.
    workspace = request.output_dir
    metrics_out = workspace / "metrics.json"
    config = request.config(
        metrics_out,
        device=device,
        decision=result.prompt_mode_decision,
        declarations_sha256=result.declarations_sha256,
        declarations=declarations,
        trained_decision=result.trained_decision,
        structured_output_sha256=result.structured_output_sha256,
        structured_output_spelling=result.structured_output_spelling,
        lora_container=lora_container,
        device_probe=probe.as_dict(),
        host=result.host,
        mps_memory=result.mps_memory.as_dict() if result.mps_memory else None,
        mps_out_of_memory=(
            result.mps_out_of_memory.as_dict() if result.mps_out_of_memory else None
        ),
        dtype_decision=dtype,
        micro_batch_decision=micro_batch,
        quantization=(
            (
                {**QUANTIZATION, "skip_modules": list(picture_skip_modules(request.model))}
                if request.trains_pictures
                else QUANTIZATION
            )
            if quantized
            else None
        ),
    )
    # -- is the checkpoint this run's to continue? ----------------------------
    # Before anything is written into the output directory: a refused resume
    # leaves the stopped run's files as they were.
    # The output directory's owner (`_claim_output_dir`), in the manifest: a
    # checkpoint of another directory's run is not this one's to resume, and
    # the snapshots this run may remove are those naming it.
    config["run_id"] = result.run_id
    try:
        manifest = checkpoint_manifest(config, hash_file(request.data))
    except OSError as exc:
        logger.exception("could not read the training split %s", request.data)
        _refused(
            result,
            events,
            Check.failed(
                RESUME_CHECK,
                f"the training split {request.data} could not be read to identify this run's "
                f"checkpoint: {type(exc).__name__}: {exc}",
                observed={"data": str(request.data)},
            ),
        )
        return None
    config["checkpoint"]["manifest"] = manifest
    if request.resume:
        resumed = _resume_check(request, manifest)
        result.checks.add(resumed)
        events.check(resumed)
        if resumed.outcome is not Outcome.PASSED:
            events.stage_finished(result.outcome.value, attempted=False)
            return None

    script = workspace / "train_script.py"
    config_path = workspace / "train_config.json"
    progress_path = workspace / PROGRESS_FILE_NAME
    try:
        _OWNED["make_owned_dir"](workspace, workspace)
        if result.run_id is not None:
            _write_marker(request, result.run_id)
            # A rerun replaces what an earlier run recorded here rather than
            # mixing with it (`owned.remove_recorded`); anything unrecorded was
            # refused when the directory was claimed.
            replaced = owned.remove_recorded(
                workspace,
                _WRITTEN_NAMES,
                ("model", "adapter", "metrics.json"),
                run_id=result.run_id,
            )
            if replaced:
                result.limitation(
                    f"replaced the outputs an earlier run recorded in {workspace} "
                    f"({len(replaced)} entries under model/, adapter/ and metrics.json)"
                )
        _OWNED["write_owned"](workspace, script, _TRAIN_SCRIPT.encode("utf-8"))
        # A previous attempt's progress records removed, or None -- no
        # progress for this run -- where they cannot be; never a reason not to
        # train. The script appends to it, so a link there means no progress.
        progress_out = (
            fresh_progress_file(progress_path)
            if _OWNED["link_below"](workspace, progress_path) is None
            else None
        )
        _OWNED["write_owned"](
            workspace,
            config_path,
            json.dumps(
                {
                    **config,
                    # Where the script appends progress while it trains
                    # (`litetune.progress`). It changes nothing the script
                    # trains or writes besides that file.
                    "progress_out": str(progress_out) if progress_out is not None else None,
                },
                indent=2,
            ).encode("utf-8"),
        )
        # A previous attempt's metrics in place would be read as this attempt's,
        # the same way `export` refuses to inherit a stale artifact by mtime.
        _OWNED["unlink_owned"](workspace, metrics_out)
        # Recorded before the script runs, so a parent killed while it trains
        # leaves these on the record (`_left_by_a_stopped_run` vouches for the rest).
        if result.run_id is not None:
            _record_outputs(workspace, result.run_id)
    except (OSError, owned.RecordRefused) as exc:
        logger.exception("could not write the training run's files into %s", workspace)
        _refused(
            result,
            events,
            Check.unchecked(
                OUTPUT_DIR_CHECK,
                f"training was not attempted: the run's files could not be written into "
                f"{workspace} ({type(exc).__name__}: {exc})",
                observed={"output_dir": str(workspace)},
            ),
        )
        return None

    events.note(
        f"training {request.method} on {request.data.name}",
        method=request.method,
        learning_rate=request.rate,
        epochs=request.epochs,
    )
    started = time.perf_counter()
    try:
        # The retry's progress lines say it is on the CPU, so they do not read
        # as the attempt that ran out of memory still going.
        label = CPU_RETRY_PROGRESS_LABEL if result.mps_out_of_memory is not None else None
        with ProgressWatcher(progress_out, events, label=label):
            proc = request.env.run(
                ["python", str(script), str(config_path)], timeout=request.timeout_s, env=child_env
            )
    except subprocess.TimeoutExpired as expired:
        seconds = time.perf_counter() - started
        logger.warning("training timed out after %ss", request.timeout_s)
        # What the script said before it was stopped, where `StageEnv.run`
        # salvaged it: `_point_at_checkpoint` reads whether checkpointing had
        # stopped from it. `envs` notes that a timeout on Windows carries no
        # output, so there this stays empty.
        salvaged = expired.stderr
        result.stderr = (
            salvaged.decode("utf-8", "replace") if isinstance(salvaged, bytes) else salvaged or ""
        )
        # From out here a hang is indistinguishable from a stalled machine, so
        # it is recorded as not performed rather than as a verdict.
        timeout_detail = (
            f"no result after {request.timeout_s}s (timeout): the run did not finish, which says "
            "nothing about the method or the data"
        )
        if dtype.dtype == DEFAULT_DTYPE and device not in ACCELERATORS:
            # DEFAULT_TIMEOUT_S is sized for exactly this: the run whose
            # ending the slowdown caused should be the one told it exists.
            # Nothing here is read from the metrics: this ending returns
            # before any metrics file is opened, so the pre-run probe is the
            # only thing that knows anything about the device -- and an
            # unanswered probe must not swallow the one hint that explains a
            # six-hour non-result. It also must not turn into an assertion
            # about a CPU nobody observed, so the lead-in says which it is.
            lead = (
                "it was running bfloat16 on the CPU"
                if device == "cpu"
                else "its device was never established, and bfloat16 on a CPU is one way to "
                "spend this timeout"
            )
            timeout_detail = f"{timeout_detail}. {lead}: {BFLOAT16_CPU_HINT}"
        timed_out = Check.unchecked(
            TRAINING_CHECK,
            timeout_detail,
            observed={"timeout_s": request.timeout_s},
        )
        result.seconds = seconds
        result.checks.add(timed_out)
        events.check(timed_out)
        result.checks.add(masking_check(None, "the run did not finish, so no mask was observed"))
        _point_at_checkpoint(result, events)
        events.stage_finished(result.outcome.value, attempted=True)
        return None
    except OSError as exc:
        logger.exception("could not start the training script")
        blocked = Check.unchecked(
            TRAINING_CHECK,
            f"the training script could not be started: {type(exc).__name__}: {exc}",
        )
        result.seconds = time.perf_counter() - started
        result.checks.add(blocked)
        events.check(blocked)
        result.checks.add(masking_check(None, "the run never started, so no mask was observed"))
        _point_at_checkpoint(result, events)
        events.stage_finished(result.outcome.value, attempted=False)
        return None

    result.seconds = time.perf_counter() - started
    result.returncode = proc.returncode
    result.stderr = proc.stderr or ""
    result.stdout_tail = (proc.stdout or "")[-_STDOUT_TAIL:]

    # -- what did it report about itself? ----------------------------------
    metrics_error = ""
    if metrics_out.is_file():
        try:
            result.metrics = read_metrics(metrics_out)
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            logger.exception("training wrote a metrics file that could not be read")
            metrics_error = f"{type(exc).__name__}: {exc}"
    else:
        metrics_error = f"no metrics file at {metrics_out}"
    if result.metrics is not None:
        _emit_epochs(events, result.metrics)

    # -- where did it actually run? ------------------------------------------
    # From `result.metrics`, not the pre-run probe above: this is what the
    # script itself reported after using -- or falling back from -- what it
    # was given, and it needs only `result.metrics`, which is parsed by now.
    #
    # Placed ahead of the killed early return below rather than at the bottom
    # of the function. Two of the five endings this moves, not one: the killed
    # return right below, and the accelerator-failure return further down,
    # which was added in this same change and sits after this block for the
    # same reason. The timeout returns further up without ever opening a
    # metrics file, and the other two -- the blocked-start return and the
    # bottom of the function -- were already downstream of this block. The
    # window it buys the killed and accelerator-failure endings is narrow,
    # too -- `metrics.json` is the last thing the training script
    # writes, after the checkpoint and the tokenizer, so a process killed
    # mid-run has most likely written none. Narrow is not nothing: a run
    # killed just after that write is exactly the run whose device is worth
    # knowing, and there is no cost to reading a file that is already parsed.
    metrics_device = result.metrics.device if result.metrics is not None else None
    if metrics_device is not None:
        events.note(f"trained on {metrics_device}", device=metrics_device)
    # What the script read for the MPS variables against what the policy
    # records reaching it. Only where a policy was set: off mps the variables
    # bound nothing this report claims.
    if result.mps_memory is not None and result.metrics is not None:
        mismatch = devices.environment_mismatch(
            result.mps_memory, result.metrics.mps_environment, "training script"
        )
        if mismatch is not None:
            result.limitation(mismatch)
    if metrics_device == "cpu" and dtype.dtype == DEFAULT_DTYPE:
        result.limitation(f"this run trained bfloat16 on the CPU: {BFLOAT16_CPU_HINT}")
    unkept = result.metrics.raw.get("checkpoint_error") if result.metrics is not None else None
    if unkept:
        result.limitation(
            f"checkpoint not written: {unkept}. The run trained on without checkpoints from "
            f"there, so a stop after that point would have had nothing newer for {RESUME_FLAG} "
            "to continue"
        )

    # -- did the script refuse its checkpoint? ---------------------------------
    # Refused, not failed: the checkpoint is not this run's to continue (its
    # base changed, it was taken on another device, a file of it is missing or
    # unreadable), which says nothing about the method or the data, and
    # running again with --resume would only be refused again.
    reason = _script_refusal(result.stderr) if proc.returncode == REFUSED_EXIT else None
    if reason is not None:
        _refused(
            result,
            events,
            Check.failed(
                RESUME_CHECK, reason, observed={"checkpoint": str(request.checkpoint_dir)}
            ),
        )
        return None

    reading = read_returncode(proc.returncode)
    if not reading.conclusive:
        # Killed, not failed. A training run is the longest-lived and hungriest
        # process litetune starts, so it is the likeliest to meet the
        # out-of-memory killer; reading `-9` as a training failure would blame
        # the method or the data for a fact about the machine. See
        # `litetune.exits`.
        killed_detail = (
            f"training was {reading.describe('the method or the data')}. "
            f"stderr: {_tail(result.stderr) or 'none'}"
        )
        observed_device = metrics_device or device
        # No longer withheld on a SIGKILL. It used to be, on the argument that
        # `reading.describe` had already named the near-certain cause -- the
        # out-of-memory killer -- so a speed hint beside it read as a second,
        # contradictory story. That text no longer says "near-certain": it
        # offers a cancelled job as an equal possibility and tells the reader
        # to check for one first. So a CI runner cancelling a bf16-on-CPU
        # training run would be told to find more memory while the one fact
        # this run did establish stayed unsaid.
        if dtype.dtype == DEFAULT_DTYPE and observed_device not in ACCELERATORS:
            # What the script reported wins over what the probe predicted, and
            # an unanswered probe does not silence the hint: see the note
            # before the run. As there, the wording distinguishes a device
            # that was *observed* -- `metrics_device`, written by the script
            # itself -- from one that was only ever *predicted* by the
            # pre-run probe: a killed run that never wrote metrics has
            # nothing confirming it ran anywhere, and "it ran" would claim a
            # past tense nothing established.
            if metrics_device == "cpu":
                lead = "it ran bfloat16 on the CPU"
            elif observed_device == "cpu":
                lead = (
                    "the pre-run probe predicted the CPU, but the run was killed before its "
                    "own device was confirmed"
                )
            else:
                lead = (
                    "its device was never established, and bfloat16 on a CPU is one way to "
                    "reach this ending"
                )
            killed_detail = f"{killed_detail} {lead}: {BFLOAT16_CPU_HINT}."
        killed = Check.unchecked(
            TRAINING_CHECK,
            killed_detail,
            observed=reading.as_dict() | {"seconds": round(result.seconds, 3)},
        )
        result.checks.add(killed)
        events.check(killed)
        result.checks.add(
            masking_check(result.metrics, "the run was killed, so no mask was observed")
        )
        _point_at_checkpoint(result, events)
        events.stage_finished(result.outcome.value, attempted=True)
        return None

    # Not in the script's own reason for a refusal: a clip named "No space left
    # on device.wav" is the run's fault, not the machine's.
    # Nor in a failure the script logged and trained past: a checkpoint that hit a full
    # disk (`CHECKPOINTS_STOPPED_MARKER`) did not end the run.
    gpu_failure = (
        _GPU_FAILURE_RE.search(
            _unmarked(_unmarked(result.stderr, RUN_REFUSED_MARKER), CHECKPOINTS_STOPPED_MARKER)
        )
        if proc.returncode != 0
        else None
    )
    if gpu_failure is not None:
        # The machine, not the run. An out-of-memory allocation on the GPU or
        # the host, a device that disappeared between the probe and the run, a
        # driver too old for the binary: each of them exits 1, and each of
        # them says nothing at all about whether this method on this data
        # would have worked. Same judgement as the killed branch above,
        # arriving through stderr rather than through a signal.
        # Unless it is retried on the CPU below, an MPS ending carries the ways
        # forward -- out of memory worded by who set the limit that ran out --
        # and every other ending reads as it always has.
        removed: list[Path] = []
        cleanup_failed = False
        if request.resume and device == "mps" and _MPS_OOM_RE.search(result.stderr):
            result.limitation(
                "training on mps ran out of memory and was not run again on the CPU: the "
                f"checkpoint this run continued, in {request.checkpoint_dir}, was taken on mps, "
                "and a run on the CPU cannot continue it. Nothing was removed: the checkpoint is "
                "kept for another --resume on mps"
            )
        four_bits = result.quantized_base is not None and result.quantized_base.quantized
        if four_bits and device == "mps" and _MPS_OOM_RE.search(result.stderr):
            result.limitation(
                "training on mps ran out of memory and was not run again on the CPU: the base "
                "was held in 4 bits, which litetune does not run on the CPU, and on the CPU "
                "`auto` would load the whole base unquantized, without asking whether it fits"
            )
        if retry_from is not None and device == "mps" and _MPS_OOM_RE.search(result.stderr):
            # Out of memory on mps, and the caller runs it again on the CPU:
            # first what this attempt wrote goes, so the CPU run's checkpoint
            # is not a mix of the MPS attempt's files and its own.
            try:
                _remove_attempt_outputs(_attempt_dirs(request), retry_from, removed)
            except OSError as exc:
                logger.exception("could not remove what the training run on mps wrote")
                cleanup_failed = True
                already = (
                    f"; removed before that: {', '.join(str(p) for p in removed)}"
                    if removed
                    else "; nothing was removed"
                )
                result.limitation(
                    "training on mps ran out of memory and was not run again on the CPU: what the "
                    f"attempt wrote under {request.output_dir} could not be removed first "
                    f"({type(exc).__name__}: {exc}){already}"
                )
            else:
                memory = result.mps_memory
                return MpsOutOfMemory(
                    returncode=proc.returncode,
                    seconds=result.seconds,
                    matched=gpu_failure.group(0),
                    stderr_tail=_tail(result.stderr, 2000),
                    advice=devices.mps_oom_advice(memory, retried_on_cpu=True),
                    mps_memory=memory.as_dict() if memory is not None else None,
                    mps_limitations=tuple(memory.limitations) if memory is not None else (),
                    removed=tuple(str(p) for p in removed),
                    dtype=dtype,
                    micro_batch=micro_batch,
                )
        advice = _mps_advice(
            result.stderr, result.mps_memory, not four_bits, result.quantized_base
        ) or _cuda_oom_advice(result.stderr, request, micro_batch.size, result.quantized_base)
        accelerator = Check.unchecked(
            TRAINING_CHECK,
            f"training exited {proc.returncode} on a machine failure "
            f"({gpu_failure.group(0)}), which says nothing about the method or the data"
            f"{advice}: {_tail(result.stderr) or 'no stderr'}",
            observed={
                "returncode": proc.returncode,
                "seconds": round(result.seconds, 3),
                "matched": gpu_failure.group(0),
                "device": metrics_device or device,
                "stderr_tail": _tail(result.stderr, 2000),
                # Only where a cleanup before a CPU retry stopped part-way.
                **(
                    {"removed_before_cleanup_failed": [str(p) for p in removed]}
                    if cleanup_failed
                    else {}
                ),
            },
        )
        result.checks.add(accelerator)
        events.check(accelerator)
        # Returns here, exactly as the killed branch above does, and for the
        # same reason: nothing downstream of this point has an observation to
        # make. Falling through would run `_merge_check`, which on a LoRA run
        # would record a *failed* merge -- "no adapter was retained, the
        # learned delta is unrecoverable" -- for a run that never got far
        # enough to have one, while a full fine-tune's merge check returns
        # `passed` unconditionally (there is no adapter to merge for that
        # method, so it has nothing to fail on). A false *passed* is worse
        # than the silence an early return leaves: it reports a merge that did
        # not happen as though it had. One machine event, two wrong reports,
        # chosen by `--method`.
        result.checks.add(
            masking_check(result.metrics, "the accelerator failed, so no mask was observed")
        )
        _point_at_checkpoint(result, events)
        events.stage_finished(result.outcome.value, attempted=True)
        return None

    if proc.returncode != 0:
        observed = {
            "returncode": proc.returncode,
            "seconds": round(result.seconds, 3),
            "stderr_tail": _tail(result.stderr, 2000),
        }
        refused = _run_refusal(result.stderr)
        if refused is not None:
            # The script named a fault of the run's own data or settings.
            training = Check.failed(
                TRAINING_CHECK, f"training exited {proc.returncode}: {refused}", observed=observed
            )
        else:
            # Anything else -- a file it could not read or write, a Hub it could
            # not reach, a package missing from its environment, a crash nobody
            # anticipated -- is not established to be about the method or the
            # data, and reading it as a verdict would send the user to fix
            # rows that may be fine.
            training = Check.unchecked(
                TRAINING_CHECK,
                f"training exited {proc.returncode} without naming a fault of the run's data or "
                "settings, so this says nothing established about the method or the data: "
                f"{_tail(result.stderr) or 'no stderr'}",
                observed=observed,
            )
    elif not _directory_is_populated(request.model_dir):
        # Exit zero and no checkpoint is the documented shape of this toolchain's
        # failures, and it is the reason `export` measures the same thing.
        training = Check.failed(
            TRAINING_CHECK,
            f"training exited zero but wrote no checkpoint into {request.model_dir}",
            observed={"returncode": 0, "model_dir": str(request.model_dir)},
        )
    elif result.metrics is not None and result.metrics.non_finite_losses:
        # The script stops on a step whose loss is not finite before it saves
        # anything; a metrics file that still reports one is not a trained model.
        bad = result.metrics.non_finite_losses
        training = Check.failed(
            TRAINING_CHECK,
            "the training loss is not finite ("
            + ", ".join(f"epoch {e.epoch}: {e.loss}" for e in bad)
            + f"), so the weights in {request.model_dir} are not a trained model",
            observed={
                "returncode": 0,
                "model_dir": str(request.model_dir),
                "epoch_losses": [str(e.loss) for e in result.metrics.epochs],
            },
        )
    else:
        result.model_dir = request.model_dir
        training = Check.passed(
            TRAINING_CHECK,
            f"{request.method} fine-tune finished in {result.seconds:.1f}s at learning rate "
            f"{request.rate:g} — trained, not verified",
            observed={
                "returncode": 0,
                "seconds": round(result.seconds, 3),
                "model_dir": str(request.model_dir),
                "learning_rate": request.rate,
                "final_loss": result.metrics.final_loss if result.metrics else None,
                "steps_planned": result.steps_planned,
                "steps_trained": result.metrics.steps_trained if result.metrics else None,
                "epochs_trained": result.metrics.epochs_trained if result.metrics else None,
                "verified": False,
            },
        )
        result.limitation(NOT_VERIFIED)
        if result.quantized_base is not None and result.quantized_base.quantized:
            result.limitation(QUANTIZED_LIMITATION)
    result.checks.add(training)
    events.check(training)
    if training.outcome is Outcome.PASSED:
        # Finished: nothing is left to resume, and a checkpoint left behind
        # would refuse the next run into this directory.
        _remove_checkpoint(result)
    else:
        _point_at_checkpoint(result, events)
    if result.model_dir is not None:
        events.artifact(str(result.model_dir), name="model", verified=False)

    # -- was the loss actually masked? -------------------------------------
    mask = masking_check(
        result.metrics,
        f"the run reported no supervised-token fraction ({metrics_error or 'field absent'}), so "
        "whether the prompt was masked out of the loss is unknown. An unmasked run is the one "
        "that scored 0.0625 against a 0.5625 base",
    )
    # A run that did not finish and left no adapter and no resumable checkpoint
    # left nothing for a mask to be a fact about, so a mask it did not report is
    # left out rather than recorded as could-not-check about a model that does
    # not exist. A fraction it did report is an observation, and is kept; so is
    # the question, for an adapter a failed LoRA run left behind, which
    # `_merge_check` announces as an artifact, and for a checkpoint a later
    # `--resume` continues (`_point_at_checkpoint`).
    adapter_left = request.adapter_dir is not None and _directory_is_populated(request.adapter_dir)
    checkpoint_left = _directory_is_populated(request.checkpoint_dir)
    if (
        training.outcome is Outcome.PASSED
        or mask.outcome is not Outcome.UNCHECKED
        or adapter_left
        or checkpoint_left
    ):
        result.checks.add(mask)
        events.check(mask)
    if mask.outcome is Outcome.FAILED:
        result.limitation(
            "the loss was not masked to the completion; this checkpoint is expected to be worse "
            "than the model it started from, and its training loss will not show it"
        )

    # -- the adapter, and the merge ----------------------------------------
    # Not for a run that stopped before it kept anything: with no adapter, a
    # LoRA run's merge check would record the delta as lost, and a full
    # fine-tune's would pass a merge nobody reached.
    if training.outcome is Outcome.PASSED or adapter_left:
        result.checks.add(
            _merge_check(request, result, events, finished=training.outcome is Outcome.PASSED)
        )
    if request.trains_pictures and result.model_dir is not None:
        frozen = result.checks.add(
            _frozen_check(result.metrics, spec=checkpoint_spec(request.model))
        )
        events.check(frozen)
    if request.trains_audio and result.model_dir is not None:
        audio_spec = audio_spec_for(request.model) or GEMMA4_E2B
        frozen = result.checks.add(_frozen_check(result.metrics, audio=True, spec=audio_spec))
        events.check(frozen)
        recorded = result.checks.add(_audio_record_check(result.metrics, audio_spec))
        events.check(recorded)
    if (
        request.trains_video
        and result.model_dir is not None
        and (video_spec := llm_video.video_spec_for(request.model)) is not None
    ):
        recorded = result.checks.add(_video_record_check(result.metrics, video_spec))
        events.check(recorded)

    if metrics_error and result.metrics is None:
        result.limitation(
            f"training reported no metrics ({metrics_error}); the supervised-token fraction, the "
            "per-epoch losses and the trainable-parameter count are all unavailable for this run"
        )

    events.stage_finished(
        result.outcome.value,
        method=request.method,
        returncode=result.returncode,
        verified=False,
    )
    return None


def _merge_check(
    request: TuneRequest, result: TuneResult, events: EventStream, *, finished: bool
) -> Check:
    """For LoRA: the adapter is kept and the merged checkpoint is a separate thing.

    `convert` cannot take an adapter, so the merge has to happen before export.
    Keeping the adapter afterwards is not tidiness: a merged checkpoint cannot be
    un-merged, and without the adapter there is no way to re-apply the delta to a
    different base revision, inspect what was learned, or ship the 30 MB instead
    of the 500 MB.
    """
    if request.method != "lora":
        return Check.passed(
            MERGE_CHECK,
            "a full fine-tune produces the checkpoint directly; there is no adapter to merge",
            observed={"method": request.method},
        )

    adapter = request.adapter_dir
    if adapter is None or not _directory_is_populated(adapter):
        return Check.failed(
            MERGE_CHECK,
            f"no adapter was retained at {adapter}: the merged checkpoint cannot be un-merged, so "
            "the learned delta is unrecoverable and cannot be re-applied to another base revision",
            observed={"adapter_dir": str(adapter) if adapter else None},
        )
    result.adapter_dir = adapter
    events.artifact(str(adapter), name="adapter", verified=False)
    if not finished:
        # Training stopped after keeping the adapter: the merge was never
        # reached, or did not finish -- files in the model directory may be a
        # save that crashed part-way -- and why is the training check's to say.
        return Check.unchecked(
            MERGE_CHECK,
            f"the adapter was written to {adapter}, and training did not finish, so the merge "
            f"into {request.model_dir} was not established",
            observed={"adapter_dir": str(adapter), "model_dir": str(request.model_dir)},
        )
    if not _directory_is_populated(request.model_dir):
        return Check.failed(
            MERGE_CHECK,
            f"the adapter was written to {adapter} but no merged checkpoint is at "
            f"{request.model_dir}; conversion cannot read an adapter",
            observed={"adapter_dir": str(adapter), "model_dir": str(request.model_dir)},
        )
    return Check.passed(
        MERGE_CHECK,
        f"adapter retained at {adapter} and merged into {request.model_dir}",
        observed={"adapter_dir": str(adapter), "model_dir": str(request.model_dir)},
    )


def write_report(result: TuneResult, path: Path | None = None) -> Path:
    """Persist the training report. Written for a failed run too, through `owned`:
    into the output directory only as the run that claimed it."""
    # A loss or a rate can be NaN or infinite, which `json.dumps` writes as no JSON.
    text = jsonfile.dumps(result.as_dict(), indent=2, default=str).encode("utf-8")
    return owned.write_report(result.request.output_dir, _WRITTEN_NAMES, result.run_id, text, path)
