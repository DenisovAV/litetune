"""Whether the runtime and the reference put the same prompt tokens in front of the model.

In `runtime_rendered` each side of a measurement renders the prompt itself: the
reference through its tokenizer's chat template in transformers (Jinja2), the
converted model through the template inside the `.litertlm`, rendered by the
runtime (MiniJinja). A difference there is not a conversion cost, and nothing
downstream could tell it from one. Equal template text proves nothing either:
two engines can render the same template differently, and a tokenizer can add
tokens neither template shows.

So the check compares token ids. For every prompt, a script in `envs.RUNTIME`
renders it with `Conversation.render_message_to_string`. The 0.21.0 binding
calls `litert_lm_conversation_render_message_to_string`
(`python/litert_lm/conversation.py`, L716-L730; 0.20.0 has the same code at
L644-L658 and 0.19.1 at L593-L607); at LiteRT-LM v0.21.0
that C function calls `RenderMessageIntoString` (`c/conversation.cc`, L796, the call
at L809; L751-L770 at v0.20.0),
and turns the result into ids the way a first-turn prefill does. A template renders
single-turn only when its text contains `is_appending_to_prefill`
(`minijinja_template.rs`), and none that litetune packages or fetches does (checked
2026-10-08), so those render from the full history on both versions. What v0.18.0 did
change is what the
template is handed: each message's content as a list of parts, `[{"type": "text",
"text": ...}]` (`model_data_processor.h`, `MessageToTemplateInput`, calling
`NormalizeMessageContent` in `data_utils.cc`), where v0.17.1's Qwen processor handed a
single text part over as the string (`qwen3_data_processor.cc`). A template that reads
`content` as a string then renders without the user's text and raises nothing --
measured on a Qwen3 bundle on 2026-10-08 -- which is why the Qwen rules put a block in
front of the checkpoint's own template (`models._TEXT_PARTS_REASON`), and why this
comparison runs on every model rather than on the ones a reading of the source flagged. A
script in the reference's environment produces the ids the reference generates from, through
the same `prompt_mode.RENDERING_SOURCE` training and the generation script use. The lists
must be equal. On the first few prompts the runtime also sends the message, and the
prefill count it reports must equal the reference's id count: that catches a
wrong mirror of the prefill step, and tokens the runtime adds outside the
rendered text.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

from litetune import devices, envs, llm_audio, llm_video
from litetune.checks import Check
from litetune.evaluate import cpu_cache_dir, lora_spec
from litetune.events import EventStream
from litetune.exits import read_returncode
from litetune.prompt_mode import RENDERING_SOURCE

RENDERING_CHECK = "runtime and reference render the same prompt tokens"


# How many prompts are also sent, to compare the runtime's own prefill count.
# A parameter, not a derived number: every prompt's ids are compared regardless,
# and a send costs a prefill where a render costs nothing.
DEFAULT_PREFILL_SAMPLE = 8

# How much of each rendering a mismatch quotes, from the end. The generation
# prompt is where a template difference shows first.
_TAIL = 120

# The ids a LiteRT-LM session reads for a rendered first turn, in every script
# that compares them with the reference's: this rendering check, and the
# runtime side of option scoring (`decision_scripts.ENGINE_SCRIPT`). Pasted into
# each as source, as `prompt_mode.RENDERING_SOURCE` is.
SESSION_IDS_SOURCE = r'''
def session_prefix(engine):
    """The ids a session puts before the first turn's text: the BOS, when the model has one.

    A session pushes the BOS string first on a first turn when its start
    token is a valid id (runtime/core/session_utils.cc, ApplyPromptTemplates,
    v0.18.0 as v0.17.1, as `runtime_ids` below reads it), and prefill turns it
    into that id. A model without a BOS gets nothing.
    """
    bos = engine.bos_token_id
    return [bos] if bos is not None and bos >= 0 and engine.detokenize([bos]) else []


def prefill_ids(engine, text):
    """`text` tokenized the way prefill tokenizes it.

    `Engine.tokenize` calls the tokenizer directly. Prefill first strips a
    leading BOS string and inserts the BOS id in its place, because the
    tokenizer does not read that string as the token (LiteRT-LM
    runtime/core/session_utils.cc, StringToProcessedInputText, v0.18.0 as v0.17.1). This
    mirrors that step, and a mirror can be wrong: the prefill count the parent
    compares is what would say so.
    """
    bos = engine.bos_token_id
    if bos is not None and bos >= 0:
        bos_text = engine.detokenize([bos])
        if bos_text and text.startswith(bos_text):
            return [bos] + list(engine.tokenize(text[len(bos_text) :]))
    return list(engine.tokenize(text))


def runtime_ids(engine, rendered):
    """What a first turn gives the model: the session's BOS, then the rendered text.

    A session prepends the BOS string on its first turn, outside the rendered
    text (runtime/core/session_utils.cc, ApplyPromptTemplates, v0.18.0 as v0.17.1), and
    prefill turns that string into the BOS id. Measured on a gemma-3-270m export
    on 2026-09-15: `render_message_to_string` gave 46 ids, the conversation
    prefilled 47, and the transformers template renders 47 with one <bos>. A
    rendering that carries its own BOS string gets a second one here, as it
    would in the runtime. A model without a BOS gets nothing added.
    """
    return session_prefix(engine) + prefill_ids(engine, rendered)
'''

_RUNTIME_SCRIPT_HEAD = r'''
"""What the runtime puts in front of the model for each prompt. Writes JSON."""
import json
import sys
from pathlib import Path

# What a template that would not apply raises with (see where it is caught).
TEMPLATE_FAILURE = "Failed to apply template: "


'''

_RUNTIME_SCRIPT = (
    _RUNTIME_SCRIPT_HEAD
    + SESSION_IDS_SOURCE
    # `audio_message`, the turn the candidate is sent for a row with an audio
    # clip, as its driver sends it.
    + llm_audio.AUDIO_MESSAGE_SOURCE
    # `video_message`, the turn the candidate is sent for a row with a video, as its driver
    # sends it: its frames as pictures.
    + llm_video.VIDEO_ENTRY_SOURCE
    + r'''

def section_types(path):
    """The bundle's section model types, `tf_lite_` dropped, from its header."""
    import io

    from litert_lm_builder import litertlm_peek

    header = litertlm_peek.read_litertlm_header(path, io.StringIO())
    listed = header.SectionMetadata()
    found = set()
    for index in range(listed.ObjectsLength() if listed else 0):
        kind = litertlm_peek.get_model_type(listed.Objects(index))
        if kind:
            found.add(str(kind).lower().removeprefix("tf_lite_"))
    return sorted(found)


def picture_message(prompt, picture):
    """The user turn the candidate is sent: the picture's bytes, base64, then the text.

    The bytes are checked against the digest the split's row names, as the
    candidate's driver checks them.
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


def main():
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))

    import litert_lm

    try:
        litert_lm.set_min_log_severity(litert_lm.LogSeverity.ERROR)
    except AttributeError:
        pass
    greedy = litert_lm.SamplerConfig(top_k=1, top_p=1.0, temperature=1.0, seed=0)

    # Without declarations this is the call it has always made, and it touches
    # nothing new: the adapter below is built only when there are tools, so a
    # runtime without a `Tool` base is never asked for one on that path.
    conversation_args = {"sampler_config": greedy, "max_output_tokens": 1}
    if spec.get("lora_file"):
        # The candidate's file on every conversation, as the generation script has it.
        conversation_args["lora_config"] = litert_lm.LoraConfig(lora_path=spec["lora_file"])
    if spec.get("enable_thinking") is not None:
        # The template's `enable_thinking`, as the candidate's conversations ask for it.
        conversation_args["thinking_config"] = litert_lm.ThinkingConfig(
            enable_thinking=bool(spec["enable_thinking"])
        )
    declared = spec.get("tools")
    if declared:

        class Declared(litert_lm.Tool):
            """A declaration the runtime may render and must never run.

            Inside `main` because `litert_lm` is imported there: the base class
            does not exist until then. `create_conversation` takes `Tool`
            instances or callables, never the raw JSON -- it calls
            `get_tool_description()` and refuses a description with no
            `['function']['name']` -- so the file's entries are handed back
            unchanged and the refusal, when it comes, is the runtime's own.
            """

            def __init__(self, description):
                self._description = description

            def get_tool_description(self):
                return self._description

            def execute(self, param):
                raise AssertionError(
                    "the runtime executed a declared tool during a rendering check; "
                    "automatic tool calling should be off"
                )

        conversation_args["tools"] = [Declared(entry) for entry in declared]
        # The prefill sample below really sends a message, and a check that
        # executed someone's tool in order to measure a prompt would be doing
        # something nobody asked for.
        conversation_args["automatic_tool_calling"] = False
    rows = []
    # One thread on a CPU with SME2 (`devices.runtime_cpu_threads`), as every
    # LiteRT-LM CPU run verify drives; otherwise the runtime's default count.
    threads = spec.get("thread_count")
    if threads is None:
        cpu = litert_lm.Backend.CPU()
    else:
        cpu = litert_lm.Backend.CPU(thread_count=threads)
    pictures = spec.get("images")
    clips = spec.get("audio")
    engine_args = {"backend": cpu, "enable_benchmark": True}
    if spec.get("cache_dir") is not None:
        # The verify run's cache folder, or `:nocache`, from the parent: the runtime's
        # default on the CPU writes an XNNPACK cache file beside the model.
        engine_args["cache_dir"] = spec["cache_dir"]
    if spec.get("lora_file"):
        engine_args["lora_rank_config"] = litert_lm.LoraRankConfig(lora_rank=int(spec["lora_rank"]))
    if pictures or clips:
        # Rows with a picture or an audio clip: which sections the bundle
        # carries, read from its header before an engine is asked for -- one
        # with a vision or audio backend is not created on a bundle without
        # that encoder.
        sections = section_types(spec["model"])
        Path(spec["sections_out"]).write_text(json.dumps(sections), encoding="utf-8")
        needed = ["vision_encoder"] if pictures else spec["audio_sections"]
        if any(section not in sections for section in needed):
            Path(spec["out"]).write_text("[]", encoding="utf-8")
            return 0
    if pictures:
        # This engine only renders the message and never measures the candidate
        # or runs its vision graphs, so the rendering check keeps its CPU
        # backend independently of the backend `verify` measures.
        engine_args["vision_backend"] = litert_lm.Backend.CPU()
    elif clips:
        # Without an audio backend the engine refuses an audio part; the CPU
        # one, with the text backend's threads, as the candidate's driver.
        if threads is None:
            engine_args["audio_backend"] = litert_lm.Backend.CPU()
        else:
            engine_args["audio_backend"] = litert_lm.Backend.CPU(thread_count=threads)
    with litert_lm.Engine(spec["model"], **engine_args) as engine:
        # Rendering reads the conversation's history and never adds to it, so
        # one conversation renders every prompt as the first turn it would be.
        with engine.create_conversation(**conversation_args) as renderer:
            for index, prompt in enumerate(spec["prompts"]):
                message = prompt
                if pictures and is_video(pictures[index]):
                    message = video_message(prompt, pictures[index])
                elif pictures:
                    message = picture_message(prompt, pictures[index])
                elif clips:
                    message = audio_message(prompt, clips[index])
                render_error = None
                try:
                    rendered = renderer.render_message_to_string(message)
                except RuntimeError as exc:
                    # The 0.21.0 binding, as 0.19.1's and 0.20.0's, raises from
                    # `get_checked` (`_ffi.py:1682`, through `check_status`, L1580-L1612)
                    # on any failed status (`conversation.py`, L716-L730), a
                    # `LiteRtLmError`, which is a `RuntimeError`. Only a template that would
                    # not apply is this row's `unrendered` mismatch: its status is
                    # INTERNAL with "Failed to apply template: " (LiteRT-LM v0.19.0 to
                    # v0.21.0 `runtime/components/prompt_template.cc`, L145-L147 at
                    # v0.21.0). Any
                    # other failure is the harness's and ends the script.
                    if TEMPLATE_FAILURE not in str(exc):
                        raise
                    rendered = ""
                    render_error = str(exc)
                rows.append(
                    {
                        "index": index,
                        "rendered": rendered,
                        "ids": runtime_ids(engine, rendered),
                        "prefill_tokens": None,
                        **({"render_error": render_error} if render_error is not None else {}),
                    }
                )
        for row in rows[: spec["prefill_sample"]]:
            if not row["rendered"]:
                # Through 0.18 the binding returned "" for a failed render;
                # 0.19.1 to 0.21.0 raise through `get_checked` (`conversation.py`,
                # L716-L730 at 0.21.0), and both become an empty rendering above. Sending
                # the prompt
                # fails the same way: the comparison reports it as
                # unrendered, and the parent does not count it as sent.
                row["prefill_skipped"] = True
                continue
            # With channel content kept in the KV cache: by default the runtime takes a
            # reply's channel text (a thinking model's `<think>`) out of the cache by
            # prefilling again, and `last_prefill_token_count` is then that prefill's.
            # Measured 2026-12-14 on LiteRT-LM 0.20.0 with the untuned Qwen3-0.6B, whose
            # first token opens its thought channel: 2 tokens by default, 728 -- the
            # prompt, as the reference renders it -- with the filter off, on the same
            # prompt. A binding without the argument is asked as before.
            try:
                probe = engine.create_conversation(
                    **conversation_args, filter_channel_content_from_kv_cache=False
                )
            except TypeError:
                probe = engine.create_conversation(**conversation_args)
            with probe as conversation:
                conversation.send_message(spec["prompts"][row["index"]])
                row["prefill_tokens"] = conversation.get_benchmark_info().last_prefill_token_count
    Path(spec["out"]).write_text(json.dumps(rows), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''
)

_REFERENCE_SCRIPT = (
    r'''
"""The ids the reference generates from, for each prompt. Writes JSON."""
import json
import sys
from pathlib import Path
'''
    + RENDERING_SOURCE
    # `audio_turn`, the turn `tune` and the reference render for a row with an
    # audio clip.
    + llm_audio.AUDIO_CLIP_SOURCE
    # `video_entry_turn`, the turn `tune` and the reference render for a row with a video.
    + llm_video.VIDEO_ENTRY_SOURCE
    + r"""

def main():
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(spec["model"])
    if spec.get("chat_template") is not None:
        # The template the bundle carries, where it is not the checkpoint's own.
        tok.chat_template = spec["chat_template"]
    rows = []
    template = spec.get("template")
    for index, prompt in enumerate(spec["prompts"]):
        if template is not None and spec.get("media") == "audio":
            # A row with an audio clip, as `tune` renders it: one user turn, the
            # text and then the clip, in the bundle's template. Its audio
            # placeholder stays one token here; the processor expands it.
            text = tok.apply_chat_template(
                audio_turn(prompt), chat_template=template, tokenize=False,
                add_generation_prompt=True,
            )
            # A runtime that writes its own text around each clip (`onnx_verify.TrainedIds`):
            # the clip's placeholder as that runtime gives it.
            form = spec.get("audio_form")
            if form is not None:
                if text.count(form[0]) != 1:
                    raise ValueError("the template wrote the audio part %d times as %r"
                                     % (text.count(form[0]), form[0]))
                text = text.replace(form[0], form[1])
            add_special = False
        elif template is not None:
            # A row with a picture, as `tune` renders it: one user turn, the
            # picture and then the text, in the bundle's template. Its image
            # placeholder stays one token here; the processor expands it. A row
            # with a video is its turn (`video_entry_turn`): an image part for
            # each frame, the manifest's text between them, then the text.
            video = (spec.get("videos") or [None] * len(spec["prompts"]))[index]
            parts = 1
            if video is not None:
                content, frames = video_entry_turn(prompt, video)
                parts = len(frames)
            else:
                content = [{"type": "image"}, {"type": "text", "text": prompt}]
            messages = [{"role": "user", "content": content}]
            text = tok.apply_chat_template(
                messages, chat_template=template, tokenize=False, add_generation_prompt=True
            )
            # A folder whose template writes an image part otherwise than the bundle
            # template (`onnx_own_layout`): its part, as this tokenizer spells it.
            form = spec.get("image_form")
            if form is not None:
                if text.count(form[0]) != parts:
                    raise ValueError("the template wrote the image part %d times as %r, for %d"
                                     % (text.count(form[0]), form[0], parts))
                text = text.replace(form[0], form[1])
            add_special = False
        else:
            text, add_special = render_prompt(
                tok, prompt, True, spec.get("tools"), spec.get("enable_thinking")
            )
        ids = tok(text, add_special_tokens=add_special)["input_ids"]
        rows.append({"index": index, "rendered": text, "ids": [int(i) for i in ids]})
    Path(spec["out"]).write_text(json.dumps(rows), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
"""
)


def video_spec(images: Sequence[Mapping[str, Any]] | None) -> dict[str, Any]:
    """The reference script's `videos`, each row's video entry or None, where any row carries a
    video (`llm_video.video_entry`); nothing for any other split, whose spec stays what it was."""
    if not any(llm_video.is_video_entry(i) for i in images or ()):
        return {}
    return {
        "videos": [
            llm_video.script_entry(i) if llm_video.is_video_entry(i) else None for i in images or ()
        ]
    }


class RenderingProbeError(RuntimeError):
    """A rendering script could not answer. A fact about the harness, not the model."""


@dataclass(frozen=True)
class RenderingMismatch:
    """One prompt the two sides did not put in front of the model identically."""

    index: int
    prompt: str
    # `ids`: the rendered id lists differ. `prefill`: they agree, and the count
    # the runtime prefilled when the prompt was sent does not. `unrendered`: the
    # runtime's rendering is empty where the reference's is not -- what the
    # binding returned through 0.18 when the template failed (0.19 raises), and also for
    # a template that renders nothing (`conversation.py`,
    # `render_message_to_string`, v0.18.0) -- not a rendering of only the
    # tokens the session adds.
    kind: str
    runtime_tokens: int
    reference_tokens: int
    first_difference: int | None
    prefill_tokens: int | None
    runtime_tail: str
    reference_tail: str
    render_error: str | None = None
    # The reference's rendering holds the prompt's text and the runtime's does
    # not: the shape of a template that reads `content` as a string on a
    # runtime that hands it a list of parts.
    prompt_missing: bool = False

    def describe(self) -> str:
        if self.kind == "prefill":
            return (
                f"prompt {self.index}: the runtime prefilled {self.prefill_tokens} tokens when it "
                f"was sent, where its rendering and the reference both have "
                f"{self.reference_tokens}"
            )
        if self.kind == "unrendered":
            if self.render_error is not None:
                return (
                    f"prompt {self.index}: the runtime could not render the prompt: "
                    f"{self.render_error}"
                )
            return f"prompt {self.index}: the runtime's rendering is empty and it reported no error"
        missing = (
            "; the runtime's rendering does not contain the prompt's text"
            if self.prompt_missing
            else ""
        )
        return (
            f"prompt {self.index}: the runtime renders {self.runtime_tokens} tokens and the "
            f"reference {self.reference_tokens}, first differing at position "
            f"{self.first_difference}{missing}"
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "prompt": self.prompt[:_TAIL],
            "kind": self.kind,
            "runtime_tokens": self.runtime_tokens,
            "reference_tokens": self.reference_tokens,
            "first_difference": self.first_difference,
            "prefill_tokens": self.prefill_tokens,
            "runtime_rendered_tail": self.runtime_tail,
            "reference_rendered_tail": self.reference_tail,
            "render_error": self.render_error,
            "prompt_missing": self.prompt_missing,
        }


@dataclass(frozen=True)
class RenderingComparison:
    """What the two renderings were found to be, over every prompt."""

    compared: int
    prefill: tuple[Mapping[str, int], ...] = ()
    # How many prompts the runtime was actually sent for prefill, which is not
    # the sample a caller asked for: the runtime script slices that sample over
    # the prompts it was given. Zero means none were sent -- a sample of zero,
    # no prompts at all, or a negative sample at least as large as the split --
    # which is not the same as a runtime that was sent prompts and answered for
    # none of them.
    prefill_sent: int = 0
    mismatches: tuple[RenderingMismatch, ...] = field(default_factory=tuple)
    # Prompts in the prefill sample the runtime script did not send because
    # their rendering was empty; not counted in `prefill_sent`.
    prefill_skipped: int = 0
    # The threads the runtime script's CPU engine used; `None` when not recorded.
    cpu_threads: devices.CpuThreads | None = None
    # Rows with a picture: the bundle's section types, read from its header
    # before anything was rendered. `None` for text.
    vision_sections: tuple[str, ...] | None = None
    # Rows with an audio clip: the same reading. `None` for text and pictures.
    audio_sections: tuple[str, ...] | None = None

    @property
    def agrees(self) -> bool:
        return not self.mismatches

    def check(self) -> Check:
        if self.vision_sections is not None and "vision_encoder" not in self.vision_sections:
            return Check.failed(
                RENDERING_CHECK,
                "the held-out rows carry pictures, and the bundle has no vision encoder (its "
                f"sections: {', '.join(self.vision_sections) or 'none read'}), so it cannot be "
                "sent one. Convert the checkpoint `tune` trained on these pictures with this "
                "litetune, which exports its vision encoder",
                observed=self.as_dict(),
            )
        missing = [
            section
            for section in llm_audio.AUDIO_SECTIONS
            if self.audio_sections is not None and section not in self.audio_sections
        ]
        if missing:
            assert self.audio_sections is not None
            return Check.failed(
                RENDERING_CHECK,
                "the held-out rows carry audio clips, and the bundle has no audio encoder: it "
                f"carries no {', '.join(missing)} (its sections: "
                f"{', '.join(self.audio_sections) or 'none read'}), so it cannot be "
                "sent one. Convert the checkpoint `tune` trained on these clips with this "
                "litetune, which exports its audio encoder",
                observed=self.as_dict(),
            )
        sampled = len(self.prefill)
        if self.agrees and self.prefill_sent and not sampled:
            # Equal ids are half of this check. The other half -- the runtime's
            # own prefill count against the reference's id count -- is what
            # catches tokens added outside the rendered text, and it is how the
            # BOS a session prepends was found. If the runtime reported no count
            # for any prompt it was sent, that half did not run, and passing here
            # would vouch for a comparison nobody made.
            return Check.unchecked(
                RENDERING_CHECK,
                f"identical token ids for all {self.compared} prompts, but the runtime reported no "
                f"prefill count for any of the {self.prefill_sent} prompts it was sent, so that "
                "half of the check did not run",
                observed=self.as_dict(),
            )
        if self.agrees and self.prefill_skipped and not self.prefill_sent:
            # An empty rendering is either a successful empty result or the
            # row form used above after the 0.19.1 to 0.21.0 binding raises, so a sample
            # that was skipped whole is a check that did not run, not one that passed.
            return Check.unchecked(
                RENDERING_CHECK,
                f"identical token ids for all {self.compared} prompts, but none of the "
                f"{self.prefill_skipped} prompts sampled for a prefill count was sent, their "
                "rendering being empty, so that half of the check did not run",
                observed=self.as_dict(),
            )
        if self.agrees:
            # `sampled` counts the prompts that answered with a count, which is
            # not the number that were sent: the runtime can leave
            # `last_prefill_token_count` unset for some of them. Naming one
            # number with the other's word is the mistake this whole check is
            # about, so say both.
            if self.prefill_sent:
                half = (
                    f"and the runtime's prefill count equal to the reference's on {sampled} of "
                    f"the {self.prefill_sent} prompts it was sent"
                )
            else:
                half = "and no prefill count asked for"
            return Check.passed(
                RENDERING_CHECK,
                f"identical token ids for all {self.compared} prompts, {half}",
                observed=self.as_dict(),
            )
        first = self.mismatches[0]
        return Check.failed(
            RENDERING_CHECK,
            f"{len(self.mismatches)} of {self.compared} prompts differ; {first.describe()}. The "
            "two sides would score different prompts, so no difference between them could be "
            f"attributed to conversion{self._lost_prompt_note()}",
            observed=self.as_dict(),
        )

    def _lost_prompt_note(self) -> str:
        """Name the one cause this check has seen lose a prompt, when it may be this.

        Measured 2026-10-08 on litert-lm 0.18.0: Qwen bundles carrying their
        checkpoint's template rendered the user's text away (Qwen3) or failed
        (Qwen2.5), because from 0.18.0 the runtime hands a template each
        message's content as a list of parts (`models._TEXT_PARTS_REASON`).
        The names litetune 0.4.0 claimed are its two Qwen patterns
        (`models.py` at v0.4.0); Qwen3-1.7B and Qwen2.5-1.5B-Instruct were
        first claimed after 0.5.1, and Qwen3-8B after 0.12.4, and ship the smaller
        sizes' templates.
        """
        lost = [m for m in self.mismatches if m.prompt_missing or m.kind == "unrendered"]
        if not lost:
            return ""
        return (
            f". On {len(lost)} of them the runtime's rendering is empty or lacks the prompt's "
            "text. One known cause: from LiteRT-LM 0.18.0 the runtime hands the bundle's "
            "template each message's content as a list of parts, and a template that reads it "
            "as a string loses the text or fails. A Qwen3 0.6B or Qwen2.5 0.5B Instruct bundle "
            "with no template of the caller's is such a bundle when litetune 0.3.0 or earlier "
            "converted it, or litetune 0.4.0 under a name 0.4.0 did not claim (it claimed only "
            "Qwen/Qwen3-0.6B, Qwen/Qwen3-0.6B-Base and Qwen/Qwen2.5-0.5B-Instruct, their local "
            "snapshots, paths ending in those names and what `tune` made from them), and a Qwen3 "
            "1.7B or Qwen2.5 1.5B Instruct bundle with no template of the caller's when litetune "
            "0.5.1 or earlier converted it, or a Qwen3 8B one when litetune 0.12.4 or earlier did "
            "(no earlier litetune claimed those names); converting "
            "it again with this litetune puts a block that reads a list of parts in front of its "
            "checkpoint's own template"
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "applied": True,
            "prompts_compared": self.compared,
            "prefill_sent": self.prefill_sent,
            "prefill_skipped": self.prefill_skipped,
            "prefill_sampled": [dict(row) for row in self.prefill],
            "runtime_cpu_threads": self.cpu_threads.as_dict() if self.cpu_threads else None,
            "vision_sections": (
                list(self.vision_sections) if self.vision_sections is not None else None
            ),
            # Only for rows with an audio clip, so a text or picture comparison
            # reads as it always did.
            **(
                {"audio_sections": list(self.audio_sections)}
                if self.audio_sections is not None
                else {}
            ),
            "mismatches": len(self.mismatches),
            # The first few, which is what a reader needs to find the cause; the
            # count above says how many there were.
            "first_mismatches": [m.as_dict() for m in self.mismatches[:5]],
        }


def _first_difference(a: Sequence[int], b: Sequence[int]) -> int | None:
    for position, (left, right) in enumerate(zip(a, b, strict=False)):
        if left != right:
            return position
    return None if len(a) == len(b) else min(len(a), len(b))


def compare_renderings(
    prompts: Sequence[str],
    runtime_rows: Sequence[Mapping[str, Any]],
    reference_rows: Sequence[Mapping[str, Any]],
    prefill_sent: int,
) -> RenderingComparison:
    """Compare what the two scripts returned. Raises if either did not cover every prompt.

    `prefill_sent` has no default on purpose. It is a statement about what the
    runtime was given, which only the caller that ran it knows; defaulting it to
    zero would let a caller that never established it record "none were sent",
    and zero also switches off the guard that refuses to pass a prefill
    comparison nobody made.
    """
    runtime = {int(row["index"]): row for row in runtime_rows}
    reference = {int(row["index"]): row for row in reference_rows}
    expected = set(range(len(prompts)))
    for side, rows in (("runtime", runtime), ("reference", reference)):
        if set(rows) != expected:
            raise RenderingProbeError(
                f"the {side} rendering script returned {len(rows)} prompts of {len(prompts)}"
            )

    mismatches: list[RenderingMismatch] = []
    prefill: list[Mapping[str, int]] = []
    for index, prompt in enumerate(prompts):
        ours, theirs = runtime[index], reference[index]
        runtime_ids = [int(i) for i in ours["ids"]]
        reference_ids = [int(i) for i in theirs["ids"]]
        sent = ours.get("prefill_tokens")
        if sent is not None:
            prefill.append(
                {
                    "index": index,
                    "prefill_tokens": int(sent),
                    "reference_tokens": len(reference_ids),
                }
            )
        ours_rendered = str(ours.get("rendered", ""))
        theirs_rendered = str(theirs.get("rendered", ""))
        render_error = ours.get("render_error")
        kind = None
        if render_error is not None or (not ours_rendered and theirs_rendered):
            kind = "unrendered"
        elif runtime_ids != reference_ids:
            kind = "ids"
        elif sent is not None and int(sent) != len(reference_ids):
            kind = "prefill"
        if kind is not None:
            text = prompt.strip()
            mismatches.append(
                RenderingMismatch(
                    index=index,
                    prompt=prompt,
                    kind=kind,
                    runtime_tokens=len(runtime_ids),
                    reference_tokens=len(reference_ids),
                    first_difference=_first_difference(runtime_ids, reference_ids),
                    prefill_tokens=None if sent is None else int(sent),
                    runtime_tail=ours_rendered[-_TAIL:],
                    reference_tail=theirs_rendered[-_TAIL:],
                    render_error=str(render_error) if render_error is not None else None,
                    prompt_missing=kind == "ids"
                    and bool(text)
                    and text in theirs_rendered
                    and text not in ours_rendered,
                )
            )
    return RenderingComparison(
        compared=len(prompts),
        prefill=tuple(prefill),
        prefill_sent=prefill_sent,
        mismatches=tuple(mismatches),
        prefill_skipped=sum(1 for row in runtime_rows if row.get("prefill_skipped")),
    )


class RenderingObserver(Protocol):
    """Anything that can say how both sides render a set of prompts."""

    def observe(
        self, prompts: Sequence[str], events: EventStream | None = None
    ) -> RenderingComparison: ...


@dataclass
class RenderingProbe:
    """The real observer: one script in the runtime's environment, one in the reference's."""

    model: Path
    reference: str
    # The declarations both sides render, as parsed JSON: the scripts run in
    # environments that cannot read the caller's file. The check is only
    # meaningful when both sides are asked for the same thing, so one field
    # feeds both scripts.
    declarations: list | None = None
    # The template's `enable_thinking` on both sides, where the family's rule sets
    # it (`models.ModelRules.enable_thinking`); `None` hands nothing.
    enable_thinking: bool | None = None
    prefill_sample: int = DEFAULT_PREFILL_SAMPLE
    runtime_env: envs.StageEnv = envs.RUNTIME
    reference_env: envs.StageEnv = envs.TRAIN
    auto_provision: bool = True
    timeout_s: int = 1800
    # Rows with a picture: each prompt's picture as `{"path", "sha256"}`, and
    # the bundle template the reference renders them with. Then the runtime is
    # sent each prompt with its picture's bytes and asked only to render it --
    # no prefill count is taken, the picture's soft tokens being the runtime's
    # own -- and the reference's tokenizer renders the same turn, the image
    # placeholder one token on both sides. `None` for text.
    images: tuple[Mapping[str, str], ...] | None = None
    template: str | None = None
    # Rows with an audio clip, as pictures: each prompt's clip as `{"path",
    # "sha256"}`, sent as its bytes after the text and only rendered, and the
    # reference's tokenizer rendering the same turn with `template`, the audio
    # placeholder one token on both sides. The bundle must carry
    # every `llm_audio.AUDIO_SECTIONS`. `None` for text and pictures.
    audio: tuple[Mapping[str, str], ...] | None = None
    # A LoRA file for `model`, a base with slots, and their rank (`verify --lora-file`):
    # the prompts the sample sends are answered as the candidate answers them, with
    # the file, so the prefill they report is the candidate's.
    lora_file: Path | None = None
    lora_rank: int | None = None
    # Text rows: the chat template the reference's tokenizer renders with in place of
    # the checkpoint's own, where the bundle carries another (`verify._bundle_chat_template`).
    # `None` keeps the checkpoint's own.
    chat_template: str | None = None

    def observe(
        self, prompts: Sequence[str], events: EventStream | None = None
    ) -> RenderingComparison:
        # Always the CPU, which `verify --backend gpu` does not change.
        threads = devices.runtime_cpu_threads(None)
        pictures = self.images is not None
        clips = self.audio is not None
        runtime_spec: dict[str, Any] = {
            "model": str(self.model),
            "prompts": list(prompts),
            "prefill_sample": 0 if pictures or clips else self.prefill_sample,
            "tools": self.declarations,
            **(
                {"enable_thinking": self.enable_thinking}
                if self.enable_thinking is not None
                else {}
            ),
            "thread_count": threads.used,
            **lora_spec(self.lora_file, self.lora_rank),
        }
        if pictures:
            runtime_spec["images"] = [llm_video.script_entry(i) for i in self.images or ()]
        elif clips:
            runtime_spec["audio"] = [
                {"path": str(c["path"]), "sha256": str(c["sha256"])} for c in self.audio or ()
            ]
            runtime_spec["audio_sections"] = list(llm_audio.AUDIO_SECTIONS)
        runtime_rows, sections = self._run(
            self.runtime_env, _RUNTIME_SCRIPT, runtime_spec, events, sections=pictures or clips
        )
        found = tuple(sections) if sections is not None else None
        vision = found if pictures else None
        audio = found if clips and not pictures else None
        if vision is not None and "vision_encoder" not in vision:
            return RenderingComparison(
                compared=0, prefill_sent=0, cpu_threads=threads, vision_sections=vision
            )
        if audio is not None and any(s not in audio for s in llm_audio.AUDIO_SECTIONS):
            return RenderingComparison(
                compared=0, prefill_sent=0, cpu_threads=threads, audio_sections=audio
            )
        reference_rows, _ = self._run(
            self.reference_env,
            _REFERENCE_SCRIPT,
            {
                "model": self.reference,
                "prompts": list(prompts),
                "tools": self.declarations,
                **(
                    {"enable_thinking": self.enable_thinking}
                    if self.enable_thinking is not None
                    else {}
                ),
                **({"template": self.template} if pictures or clips else {}),
                **({"media": "audio"} if clips and not pictures else {}),
                **({"chat_template": self.chat_template} if self.chat_template else {}),
                **video_spec(self.images),
            },
            events,
        )
        # What the runtime script's own slice sends, not the sample asked for:
        # it prefills `rows[: prefill_sample]` over one row per prompt, so
        # slicing the prompts the same way answers it for every value the field
        # can hold -- a sample larger than the split, zero, a negative one --
        # instead of restating the configured number as a fact about what the
        # runtime was given. Less the rows it skipped because they did not render.
        skipped = {int(row["index"]) for row in runtime_rows if row.get("prefill_skipped")}
        sample = int(runtime_spec["prefill_sample"])
        sent = [i for i in range(len(prompts))[:sample] if i not in skipped]
        compared = compare_renderings(prompts, runtime_rows, reference_rows, prefill_sent=len(sent))
        return replace(compared, cpu_threads=threads, vision_sections=vision, audio_sections=audio)

    def _run(
        self,
        env: envs.StageEnv,
        source: str,
        spec: dict[str, Any],
        events: EventStream | None,
        sections: bool = False,
    ) -> tuple[list[dict[str, Any]], list[str] | None]:
        """The script's rows, and with `sections` the section types it read from the bundle."""
        if self.auto_provision:
            env.provision(events=events)
        with tempfile.TemporaryDirectory(prefix="litetune-render-") as tmp:
            work = Path(tmp)
            script = work / "render.py"
            script.write_text(source, encoding="utf-8")
            out = work / "rows.json"
            found = work / "sections.json"
            spec_path = work / "spec.json"
            extra: dict[str, Any] = {"sections_out": str(found)} if sections else {}
            # Always the CPU here: the verify run's cache folder, never the default beside
            # the model (`evaluate.cpu_engine_cache`).
            extra["cache_dir"] = cpu_cache_dir()
            spec_path.write_text(json.dumps({**spec, **extra, "out": str(out)}), encoding="utf-8")
            try:
                proc = env.run(["python", str(script), str(spec_path)], timeout=self.timeout_s)
            except subprocess.TimeoutExpired:
                raise RenderingProbeError(
                    f"the rendering script in {env.name!r} gave no result after {self.timeout_s}s"
                ) from None
            reading = read_returncode(proc.returncode)
            if proc.returncode != 0 or not out.is_file():
                raise RenderingProbeError(
                    f"the rendering script in {env.name!r} {reading.describe('the model')}: "
                    f"{(proc.stderr or '').strip()[-300:] or 'no stderr'}"
                )
            rows = json.loads(out.read_text(encoding="utf-8"))
            types = None
            if sections:
                if not found.is_file():
                    raise RenderingProbeError(
                        f"the rendering script in {env.name!r} did not say which sections the "
                        "bundle carries"
                    )
                types = json.loads(found.read_text(encoding="utf-8"))
                if not isinstance(types, list):
                    raise RenderingProbeError(
                        f"the rendering script in {env.name!r} wrote no section list"
                    )
        if not isinstance(rows, list):
            raise RenderingProbeError(f"the rendering script in {env.name!r} wrote no row list")
        return rows, types
