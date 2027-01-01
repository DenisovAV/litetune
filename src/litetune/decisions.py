"""The decision a model is trained to make by option scoring, and the text it is asked in.

A decision model is an ordinary chat model, trained to answer a question about a
state with the id of one of the listed options. flutter_edge_ai's
`InferenceModel.createDecider` (2.9.6, experimental) does not let it generate: it
renders the same prompt and scores each option's log-probability through the
engine. So the prompt is a contract between two renderers, this one and
flutter_edge_ai's (`DecisionSection.render`), and the golden strings in
`tests/fixtures/decision-contract-v1.json` pin it for both.

**Contract version 1** is the text the option-scoring measurement of
2026-10-15 trained and scored, on four models on three tasks (6 to 151 options). It is the
content of one user message, which the model's own chat template renders:

    <state>

    Question: <question>
    Options:
    - <id>: <description>
    - <id>
    Answer with the id of one option.

An option with a description is `- <id>: <description>`, one without is
`- <id>`, in the order given, and the `none_option` comes last. The completion
is the id alone; `tune` closes the turn with the template's end of turn.
`render` reproduces all 74,489 prompts and answers of that measurement byte for
byte, rendered from the datasets' own text, and the fixture's measured cases
were taken from them. A change to this text is a new contract
version: models trained on the old text keep the old one.

**Three question types**, as Jev answers them. A Choice question picks one of
its options. A Noul question has the options `no` and `yes`, in that order, and
its answer is P(yes). A Score question lists its levels lowest first; a level's
id is its index as a string and the text given is its description, which Jev's
Score answer returns as its legend. Option scoring has measured Choice on
several tasks; how far it has measured Noul and Score is `TYPE_MEASURED`.

**The record.** `canonical_text` is what `prepare` writes to `decision.json`
and what `read_questions` reads back to the same decision, so a later stage
works from the decision the split was rendered with, including one inferred
from the labels.

A leaf module, like `declarations`: any stage may import it without a cycle.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from litetune import jsonfile
from litetune.prompt_mode import TURN_MARKERS
from litetune.storage import hash_bytes

CONTRACT_VERSION = 1

QUESTION_TYPES = ("choice", "noul", "score")

# The prompt lists `no` then `yes`, as trained; another order is not measured.
# The answer is P(yes), read by id.
NOUL_IDS = ("no", "yes")

# How far option scoring has trained and measured each type but `choice`,
# which it has on several tasks: irony and SST-2 as `noul`, SST-5 as `score`
# (MEASUREMENTS.md, "Decisions"). `prepare` and `verify` carry it as a
# limitation.
TYPE_MEASURED = {
    "noul": "on two",
    "score": "on one only",
}

ANSWER_LINE = "Answer with the id of one option."

# The question a split is rendered with when no `--questions` names one. The
# measurement always asked a task-specific question, so this one is not
# measured, and `prepare` says so.
GENERIC_QUESTION = "Which option applies?"

# Text that a template or a tokenizer reads as structure rather than as words:
# the turn markers `prompt_mode` recognises, and each family's own control
# tokens, for every family with a rule in `models.RULES`. A state or an option
# carrying one would close the user turn early in one renderer and not in the
# other, or reach the model as a control token rather than as the text written.
# One list for every family: a split is rendered before the model is fixed
# (`prepare` without --base-model), and a decision moves between models.
#
# An entry is a string that is one reserved (added) token in some family's
# tokenizer, so typed text becomes that token: turn and role markers, BOS, EOS,
# padding and unknown, thinking, tools, media, code infill and Qwen's grounding
# markers. Some also occur in plain text or code (`<tools>`, `<img>`), and a
# state holding one is refused all the same.
#
# Not every added token is listed. Left out, each an added token in the
# tokenizer named: ordinary words (LFM2's `Mathias` and `python`), runs of
# newlines or spaces and `<mask>` (Gemma 3); tags that also occur in plain text
# or code (InternVL3's `<ref>`, `<box>` and `<quad>` pairs, MiniCPM5's
# `<function`, `<param`, `<arguments>` and `<parameters>`, Granite 4.1's
# `<schema>` and `<documents>`); switches written as words (MiniCPM5's `/think`
# and `/no_think`, Granite 4.1's `<think_on>` and `<think_off>`); Qwen 3.5's
# audio and speech tokens (`<|audio_start|>`, `<|audio_end|>`, `<|audio_pad|>`,
# `<tts_pad>`, `<tts_text_bos>`, `<tts_text_eod>`, `<tts_text_bos_single>`);
# LFM2's `<|cot_start|>`, `<|review_start|>` and `<|file_start|>` and their
# ends, and LFM2.5's `<|audio_start|>`, `<|text_start|>`, `<|mixed_start|>`,
# `<|img_thumbnail|>` and `<|image_split|>`; SmolVLM2's code-corpus tokens
# (`<repo_name>`, `<file_sep>`, `<issue_start>`, `<jupyter_code>` and the like);
# Llama 3.1's `<|finetune_right_pad_id|>`, its `pad_token`; unused or reserved
# slots; numbered image-grid tokens (SmolVLM2's `<row_1_col_1>`, LFM2.5-VL's
# `<|img_row_1_col_1|>`). The tokenizers read: Qwen/Qwen3.5-0.8B at 2fc0636,
# LiquidAI/LFM2-700M at 86f49fc, LFM2.5-350M at 9921cd4, LFM2.5-VL-450M at
# fc6221c, ibm-granite/granite-4.1-3b at c065040, openbmb/MiniCPM5-1B at
# 87179e5, HuggingFaceTB/SmolVLM2-500M-Video-Instruct at 4cde9d2,
# OpenGVLab/InternVL3-1B-hf at 014c058, google/gemma-3-270m-it at ac82b4e and
# unsloth/Llama-3.1-8B-Instruct at 4699cc7.
#
# This is the fallback. Where a tokenizer is in hand, `prepare --tokenizer`
# refuses that tokenizer's own special tokens too (`prepare.refuse_tokenizer_specials`),
# which is authoritative: a tokenizer has specials no hand list holds. `tune`'s
# own check, `verify` and a `prepare` without --tokenizer have only this list.
#
# Gemma 3 and FunctionGemma:
# `<end_of_turn>`, `<bos>`, `<eos>`, `<pad>`.
# ChatML, which Qwen 2.5, Qwen 3, Qwen 3.5 and MiniCPM5 close turns with:
# `<|im_start|>` (in `TURN_MARKERS`) and `<|im_end|>`, in each of their
# templates under tests/fixtures; `<|endoftext|>` is the Qwen tokenizers'
# `pad_token` (`metrics.TERMINATORS` lists it too).
# Qwen 3, Qwen 3.5 and MiniCPM5 templates write reasoning between `<think>`
# and `</think>` (tests/fixtures/qwen3-0.6b-c1899de.chat_template.jinja,
# qwen3.5-0.8b-2fc0636, minicpm5-1b-87179e5).
# Granite 4.1: `<|start_of_role|>`, `<|end_of_role|>` and `<|end_of_text|>`,
# its BOS and EOS (tests/fixtures/granite-4.1-3b-c065040.chat_template.jinja;
# `models.RULES`, the granite-4.1 rule).
# MiniCPM5: `<s>` and `</s>`, its tokenizer's `bos_token` and `eos_token`
# (openbmb/MiniCPM5-1B's tokenizer_config.json at 87179e5, read 2026-10-20);
# its template prints the `bos_token` first
# (tests/fixtures/minicpm5-1b-87179e5.chat_template.jinja).
# Gemma 4: `<|turn>` (in `TURN_MARKERS`) and `<turn|>`, which closes its turn
# (`models._gemma4`'s stop tokens).
# LFM2.5: ChatML's markers, `<think>` and `</think>`, and `<|startoftext|>`, its
# BOS, which its template prints first, and `<|tool_call_start|>` and
# `<|tool_call_end|>`, around a call (tests/fixtures/lfm2.5-350m-9921cd4.chat_template.jinja;
# LiquidAI/LFM2.5-350M's tokenizer_config.json at 9921cd4d names the BOS).
# LFM2 and LFM2.5-1.2B-JP-202606: `<|tool_list_start|>` and `<|tool_list_end|>`
# around the list of tools, and `<|tool_response_start|>` and `<|tool_response_end|>`
# around a tool's reply (tests/fixtures/lfm2-700m-86f49fc.chat_template.jinja,
# lfm2.5-1.2b-jp-202606-52b8b44).
# Llama 3: `<|start_header_id|>` (in `TURN_MARKERS`) opens a role that
# `<|end_header_id|>` closes (`prompt_mode`'s rule for that marker), and
# `<|eot_id|>` closes its turn (`metrics.TERMINATORS`); `<|begin_of_text|>`, its
# `bos_token`, and `<|eom_id|>`. All four are special tokens in
# unsloth/Llama-3.1-8B-Instruct's tokenizer.json at 4699cc7, whose template
# writes `<|start_header_id|>`, `<|end_header_id|>`, `<|eot_id|>` and `<|eom_id|>`.
# Qwen 2.5, Qwen 3, Qwen 3.5, MiniCPM5 and Granite 4.1: `<tool_call>` and
# `</tool_call>` around a call, `<tool_response>` and `</tool_response>` around a
# tool's reply. All four are added tokens in the tokenizer_config.json of
# Qwen/Qwen3-0.6B at c1899de, Qwen/Qwen3.5-0.8B at 2fc0636, openbmb/MiniCPM5-1B at
# 87179e5 and ibm-granite/granite-4.1-3b at c065040; Qwen/Qwen2.5-0.5B-Instruct's at
# 7ae5576 has the call pair only, and its template writes the reply pair as text.
# The Qwen and Granite templates write all four
# (tests/fixtures/qwen2.5-0.5b-instruct-7ae5576.chat_template.jinja, qwen3-0.6b-c1899de,
# qwen3.5-0.8b-2fc0636, granite-4.1-3b-c065040); MiniCPM5's writes the reply pair
# and a call as `<function` (minicpm5-1b-87179e5).
# Qwen 2.5, Qwen 3 and Qwen 3.5: `<|object_ref_start|>`, `<|object_ref_end|>`,
# `<|box_start|>`, `<|box_end|>`, `<|quad_start|>`, `<|quad_end|>`,
# `<|vision_start|>`, `<|vision_end|>`, `<|vision_pad|>`, `<|image_pad|>`,
# `<|video_pad|>`, `<|fim_prefix|>`, `<|fim_middle|>`, `<|fim_suffix|>`,
# `<|fim_pad|>`, `<|repo_name|>` and `<|file_sep|>`, added tokens in the
# tokenizer_config.json of Qwen/Qwen2.5-0.5B-Instruct at 7ae5576, Qwen/Qwen3-0.6B
# at c1899de and Qwen/Qwen3.5-0.8B at 2fc0636; the Qwen 3.5 template prints
# `<|vision_start|>`, `<|vision_end|>`, `<|image_pad|>` and `<|video_pad|>`
# (tests/fixtures/qwen3.5-0.8b-2fc0636.chat_template.jinja).
# MiniCPM5: `<|im_sep|>`, `<|thought_begin|>`, `<|thought_end|>`, `<|tool_call|>`,
# `<|execute_start|>` and `<|execute_end|>`, with `<|fim_prefix|>`,
# `<|fim_middle|>` and `<|fim_suffix|>` (openbmb/MiniCPM5-1B's
# tokenizer_config.json at 87179e5).
# Granite 4.1: `<|pad|>` and `<|unk|>`, its `pad_token` and `unk_token`,
# `<|start_of_plugin|>`, `<|end_of_plugin|>`, `<|filename|>` and `<|reponame|>`,
# with the four `<|fim_...|>` tokens Qwen has (ibm-granite/granite-4.1-3b's
# tokenizer_config.json at c065040).
# LFM2 and LFM2.5: `<|pad|>`, LFM2-700M's `pad_token`, and `<|fim_pre|>`,
# `<|fim_mid|>` and `<|fim_suf|>` (the tokenizer_config.json of
# LiquidAI/LFM2-700M at 86f49fc and LiquidAI/LFM2.5-350M at 9921cd4).
# FunctionGemma: `<start_function_declaration>`, `<end_function_declaration>`,
# `<start_function_call>`, `<end_function_call>`, `<start_function_response>` and
# `<end_function_response>` (src/litetune/templates/functiongemma.jinja), and
# `<start_receiver>` and `<end_receiver>` (google/functiongemma-270m-it's
# tokenizer_config.json at 39eccb0).
# Gemma 3: `<end_of_image>`, its `eoi_token`, closing the picture its `boi_token`
# `<start_of_image>` opens (google/gemma-3-270m-it's tokenizer_config.json at ac82b4e).
# Gemma 4: `<|channel>` and `<channel|>`, `<|tool_call>` and `<tool_call|>`,
# `<|tool_response>` and `<tool_response|>`, `<|tool>` and `<tool|>`, `<|think|>`,
# `<|image|>`, `<|audio|>`, `<|video|>` and `<|"|>`, which its templates print
# (tests/fixtures/gemma-4-e2b-it-3e22461.chat_template.jinja, gemma-4-31b-it-842da37);
# `<|image>` and `<image|>`, `<|audio>` and `<audio|>`, the markers around a
# picture and a clip (`llm_images.START_OF_IMAGE`, `llm_audio.START_OF_AUDIO`
# and their ends, from google/gemma-4-E2B-it's tokenizer_config.json at 3e22461f).
# SmolVLM2: `<end_of_utterance>`, its `eos_token`, which closes a turn
# (tests/fixtures/smolvlm2-500m-4cde9d2.chat_template.jinja); `<image>`, its
# `image_token`, and `<fake_token_around_image>` and `<global-img>`, its
# `fake_image_token` and `global_image_token`, around a picture
# (HuggingFaceTB/SmolVLM2-500M-Video-Instruct's tokenizer_config.json at 4cde9d2;
# `llm_images`' SmolVLM2 markers).
# LFM2.5-VL: `<|image_start|>` and `<|image_end|>`, its `image_start_token` and
# `image_end_token`, around a picture whose `image_token` is `<image>`
# (LiquidAI/LFM2.5-VL-450M's tokenizer_config.json at fc6221c;
# tests/fixtures/lfm2.5-vl-450m-fc6221c.chat_template.jinja writes `<image>`).
# MiniCPM5 and Granite 4.1: `<tools>` and `</tools>` around the list of tools,
# special tokens in openbmb/MiniCPM5-1B's tokenizer_config.json at 87179e5 and
# ibm-granite/granite-4.1-3b's at c065040, which their templates write
# (tests/fixtures/minicpm5-1b-87179e5.chat_template.jinja, granite-4.1-3b-c065040).
# InternVL3: `<img>` and `</img>`, `<IMG_CONTEXT>` and `<video>`, its
# `start_image_token`, `end_image_token`, `context_image_token` and
# `video_token` (OpenGVLab/InternVL3-1B-hf's tokenizer_config.json at 014c058;
# tests/fixtures/internvl3-1b-hf-014c058.chat_template.jinja writes the last two).
# Llama 3: `<|python_tag|>`, which its template writes before a built-in tool call
# (unsloth/Llama-3.1-8B-Instruct's tokenizer.json and tokenizer_config.json at
# 4699cc7).
# FunctionGemma: `<escape>`, an added token its template writes around a string
# (google/functiongemma-270m-it's tokenizer_config.json and chat_template.jinja
# at 39eccb0).
# Gemma 3: `<image_soft_token>`, its `image_token` (google/gemma-3-270m-it's
# tokenizer_config.json at ac82b4e).
# Gemma 3, FunctionGemma and MiniCPM5: `<unk>`, their `unk_token`
# (the tokenizer_config.json of google/gemma-3-270m-it at ac82b4e,
# google/functiongemma-270m-it at 39eccb0 and openbmb/MiniCPM5-1B at 87179e5).
#
# tests/fixtures/decision-control-text-v1.json holds this list in this order,
# for an implementation outside litetune to compare with.
CONTROL_TEXT = tuple(
    dict.fromkeys(
        (
            *TURN_MARKERS,
            "<end_of_turn>",
            "<bos>",
            "<eos>",
            "<pad>",
            "<|im_end|>",
            "<|endoftext|>",
            "<think>",
            "</think>",
            "<|start_of_role|>",
            "<|end_of_role|>",
            "<|end_of_text|>",
            "<s>",
            "</s>",
            "<turn|>",
            "<|startoftext|>",
            "<|tool_call_start|>",
            "<|tool_call_end|>",
            "<|tool_list_start|>",
            "<|tool_list_end|>",
            "<|tool_response_start|>",
            "<|tool_response_end|>",
            "<|eot_id|>",
            "<|end_header_id|>",
            "<|begin_of_text|>",
            "<|eom_id|>",
            "<tool_call>",
            "</tool_call>",
            "<tool_response>",
            "</tool_response>",
            "<|object_ref_start|>",
            "<|object_ref_end|>",
            "<|box_start|>",
            "<|box_end|>",
            "<|quad_start|>",
            "<|quad_end|>",
            "<|vision_start|>",
            "<|vision_end|>",
            "<|vision_pad|>",
            "<|image_pad|>",
            "<|video_pad|>",
            "<|fim_prefix|>",
            "<|fim_middle|>",
            "<|fim_suffix|>",
            "<|fim_pad|>",
            "<|repo_name|>",
            "<|file_sep|>",
            "<|im_sep|>",
            "<|thought_begin|>",
            "<|thought_end|>",
            "<|tool_call|>",
            "<|execute_start|>",
            "<|execute_end|>",
            "<|pad|>",
            "<|unk|>",
            "<|start_of_plugin|>",
            "<|end_of_plugin|>",
            "<|filename|>",
            "<|reponame|>",
            "<|fim_pre|>",
            "<|fim_mid|>",
            "<|fim_suf|>",
            "<start_function_declaration>",
            "<end_function_declaration>",
            "<start_function_call>",
            "<end_function_call>",
            "<start_function_response>",
            "<end_function_response>",
            "<start_receiver>",
            "<end_receiver>",
            "<end_of_image>",
            "<|channel>",
            "<channel|>",
            "<|tool_call>",
            "<tool_call|>",
            "<|tool_response>",
            "<tool_response|>",
            "<|tool>",
            "<tool|>",
            "<|think|>",
            "<|image>",
            "<image|>",
            "<|image|>",
            "<|audio>",
            "<audio|>",
            "<|audio|>",
            "<|video|>",
            '<|"|>',
            "<end_of_utterance>",
            "<|image_start|>",
            "<|image_end|>",
            "<tools>",
            "</tools>",
            "<img>",
            "</img>",
            "<IMG_CONTEXT>",
            "<|python_tag|>",
            "<image>",
            "<video>",
            "<fake_token_around_image>",
            "<global-img>",
            "<escape>",
            "<image_soft_token>",
            "<unk>",
        )
    )
)

# The keys a decision has: in `--questions`, in `decision.json`, in the checkpoint's
# record, and first in the bundle's section, which adds how the options were scored.
CONTRACT_KEYS = frozenset(
    {"contract_version", "type", "question", "options", "none_option", "mirror"}
)
_KEYS = CONTRACT_KEYS


class DecisionError(ValueError):
    """A decision or a row that cannot be rendered. Names the file or row and the field."""


# The characters, besides \\n and \\r, on which `str.splitlines()` splits; a reader
# of the prompt that splits lines this way would see another option.
_LINE_BREAKS = frozenset("\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029")

# The byte-order mark: Dart's `String.trim()` takes it off (sdk/lib/core/string.dart)
# and Python's `str.strip()` does not.
_BYTE_ORDER_MARK = "\ufeff"


def _id_text(value: object, what: str, where: str) -> str:
    """An option id: one line of text, and no ': ' in it.

    The prompt lists an option as `- <id>: <description>`, so `- a: b` reads the
    same as option `a` described as `b`. Every id the prompt lists is one: the
    options, the `none_option`, and labels a split's question is inferred from.
    """
    option_id = _line_text(value, what, where)
    if ": " in option_id:
        raise DecisionError(
            f"{where}: {what} {option_id!r} contains ': '. The line '- {option_id}' would read "
            "the same as an option with the text before it as its id and the rest as its "
            "description"
        )
    return option_id


def control_text_in(text: str) -> str | None:
    """The first control-token string `text` contains, or `None`."""
    return next((marker for marker in CONTROL_TEXT if marker in text), None)


def _line_text(value: object, what: str, where: str) -> str:
    """A non-empty string on one line, without control text, as written."""
    if not isinstance(value, str):
        raise DecisionError(f"{where}: {what} must be a string, got {json.dumps(value)}")
    if not value.strip():
        raise DecisionError(f"{where}: {what} is empty")
    if "\n" in value or "\r" in value or _LINE_BREAKS.intersection(value):
        raise DecisionError(
            f"{where}: {what} {value!r} spans more than one line. The prompt lists one option "
            "per line, so a line break inside one is read as another option"
        )
    for char in value:
        if "\ud800" <= char <= "\udfff":
            raise DecisionError(
                f"{where}: {what} {value!r} contains the lone surrogate U+{ord(char):04X}, "
                "which is not text and cannot be encoded"
            )
        if ord(char) < 0x20 and char != "\t":
            raise DecisionError(
                f"{where}: {what} {value!r} contains the control character U+{ord(char):04X}. "
                "Only a tab is allowed besides printable text"
            )
    if value != value.strip():
        raise DecisionError(
            f"{where}: {what} {value!r} starts or ends with whitespace. It is written into the "
            "prompt as given, and an application listing it trimmed would send another prompt"
        )
    if value.startswith(_BYTE_ORDER_MARK) or value.endswith(_BYTE_ORDER_MARK):
        raise DecisionError(
            f"{where}: {what} {value!r} starts or ends with U+FEFF, a byte-order mark, which an "
            "application written in Dart trims off; remove it"
        )
    marker = control_text_in(value)
    if marker is not None:
        raise DecisionError(
            f"{where}: {what} {value!r} contains {marker!r}, a control token of a model family "
            "litetune supports. Decisions reserve this text for every model family, whichever one "
            "you tune; remove or rewrite it"
        )
    return value


@dataclass(frozen=True)
class Option:
    id: str
    description: str | None = None

    def line(self) -> str:
        if self.description is None:
            return f"- {self.id}"
        return f"- {self.id}: {self.description}"

    def as_dict(self) -> dict[str, str]:
        if self.description is None:
            return {"id": self.id}
        return {"id": self.id, "description": self.description}


@dataclass(frozen=True)
class Decision:
    """One question with its options, as a model is trained and asked it.

    `options` are the ones given, in order. `listed` adds the `none_option`
    last: the order the prompt shows. The application passes `options` only, in
    any order; the renderer lists them in this order and adds the `none_option`
    itself.
    """

    type: str
    question: str
    options: tuple[Option, ...]
    none_option: str | None = None
    # A choice question about pictures only (`prepare` refuses it on text): `None`,
    # no mirrored copies; otherwise every training picture also trains as its
    # horizontal mirror, the options in a pair exchanged on the copy -- `()`
    # flips without exchanging. Absent from `as_dict` when `None`, so a decision
    # without it keeps the text and digest it had before the field existed.
    mirror: tuple[tuple[str, str], ...] | None = None

    @property
    def listed(self) -> tuple[Option, ...]:
        if self.none_option is None:
            return self.options
        return (*self.options, Option(self.none_option))

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(option.id for option in self.listed)

    def render(self, state: str) -> str:
        """The user message for `state`: contract version 1, byte for byte."""
        lines = "\n".join(option.line() for option in self.listed)
        return f"{state}\n\nQuestion: {self.question}\nOptions:\n{lines}\n{ANSWER_LINE}"

    def answer_for(self, label: str | None, where: str) -> str:
        """The id a row with `label` is trained to answer.

        `None` is a row outside every option, trained as the `none_option`; a
        decision without one refuses it rather than inventing an answer.
        """
        if label is None:
            if self.none_option is None:
                raise DecisionError(
                    f"{where}: the label is null, which marks a row outside every option, and "
                    "the decision declares no none_option to train it as. Add one to "
                    "--questions, or drop the row"
                )
            return self.none_option
        if label not in self.ids:
            raise DecisionError(
                f"{where}: the label {label!r} is not one of the options "
                f"({_listing(self.ids)}). Training it would teach an answer the prompt never "
                "offers"
            )
        return label

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "contract_version": CONTRACT_VERSION,
            "type": self.type,
            "question": self.question,
            "options": [option.as_dict() for option in self.options],
            "none_option": self.none_option,
        }
        if self.mirror is not None:
            out["mirror"] = [list(pair) for pair in self.mirror]
        return out

    def canonical_text(self) -> str:
        """What `decision.json` holds. `read_questions` reads it back to this decision."""
        return json.dumps(self.as_dict(), ensure_ascii=False, indent=2) + "\n"

    def digest(self) -> str:
        return hash_bytes(self.canonical_text().encode("utf-8"))


def _listing(ids: Iterable[str], limit: int = 12) -> str:
    shown = list(ids)
    head = ", ".join(repr(i) for i in shown[:limit])
    return head + (f" and {len(shown) - limit} more" if len(shown) > limit else "")


def _options(raw: object, kind: str, where: str) -> tuple[Option, ...]:
    if not isinstance(raw, list):
        raise DecisionError(f"{where}: 'options' must be a list, got {json.dumps(raw)}")
    options: list[Option] = []
    for i, entry in enumerate(raw):
        at = f"{where}: options[{i}]"
        if kind == "score" and isinstance(entry, str):
            # A level given as its text alone: the id is its place, lowest first.
            options.append(Option(str(i), _line_text(entry, "the level", at)))
            continue
        if not isinstance(entry, dict):
            raise DecisionError(f"{at} must be an object with an 'id', got {json.dumps(entry)}")
        unknown = sorted(set(entry) - {"id", "description"})
        if unknown:
            raise DecisionError(f"{at} has keys this contract does not read: {unknown}")
        if "id" not in entry:
            raise DecisionError(f"{at} has no 'id'")
        option_id = _id_text(entry["id"], "the id", at)
        description = entry.get("description")
        if description is not None:
            description = _line_text(description, "the description", at)
        options.append(Option(option_id, description))
    return tuple(options)


def _mirror(
    raw: object, kind: str, options: tuple[Option, ...], where: str
) -> tuple[tuple[str, str], ...]:
    """`mirror`: a list of option-id pairs, each option in at most one, none with itself."""
    if kind != "choice":
        raise DecisionError(
            f"{where}: a {kind} question has no mirror. Mirrored training copies are for a "
            "choice question about pictures"
        )
    if not isinstance(raw, list) or not all(
        isinstance(pair, list) and len(pair) == 2 and all(isinstance(i, str) for i in pair)
        for pair in raw
    ):
        raise DecisionError(
            f'{where}: \'mirror\' must be a list of option-id pairs, e.g. [["left", "right"]], '
            f"or [] to flip without exchanging; got {json.dumps(raw)}"
        )
    ids = [option.id for option in options]
    seen: set[str] = set()
    for a, b in raw:
        for option_id in (a, b):
            if option_id not in ids:
                raise DecisionError(
                    f"{where}: mirror names {option_id!r}, which is not one of the options "
                    f"({_listing(ids)})"
                )
        if a == b:
            raise DecisionError(f"{where}: mirror pairs {a!r} with itself")
        for option_id in (a, b):
            if option_id in seen:
                raise DecisionError(
                    f"{where}: mirror names {option_id!r} in two pairs; an option has one mirror "
                    "image"
                )
            seen.add(option_id)
    return tuple((a, b) for a, b in raw)


def decision_from(obj: object, where: str) -> Decision:
    """A decision from the parsed `--questions` object. Raises `DecisionError` naming the field."""
    if not isinstance(obj, dict):
        raise DecisionError(f"{where}: expected an object with a 'question', got {json.dumps(obj)}")
    unknown = sorted(set(obj) - _KEYS)
    if unknown:
        raise DecisionError(
            f"{where}: keys this contract does not read: {unknown}. It reads "
            f"{sorted(_KEYS)}; one question per model"
        )
    version = obj.get("contract_version", CONTRACT_VERSION)
    # `type is int` refuses true, which equals 1, and 1.0.
    if type(version) is not int or version != CONTRACT_VERSION:
        raise DecisionError(
            f"{where}: contract_version {json.dumps(version)} is not one this litetune renders; "
            f"it renders version {CONTRACT_VERSION}"
        )
    kind = obj.get("type", "choice")
    if kind not in QUESTION_TYPES:
        raise DecisionError(
            f"{where}: type {json.dumps(kind)} is not one of {list(QUESTION_TYPES)}"
        )
    if "question" not in obj:
        raise DecisionError(f"{where}: no 'question'")
    question = _line_text(obj["question"], "the question", where)
    none_option = obj.get("none_option")
    if none_option is not None:
        if kind != "choice":
            raise DecisionError(
                f"{where}: a {kind} question has no none_option. Only a Choice answer abstains"
            )
        none_option = _id_text(none_option, "the none_option", where)

    if kind == "noul":
        options = (
            _options(obj["options"], kind, where)
            if "options" in obj
            else tuple(Option(i) for i in NOUL_IDS)
        )
        if tuple(o.id for o in options) != NOUL_IDS:
            raise DecisionError(
                f"{where}: a noul question's options are {list(NOUL_IDS)}, in that order; got "
                f"{[o.id for o in options]}. The prompt lists them in this order, as trained "
                "(another order is not measured), and the answer is P(yes), read by id"
            )
    else:
        if "options" not in obj:
            raise DecisionError(f"{where}: a {kind} question needs 'options'")
        options = _options(obj["options"], kind, where)
        if kind == "score":
            levels = [o.id for o in options]
            if levels != [str(i) for i in range(len(options))]:
                raise DecisionError(
                    f"{where}: a score question's level ids are '0', '1', … lowest first; got "
                    f"{levels}"
                )
            missing = [o.id for o in options if o.description is None]
            if missing:
                raise DecisionError(
                    f"{where}: score levels {missing} have no text. A level's text is the "
                    "legend the answer returns"
                )

    mirror = _mirror(obj["mirror"], kind, options, where) if "mirror" in obj else None
    decision = Decision(kind, question, options, none_option, mirror)
    ids = decision.ids
    repeated = sorted({i for i in ids if ids.count(i) > 1})
    if repeated:
        raise DecisionError(f"{where}: option ids {repeated} are listed more than once")
    if len(ids) < 2:
        raise DecisionError(f"{where}: a decision needs at least two options, got {list(ids)}")
    return decision


def read_questions(path: Path) -> tuple[Decision, str]:
    """The decision in `path`, and the digest of the file's bytes."""
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise DecisionError(
            f"the questions at {path} could not be read: {type(exc).__name__}: {exc}"
        ) from exc
    try:
        text = jsonfile.decode(raw)
    except UnicodeDecodeError as exc:
        raise DecisionError(f"the questions at {path} {jsonfile.UNREADABLE} ({exc})") from exc
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DecisionError(f"the questions at {path} are not valid JSON ({exc})") from exc
    return decision_from(parsed, str(path)), hash_bytes(raw)


def inferred_decision(labels: Iterable[str]) -> Decision:
    """The Choice question a split without `--questions` is rendered with.

    The options are the labels' distinct ids, sorted, without descriptions; the
    question is `GENERIC_QUESTION`. Each id is checked as a `--questions` one
    would be, since it is written into the prompt the same way.
    """
    ids = sorted(set(labels))
    options = tuple(Option(_id_text(i, "the label", "the labels")) for i in ids)
    if len(options) < 2:
        raise DecisionError(
            f"the labels name {len(options)} distinct option(s) ({_listing(ids)}); a decision "
            "needs at least two. Pass --questions to list the options"
        )
    return Decision("choice", GENERIC_QUESTION, options)


def state_problem(state: object) -> str | None:
    """Why `state` cannot be rendered into a decision prompt, or `None`.

    A state may span lines -- a conversation is one line per turn -- but it has
    to say something, and it cannot carry text a template reads as structure.
    """
    if not isinstance(state, str):
        return f"the prompt must be a string, got {json.dumps(state)}"
    if not state.strip():
        return "the prompt is empty: there is no state to decide about"
    marker = control_text_in(state)
    if marker is not None:
        return (
            f"the prompt contains {marker!r}, a control token of a model family litetune "
            "supports. Decisions reserve this text for every model family, whichever one you "
            "tune, and a decision prompt may not hold it; remove or rewrite it"
        )
    return None


def rendered_state_problem(prompt: str, decision: Decision) -> str | None:
    """Why a split row's prompt is not `decision` rendered around a state it may hold, or `None`.

    The check `prepare` makes on a row's state, made again on a row read back
    from a split: `tune`, `verify` and the embedding stages read rendered
    prompts, and a split written by another release or by hand reaches them
    without passing `prepare`.
    """
    suffix = decision.render("")
    if not prompt.endswith(suffix) or len(prompt) == len(suffix):
        return (
            "the prompt is not a state rendered with the decision: it does not end with that "
            "decision's question and options"
        )
    return state_problem(prompt[: -len(suffix)])
