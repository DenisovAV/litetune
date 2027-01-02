"""Per-model rules, with the reason for each one written next to it.

A rule recorded without its evidence is a rule that gets refactored away by the
next person who reads it as arbitrary. Every entry below therefore carries what
was observed, or who said it and where -- a run, an issue number, a line in a
vendor's source. None of them is a preference.

Three kinds of knowledge live here:

**Export flags a family requires.** Gemma 4 will not export without
`--externalize_embedder`, and will export *wrongly* -- silently -- without
`--jinja_chat_template_override`. litetune adds them and says so; a
`--litert_lm_model_type_override` is refused rather than dropped, because a flag
that quietly does the opposite of its name is worse than an error.

**The minimum `transformers` a family needs.** A version too old does not
produce a subtly worse model, it raises `AttributeError: 'list' object has no
attribute 'keys'` from inside a tokenizer load. That is a diagnosable message
here and an unreadable traceback six hours into a training run.

**A ceiling that has to be stated.** No public recipe reproduces Google's
published Gemma 4 artifact, so an export made here is not equivalent to it. That
is recorded as a limitation on every result, because the alternative is a user
assuming parity that was never claimed.

**What is deliberately *not* here: the prompt-rendering mode.** It is tempting
to write `gemma-4 -> runtime_rendered` in the table below and be done with it,
and it would be wrong. The mode is a property of *how the checkpoint was
trained*, not of its family: FunctionGemma needed `--no-template` because the
tool declarations were hand-rendered into the prompt, and the same FunctionGemma
trained through `apply_chat_template` would need the opposite. Same weights, same
family, different answer. It is decided by `tune`, carried by
`bundle.Contract.prompt_mode`, and resolved for a foreign artifact by
`prompt_mode.resolve_prompt_mode` -- never inferred from a model id.
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import os
import re
import stat
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from importlib.resources import files
from pathlib import Path
from typing import Any

from litetune import structured, wheels
from litetune.checks import Check, Outcome, worst
from litetune.fast_vlm_export import (
    INTERNVL3_FILE,
    INTERNVL3_SOURCE,
    SMOLVLM2_FILE,
    SMOLVLM2_SOURCE,
)
from litetune.lfm2_vl_export import TEXT_EXTENSION_FILE, TEXT_EXTENSION_SOURCE

logger = logging.getLogger(__name__)

MODELS_SCHEMA = "litetune.models/1"

EXPORT_FLAGS_CHECK = "export flags this model family requires"
TRANSFORMERS_CHECK = "transformers supports this model"

# Files consulted when the model is a local checkpoint rather than a hub id. A
# merged checkpoint in `runs/out/model` carries no family in its path, and
# `config.json` is the only place the family is written down.
CONFIG_NAME = "config.json"
_CONFIG_KEYS = ("model_type", "_name_or_path", "architectures")


class FlagRefused(ValueError):
    """A requested export flag is refused, with the reason it is refused.

    Not a silent drop: a caller who asked for a flag and did not get it, with no
    error, would reasonably believe the artifact was built with it.
    """


# ---------------------------------------------------------------------------
# Flags
# ---------------------------------------------------------------------------

TEMPLATE_FLAG = "--jinja_chat_template_override"
METADATA_OVERRIDE_FLAG = "--litert_lm_llm_metadata_override"


def flag_key(name: str) -> str:
    """The keyword a flag name sets on the exporter's command line.

    `litert-torch export_hf` hands its arguments to Fire (`litert_torch/cli.py`),
    which strips every leading hyphen and then reads `-` in the name as `_`
    (`fire/core.py:868` and `:875`, fire 0.7.1).
    """
    return name.split("=", 1)[0].lstrip("-").replace("-", "_")


@dataclass(frozen=True)
class ExporterFlag:
    """One keyword the exporter's command line sets, as Fire reads it."""

    name: str  # Fire's keyword: leading hyphens stripped, `-` read as `_`
    value: object  # what Fire hands the exporter for it
    token: str  # the argument that sets it, handed to the exporter unchanged

    @property
    def shown(self) -> str:
        """The flag as it takes effect: its keyword and the value the exporter gets."""
        value = self.value if isinstance(self.value, str) else repr(self.value)
        return f"--{self.name}={value}"


# The keywords litetune passes itself, from `convert`'s own options. Fire keeps
# the last of a repeated keyword (`fire/core.py:925`), so a caller's token for
# one would replace litetune's in the exporter's argv while the report named
# litetune's.
OWNED_FLAGS = {"model": "--model", "output_dir": "--output-dir", "quantization_recipe": "--recipe"}

# litert-torch's `export` (`export_hf/export.py`, litert-torch 0.11.1) takes `**kwargs`,
# so Fire accepts every keyword (`fire/core.py:881-884`). A valueless `--no<name>` then
# sets <name> to False unless `no<name>` is itself a parameter (`:902-912`); none of
# `export`'s parameters begins with "no".
_EXPORT_PARAMETERS_NAMED_NO: frozenset[str] = frozenset()


def _is_fire_flag(token: str) -> bool:
    """Fire's `_IsFlag` (`fire/core.py:936-956`): two hyphens, or one and a letter."""
    return token.startswith("--") or re.match(r"-[a-zA-Z]", token) is not None


def parse_exporter_flags(model: str, tokens: Sequence[str]) -> dict[str, ExporterFlag]:
    """The keywords `tokens` set on the exporter, by Fire's rules; raises `FlagRefused`.

    Each token is read as Fire's `_ParseKeywordArgs` reads it (`fire/core.py:
    816-934`): `--name=text` sets `name` to `exporter_value(text)`; a valueless
    `--name` sets it to True, or `--no<name>` sets `<name>` to False. The last
    token for a keyword is the one in effect, and the only one kept: the table
    is what litetune reasons about and, one token per keyword, what the
    exporter is given, so the two cannot disagree. Refused, each with what to
    pass instead, are the tokens Fire would read some other way -- a positional
    argument, a bare `--` and everything after it, a value in the next
    argument -- and the keywords litetune sets itself.
    """
    table: dict[str, ExporterFlag] = {}
    for index, token in enumerate(tokens):
        if token == "--":
            raise FlagRefused(_DOUBLE_DASH.format(model=model))
        if not _is_fire_flag(token):
            raise FlagRefused(_POSITIONAL.format(model=model, token=token))
        stripped = token.lstrip("-")
        if "=" in token:
            key, text = stripped.split("=", 1)
            key = key.replace("-", "_")
            value: object = exporter_value(text)
        else:
            key = stripped.replace("-", "_")
            following = tokens[index + 1] if index + 1 < len(tokens) else None
            if following is not None and not _is_fire_flag(following):
                raise FlagRefused(_split_value(model, token, f"--{key}"))
            if key not in _EXPORT_PARAMETERS_NAMED_NO and key.startswith("no"):
                key, value = key[2:], False
            else:
                value = True
        if not key:
            raise FlagRefused(f"{model}: litetune refuses {token!r}: it names no keyword")
        if key in OWNED_FLAGS:
            raise FlagRefused(
                f"{model}: litetune refuses {token!r}: litetune passes --{key} to the exporter "
                f"itself, from convert's {OWNED_FLAGS[key]}, and Fire would let this one replace "
                f"it (`fire/core.py:925`). Use {OWNED_FLAGS[key]}"
            )
        table.pop(key, None)
        table[key] = ExporterFlag(key, value, token)
    return table


_DOUBLE_DASH = (
    "{model}: litetune refuses '--': Fire hands every argument after a bare '--' to its own "
    "options and drops what they do not name (`fire/parser.py:39-56`, `fire/core.py:121-124`), "
    "so litetune's own flags after it would never reach the exporter"
)

_POSITIONAL = (
    "{model}: litetune refuses {token!r}: Fire reads an argument that begins with neither two "
    "hyphens nor a hyphen and a letter as a positional one (`fire/core.py:936-956`), and the "
    "exporter would take it for its first parameter not yet given. Pass an exporter flag as "
    "--flag=--name=value"
)


def exporter_value(text: str) -> object:
    """The value Fire hands the exporter for `--name=<text>`.

    Fire's `DefaultParseValue` (`fire/parser.py:59-76`): `_LiteralEval`
    (`:79-116`) reads the text as a Python literal after turning every bare
    name but `True`, `False` and `None` into a string (`_Replacement`,
    `:119-132`), refuses a binary operation, and on a syntax or value error the
    text stays the string it was. So `None` is None, `0` is 0, `''` and `""` are
    empty, `"gemma4"` is `gemma4`, and a path is itself. Written out here rather
    than imported: litetune does not depend on Fire.
    """
    try:
        root = ast.parse(text, mode="eval")
        if isinstance(root.body, ast.BinOp):
            raise ValueError(text)
        for node in ast.walk(root):
            for field, child in ast.iter_fields(node):
                if isinstance(child, list):
                    for index, item in enumerate(child):
                        if isinstance(item, ast.Name):
                            child[index] = _bare_word(item)
                elif isinstance(child, ast.Name):
                    setattr(node, field, _bare_word(child))
        return ast.literal_eval(root)
    except (SyntaxError, ValueError):
        return text


def _bare_word(node: ast.Name) -> ast.expr:
    if node.id in ("True", "False", "None"):
        return node
    return ast.Constant(node.id)


@dataclass(frozen=True)
class RequiredFlag:
    """A flag this family's export must carry, and why.

    `value_unknown` is set when the flag is required but litetune cannot work
    out its value for this particular model -- the Gemma 4 template override is
    per-variant. That is `could not check`, not a guess: the wrong template is
    the failure the flag exists to prevent.
    """

    name: str
    value: str | None = None
    reason: str = ""
    value_unknown: str = ""

    @property
    def rendered(self) -> str | None:
        """The flag as it reaches the command line, or None if the value is unknown."""
        if self.value_unknown:
            return None
        return self.name if self.value is None else f"{self.name}={self.value}"

    @property
    def takes_value(self) -> bool:
        """Whether the flag means anything without a value after `=`."""
        return self.value is not None or bool(self.value_unknown)

    def satisfied_by(self, table: dict[str, ExporterFlag]) -> ExporterFlag | None:
        """The caller's own setting of this flag, if they passed one.

        Looked up by keyword in `parse_exporter_flags`' table, so a caller who
        supplied their own value, in any spelling Fire reads as this keyword,
        has satisfied the requirement with the value the exporter will get.
        Their value wins: litetune knows this flag is needed, and does not know
        better than the caller which template their checkpoint was trained
        against.
        """
        return table.get(flag_key(self.name))

    def as_dict(self) -> dict[str, Any]:
        return {
            "flag": self.rendered,
            "name": self.name,
            "reason": self.reason,
            "value_unknown": self.value_unknown or None,
        }


@dataclass(frozen=True)
class ForbiddenFlag:
    """A flag that must never be passed for this family, and what it really does."""

    name: str
    value: str | None
    reason: str

    def matches(self, flag: ExporterFlag) -> bool:
        """Whether `flag` sets this one, to this value or, with none named, to any
        the exporter acts on (a falsy override is none to it)."""
        if flag.name != flag_key(self.name):
            return False
        return bool(flag.value) if self.value is None else flag.value == self.value

    @property
    def rendered(self) -> str:
        return self.name if self.value is None else f"{self.name}={self.value}"

    def as_dict(self) -> dict[str, Any]:
        return {"flag": self.rendered, "reason": self.reason}


# ---------------------------------------------------------------------------
# The rules
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelRules:
    """Everything litetune knows about one model family."""

    family: str
    # Regexes matched against a normalised model id (see `_normalise`). Ordered
    # most specific first in `RULES`, because a variant's rules are the family's
    # rules plus a value only the variant fixes.
    patterns: tuple[str, ...]
    required_flags: tuple[RequiredFlag, ...] = ()
    forbidden_flags: tuple[ForbiddenFlag, ...] = ()
    min_transformers: str | None = None
    min_transformers_reason: str = ""
    recommended_recipes: tuple[str, ...] = ()
    # Recipes whose bundle this family's runtime cannot open, with the reason.
    # `plan_export` refuses them rather than ship a bundle that fails at load.
    unloadable_recipes: tuple[str, ...] = ()
    unloadable_recipes_reason: str = ""
    recipe_reason: str = ""
    limitations: tuple[str, ...] = ()
    # Terminators the serving convention requires that a training run cannot
    # reveal. `tune` records the terminator it supervised, which is the one the
    # completions end with -- and for a function-calling family that is only
    # half the answer: the model must also stop where the application has to
    # take over. Not derivable from `config.json` either, which is what this
    # module is for.
    extra_stop_tokens: tuple[str, ...] = ()
    stop_token_reason: str = ""

    # Which part of a multimodal checkpoint a LoRA run may adapt, named as the
    # container its modules sit under -- `tune` restricts its projection set to
    # modules whose path passes through it. `None` for a text-only family:
    # there is no second tower to exclude, so the projection list alone decides
    # which modules are adapted, and naming a container would be a claim about
    # a structure that does not exist.
    lora_container: str | None = None
    lora_container_reason: str = ""
    # The transformers auto class `tune`, the float reference, the decision scripts and
    # `convert`'s int4 GPTQ and int4-tuned steps (`int4_gptq.loader_fields`) load this
    # family's checkpoint with, where it is not `AutoModelForCausalLM`: a vision-language
    # checkpoint whose architecture that class does not map. `None` for every family
    # `AutoModelForCausalLM` loads.
    auto_model: str | None = None
    # A litert-torch extension module, as (file name, source), that `convert litertlm` writes
    # into its output directory and names with `--extension_modules` for a checkpoint of this
    # family exported without pictures or audio clips, and why. `None` for every family but
    # lfm2.5-vl (`lfm2_vl_export.TEXT_EXTENSION_SOURCE`).
    export_extension: tuple[str, str] | None = None
    export_extension_reason: str = ""

    # How this family's base with LoRA input slots is exported, for `tune
    # --delivery adapter` and `convert litertlm --lora-slots` (`lora_export`): "gemma3",
    # through litert-torch's authored Gemma 3 builder and its older converter
    # (`lora_export.BASE_SCRIPT`, measured on Gemma 3 270M and 1B and
    # FunctionGemma 270M; the builder LiteRT-LM v0.20.0's own FunctionGemma LoRA
    # colab uses), or "export_hf", through the exporter `convert` uses, with the
    # slots added in its process (`lora_export.HF_SLOTS_SCRIPT`; measured on
    # Qwen3-0.6B, Qwen2.5-0.5B-Instruct, MiniCPM5-1B and Qwen3.5-0.8B, one size
    # each, in MEASUREMENTS.md; the other sizes these rules claim were not run).
    # `None` where neither has been measured: a family whose export has not been
    # run with slots.
    lora_slots_exporter: str | None = None
    # Why this family's base gets no MLP slots (`--adapter-targets all`,
    # `--lora-slot-targets all`); empty where they are exported.
    lora_mlp_refused: str = ""
    # The module names a merged LoRA run adapts on this family, where its layers
    # are not named as `tune.DEFAULT_LORA_TARGETS` names them; empty for every
    # family whose attention and MLP project through those seven names. The
    # reason says where the names were read.
    lora_targets: tuple[str, ...] = ()
    lora_targets_reason: str = ""
    # The module names of q, k, v and o, in that order, where they are not
    # `tune.ADAPTER_LORA_TARGETS`: what `tune --delivery adapter --adapter-targets
    # attention` adapts, scoped to `self_attn` because one of the names is another
    # layer's too (`lora.ATTENTION_SCOPED_TARGETS_RE`). Empty for every other family.
    lora_attention_names: tuple[str, ...] = ()
    # The base with slots also carries the vision encoder, exported as `convert`
    # exports a checkpoint trained on pictures (`llm_images.EXPORT_FLAGS`, in
    # `envs.EXPORT_VISION`), so that one base serves both text and pictures.
    lora_base_vision: bool = False
    # And the audio encoder, with the vision encoder kept (`--task=multimodal_lm`,
    # `--export_audio_encoder=True`, `lora_export.base_media_flags`), so that one
    # base serves text, pictures and audio clips. A Gemma 4 E2B export with those
    # flags and slots carried the vision and audio sections byte-identical to the
    # same export without slots (MEASUREMENTS.md, "LoRA files on one base", the
    # paragraph "Gemma 4 E2B, through `export_hf`").
    lora_base_audio: bool = False

    # The tool path, recorded together because one measurement establishes both:
    # whether this family's serving runtime renders tool declarations into the
    # prompt, and the spelling its calls use. Neither is in `config.json` and
    # neither can be asked of the user without letting them contradict the
    # runtime. A family that records no `wire_format` is not a family litetune
    # knows nothing about -- that is `identify` returning `None` -- it is one
    # whose calls this project has never measured, which is why the two are
    # different answers with different messages.
    renders_declarations: bool = False
    wire_format: str | None = None
    tool_path_reason: str = ""
    # The packaged chat template a bundle of a checkpoint trained with tool
    # declarations carries, in place of the one the family's export rule names,
    # for a family whose usual bundle template renders the declarations otherwise
    # than the checkpoint's own template, which training renders them with
    # (`export._recorded_tool_template`) -- Gemma 4's -- or whose rule's template
    # is otherwise composed for a checkpoint trained with declarations, and the
    # composed one does not render -- LFM's, where this is the rule's own
    # canonical template. `None` where the rule's template is used as it is.
    tool_path_template: str | None = None
    # The packaged chat template a `runtime_rendered` run with tool declarations renders its
    # rows with -- in `prepare`, which measures them, and in `tune`, which trains them -- in
    # place of the checkpoint's own, for a family whose own cannot train its tool path:
    # LFM2.5-VL-450M's, which writes nothing after a call alone (`_LFM2_VL_TEMPLATE_REASON`).
    # The checkpoint `tune` writes then carries it as its own, so the float reference, the
    # rendering check and GPTQ's calibration render what was trained. `None` where the
    # checkpoint's own template trains the rows.
    declarations_train_template: str | None = None
    # The `llm_model_type` case a bundle of this family has to carry, which
    # `convert litertlm` writes into its LlmMetadata after the exporter has
    # written `generic_model` (`export.repack_bundle`), and refuses a bundle
    # without: LiteRT-LM picks the data processor that reads a reply's calls by
    # this case. `None` where the exporter's own case is kept.
    bundle_model_type: str | None = None
    bundle_model_type_reason: str = ""
    # The `llm_model_type` case a bundle of this family needs for its tool path where the
    # exporter writes that case itself -- Qwen's: litert-torch 0.11.1
    # types it from the checkpoint's config (`litert_lm_builder.py`, `case 'qwen3'`,
    # `case 'qwen2' | 'qwen2p5'`). Nothing is written, and `verify` measures no bundle typed
    # otherwise, whose reader would hand every call back as text (`toolpath.WRONG_TYPE`).
    # `bundle_model_type` is the case where litetune writes it.
    tool_path_model_type: str | None = None
    # Where set, the tool path above is the rule's only for the checkpoints these
    # patterns claim -- those whose own chat template is, byte for byte, one the
    # tool path was measured with -- and every other checkpoint of the rule records
    # no call format (`wire_format_for`, `_UNMEASURED_TEMPLATE`).
    tool_path_patterns: tuple[str, ...] = ()
    # The call format (`metrics.CALL_FORMATS`) whose fences and regexes a bundle of
    # this family has to carry as its LlmMetadata's `tool_call_config`, which
    # `convert litertlm` writes after the export (`export.repack_bundle`) and
    # refuses a bundle without: a bundle typed `generic_model` reads a reply's calls
    # only with one. `None` where the family's bundle needs none.
    bundle_call_config: str | None = None
    bundle_call_config_reason: str = ""
    # What the chat template is handed as `enable_thinking` wherever it renders a
    # prompt -- training, the float reference, the rendering check, GPTQ's
    # calibration -- and what `verify` asks the runtime's conversation for (its
    # `ThinkingConfig`), so that what is trained and measured is the prompt an
    # application gets by asking for the same. `convert litertlm` holds the bundle's
    # template to it where it renders with no `enable_thinking` at all. `None` hands
    # the template nothing and leaves its own default. Where
    # `enable_thinking_patterns` is set, only for the checkpoints they claim, by name or
    # by a chat template in `enable_thinking_templates` (sha256 of its bytes): a local
    # folder's path need not name its size (`thinking_for`).
    enable_thinking: bool | None = None
    enable_thinking_reason: str = ""
    enable_thinking_patterns: tuple[str, ...] = ()
    enable_thinking_templates: tuple[str, ...] = ()
    # Stop tokens, by their text, a bundle of this family has to name: `convert litertlm`
    # adds each the exporter left out to its LlmMetadata after the export
    # (`export.repack_bundle`) and refuses a bundle without them.
    bundle_stop_tokens: tuple[str, ...] = ()
    bundle_stop_tokens_reason: str = ""

    # Whether this rule's patterns may be satisfied by the *path*. `hint_for`
    # merges the model string and the config values into one text, so by default
    # a directory named after a base model matches as if the config had said so.
    # For a rule that exists to refuse an ambiguous config that is exactly wrong:
    # `runs/gemma-3-270m-tools/model` holding a FunctionGemma checkpoint would be
    # claimed by the wrong family and exported with the wrong flags, green.
    config_only: bool = False

    # Whether a repack -- already-quantized or non-PyTorch weights -- is turned
    # away rather than claimed. The evidence differs by where the checkpoint
    # is: a directory's own `config.json` says whether its weights are
    # quantized, so the names in its hint (the path, the sidecar's base, the
    # config's `_name_or_path`, which may name the repack a full-precision merge
    # came from) are not consulted for it; a Hub id has only its name, which is
    # read for one of `_REPACK_MARKERS` after the match.
    repack_guard: bool = False

    # A chat template LiteRT-LM publishes for this family, packaged under
    # `templates/` and pinned in `CANONICAL_TEMPLATES`, which a rule whose
    # template override is `CANONICAL_OR_COMPOSED_TEMPLATE` packs in place of
    # the composed one when it renders single turns as the checkpoint's own.
    canonical_template: str | None = None

    # Why `verify` builds a LiteRT-LM Engine for every prompt instead of one per
    # split, for a family whose state a session on a shared Engine may not
    # reset; empty for every other family. A decision for such a family is
    # scored on an Engine of its own per option, never rewound
    # (`decision_section.METHOD_FRESH_ENGINE`), and its section says so.
    engine_per_prompt_reason: str = ""
    # Why a score the runtime computes after rewinding a session -- a decision's
    # options, a LoRA file's twin -- is not taken for this family, where verify
    # still shares one Engine across prompts; empty for every other family. Such
    # scoring then goes an Engine per option (`decision_section.METHOD_FRESH_ENGINE`),
    # as for a family with an `engine_per_prompt_reason`.
    rewind_refused_reason: str = ""
    # Whether this family's packed template ends every generation prompt by opening
    # a think block (LFM2.5-2.6B's): a generation that never writes the closing
    # marker then never closed it, and verify counts it as unclosed reasoning
    # (`metrics.reasoning_unclosed`). Scoring is the same either way.
    prompt_opens_reasoning: bool = False

    # The largest per-token difference, in nats, a decision's float twin may
    # have from the reference, for a family whose float32 bundle is measured
    # further from its model than `decision_verify.TWIN_TOLERANCE`; `None` for
    # that tolerance. The reason says what measured it, and `verify` records it.
    decision_twin_tolerance: float | None = None
    decision_twin_tolerance_reason: str = ""
    # The same for the twin `verify --lora-file` compares on a generative
    # checkpoint's own completions (`decision_verify.verify_lora_generation`), on a
    # run measured through the runtime's tool path only, where the completions are
    # tool calls; `None`, and on every other generative run, the default
    # `decision_verify.TWIN_TOLERANCE`, never the decision tolerance above.
    tool_path_twin_tolerance: float | None = None
    tool_path_twin_tolerance_reason: str = ""

    def matches(self, text: str) -> bool:
        return any(re.search(pattern, text) for pattern in self.patterns)

    @property
    def fresh_engine_reason(self) -> str:
        """Why scoring is never rewound on this family, or empty where it may be."""
        return self.engine_per_prompt_reason or self.rewind_refused_reason

    @property
    def lora_mlp_default(self) -> bool:
        """Whether this family's LoRA files cover the MLP when no target set is asked.

        The one rule behind both defaults: `tune --delivery adapter` trains the
        seven projections (`tune.default_adapter_targets`) and `convert litertlm
        --lora-slots` exports MLP slots (`lora_export.default_mlp_slots`) wherever
        the family's base takes them.
        """
        return not self.lora_mlp_refused

    def claims_tool_path(self, model: str) -> bool:
        """Whether the rule's tool path is this checkpoint's (`tool_path_patterns`)."""
        if self.wire_format is None:
            return False
        if not self.tool_path_patterns:
            return True
        text = hint_for(model).text
        return any(re.search(pattern, text) for pattern in self.tool_path_patterns)

    def thinking_for(self, model: str) -> bool | None:
        """The `enable_thinking` this checkpoint is rendered with (`enable_thinking`)."""
        if self.enable_thinking is None:
            return None
        if not self.enable_thinking_patterns:
            return self.enable_thinking
        text = hint_for(model).text
        if any(re.search(pattern, text) for pattern in self.enable_thinking_patterns):
            return self.enable_thinking
        if self.enable_thinking_templates and own_template_sha256(model) in set(
            self.enable_thinking_templates
        ):
            return self.enable_thinking
        return None

    def matches_hint(self, hint: ModelHint) -> bool:
        if self.config_only:
            # The path is precisely the evidence this rule declares worthless.
            return any(self.matches(_normalise(value)) for value in hint.from_config)
        if not self.repack_guard:
            return self.matches(hint.text)
        if hint.local:
            return not hint.quantized and self.matches(hint.text)
        return any(re.search(pattern + _NOT_A_REPACK, hint.text) for pattern in self.patterns)

    def as_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "required_flags": [f.as_dict() for f in self.required_flags],
            "forbidden_flags": [f.as_dict() for f in self.forbidden_flags],
            "min_transformers": self.min_transformers,
            "min_transformers_reason": self.min_transformers_reason,
            "recommended_recipes": list(self.recommended_recipes),
            "recipe_reason": self.recipe_reason,
            "limitations": list(self.limitations),
            "extra_stop_tokens": list(self.extra_stop_tokens),
            "stop_token_reason": self.stop_token_reason,
            "lora_container": self.lora_container,
            "lora_container_reason": self.lora_container_reason,
            "lora_slots_exporter": self.lora_slots_exporter,
            "lora_mlp_refused": self.lora_mlp_refused,
            "lora_base_vision": self.lora_base_vision,
            "lora_base_audio": self.lora_base_audio,
            "renders_declarations": self.renders_declarations,
            "wire_format": self.wire_format,
            "tool_path_reason": self.tool_path_reason,
            "canonical_template": self.canonical_template,
            # Only where set: a family without them reads as it did before they existed.
            **{
                key: value
                for key, value in (
                    ("auto_model", self.auto_model),
                    (
                        "export_extension",
                        self.export_extension[0] if self.export_extension else None,
                    ),
                    ("lora_targets", list(self.lora_targets)),
                    ("lora_targets_reason", self.lora_targets_reason),
                    ("lora_attention_names", list(self.lora_attention_names)),
                    ("rewind_refused_reason", self.rewind_refused_reason),
                    ("prompt_opens_reasoning", self.prompt_opens_reasoning),
                    ("tool_path_template", self.tool_path_template),
                    ("declarations_train_template", self.declarations_train_template),
                    ("bundle_model_type", self.bundle_model_type),
                    ("tool_path_model_type", self.tool_path_model_type),
                    ("bundle_call_config", self.bundle_call_config),
                    ("bundle_stop_tokens", list(self.bundle_stop_tokens)),
                    ("unloadable_recipes", list(self.unloadable_recipes)),
                )
                if value
            },
            # False is a setting, not an absence: said wherever a rule sets it.
            **(
                {
                    "enable_thinking": self.enable_thinking,
                    "enable_thinking_reason": self.enable_thinking_reason,
                }
                if self.enable_thinking is not None
                else {}
            ),
        }


# -- the evidence, once, so the entries below can share it -------------------

# Measured: without it the exporter raises
# `AssertionError: External embedder is required for Gemma4`.
_EXTERNALIZE_REASON = (
    "Gemma 4 does not export without it: the exporter raises 'AssertionError: External embedder "
    "is required for Gemma4'. It is harmless on other families, where it writes the tied embedding "
    "as its own section -- but it is not cosmetic. On Gemma-3-270M the embedding table is over 60% "
    "of the model's parameters, so this changes the artifact's structure and not just its "
    "packaging: the same model measures 286 MB one way and 457 MB the other, depending on nothing "
    "but this flag. Two exports that differ in it cannot be compared on .litertlm size (compare "
    "shipped bytes, which include the externalised embedder, or do not compare them at all)"
)

# Sourced: litert-torch#998, a Google engineer -- "the flag is indeed needed as
# the rendering engine litert-lm uses (minijinja) doesn't support many pythonic
# semantics from the original jinja template."
_TEMPLATE_REASON = (
    "Gemma 4's own chat_template.jinja calls .get()/.map() 23 times and LiteRT-LM renders with "
    "MiniJinja, which supports neither. A Google engineer, litert-torch#998: 'the flag is indeed "
    "needed as the rendering engine litert-lm uses (minijinja) doesn't support many pythonic "
    "semantics from the original jinja template.' LiteRT-LM/models/gemma4/README.md records that "
    "the forks differ first on tool-response handling -- exactly the structured-output path. "
    "Without the override the bundle carries a template the runtime cannot render, and it fails "
    "silently rather than erroring"
)

_TEMPLATE_VARIANT_UNKNOWN = (
    "the override names a per-variant repository (E2B and E4B have different ones; 31B takes the "
    "one litetune packages) and this model id does not say which variant it is, so litetune will "
    "not guess: the wrong chat template is the exact failure this flag exists to prevent, and it "
    "fails silently. Name the variant in the model id, or pass "
    "--flag=--jinja_chat_template_override=<repo> to convert litertlm yourself"
)

# Measured when litetune 0.1.0a1 pinned an earlier litert-torch nightly: the
# value `gemma4` left `generic_model` set *and* skipped the Gemma 4 metadata
# builder. In litert-torch 0.11.1, pinned now, `gemma4` does select the gemma4 type,
# but the model-specific metadata builder -- Gemma 4's, for a Gemma 4 config -- runs
# only when there is no override at all (`build_llm_metadata` in
# `core/litert_lm_builder.py`). So every value the exporter acts on is refused, not only
# `gemma4`.
_TYPE_OVERRIDE_REASON = (
    "--litert_lm_model_type_override does the opposite of what it suggests on Gemma 4: whatever "
    "its value, the exporter then skips the Gemma 4 metadata builder, which it runs only when "
    "there is no override, so the artifact has none of the Gemma 4 metadata. With gemma4 it was "
    "measured, on an earlier exporter, to leave generic_model set as well. litetune refuses it "
    "rather than dropping it silently, because a dropped flag reads as an applied one"
)

# Measured on both families: every 4.x release in [4.55.0, 4.57.6] dies at
# tokenizer load. Fixed in 5.0.0, never backported.
_TRANSFORMERS_5_REASON = (
    "every transformers 4.x from 4.55.0 to 4.57.6 raises \"AttributeError: 'list' object has no "
    "attribute 'keys'\" at tokenizer load for this family, because extra_special_tokens ships as a "
    "list where 4.x expects a mapping. Fixed only in 5.0.0 and never backported. Observed on both "
    "Gemma 4 and Qwen3.5"
)

_GEMMA4_TRANSFORMERS_REASON = (
    _TRANSFORMERS_5_REASON + ". Gemma 4 additionally needs 5.5.0, where AutoConfig first "
    "recognises the `gemma4` architecture; 5.0.0 loads the tokenizer but not the config"
)

# Sourced: a Google engineer, on remaining "the model quality" for Gemma 4.
_GEMMA4_RECIPE_REASON = (
    "for Gemma 4 a Google engineer recommends dynamic_wi4c_hr_afp32 or dynamic_wi4b32_afp32 'to "
    "remain the model quality', noting that the published artifact is half int2 while the public "
    "recipes reach int4. This is a recommendation and not a substitution: the recipe you asked for "
    "is the recipe that was exported. Of the two, litetune has measured dynamic_wi4b32_afp32 once, "
    "on base weights rather than a tuned checkpoint (MEASUREMENTS.md), and dynamic_wi4c_hr_afp32 "
    "not at all. litetune's int4, dynamic_wi4b32_emb8_afp32, is that block-32 int4 with the "
    "embedding table and the output projection at int8"
)

# Sourced: peft 0.20.0 ships this scope itself. Its
# `TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING` maps `gemma4` to the
# regex `.*language_model\..*\.(q_proj|v_proj)` -- so upstream agrees both
# that the container is called `language_model` and that a name list is not
# enough to reach it. litetune cannot take that default: it names its
# projection set explicitly so that two runs recorded as `lora` are the same
# method, and passing `target_modules` is what switches the default off.
#
# The reason below says which modules repeat across the towers and not how
# many. An earlier draft carried three counts off the module graph; nothing in
# this repository derives, stores or re-derives them, no revision was attached
# to them, and the checkpoint they describe is one this project does not pin --
# so they were precision the tree cannot point at. What a reader needs is the
# structure, and that is checkable against any Gemma 4 config.
# Sourced: the same peft mapping, read the other way. It gives every entry
# below a plain projection-name list and reserves the container regex for
# `gemma4` alone -- which is upstream recording that a suffix match on these
# has no second tower to reach. litetune records the decision rather than the
# default, so that "examined, text-only" and "nobody looked" do not arrive as
# the same empty string.
_NO_CONTAINER_UPSTREAM = (
    "no container. peft 0.20.0 maps this architecture to a plain projection-name list and "
    "reserves its container regex for the multimodal `gemma4`, which is upstream recording "
    "that a suffix match here has no second tower to reach"
)

# Granite, which that mapping does not cover either, and which needs no container
# for a plainer reason than Qwen3.5.
_NO_CONTAINER_GRANITE = (
    "no container is needed: `GraniteForCausalLM` is a text-only decoder whose attention "
    "projects through q_proj/k_proj/v_proj/o_proj and whose MLP through gate_proj/up_proj/"
    "down_proj, all seven of the names, so `lora` reaches every layer. Read off transformers "
    "5.16.1's modeling_granite.py; peft 0.20.0 has no entry for this architecture to compare "
    "against"
)

# And the one family that mapping does not cover at all.
# Sourced: google-ai-edge/LiteRT-LM#3165, open; e1f86b05 (from #3945, in v0.20.0 and v0.21.0);
# and v0.21.0's `llm_litert_compiled_model_executor.cc`: `Reset()` resets the state buffers,
# `RestoreContext` and `SetCurrentStep` reach it at step 0, and for a step between 0 and the last
# one `SetCurrentStep` moves `current_step` and leaves the buffers. The prompts one Engine
# answered otherwise before v0.20.0: MEASUREMENTS.md, "A shared Engine carries Qwen 3.5's state".
_ENGINE_PER_PROMPT_REASON = (
    "Qwen3.5's gated-delta-net layers carry recurrent state. LiteRT-LM v0.20.0 zeroes it for a "
    "new conversation and a rewind to step 0 (e1f86b05); as of v0.21.0 a rewind to a later step "
    "moves the step counter and not that state, so what follows continues from a state the "
    "rewind should have taken back (google-ai-edge/LiteRT-LM#3165, open). Before v0.20.0 a new "
    "conversation on a shared Engine could continue from the previous one's state too, and "
    "held-out prompts share their instructions, so one answer could depend on the prompts "
    "scored before it. verify builds an Engine for every "
    "prompt and closes it before the next, which costs an engine load per prompt and is "
    "recorded in the manifest"
)

_FUNCTIONGEMMA_TOOL_TWIN_REASON = (
    "the float32 export of a merged FunctionGemma 270M checkpoint, with no LoRA file, differs "
    "from its PyTorch reference by up to 1.07e-3 nats per token on its own tool calls, on the "
    "fourth token of each (MEASUREMENTS.md, \"The twin's tolerance on tool calls\"): the runtime's "
    "arithmetic, which a LoRA file's check cannot hold to 1e-3"
)

_QWEN35_TWIN_REASON = (
    "Qwen 3.5's float32 bundle is further from the model than its float32 PyTorch is. On the "
    "four twin rows of a tuned Qwen3.5-0.8B (2026-10-21, 60 option tokens) the runtime, on an "
    "Engine per option, was up to 2.65e-02 nats per token from a float64 reference, where "
    "PyTorch in float32 was 1.2e-05 from it on a GPU and 2.7e-05 on a CPU; on Qwen3-0.6B the "
    "runtime was 3.8e-04 from it. The largest differences were on options' first tokens at "
    "log-probabilities of -11 to -17, and the six options' normalised probabilities differed by "
    "at most 1.4e-03. Scoring the same rows with the other prefill mode moved a score by 9.1 "
    "nats, which a twin tolerance of 5e-02 still refuses"
)

_NO_CONTAINER_NOT_ESTABLISHED = (
    "no container is needed: `AutoModelForCausalLM` loads this architecture as a text-only "
    "model and its vision projections are named qkv/proj/linear_fc1/linear_fc2, which none of "
    "the seven names reaches. What a LoRA run here does NOT reach is the other half of its own "
    "text tower: the gated-delta-net layers project through in_proj_qkv/in_proj_z/in_proj_b/"
    "in_proj_a/out_proj, so `lora` adapts attention in the full-attention layers only, and the "
    "MLP everywhere. Read off transformers 5.16.1; peft 0.20.0 has no entry for this "
    "architecture to compare against"
)

# Sourced twice, because an earlier draft of this string was wrong in the more
# frightening direction. The counts are re-derivable from `config.json` at
# 3e22461f: 16 vision layers x 7 names, 12 audio layers x 3 (their MLPs are
# `ffw_layer_*`, which none of the seven names matches), and 35 text layers of
# which `num_kv_shared_layers: 20` carry no `k_proj`/`v_proj`, so 15 x 7 +
# 20 x 5. What an unscoped run then *does* was read out of transformers 5.16.1
# -- the tower projections are `Gemma4ClippableLinear`, an `nn.Module` holding
# an `nn.Linear`, while the text ones are bare -- and executed against peft
# 0.20.0, whose `dispatch_default` takes a bare `nn.Linear` and raises on
# anything else. The earlier draft said such a run trained quietly. It does
# not; it stops before the first step.
_GEMMA4_LORA_CONTAINER_REASON = (
    "the checkpoint is multimodal and its vision and audio towers use the same projection names "
    "as its text layers, so a name-suffix match reaches all three: 112 modules in the vision "
    "tower and 36 in the audio tower against 205 in the text one, on google/gemma-4-E2B-it at "
    "3e22461f. peft cannot adapt the tower ones -- transformers wraps them in "
    "Gemma4ClippableLinear and peft 0.20.0 dispatches on a bare nn.Linear -- so an unscoped run "
    "stops in get_peft_model with 'Target module ... is not supported' rather than training the "
    "wrong thing quietly. Scoping to `language_model` is what lets the projection set apply at "
    "all. The refusal is loud because the towers are unadaptable, not because they are unwanted: "
    "a peft that learned to wrap them would make the same run silent"
)

# Sourced: litert-torch#1044 -- "Right now litert-torch don't support QAT
# checkpoint conversion".

_GEMMA4_NOT_GOOGLES_ARTIFACT = (
    "a Gemma 4 export made here is NOT equivalent to Google's published .litertlm. Google's comes "
    "from a quantized-safetensors (QAT) path that litert-torch does not support -- 'Right now "
    "litert-torch don't support QAT checkpoint conversion', litert-torch#1044 -- and no public "
    "recipe reproduces its int2/int4/int8 mixture. Whatever recipe you choose, this artifact is a "
    "different quantization of the same weights, and Google's published numbers are not a baseline "
    "for it"
)


def _gemma4(
    family: str,
    patterns: tuple[str, ...],
    override_repo: str | None,
    lora_slots: bool = False,
    tool_path: bool = False,
    limitations: tuple[str, ...] = (),
    repack_guard: bool = False,
    tool_template: str | None = None,
    tool_reason: str = "",
) -> ModelRules:
    """One Gemma 4 variant: its template repository, whether a base with LoRA slots
    is exported for it, and for another publisher's post-train its own limitations
    and repack guard.

    `tool_path` for a variant whose chat template is the one the runtime's tool
    path was measured with (`_GEMMA4_TOOL_PATH_REASON`). `tool_template` and
    `tool_reason`, for another publisher's post-train on that path, name the
    packaged template its tool-path bundle carries and why, in place of
    `GEMMA4_TOOL_TEMPLATE` and `_GEMMA4_TOOL_PATH_REASON`.

    `limitations` are said after Gemma 4's own, for a checkpoint that has Gemma
    4's architecture and another publisher's weights and chat template.
    """
    template = (
        RequiredFlag(name=TEMPLATE_FLAG, value=override_repo, reason=_TEMPLATE_REASON)
        if override_repo is not None
        else RequiredFlag(
            name=TEMPLATE_FLAG,
            reason=_TEMPLATE_REASON,
            value_unknown=_TEMPLATE_VARIANT_UNKNOWN,
        )
    )
    return ModelRules(
        family=family,
        patterns=patterns,
        required_flags=(
            RequiredFlag(name="--externalize_embedder", reason=_EXTERNALIZE_REASON),
            template,
        ),
        forbidden_flags=(
            ForbiddenFlag(
                name="--litert_lm_model_type_override",
                value=None,
                reason=_TYPE_OVERRIDE_REASON,
            ),
        ),
        min_transformers="5.5.0",
        min_transformers_reason=_GEMMA4_TRANSFORMERS_REASON,
        # With litetune's int4, the recommended block-32 int4 with its table and head at int8.
        recommended_recipes=(
            "dynamic_wi4c_hr_afp32",
            "dynamic_wi4b32_afp32",
            "dynamic_wi4b32_emb8_afp32",
        ),
        recipe_reason=_GEMMA4_RECIPE_REASON,
        limitations=(_GEMMA4_NOT_GOOGLES_ARTIFACT, *limitations),
        extra_stop_tokens=("<turn|>", "<|tool_response>"),
        stop_token_reason=_GEMMA4_STOP_REASON,
        lora_container="language_model",
        lora_container_reason=_GEMMA4_LORA_CONTAINER_REASON,
        # Measured on E2B only (MEASUREMENTS.md, "LoRA files on one base",
        # the paragraph "Gemma 4 E2B, through `export_hf`", and for Nemotron 3.5
        # Bolt E2B its own section): the other variants' export with slots has
        # not been run.
        lora_slots_exporter="export_hf" if lora_slots else None,
        lora_mlp_refused=_GEMMA4_LORA_MLP_REASON if lora_slots else "",
        lora_base_vision=lora_slots,
        lora_base_audio=lora_slots,
        renders_declarations=tool_path,
        wire_format="gemma4" if tool_path else None,
        tool_path_reason=(tool_reason or _GEMMA4_TOOL_PATH_REASON) if tool_path else "",
        tool_path_template=(tool_template or GEMMA4_TOOL_TEMPLATE) if tool_path else None,
        repack_guard=repack_guard,
    )


_GEMMA4_LORA_MLP_REASON = (
    "a Gemma 4 base gets attention slots only: E2B's KV-shared layers have an MLP twice as wide "
    "as the others (use_double_wide_mlp), and no Gemma 4 base with MLP slots has been exported"
)


# Most specific first: `gemma-4-e2b` must win over the generic `gemma-4` entry,
# whose template override is deliberately unknown.
# -- the model-type trap ------------------------------------------------------
#
# `litert_lm_builder.py` chooses the bundle's declared type by matching
# `config.json`'s `model_type` against a fixed list, and everything else falls to a
# silent `case _` that writes `generic_model`.
#
# FunctionGemma's config says `model_type: "gemma3_text"`. So does plain
# Gemma 3. litert-torch 0.11.1 types both `gemma3` (the nightly litetune pinned before
# it typed both `generic_model`), with no warning, and the model's
# *name* is the only place the word "function" appears.
#
# What a generic type costs, from LiteRT-LM's own source: the runtime picks a
# data processor by type, and `GenericDataProcessor` returns empty code fences,
# so `internal_callback_util.cc` never creates the tool-call channel; and its
# `CreateConstraint` returns `Unimplemented`, which `conversation.cc` swallows,
# so constrained decoding turns itself off without a diagnostic. A consumer that
# parses the response text (flutter_gemma) is unaffected; one that passes tools
# natively receives no calls at all.
#
# Measured, not inferred: Google's published
# `mobile_actions_q8_ekv1024.litertlm` declares `llm_model_type {
# function_gemma {} }`, ours declared `generic_model`, and the override produces
# byte-identical metadata to theirs. Google's only published FunctionGemma
# recipe sets the type by hand through the older converter; no Google page
# mentions this flag at all.
#
# The value cannot be derived from `model_type`, because the two families share
# one. It has to come from the model's identity, which is what these rules are.
def functiongemma_template() -> str:
    """Path to the prompt template a FunctionGemma bundle must carry.

    Not the one the checkpoint ships with. That template uses `{% macro %}` and
    `dictsort`, which the MiniJinja engine inside LiteRT-LM does not support, so
    a bundle built from it fails the native tool path. Through LiteRT-LM 0.20.0
    the caller saw `litert_lm_conversation_send_message_stream failed` and nothing
    else, because the wrapper dropped the message under it; from 0.21.0 the
    exception carries the status and the runtime's last error
    (`conversation.py:636-638`, `_ffi.py:1580-1612`).

    Shipped as a file rather than fetched from a repository the way Gemma 4's
    override is. That one points at `litert-community`, which Google publishes
    and maintains under Apache-2.0; pointing at anything else would make an
    export depend on a mutable ref and a network round trip, which is the same
    objection this package raises to `--base-model-revision main`.
    """
    return packaged_template("functiongemma.jinja")


def packaged_template(name: str) -> str:
    """Path to a prompt template that ships inside this package."""
    return str(files("litetune") / "templates" / name)


TEXT_PARTS_BLOCK = "text_parts.jinja"
"""The packaged block a Qwen rule puts in front of the checkpoint's own template."""

COMPOSED_TEMPLATE = "<the checkpoint's own chat template behind litetune's text-parts block>"
"""The `--jinja_chat_template_override` value that means "compose it at export".

Not a path and not a repository: the template it stands for is the converted
checkpoint's own, which only the export environment can read, so
`export.run_export` writes it there -- `TEXT_PARTS_BLOCK`, then the checkpoint's
template -- and hands the exporter that file in place of this value. A plan that
carries it and cannot be composed exports nothing.
"""

CANONICAL_OR_COMPOSED_TEMPLATE = (
    "<LiteRT-LM's canonical chat template if it renders single turns as the checkpoint's own "
    "does, else the checkpoint's own behind litetune's text-parts block>"
)
"""Like `COMPOSED_TEMPLATE`, for a rule that names a `canonical_template`.

`export.compose_chat_template` reads the checkpoint's template as it does for
`COMPOSED_TEMPLATE` and writes the rule's canonical template in place of this
value when that renders every single-turn case in `template_checks` as the
checkpoint's own does; otherwise the composed one, under the same refusals.
"""

WRITTEN_AT_EXPORT = (COMPOSED_TEMPLATE, CANONICAL_OR_COMPOSED_TEMPLATE)
"""The template override values `export.run_export` replaces with a file it writes."""

QWEN3_CANONICAL_TEMPLATE = "litert-lm-v0.18.0-qwen3.jinja"
"""LiteRT-LM v0.18.0's `models/qwen3/chat_template.jinja`, as packaged here."""

MINICPM5_CANONICAL_TEMPLATE = "litert-lm-v0.18.0-minicpm5-litetune.jinja"
"""LiteRT-LM v0.18.0's `models/minicpm5/chat_template.jinja` with `CANONICAL_EDITS`' edits."""

QWEN35_CANONICAL_TEMPLATE = "litert-lm-v0.18.0-qwen3_5-litetune.jinja"
"""LiteRT-LM v0.18.0's `models/qwen3_5/chat_template.jinja` with `CANONICAL_EDITS`' edits."""

QWEN25_TOOL_TEMPLATE = "litert-lm-v0.18.0-qwen2_5-litetune.jinja"
"""LiteRT-LM v0.18.0's `models/qwen2_5/chat_template.jinja` with `CANONICAL_EDITS`' edit.

What a bundle of a Qwen 2.5 checkpoint trained with tool declarations carries
(`ModelRules.tool_path_template`). The template every other Qwen 2.5 bundle carries,
the checkpoint's own behind the text-parts block (`COMPOSED_TEMPLATE`), keeps a
tool response as the runtime hands it over, a list of parts, and prints that list
where the response belongs (rendered 2026-12-14 on LiteRT-LM 0.20.1, measurements
2026-12-14-tool-formats-research). LiteRT-LM's own prints a tool response's
`response`, but writes no system turn where the checkpoint's own writes its default
one ("You are Qwen, created by Alibaba Cloud. You are a helpful assistant."), so a
prompt with no system message would differ; the edit writes it. With it, a prompt
with declarations and a call turn render as the checkpoint's own does
(tests/test_qwen_tools.py, on Qwen/Qwen2.5-0.5B-Instruct's template at 7ae5576).
"""

GEMMA4_TOOL_TEMPLATE = "litert-lm-v0.20.0-gemma4-e2b-e4b-litetune.jinja"
"""LiteRT-LM v0.20.0's `models/gemma4/chat_template_e2b_e4b.jinja` with `CANONICAL_EDITS`' edits.

What a bundle of a Gemma 4 E2B or E4B checkpoint trained with tool declarations
carries (`ModelRules.tool_path_template`). The template the family's rule names
for every other Gemma 4 bundle, `chat_template.jinja` of
`litert-community/gemma-4-E2B-it-litert-lm` (`llm_images.TEMPLATE_SHA256`),
writes `\n\n` between `<|turn>system\n` and the first declaration, where the
checkpoint's own template -- the one training renders the prompt with --
writes none; so a model trained on the one would be served the other. This
one renders a prompt with declarations, with or without a system message, and a
call turn with string arguments, as the checkpoint's own does
(tests/test_gemma4_tools.py, on google/gemma-4-E2B-it's template); a null argument
in a conversation's history it writes `none`, where the checkpoint's writes `null`.
The first edit makes it print `bos_token` first, as the checkpoint's own does:
without it the exporter writes no start token (it writes one where plain
tokenization or the template puts the BOS first: `_tokenizer_prepends_bos`,
litert-torch 0.11.1), and the runtime then sent every prompt
without the BOS the model was trained after (measured 2026-12-14: 587 tokens
where the reference rendered 588, differing at position 0, on 640 of 640). The
second makes it write nothing between a system message and the first
declaration, where LiteRT-LM's file writes `\n` and the checkpoint's own nothing.
"""

GEMMA4_31B_TEMPLATE = "litert-lm-v0.20.0-gemma4-litetune.jinja"
"""LiteRT-LM v0.20.0's `models/gemma4/chat_template.jinja` with `CANONICAL_EDITS`' two edits.

What every bundle of a Gemma 4 31B checkpoint carries, with tool declarations or
without, as `--jinja_chat_template_override`.
LiteRT-LM's `models/gemma4/README.md` names this file the canonical template for 12B,
26B and 31B, and the bundle Google publishes for 31B carries it byte for byte
(`litert-community/gemma-4-31B-it-litert-lm` at fe36f5a6, `gemma-4-31B-it-gpu.litertlm`,
its LlmMetadata's `jinja_prompt_template`, sha256 739cc852...). The repository that
bundle sits in publishes no `chat_template.jinja`, so the per-variant repository the
E2B and E4B rules name has no 31B counterpart: an export pointed at it fails at its
last step, fetching the file (measured 2026-12-18, after a 90-minute export). E4B's
template is not a substitute: it writes no empty thought block after the generation
prompt where this one and the 31B checkpoint's own do, and verify's rendering check
found 47 runtime tokens against the reference's 51 on 200 of 200 prompts.
The first edit makes it print `bos_token` first. Google's bundle carries the BOS as a start
token in its metadata (`models/gemma4/LlmMetadataProto_26b_31b.pbtext`, start_token id
2), which the exporter writes only when the template renders one
(`_tokenizer_prepends_bos`); without it the runtime rendered 50 tokens where the
reference rendered 51, differing at position 0, on 200 of 200 prompts. With it, a
bundle of a tuned google/gemma-4-31B-it rendered the reference's token ids on all 200
prompts and the runtime's prefill count matched on 8 of 8 (2026-12-19). The second, as
for `GEMMA4_TOOL_TEMPLATE`, writes nothing between a system message and the first
declaration. The tool path has not been measured on this size.
"""

BOLT_TOOL_TEMPLATE = "litert-lm-v0.20.0-gemma4-e2b-e4b-bolt-litetune.jinja"
"""`GEMMA4_TOOL_TEMPLATE`'s upstream file with `CANONICAL_EDITS`' three edits, for Bolt.

What a bundle of an NVIDIA Nemotron 3.5 Bolt E2B or E4B checkpoint trained with
tool declarations carries (`ModelRules.tool_path_template`). Bolt's own chat
template (`BOLT_TEMPLATE_SHA256`) renders as Google's does on every case
recorded but a model message with text and tool calls, whose text it writes
before the calls. LiteRT-LM's file renders as Bolt's on every case recorded but
two: that turn, whose text it writes after the calls, and a system message
followed by declarations, where it writes `\n` between them and Bolt's and
Google's write nothing. The first two edits are Gemma 4's, the bos_token and no
`\n` there; the third writes a model message's text before its calls, as Bolt's
does (tests/test_nemotron_bolt.py, on renderings of Bolt's template,
`fixtures/nemotron-3.5-bolt-a72c56a.renderings.json`). As for
`GEMMA4_TOOL_TEMPLATE`, a null argument or response value in a conversation's
history it writes `none`, where Bolt's writes `null`; no case recorded has one.
"""

# sha256 of the chat template both Bolt checkpoints ship, `chat_template.jinja` and
# `tokenizer_config.json`'s `chat_template` alike, at
# nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16 a72c56a6 and -E4B-BF16 45cdd367.
BOLT_TEMPLATE_SHA256 = "eb6e372b1e1dbdb3782d3c264a292afb446df162d3afaed6a8d7052c570fb571"

LFM2_CANONICAL_TEMPLATE = "litert-lm-v0.20.0-lfm2-litetune.jinja"
"""LiteRT-LM v0.20.0's `models/lfm2/chat_template.jinja` with `CANONICAL_EDITS`' edits:
a conversation's tool history written as LFM2.5's own templates write it.

From v0.20.0 rather than v0.18.0, the tag the other packaged templates come from:
v0.20.0's reads `messages[0]` only when there is one (LiteRT-LM d3bcc69c, "guard
messages[0] against empty messages in model chat templates"), and prints an image
part as `<image>`, which litetune's text path never sends. Nothing else differs
(`git diff v0.18.0 v0.20.0 -- models/lfm2/chat_template.jinja`).
"""

LFM2_TOOL_LIST_CANONICAL_TEMPLATE = "litert-lm-v0.20.0-lfm2-tool-list-litetune.jinja"
"""`LFM2_CANONICAL_TEMPLATE`'s upstream file with `CANONICAL_EDITS`' edit: the list
of tools between `<|tool_list_start|>` and `<|tool_list_end|>`, as LFM2's own
templates write it."""

LFM2_VL_CANONICAL_TEMPLATE = "litert-lm-v0.20.0-lfm2-vl-litetune.jinja"
"""`LFM2_CANONICAL_TEMPLATE`'s upstream file with its five edits and one more: a message's
content read as a string as well as a list of parts, as LFM2.5-VL-450M's own template
reads it, so that transformers renders the rows `tune` trains through it as LiteRT-LM
renders the bundle's prompts. Every LFM2.5-VL-450M bundle carries it, pictures or none
(`_LFM2_VL_TEMPLATE_REASON`)."""

LFM2_THINK_CANONICAL_TEMPLATE = "litert-lm-v0.20.0-lfm2-think-litetune.jinja"
"""`LFM2_CANONICAL_TEMPLATE`'s upstream file with `CANONICAL_EDITS`' edit: the
generation prompt opens a think block, as LFM2.5-2.6B's own template does."""

# sha256 of each packaged canonical template's text after its provenance
# comment: the upstream file the comment names by path and git blob, byte for
# byte or with the edits `CANONICAL_EDITS` lists for it.
# `canonical_template_text` refuses a packaged file that is not.
CANONICAL_TEMPLATES = {
    QWEN3_CANONICAL_TEMPLATE: "4315c96833e8b2a21b878d70e8d2f6415416d5e23ed8ee0ae0a111a540d844f7",
    MINICPM5_CANONICAL_TEMPLATE: "4ef4aad4540889fa9904246ac89261940ac3c9d397c85a4aaeec2c6be5f81d8d",
    QWEN35_CANONICAL_TEMPLATE: "a25cb17845462872f17aee8f7debdc26b40ee8d155f2c499f38a3a4721e8f6d7",
    LFM2_CANONICAL_TEMPLATE: ("609461a3c31f3bf76b8dd220783d3639df96e0bc17a9fb02eb905e3465a084bb"),
    LFM2_TOOL_LIST_CANONICAL_TEMPLATE: (
        "2110550530e8e54222defe5f503757743984a5005ae71f7866aa148358b66c9e"
    ),
    LFM2_THINK_CANONICAL_TEMPLATE: (
        "9d092dae60d314328c065432b4ab48aeec154ba1bdce4478d5d12cb91695c05c"
    ),
    LFM2_VL_CANONICAL_TEMPLATE: (
        "20b6022de83bde9889600beb8948b9b36c7b661516fb1bd766f5daa0358b7b5e"
    ),
    GEMMA4_TOOL_TEMPLATE: "c159efc75dd6a36b0298db251b8b76ad79a9ae7dad4c589847d44e991079afb6",
    QWEN25_TOOL_TEMPLATE: "b4a05ffe75395b05cd2c3e240507c1ac5ab7caf560daea4ab0ef7bc3fa9d1d28",
    BOLT_TOOL_TEMPLATE: "17774f52800fb3935ecbbb507d60089ac8fd4dbd42ccee655368b9d702b88f47",
    GEMMA4_31B_TEMPLATE: "d2aa567ad8d816863b1d467302135ac5d56b2797524d778f96a0b35f792e6ce6",
}

# The edits that make a packaged LFM template write a conversation's tool history as
# the checkpoints' own templates write it (LFM2.5-350M at 9921cd4, LFM2-700M at
# 86f49fc, LFM2.5-2.6B at 7141b56): a call's arguments Python-style, in the order
# given, a string quoted and escaped, true, false and none as `True`, `False` and
# `None`; the reply's text before its calls; a tool's response as it was given, in
# LFM2's markers for the `lfm2` rule. LiteRT-LM renders a conversation's history again
# from the bundle's template on every message, so this is what the model is shown.
# `== none` because LiteRT-LM replaces MiniJinja's `none` test with "is undefined"
# (`template_checks.runtime_environment`). Rendered against the pinned templates in
# tests/test_lfm.py.
_LFM2_FORMAT_ARGS = (
    ("{%- macro render_tool_calls(tool_calls) -%}"),
    (
        "{%- macro format_arg_value(arg_value) -%}\n"
        "    {%- if arg_value is string -%}\n"
        '        {{- "\'" + (arg_value | replace("\\\\", "\\\\\\\\") | replace("\'", "'
        '\\\\\'") | replace("\\n", "\\\\n") | replace("\\r", "\\\\r")) + "\'" -}}\n'
        "    {%- elif arg_value is true -%}\n"
        "        {{- 'True' -}}\n"
        "    {%- elif arg_value is false -%}\n"
        "        {{- 'False' -}}\n"
        "    {%- elif arg_value == none -%}\n"
        "        {{- 'None' -}}\n"
        "    {%- elif arg_value is mapping or arg_value is iterable -%}\n"
        "        {{- arg_value | tojson -}}\n"
        "    {%- else -%}\n"
        "        {{- arg_value | string -}}\n"
        "    {%- endif -%}\n"
        "{%- endmacro -%}\n"
        "\n"
        "{%- macro render_tool_calls(tool_calls) -%}"
    ),
)
_LFM2_ARGS_IN_ORDER = (
    (
        "            {%- for arg_name, arg_value in func_args | dictsort -%}\n"
        "                {%- set args_ns.arg_strings = args_ns.arg_strings + [arg_name "
        "+ '=' + (arg_value | tojson)] -%}"
    ),
    (
        "            {%- for arg_name, arg_value in func_args | items -%}\n"
        "                {%- set args_ns.arg_strings = args_ns.arg_strings + [arg_name "
        "+ '=' + format_arg_value(arg_value)] -%}"
    ),
)
_LFM2_TEXT_BEFORE_CALLS = (
    (
        "        {%- if message['tool_calls'] -%}\n"
        "            {{- render_tool_calls(message['tool_calls']) -}}\n"
        "        {%- endif -%}\n"
        "        {{- format_content(message['content']) -}}"
    ),
    (
        "        {{- format_content(message['content']) -}}\n"
        "        {%- if message['tool_calls'] -%}\n"
        "            {{- render_tool_calls(message['tool_calls']) -}}\n"
        "        {%- endif -%}"
    ),
)
_LFM2_TOOL_RESPONSE = (
    ("{{- '<|im_start|>tool\\n' + format_tool_content(message['content']) + '<|im_end|>\\n' -}}"),
    ("{{- '<|im_start|>tool\\n' + format_content(message['content']) + '<|im_end|>\\n' -}}"),
)
_LFM2_TOOL_RESPONSE_MARKED = (
    ("{{- '<|im_start|>tool\\n' + format_tool_content(message['content']) + '<|im_end|>\\n' -}}"),
    (
        "{{- '<|im_start|>tool\\n<|tool_response_start|>' + format_content(message['con"
        "tent']) + '<|tool_response_end|><|im_end|>\\n' -}}"
    ),
)
# Arguments given as a JSON string are refused, as the checkpoints' own templates
# refuse them, where LiteRT-LM's writes the call without its arguments.
_LFM2_STRING_ARGS_REFUSED = (
    "            {%- endfor -%}\n"
    "        {%- endif -%}\n"
    "        {%- set tool_calls_ns.tool_calls",
    "            {%- endfor -%}\n"
    "        {%- elif func_args is string and (func_args | trim) not in ['', '{}', 'null'] -%}\n"
    "            {{- raise_exception('Tool call arguments must be a mapping, got a JSON-encoded "
    "string: parse arguments with json.loads() before applying the chat template') -}}\n"
    "        {%- endif -%}\n"
    "        {%- set tool_calls_ns.tool_calls",
)
# A message's content read as a string too, as LFM2.5-VL-450M's own template reads it
# (`parse_content`): `tune` and the reference render through transformers, which hand the
# template a text message's content as the string it is, and LiteRT-LM hands it a list of
# parts (`_LFM2_VL_TEMPLATE_REASON`).
_LFM2_STRING_CONTENT = (
    "{%- macro format_content(content) -%}\n" "    {%- for item in content -%}",
    "{%- macro format_content(content) -%}\n"
    "    {%- if content is string -%}\n"
    "        {{- content -}}\n"
    "    {%- else -%}\n"
    "    {%- for item in content -%}",
)
_LFM2_STRING_CONTENT_END = (
    "    {%- endfor -%}\n{%- endmacro -%}\n\n{%- macro format_tool_content",
    "    {%- endfor -%}\n    {%- endif -%}\n{%- endmacro -%}\n\n{%- macro format_tool_content",
)
_LFM2_HISTORY = (
    _LFM2_FORMAT_ARGS,
    _LFM2_ARGS_IN_ORDER,
    _LFM2_STRING_ARGS_REFUSED,
    _LFM2_TEXT_BEFORE_CALLS,
)

# The edits a packaged canonical template makes to the upstream file, as
# (sha256 of the upstream file, ((text, replacement), ...)): each text occurs
# once and is replaced in order. Each makes the template render a single turn, or
# for LFM a conversation's tool history, as the family's own checkpoint template
# does, which upstream's does not --
# tests/test_template_checks.py renders both before and after, and checks that
# these edits applied to the upstream fixture give the packaged text.
CANONICAL_EDITS: dict[str, tuple[str, tuple[tuple[str, str], ...]]] = {
    # LiteRT-LM's Qwen 2.5 template writes a system turn only for a system message or
    # tools; Qwen/Qwen2.5-0.5B-Instruct's own at 7ae5576 always writes one, with its
    # default system message where there is none, and puts the tools after it.
    QWEN25_TOOL_TEMPLATE: (
        "16c167641c699bda0948e9247f385adaac72ee3f969ed61d446fccd938b7c65b",
        (
            (
                (
                    "{%- if tools or messages[0]['role'] == 'system' -%}\n"
                    "    {{- '<|im_start|>system\\n' -}}\n"
                    "\n"
                    "    {%- if messages[0]['role'] == 'system' -%}\n"
                    "        {{- format_content(messages[0]['content']) -}}\n"
                    "    {%- endif -%}\n"
                    "\n"
                    "    {%- if tools -%}\n"
                    "        {%- if messages[0]['role'] == 'system' -%}\n"
                    "            {{- '\\n\\n' -}}\n"
                    "        {%- endif -%}\n"
                ),
                (
                    "{%- if true -%}\n"
                    "    {{- '<|im_start|>system\\n' -}}\n"
                    "\n"
                    "    {%- if messages[0]['role'] == 'system' -%}\n"
                    "        {{- format_content(messages[0]['content']) -}}\n"
                    "    {%- else -%}\n"
                    "        {{- 'You are Qwen, created by Alibaba Cloud. "
                    "You are a helpful assistant.' -}}\n"
                    "    {%- endif -%}\n"
                    "\n"
                    "    {%- if tools -%}\n"
                    "        {{- '\\n\\n' -}}\n"
                ),
            ),
        ),
    ),
    # Gemma 4's own template begins `{{- bos_token -}}`, LiteRT-LM's does not;
    # the exporter writes the BOS as the bundle's start token only for a template
    # that prints one, and LiteRT-LM's own Gemma 4 metadata carries it
    # (`models/gemma4/LlmMetadataProto.pbtext` at v0.20.0, start_token id 2).
    # And Gemma 4's own writes nothing between a system message and the first
    # declaration, where LiteRT-LM's writes `\n`.
    GEMMA4_TOOL_TEMPLATE: (
        "5cdb725e75377d5781c44649fcf72da05c3b13eaeb1e559f66b4366042487b5d",
        (
            (
                "{%- macro format_parameters(properties) -%}",
                "{{- bos_token -}}\n{%- macro format_parameters(properties) -%}",
            ),
            (
                "    {%- if tools -%}\n        {{- '\\n' -}}\n",
                "    {%- if tools -%}\n"
                "        {%- if not is_first_system -%}\n"
                "            {{- '\\n' -}}\n"
                "        {%- endif -%}\n",
            ),
        ),
    ),
    # Gemma 4's two edits, on the template LiteRT-LM names for 12B, 26B and 31B
    # (`GEMMA4_31B_TEMPLATE`). With them a conversation with declarations, a call and
    # a tool's response renders as google/gemma-4-31B-it's own template at 842da379
    # writes it (tests/test_gemma4_31b.py).
    GEMMA4_31B_TEMPLATE: (
        "739cc852ce9823b71687a854abfe231b46e97e12778294ab2e56484e797c8102",
        (
            (
                "{%- macro format_parameters(properties) -%}",
                "{{- bos_token -}}\n{%- macro format_parameters(properties) -%}",
            ),
            (
                "    {%- if tools -%}\n        {{- '\\n' -}}\n",
                "    {%- if tools -%}\n"
                "        {%- if not is_first_system -%}\n"
                "            {{- '\\n' -}}\n"
                "        {%- endif -%}\n",
            ),
        ),
    ),
    # Gemma 4's two edits, then one that renders as Bolt's own template does, in
    # two replacements: a model message's text before its tool calls -- one
    # writing it ahead of the calls, one no longer writing it after
    # (`BOLT_TOOL_TEMPLATE`).
    BOLT_TOOL_TEMPLATE: (
        "5cdb725e75377d5781c44649fcf72da05c3b13eaeb1e559f66b4366042487b5d",
        (
            (
                "{%- macro format_parameters(properties) -%}",
                "{{- bos_token -}}\n{%- macro format_parameters(properties) -%}",
            ),
            (
                "    {%- if tools -%}\n        {{- '\\n' -}}\n",
                "    {%- if tools -%}\n"
                "        {%- if not is_first_system -%}\n"
                "            {{- '\\n' -}}\n"
                "        {%- endif -%}\n",
            ),
            (
                "    {%- if message['tool_calls'] -%}\n"
                "        {%- for tool_call in message['tool_calls'] -%}",
                "    {%- if role != 'tool' and message['tool_calls'] -%}\n"
                "        {{- format_content(message['content']) -}}\n"
                "    {%- endif -%}\n"
                "\n"
                "    {%- if message['tool_calls'] -%}\n"
                "        {%- for tool_call in message['tool_calls'] -%}",
            ),
            (
                "    {%- else -%}\n"
                "        {{- format_content(message['content']) -}}\n"
                "        {%- if not message['tool_calls'] -%}\n"
                "            {%- set ns.prev_message_type = None -%}\n"
                "        {%- endif -%}",
                "    {%- elif not message['tool_calls'] -%}\n"
                "        {{- format_content(message['content']) -}}\n"
                "        {%- set ns.prev_message_type = None -%}",
            ),
        ),
    ),
    # LiteRT-LM's adds an empty think block when enable_thinking is undefined;
    # MiniCPM5-1B's own adds nothing then. And MiniCPM5-1B's own begins with
    # `{{- bos_token }}`, which LiteRT-LM's does not: the runtime renders it empty
    # either way, but the exporter writes the BOS as the bundle's start token, which
    # the runtime then prepends, only when the template it is handed prints one
    # (litert-torch 0.11.1, `_tokenizer_prepends_bos` in
    # `generative/export_hf/core/litert_lm_builder.py`). LiteRT-LM's own
    # metadata for the family carries that start token, `<s>`
    # (`models/minicpm5/LlmMetadataProto.pbtext` at v0.18.0, git blob 5b65487e).
    MINICPM5_CANONICAL_TEMPLATE: (
        "a634466cb817628316761c75829c01b5315038c3ed23f626f43026fafcda9535",
        (
            (
                "{%- macro format_content(content) -%}",
                "{{- bos_token -}}\n{%- macro format_content(content) -%}",
            ),
            (
                "    {%- if enable_thinking | default(false) -%}\n"
                "        {{- '<think>\\n' -}}\n"
                "    {%- else -%}\n"
                "        {{- '<think>\\n\\n</think>\\n\\n' -}}\n"
                "    {%- endif -%}",
                "    {%- if enable_thinking is defined -%}\n"
                "        {%- if enable_thinking is false -%}\n"
                "            {{- '<think>\\n\\n</think>\\n\\n' -}}\n"
                "        {%- elif enable_thinking is true -%}\n"
                "            {{- '<think>\\n' -}}\n"
                "        {%- endif -%}\n"
                "    {%- endif -%}",
            ),
        ),
    ),
    # Qwen3.5's own trims each message's text and the system message's, and
    # with enable_thinking undefined closes an empty think block; LiteRT-LM's
    # does neither and opens one.
    QWEN35_CANONICAL_TEMPLATE: (
        "ba2e9a48ec90026504236cf463d0d92b06409260382183a147e7377c706be13f",
        (
            (
                "{{- '\\n\\n' + format_content(messages[0]['content']) -}}",
                "{{- '\\n\\n' + format_content(messages[0]['content']) | trim -}}",
            ),
            (
                "{{- format_content(messages[0]['content']) -}}",
                "{{- format_content(messages[0]['content']) | trim -}}",
            ),
            (
                "{%- set content = format_content(message['content']) -%}",
                "{%- set content = format_content(message['content']) | trim -%}",
            ),
            (
                "{%- if enable_thinking | default(true) -%}",
                "{%- if enable_thinking is defined and enable_thinking is true -%}",
            ),
        ),
    ),
    # LFM2's own templates enclose the list of tools in `<|tool_list_start|>` and
    # `<|tool_list_end|>` (LFM2-700M at 86f49fc, LFM2.5-1.2B-JP-202606 at 52b8b44,
    # and the card's tool-use steps), and LiteRT-LM's prints the list bare.
    LFM2_TOOL_LIST_CANONICAL_TEMPLATE: (
        "9a9e26c49f13fc5fd4db9e0e01f68d728d3a2605cb0335e990eb115eca7c0366",
        (
            (
                "{%- set tools_block = 'List of tools: [' + (tools_ns.tool_strings | join(', '))"
                " + ']' -%}",
                "{%- set tools_block = 'List of tools: <|tool_list_start|>[' + "
                "(tools_ns.tool_strings | join(', ')) + ']<|tool_list_end|>' -%}",
            ),
            *_LFM2_HISTORY,
            _LFM2_TOOL_RESPONSE_MARKED,
        ),
    ),
    # LFM2.5-2.6B's own template ends its generation prompt with `<think>`, with
    # no switch (its card: "a pure reasoning model that always thinks before it
    # answers"); LiteRT-LM's ends it after the role. The edit writes the marker
    # in two pieces so that the template's text holds no `<think>`: the exporter
    # declares a `thought` channel for a template whose text does
    # (`build_llm_metadata` in `litert_lm_builder.py`, litert-torch 0.11.1),
    # and with that channel and a prompt that opens it, litert-lm 0.20.0 put the
    # reply in the channel and left its text empty, and prefilled one token more
    # than the prompt holds (measured 2026-12-13 on LFM2.5-350M exported with this
    # edit written whole, CPU; lora_project/measurements/2026-12-13-lfm-text/).
    LFM2_THINK_CANONICAL_TEMPLATE: (
        "9a9e26c49f13fc5fd4db9e0e01f68d728d3a2605cb0335e990eb115eca7c0366",
        (
            (
                "{%- if add_generation_prompt -%}\n    {{- '<|im_start|>assistant\\n' -}}",
                "{%- if add_generation_prompt -%}\n"
                "    {{- '<|im_start|>assistant\\n' + '<' + 'think>' -}}",
            ),
            *_LFM2_HISTORY,
            _LFM2_TOOL_RESPONSE,
        ),
    ),
    # LFM2.5's own templates write a conversation's tool history otherwise than
    # LiteRT-LM's (`_LFM2_HISTORY`).
    LFM2_CANONICAL_TEMPLATE: (
        "9a9e26c49f13fc5fd4db9e0e01f68d728d3a2605cb0335e990eb115eca7c0366",
        (*_LFM2_HISTORY, _LFM2_TOOL_RESPONSE),
    ),
    # LFM2.5-VL-450M's: LFM2.5's, and a message's content read as a string too
    # (`_LFM2_STRING_CONTENT`), written as two pieces of one edit.
    LFM2_VL_CANONICAL_TEMPLATE: (
        "9a9e26c49f13fc5fd4db9e0e01f68d728d3a2605cb0335e990eb115eca7c0366",
        (*_LFM2_HISTORY, _LFM2_TOOL_RESPONSE, _LFM2_STRING_CONTENT, _LFM2_STRING_CONTENT_END),
    ),
}

# Where a packaged canonical template's provenance comment ends; the upstream
# text follows it.
CANONICAL_HEADER_END = "-#}\n"

# The chat templates each packaged canonical template is LiteRT-LM's version
# of, by the sha256 of the template's text as a checkpoint ships it -- the
# `chat_template` of its tokenizer_config.json, which is what transformers'
# AutoTokenizer reads and `export._COMPOSE_SCRIPT` hashes -- and where those
# bytes were read. A checkpoint that ships one of these unchanged is in that
# model family's own chat format, and LiteRT-LM v0.18.0 publishes
# `models/qwen3/chat_template.jinja` as its template for Qwen 3's format
# (`models/qwen3/README.md`: "Canonical LiteRT-LM prompt templates and
# metadata configuration for the Qwen 3 model family"; the conversion it
# describes passes the metadata carrying it). `export._canonical_basis` offers
# the canonical template on that ground to a checkpoint with no training
# record, and it is chosen only if the single-turn renderings match. That is a
# compatibility heuristic, not training provenance: these bytes say which chat
# format a checkpoint's tokenizer is configured for, not what its weights were
# trained on.
#
# Read from the Hub on 2026-10-14: Qwen/Qwen3-1.7B (70d244c), -4B (1cfa9a7),
# -8B (b968826), -14B (40c0698), -32B (9216db5) and -30B-A3B (ad44e77) ship
# these same bytes, so the one digest is theirs too -- though the qwen-3 rule
# claims only names containing Qwen3-0.6B, Qwen3-1.7B or Qwen3-8B, so of them only
# the 1.7B and the 8B reach this.
# Qwen/Qwen3-0.6B-Base at da87bfb ships other bytes (sha256 87a2728c...), and
# is left out: nothing here establishes which format a base model is in.
#
# MiniCPM5-1B and Qwen3.5 ship their templates as chat_template.jinja, which
# transformers' AutoTokenizer reads as it reads a tokenizer_config.json's: read
# from the Hub on 2026-10-20, openbmb/MiniCPM5-1B at 87179e5 has no
# `chat_template` in tokenizer_config.json, and Qwen/Qwen3.5-0.8B (2fc0636) and
# -2B (15852e8) ship the same bytes in both places, so the one digest is both
# sizes'.
# Qwen/Qwen3.5-4B's chat_template.jinja at 851bf6e, which -9B, -27B and -35B-A3B ship too.
QWEN35_4B_TEMPLATE_SHA256 = "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715"
CANONICAL_UPSTREAM: dict[str, dict[str, str]] = {
    QWEN3_CANONICAL_TEMPLATE: {
        "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8": (
            "Qwen/Qwen3-0.6B's own at c1899de289a04d12100db370d81485cdf75e47ca "
            "(tokenizer_config.json; tests/fixtures/qwen3-0.6b-c1899de.chat_template.jinja)"
        ),
    },
    MINICPM5_CANONICAL_TEMPLATE: {
        "7451a05cf1e28a79d97d7c0bc951028c0b1915119bf9046acd06a0e3d931f47c": (
            "openbmb/MiniCPM5-1B's own at 87179e5c1f455ef22e6223592d2d61351b525bfc "
            "(chat_template.jinja; tests/fixtures/minicpm5-1b-87179e5.chat_template.jinja)"
        ),
    },
    QWEN35_CANONICAL_TEMPLATE: {
        "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80": (
            "Qwen/Qwen3.5-0.8B's own at 2fc06364715b967f1860aea9cf38778875588b17 "
            "(chat_template.jinja; tests/fixtures/qwen3.5-0.8b-2fc0636.chat_template.jinja)"
        ),
        # Read from the Hub on 2026-12-22: Qwen/Qwen3.5-9B, -27B and -35B-A3B ship these
        # bytes too. Their single turns render as the canonical template's only as the rule
        # renders them, with thinking off (`ModelRules.enable_thinking`).
        QWEN35_4B_TEMPLATE_SHA256: (
            "Qwen/Qwen3.5-4B's own at 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a "
            "(chat_template.jinja; tests/fixtures/qwen3.5-4b-851bf6e.chat_template.jinja)"
        ),
    },
    # Read from the Hub on 2026-12-10: LiquidAI/LFM2.5-350M at 9921cd4d and
    # LiquidAI/LFM2.5-1.2B-Instruct at b9d816ab ship the same chat_template.jinja,
    # and no `chat_template` in tokenizer_config.json. Read on 2026-12-13:
    # LiquidAI/LFM2.5-1.2B-Thinking at fa4681e3 ships those bytes too; -230M and
    # -1.2B-JP ship templates of their own, and so do LFM2-700M, -2.6B and
    # -2.6B-Exp (one template, the same bytes), LFM2.5-1.2B-JP-202606 and
    # LFM2.5-2.6B. None of them has a `chat_template` in tokenizer_config.json.
    LFM2_CANONICAL_TEMPLATE: {
        "ba551d58630afa3190b1be3602e28301f3d2e9bbac978dfc49d6d825171648b6": (
            "LiquidAI/LFM2.5-350M's own at 9921cd4d82c0e3986887aa4b376f9446729ef8a3, "
            "LiquidAI/LFM2.5-1.2B-Instruct's at b9d816ab510f9a28dca37cb182e9da8b0226e13c and "
            "LiquidAI/LFM2.5-1.2B-Thinking's at fa4681e33c27d2861d1eacc9d29ccb68840344a0 "
            "(chat_template.jinja; tests/fixtures/lfm2.5-350m-9921cd4.chat_template.jinja)"
        ),
        "c5b67247c9f736f6c40eaa91ae1ef27dc67f5b041eedaadb97a1bea5030fb0ff": (
            "LiquidAI/LFM2.5-230M's own at 40cb2ad3b3044d5a41eee083a6103c8b523afa45 "
            "(chat_template.jinja; tests/fixtures/lfm2.5-230m-40cb2ad.chat_template.jinja)"
        ),
        "f05bf4b967dc993bdc7a2fe6e43759ee218eb0eb340d68b063e1c4f8ad148176": (
            "LiquidAI/LFM2.5-1.2B-JP's own at 58ef35ca21bb2d3ef6e320a938765a9727aefc5d "
            "(chat_template.jinja; tests/fixtures/lfm2.5-1.2b-jp-58ef35c.chat_template.jinja)"
        ),
    },
    LFM2_TOOL_LIST_CANONICAL_TEMPLATE: {
        "5504d163d879bfb6fd4135b7fa3d56768b2e69dd718338f7b146750289f46ab0": (
            "LiquidAI/LFM2-700M's own at 86f49fc9a3800c3a325b7320bde179c318062583, "
            "LiquidAI/LFM2-2.6B's at 36ed799f7024ef169ba92ffe184821835e15cc66 and "
            "LiquidAI/LFM2-2.6B-Exp's at 2251c865342649ffb4a9f57d07ab2428bb552cf5 "
            "(chat_template.jinja; tests/fixtures/lfm2-700m-86f49fc.chat_template.jinja)"
        ),
        "89e790f027916b5a2bca145a6a8454e06ffc7a5043bf3b6d97829aff86bb543f": (
            "LiquidAI/LFM2.5-1.2B-JP-202606's own at 52b8b4475311a63bf839c6494f78f8ad59d13515 "
            "(chat_template.jinja; "
            "tests/fixtures/lfm2.5-1.2b-jp-202606-52b8b44.chat_template.jinja)"
        ),
    },
    LFM2_THINK_CANONICAL_TEMPLATE: {
        "ea663864491de7ade391839479860ca95541f892f72665c73251fbd4643b1bef": (
            "LiquidAI/LFM2.5-2.6B's own at 7141b56cd4650af95c7c7b86983443aed050c96a "
            "(chat_template.jinja; tests/fixtures/lfm2.5-2.6b-7141b56.chat_template.jinja)"
        ),
    },
}


def canonical_template_text(name: str) -> str:
    """The packaged canonical template `name`, provenance comment included.

    Raises ValueError when the text after the comment is not the text its
    sha256 is pinned to -- the upstream file, or it with `CANONICAL_EDITS`' edits:
    a bundle must carry what the comment says it does.
    """
    text = Path(packaged_template(name)).read_bytes().decode("utf-8")
    header, found, body = text.partition(CANONICAL_HEADER_END)
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    if not found or not header.startswith("{#-") or digest != CANONICAL_TEMPLATES.get(name):
        raise ValueError(
            f"the packaged {name} is not the template its sha256 is pinned to "
            f"({CANONICAL_TEMPLATES.get(name)}); after its comment it hashes to {digest}"
        )
    return text


# Sourced from the runtime and measured on it. From LiteRT-LM v0.18.0
# `ModelDataProcessor::MessageToTemplateInput` (`model_data_processor.h`) hands
# the template every message's content as a list of parts, through
# `NormalizeMessageContent` (`data_utils.cc`, LiteRT-LM #3544), and the Qwen
# processor's own override, which handed a single text part over as the string
# in v0.17.1 (`qwen3_data_processor.cc`), is gone. Both Qwen checkpoints'
# templates read `content` as a string.
#
# "As the exporter reads it": given no override and its default
# `use_jinja_template`, litert-torch's exporter embeds the `chat_template` of
# `transformers.AutoTokenizer.from_pretrained` on the model it converts
# (`export_lib.py`, `litert_lm_builder.py` `package_model`).
# `export.compose_chat_template` loads the tokenizer the same way, in the same
# environment, and falls back to `chat_template.json` as `export_lib.load_model`
# does. Where the two part: a tokenizer carrying several named templates, of
# which litetune takes "default" where the exporter would unpack the dict into
# three prompt parts (`build_llm_metadata` in `litert_lm_builder.py`), raising unless it holds
# exactly three; and
# what it refuses -- no template after that fallback, one that is only
# whitespace, one with a carriage return (the exporter reads the override file
# in text mode, in `litert_lm_builder.py`, so it could not arrive unchanged),
# and one the block is not for.
#
# The cases and the renderer are `template_checks`': the checkpoint's side as
# training rendered it, the bundle's as the export environment's Jinja2
# configured as LiteRT-LM v0.18.0 configures MiniJinja.
_SINGLE_TURN_SAID = (
    "one that, given single-turn prompts -- with and without a system message, the text in one "
    "part and in two, enable_thinking undefined, true and false, with no tools and with one -- "
    "as parts behind the block, does not print what the checkpoint's template prints given them "
    "as strings through transformers, the way training rendered them"
)
_RENDERERS_SAID = (
    "The bundle's side is rendered by the export environment's Jinja2 configured as LiteRT-LM's "
    "MiniJinja, which is not the runtime: a template using what that renderer does not vouch "
    "for is not checked, and verify's rendering check is what checks the runtime, on single "
    "turns. Whether a bundle holds a conversation past its first message, in the contexts "
    "checked, is checked after export for every family, and a bundle that does not says so in "
    "the report"
)

_COMPOSED_SAID = (
    "At export litetune "
    "reads the checkpoint's own chat template as the exporter reads it, through transformers' "
    "AutoTokenizer on the model being converted, and hands the exporter that template, "
    "unchanged, behind a block that turns a list of text parts back into the string, then "
    "reads each bundle's template back -- so a checkpoint this rule claims keeps its own "
    "template, or no bundle is handed over: one that does not carry it fails its recipe, and "
    "litetune tries to rename it with a '.refused' suffix, naming the path it ends up at. It "
    f"refuses a template the block is not for: {_SINGLE_TURN_SAID}. {_RENDERERS_SAID}"
)

_TEXT_PARTS_REASON = (
    "LiteRT-LM from 0.18.0 hands a bundle's template each message's content as a list of "
    "parts, and the chat templates of Qwen3 0.6B and Qwen2.5 0.5B Instruct read it as a "
    "string. Measured 2026-10-08 on litert-lm 0.18.0: a Qwen3 0.6B bundle carrying its "
    "checkpoint's template rendered '<|im_start|>user\\n<|im_end|>' -- the user's text gone, "
    "no error -- where 0.17.1 rendered it; with Qwen2.5's template every send failed, because "
    "it adds the list to a string, which the runtime's MiniJinja refuses. " + _COMPOSED_SAID
)

# granite-4.1-3b's template at c065040 reads a list of parts itself, and joins the
# text parts with a newline, where training rendered the one string: the two-part
# cases in tests/test_template_checks.py.
_GRANITE_TEMPLATE_REASON = (
    "LiteRT-LM from 0.18.0 hands a bundle's template each message's content as a list of "
    "parts. granite-4.1-3b's chat template reads such a list itself, but joins its text "
    "parts with a newline, so a message the runtime hands over in more than one part renders "
    "otherwise than the one string training rendered. " + _COMPOSED_SAID
)


# Sourced. Qwen3 0.6B's template (`Qwen/Qwen3-0.6B` at c1899de, the fixture
# `tests/fixtures/qwen3-0.6b-c1899de.chat_template.jinja`) renders an assistant
# turn after `ns.last_query_index` -- the last user message -- with
# `<think>\n`, its reasoning and `\n</think>\n\n`, and an earlier one without:
# the reply a conversation has just received is rendered one way while it is
# last and the other once the next user message arrives, and
# `Conversation::GetSingleTurnTextFromFullHistory` (`conversation.cc`, LiteRT-LM
# v0.18.0) refuses the second rendering because it does not begin with the
# first (google-ai-edge/LiteRT-LM#3443). LiteRT-LM v0.18.0's own Qwen 3
# template (`models/qwen3/chat_template.jinja`) prints a reply's text as it is
# wherever the reply falls, and reads the list of parts itself. Which of the
# two a checkpoint renders, and how each renders single turns, is
# `template_checks`' to show, and tests/test_template_checks.py renders both.
def _canonical_said(packaged: str, renderer: str, own: str, format_said: str) -> str:
    """How litetune chooses between the rule's packaged canonical template and the composed
    one at export, for a family whose canonical template is named `packaged` and then
    `renderer`, offered without a training record to a checkpoint whose template is
    `own`'s, byte for byte."""
    return (
        f"At export litetune reads the checkpoint's own chat template as the exporter reads it, "
        "through transformers' AutoTokenizer on the model being converted, and hands the exporter "
        f"{packaged} only when {renderer} renders single-turn prompts (with and without "
        "a system message, the text in one part and in two, enable_thinking undefined, true and "
        "false, with no tools and with one) exactly as the checkpoint's own renders them, and "
        "either the litetune.json `tune` wrote beside the checkpoint records that it was trained "
        "runtime_rendered without tool declarations -- one user message rendered through that "
        f"template -- or there is no litetune.json and the checkpoint's template is {own}'s "
        f"own, byte for byte: {format_said}. "
        "Otherwise -- a prerendered run, a run with declarations, which the record keeps only as a "
        "digest, a record it cannot read, no record and any other template, or a template that "
        "renders otherwise -- it hands the exporter the checkpoint's "
        "template behind a block that turns a list of text parts back into the string, and refuses "
        "a template the block is not for: "
        f"{_SINGLE_TURN_SAID}. It reads each bundle's template back, and one that does not carry "
        "the file handed over fails its recipe. " + _RENDERERS_SAID
    )


_QWEN3_TEMPLATE_REASON = (
    "LiteRT-LM from 0.18.0 hands a bundle's template each message's content as a list of "
    "parts, which Qwen3 0.6B's chat template reads as a string (measured 2026-10-08 on "
    "litert-lm 0.18.0: a bundle carrying it rendered '<|im_start|>user\\n<|im_end|>'), and "
    "LiteRT-LM renders a conversation's whole history again on every message and refuses one "
    "that does not begin with the previous rendering, which that template's think block breaks: "
    "it renders the latest reply with `<think>...</think>` and an earlier one without, so the "
    "second message of every conversation fails with INTERNAL (google-ai-edge/LiteRT-LM#3443). "
    "LiteRT-LM v0.18.0 publishes its own Qwen 3 template (models/qwen3/chat_template.jinja), "
    f"which litetune packages as {QWEN3_CANONICAL_TEMPLATE} with its sha256 pinned. "
) + _canonical_said(
    "LiteRT-LM's template",
    "LiteRT-LM's",
    "Qwen/Qwen3-0.6B",
    "Qwen 3's own chat format, which LiteRT-LM " "publishes that template for",
)

# Sourced: the fixtures `minicpm5-1b-87179e5.chat_template.jinja` (lines 30-40
# keep content only `if message.content is string`; line 6 passes `ensure_ascii`
# to `tojson`) and `litert-lm-v0.18.0-minicpm5.chat_template.jinja`, rendered in
# tests/test_template_checks.py.
_MINICPM5_TEMPLATE_REASON = (
    "LiteRT-LM from 0.18.0 hands a bundle's template each message's content as a list of "
    "parts, which MiniCPM5-1B's chat template keeps only when it is a string, so the user's "
    "text renders empty; behind litetune's text-parts block its tools branch passes "
    "`ensure_ascii` to `tojson`, which LiteRT-LM's MiniJinja does not take "
    "(google-ai-edge/LiteRT-LM#3576), and a reply with a think block renders otherwise once "
    "the next message arrives, which LiteRT-LM refuses from a conversation's second message. "
    "LiteRT-LM v0.18.0 publishes its own MiniCPM5 template (models/minicpm5/chat_template.jinja), "
    "which reads parts and holds a conversation, but with enable_thinking undefined adds an "
    "empty think block the checkpoint's own does not add, and prints no BOS where the "
    "checkpoint's own prints `<s>`, so the exporter would write no start token for the "
    "runtime to prepend in its place. litetune packages it as "
    f"{MINICPM5_CANONICAL_TEMPLATE} with those two edits, so that it renders as the "
    "checkpoint's own, its sha256 pinned, and refuses a bundle whose start token is not the "
    "one the template was checked with. "
) + _canonical_said(
    "that template",
    "it",
    "openbmb/MiniCPM5-1B",
    "MiniCPM5's own chat format, which LiteRT-LM " "publishes its template for",
)

# Sourced: the fixtures `qwen3.5-0.8b-2fc0636.chat_template.jinja` and
# `litert-lm-v0.18.0-qwen3_5.chat_template.jinja`, rendered in
# tests/test_template_checks.py.
_QWEN35_TEMPLATE_REASON = (
    "Qwen3.5's chat template reads a list of parts itself, but LiteRT-LM renders a "
    "conversation's whole history again on every message and refuses one that does not "
    "begin with the previous rendering, and that template renders the latest reply with a "
    "think block and an earlier one without, so the second message of a conversation fails "
    "(google-ai-edge/LiteRT-LM#3166). LiteRT-LM v0.18.0 publishes its own Qwen 3.5 template "
    "(models/qwen3_5/chat_template.jinja), which holds a conversation, but does not trim a "
    "message's text as the checkpoint's own does, and with enable_thinking undefined opens a "
    "think block where the 0.8B's and 2B's close an empty one. litetune packages it as "
    f"{QWEN35_CANONICAL_TEMPLATE} with those four edits, so that it renders as the checkpoint's "
    "own, its sha256 pinned. Like LiteRT-LM's, it prints a message's text and tool-response "
    "parts only, where the checkpoint's own prints image and video placeholders: litetune's "
    "text path sends neither, and a bundle carrying it reads no media. "
) + _canonical_said(
    "that template",
    "it",
    "Qwen/Qwen3.5-0.8B",
    "Qwen 3.5's own chat format, which LiteRT-LM " "publishes its template for",
)


# Sourced: the fixtures `lfm2.5-350m-9921cd4.chat_template.jinja`,
# `lfm2.5-230m-40cb2ad`, `lfm2.5-1.2b-jp-58ef35c` and
# `litert-lm-v0.20.0-lfm2.chat_template.jinja`, rendered in tests/test_lfm.py.
_LFM2_HISTORY_SAID = (
    "a reply's tool calls after its text, their arguments Python-style in the order given, "
    "arguments given as a JSON string refused, and a tool's response as given; a float "
    "argument is printed as LiteRT-LM's MiniJinja prints it, which for one written with an "
    "exponent in Python, 1e-07 or 1e+20, is other digits"
)

_LFM2_TEMPLATE_REASON = (
    "The chat templates of LFM2.5-230M, -350M, -1.2B-Instruct and -1.2B-Thinking read each "
    "message with `.get()`, which LiteRT-LM's MiniJinja does not take on a message, so behind "
    "litetune's text-parts block they fail every single-turn case checked; LFM2.5-1.2B-JP's "
    "renders behind it as through transformers. LiteRT-LM v0.20.0 publishes its own LFM2 "
    "template (models/lfm2/chat_template.jinja), which reads a list of parts, renders every "
    "single-turn case checked -- tools included -- as each of these checkpoints' own renders "
    "it through transformers, and holds a conversation. litetune packages it with five edits "
    f"that write a conversation's tool history as LFM2.5-350M's own does ({_LFM2_HISTORY_SAID}) "
    f"as {LFM2_CANONICAL_TEMPLATE}, its sha256 pinned. Like the checkpoint's own it prints the "
    "BOS, so the exporter writes `<|startoftext|>` as the bundle's start token. Past the "
    "first turn the two part (tests/test_lfm.py): an earlier reply keeps its think block in "
    "the bundle's template and loses it in every one of these checkpoints' own, which is what "
    "lets each rendering of a conversation begin with the one before; LFM2.5-230M's own writes "
    "a string argument unescaped and a list argument Python-style, and LFM2.5-1.2B-JP's writes "
    "no tool calls at all, where the bundle's writes them as LFM2.5-350M's, -1.2B-Instruct's "
    "and -1.2B-Thinking's own do. "
) + _canonical_said(
    "that template",
    "it",
    "LiquidAI/LFM2.5-350M, LiquidAI/LFM2.5-1.2B-Instruct, LiquidAI/LFM2.5-1.2B-Thinking, "
    "LiquidAI/LFM2.5-230M or LiquidAI/LFM2.5-1.2B-JP",
    "LFM2.5's own chat format, which LiteRT-LM publishes its template for",
)

# Sourced: the fixtures `lfm2-700m-86f49fc.chat_template.jinja` (LFM2-700M's, -2.6B's
# and -2.6B-Exp's bytes) and `lfm2.5-1.2b-jp-202606-52b8b44.chat_template.jinja`,
# rendered in tests/test_lfm.py.
_LFM2_TOOL_LIST_TEMPLATE_REASON = (
    "The chat template LFM2-700M, LFM2-2.6B and LFM2-2.6B-Exp ship reads each message with "
    "`.get()`, which LiteRT-LM's MiniJinja does not take on a message, so behind litetune's "
    "text-parts block it fails every single-turn case checked; LFM2.5-1.2B-JP-202606's renders "
    "behind it as through transformers. LiteRT-LM v0.20.0's LFM2 template "
    "(models/lfm2/chat_template.jinja) renders every single-turn case "
    "without tools as they do, and with tools prints the list of tools bare where they enclose "
    "it in `<|tool_list_start|>` and `<|tool_list_end|>`. litetune packages that template with "
    "six edits, the two markers around the list and a conversation's tool history as "
    f"LFM2-700M's own writes it ({_LFM2_HISTORY_SAID}, between `<|tool_response_start|>` and "
    f"`<|tool_response_end|>`), as {LFM2_TOOL_LIST_CANONICAL_TEMPLATE}, its "
    "sha256 pinned; it renders every single-turn case checked, tools included, as these "
    "checkpoints' own do, and holds a conversation. Like theirs it prints the BOS, so the "
    "exporter writes `<|startoftext|>` as the bundle's start token. Past the first turn "
    "(tests/test_lfm.py) the bundle's writes a conversation as LFM2-700M's own does, and "
    "LFM2.5-1.2B-JP-202606's own writes no tool calls at all. "
) + _canonical_said(
    "that template",
    "it",
    "LiquidAI/LFM2-700M, LiquidAI/LFM2-2.6B, LiquidAI/LFM2-2.6B-Exp or "
    "LiquidAI/LFM2.5-1.2B-JP-202606",
    "LFM2's own chat format, which LiteRT-LM publishes its template for",
)

# Sourced: the fixture `lfm2.5-2.6b-7141b56.chat_template.jinja`, rendered in
# tests/test_lfm.py, and LiquidAI/LFM2.5-2.6B's model card at 7141b56c.
_LFM2_THINK_TEMPLATE_REASON = (
    "LFM2.5-2.6B's own chat template reads each message with `.get()`, which LiteRT-LM's "
    "MiniJinja does not take on a message, so behind litetune's text-parts block it fails every "
    "single-turn case checked; and it ends every generation prompt with `<think>`, with no "
    "switch (its model card: 'a pure reasoning model that always thinks before it answers'). "
    "LiteRT-LM v0.20.0's LFM2 template (models/lfm2/chat_template.jinja) ends the generation "
    "prompt after the role. litetune packages it with six edits, `<think>` after the role and "
    f"a conversation's tool history as the checkpoint's own writes it ({_LFM2_HISTORY_SAID}), "
    f"as {LFM2_THINK_CANONICAL_TEMPLATE}, its sha256 pinned; it renders every single-turn case "
    "checked, tools included, as the checkpoint's own does, and holds a conversation. Like the "
    "checkpoint's own it prints the BOS, so the exporter writes `<|startoftext|>` as the "
    "bundle's start token. A runtime_rendered run trains its completions after that `<think>`, "
    "as the reference and the runtime then prompt it. Past the first turn the two part "
    "(tests/test_lfm.py): a reply's reasoning, its think block or the text through its "
    "`</think>`, stays in the bundle's template in every later turn, which is what lets each "
    "rendering of a conversation begin with the one before, and the checkpoint's own drops it "
    "from every reply before the last user turn. "
) + _canonical_said(
    "that template",
    "it",
    "LiquidAI/LFM2.5-2.6B",
    "LFM2.5-2.6B's own chat format",
)

# Sourced: transformers 5.16.1's `models/lfm2/modeling_lfm2.py` (`Lfm2Attention`,
# `Lfm2ShortConv`, `Lfm2MLP`) and Liquid AI's TRL recipe
# (docs.liquid.ai/lfm/fine-tuning/trl, read 2026-12-10), which passes
# `target_modules="all-linear"` and warns that "names copied from Llama/Qwen
# recipes do not necessarily exist in LFMs".
_LFM2_LORA_TARGETS_REASON = (
    "LFM2's layers are not named as the seven projections are. In transformers 5.16.1 its "
    "attention layers project through q_proj, k_proj, v_proj and out_proj, its short-"
    "convolution layers through in_proj and out_proj around a Conv1d, and every layer's MLP "
    "through w1, w2 and w3; of the seven names only q_proj, k_proj and v_proj exist, and only "
    "in the attention layers. Liquid AI's own LoRA recipe passes target_modules='all-linear', "
    "which peft resolves to every nn.Linear but the output layer: these eight names, `out_proj` "
    "reaching both kinds of layer. The Conv1d itself is not adapted, as all-linear does not "
    "adapt it"
)

# Sourced: transformers 5.16.1's `models/lfm2/modeling_lfm2.py`: `Lfm2DecoderLayer`
# keeps its MLP as `feed_forward`, and `Lfm2MLP` sizes w1, w3 and w2 from
# `intermediate_size` through `block_auto_adjust_ff_dim`.
_LFM2_MLP_SLOTS_REFUSED = (
    "LFM2's base gets attention slots only: its MLP sits under `feed_forward` and projects "
    "through w1, w3 and w2, not the gate_proj, up_proj and down_proj under `mlp` that "
    "litetune's MLP slots hook, and where config.json sets block_auto_adjust_ff_dim it is not "
    "its intermediate_size wide -- transformers 5.16.1 sizes it to two thirds of it, rounded "
    "up to a multiple of block_multiple_of, 4,608 on LFM2.5-350M where config.json says 6,656. "
    "MLP slots have not been exported for this family"
)

# Sourced: LiteRT-LM e1f86b05 (in v0.20.0 and v0.21.0), whose message says its zeroing of the
# state buffers covers a new sequence and a rewind to step 0 and that "Rewinds to a
# step > 0 ... are not covered here"; and the run in MEASUREMENTS.md, "LiquidAI LFM2.5".
_LFM2_REWIND_REASON = (
    "LFM2's short-convolution layers carry a state that a rewind does not take back: LiteRT-LM "
    "v0.20.0 zeroes it for a new conversation and a rewind to step 0 (e1f86b05), and its own "
    "commit message says rewinds to a later step are not covered. Measured on a decision "
    "fine-tune of LFM2.5-350M (2026-12-10): scored by rewinding one session to the prompt after "
    "each option, the float32 bundle was up to 6.67 nats per token from the PyTorch reference "
    "on every option of the four twin rows"
)

# Sourced: the checkpoint's `model.safetensors` at fc6221ca read 2026-12-23 (92 of the eight
# names' modules under `model.language_model`, 48 under `model.vision_tower`), and
# transformers 5.27.1's `modeling_lfm2_vl.py`.
_LFM2_VL_LORA_CONTAINER_REASON = (
    "the checkpoint is multimodal and its SigLIP2 vision tower uses four of the projection "
    "names its LFM2 text decoder does -- q_proj, k_proj, v_proj and out_proj -- so a "
    "name-suffix match reaches both: 48 modules in the vision tower against 92 in the text one "
    "on LiquidAI/LFM2.5-VL-450M at fc6221ca. Scoping to `language_model` adapts the text "
    "decoder alone and leaves the tower the converted bundle's vision encoder is exported from "
    "as the base's"
)

# Sourced: the fixture `lfm2.5-vl-450m-fc6221c.chat_template.jinja` (the checkpoint's own,
# sha256 309e586e...; its assistant branch writes `<|im_end|>` inside `if message.content is
# defined`, its `format_arg_value` writes a string between double quotes as it is, and with
# tools it writes `strftime_now`'s date), and `prepare` on 60 google/mobile-actions rows with
# its seven declarations in a private copy, which refused them for what follows a call
# (lora_project/measurements/2026-12-23-vlm-tune-spike/part1b/). tests/test_lfm_vl.py renders
# `LFM2_VL_CANONICAL_TEMPLATE` against the checkpoint's own through transformers -- a row with a
# picture, its ending, and every single-turn case without tools, the same text -- and through
# litetune's MiniJinja renderer.
_LFM2_VL_TEMPLATE_REASON = (
    "LFM2.5-VL-450M's own chat template closes a reply with `<|im_end|>` only where the reply "
    "has text, so a call trained from it would never stop; it writes a string argument between "
    "double quotes as it is, and with tools it opens the system turn with the date of the day it "
    "renders. Every LFM2.5-VL-450M bundle, text rows' and pictures' alike, carries "
    f"{LFM2_VL_CANONICAL_TEMPLATE} in its place, its sha256 pinned: LiteRT-LM v0.20.0's LFM2 "
    "template with the five edits that write a conversation's tool history as LFM2.5-350M's own "
    f"does ({_LFM2_HISTORY_SAID}), and one that reads a message's content as a string as well "
    "as a list of parts, as the checkpoint's own does. It renders a prompt with a picture, the "
    "ending after an answer, and every single-turn case without tools as the checkpoint's own "
    "renders them through transformers; with tools it writes the list as LFM2.5's own templates "
    "do, without the date, and ends a call with `<|im_end|>`. A run with tool declarations "
    "renders its rows with it in `prepare` and `tune`, and the checkpoint `tune` writes carries "
    "it as its own. Like the checkpoint's own it prints the BOS, so the exporter writes "
    "`<|startoftext|>` as the bundle's start token"
)

# Sourced: LiquidAI/LFM2.5-VL-450M's int8 export for text alone on 2026-12-23, without the
# module (`KeyError: 'AutoModelForImageTextToText'`) and with it (a bundle);
# `lfm2_vl_export.TEXT_EXTENSION_SOURCE` cites the exporter's lines.
_LFM2_VL_TEXT_EXTENSION_REASON = (
    "litert-torch 0.11.1 loads an lfm2_vl checkpoint exported for text by looking "
    "AutoModelForImageTextToText up in transformers' module dictionary, where transformers' "
    "lazy module puts it only once it has been read, and the export failed with KeyError "
    "without it; this module reads it, and does nothing else"
)

# The packaged chat template every SmolVLM2-500M bundle carries: the checkpoint's own, from
# `chat_template.json` at 4cde9d20 (tests/fixtures/smolvlm2-500m-4cde9d2.chat_template.jinja),
# with one edit: an image part is written as the processor writes a picture around its soft
# tokens, `<image_soft_token>` where LiteRT-LM's FastVLM processor puts them, in place of
# `<image>` (`llm_images.SMOLVLM2_TEMPLATE`).
SMOLVLM2_TEMPLATE_FILE = "smolvlm2-500m-fast-vlm.jinja"

# Sourced: the checkpoint's `model.safetensors` at 4cde9d20 read 2026-12-23 (32 of each of the
# seven names under `model.text_model`; q_proj, k_proj and v_proj 12 each under
# `model.vision_model`, beside out_proj, fc1 and fc2), and transformers 5.27.1's
# `modeling_smolvlm.py`.
_SMOLVLM2_LORA_CONTAINER_REASON = (
    "the checkpoint is multimodal and its SigLIP vision tower uses three of the projection names "
    "its Llama text decoder does -- q_proj, k_proj and v_proj -- so a name-suffix match reaches "
    "both: 36 modules in the vision tower beside 224 in the text one on "
    "HuggingFaceTB/SmolVLM2-500M-Video-Instruct at 4cde9d20. Scoping to `text_model` adapts the "
    "text decoder alone and leaves the tower the converted bundle's vision encoder is exported "
    "from as the base's"
)

# Sourced: the template's text, `llm_images.SMOLVLM2_TEMPLATE`, and the checkpoint's own
# (tests/fixtures/smolvlm2-500m-4cde9d2.chat_template.jinja), both rendered in
# tests/test_smolvlm2.py.
_SMOLVLM2_TEMPLATE_REASON = (
    "the checkpoint's repository publishes its template as chat_template.json, and its "
    "template writes an image part as `<image>`, which LiteRT-LM's FastVLM processor does not "
    "read; its bundles carry the checkpoint's template packaged with litetune, with an image "
    "part written as the processor writes a picture, `<image_soft_token>` where the runtime "
    "puts its soft tokens. A text turn renders as the checkpoint's own renders it, and like "
    "the checkpoint's own the template prints the BOS, `<|im_start|>`"
)

# Sourced: both templates rendered with `template_checks.TOOLS` and without in
# tests/test_smolvlm2.py (`test_neither_template_reads_tools`), the same text either way.
_SMOLVLM2_NO_TOOL_PATH_REASON = (
    "SmolVLM2-500M's templates -- the checkpoint's own and the one its bundle carries -- never "
    "read `tools`: given declarations they render the prompt they render without them, and "
    "neither writes a tool call or a tool's response, so there is no rendering of a call to "
    "train or for the runtime to read"
)

# The cache every SmolVLM2-500M bundle is exported with, text-only ones too: the checkpoint
# takes video, and a bundle is given whatever the application sends it.
SMOLVLM2_CACHE_LENGTH = "8192"

# Sourced: tests/fixtures/hf_configs/HuggingFaceTB--SmolVLM2-500M-Video-Instruct.json, the
# checkpoint's config.json at 4cde9d20 (`text_config.max_position_embeddings` 8192), and
# `llm_video.SMOLVLM2_500M_VIDEO` (64 frames, 64 soft tokens and 3 markers each).
_SMOLVLM2_CACHE_REASON = (
    "the checkpoint takes video, and its own recipe gives up to 64 frames of 64 soft tokens and "
    "three markers each: 4,288 tokens before the timestamps and the question between them, "
    "already more than the 4096 litetune otherwise exports (EXPORTER_SETTINGS). "
    "8192 is the checkpoint's text_config.max_position_embeddings (config.json at 4cde9d20). "
    "Every bundle gets it, text-only ones too, because an application can send a bundle any "
    "input its checkpoint takes"
)

# Sourced: HuggingFaceTB/SmolVLM2-500M-Video-Instruct's int8 export for text alone through
# `fast_vlm_export.SMOLVLM2_SOURCE` on 2026-12-23.
_SMOLVLM2_TEXT_EXTENSION_REASON = (
    "litert-torch 0.11.1 has no extension for the smolvlm model type, and for text alone it "
    "loads a checkpoint with AutoModelForCausalLM, which transformers 5.27.1 does not map to "
    "SmolVLMForConditionalGeneration; this module names AutoModelForImageTextToText for it, "
    "read first as for LFM2.5-VL"
)

# The packaged chat template every InternVL3-1B bundle carries: the checkpoint's own
# `chat_template.jinja` at 014c0583 (tests/fixtures/internvl3-1b-hf-014c058.chat_template.jinja),
# with one edit: an image part is written as the processor writes a picture around its soft
# tokens, `<img><image_soft_token></img>`, `<image_soft_token>` where LiteRT-LM's FastVLM
# processor puts them, in place of `<IMG_CONTEXT>` (`llm_images.INTERNVL3_TEMPLATE`).
INTERNVL3_TEMPLATE_FILE = "internvl3-1b-fast-vlm.jinja"

# Sourced: the checkpoint's `model.safetensors` at 014c0583 read 2026-12-23 (24 of each of the
# seven names under `language_model`; q_proj, k_proj and v_proj 24 each under `vision_tower`,
# beside projection_layer, fc1 and fc2), and transformers 5.27.1's `modeling_internvl.py`.
_INTERNVL3_LORA_CONTAINER_REASON = (
    "the checkpoint is multimodal and its InternViT vision tower uses three of the projection "
    "names its Qwen2 text decoder does -- q_proj, k_proj and v_proj -- so a name-suffix match "
    "reaches both: 72 modules in the vision tower beside 168 in the text one on "
    "OpenGVLab/InternVL3-1B-hf at 014c0583. Scoping to `language_model` adapts the text "
    "decoder alone and leaves the tower the converted bundle's vision encoder is exported "
    "from as the base's"
)

# Sourced: the template's text, `llm_images.INTERNVL3_TEMPLATE`, and the checkpoint's own
# (tests/fixtures/internvl3-1b-hf-014c058.chat_template.jinja), both rendered in
# tests/test_internvl3.py.
_INTERNVL3_TEMPLATE_REASON = (
    "the checkpoint's template writes an image part as `<IMG_CONTEXT>`, which LiteRT-LM's "
    "FastVLM processor does not read; its bundles carry the checkpoint's template packaged "
    "with litetune, with an image part written as the processor writes a picture, "
    "`<img><image_soft_token></img>`, `<image_soft_token>` where the runtime puts its soft "
    "tokens. A text turn renders as the checkpoint's own renders it"
)

# Sourced: both templates rendered with `template_checks.TOOLS` and without in
# tests/test_internvl3.py (`test_neither_template_reads_tools`), the same text either way.
_INTERNVL3_NO_TOOL_PATH_REASON = (
    "InternVL3-1B's templates -- the checkpoint's own and the one its bundle carries -- never "
    "read `tools`: given declarations they render the prompt they render without them, and "
    "neither writes a tool call or a tool's response, so there is no rendering of a call to "
    "train or for the runtime to read"
)

# Sourced: transformers 5.27.1 maps `internvl` in MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES
# and in no causal-LM mapping (`models/auto/modeling_auto.py`).
_INTERNVL3_TEXT_EXTENSION_REASON = (
    "litert-torch 0.11.1 has no extension for the internvl model type, and for text alone it "
    "loads a checkpoint with AutoModelForCausalLM, which transformers 5.27.1 does not map to "
    "InternVLForConditionalGeneration; this module names AutoModelForImageTextToText for it, "
    "read first as for LFM2.5-VL"
)

_LFM2_NO_CONTAINER = (
    "no container is needed: `Lfm2ForCausalLM` is a text-only decoder with no second tower, so "
    "the projection names alone decide what is adapted. Read off transformers 5.16.1's "
    "modeling_lfm2.py; peft 0.20.0 has no entry for this architecture to compare against"
)

# Measured 2026-12-20 on an Apple M5 Pro's GPU (Metal) through litert-lm's Python API:
# LFM2.5-350M exported at int8 by this rule's flags ran on the GPU, and with this one it
# did not, on 0.20.0 and on 0.21.0
# (lora_project/measurements/2026-12-20-llm-stack-update/).
_LFM2_SHORT_CONV_COMPOSITE_REFUSED = (
    "a bundle litert-torch 0.11.1 exports with this flag and none of its other GPU ones was "
    "refused on LiteRT-LM 0.20.0's and 0.21.0's GPU at Engine creation "
    "('AllocationPolicy::kPingPong requires matching input and output buffer types for state "
    "tensor kv_cache_c_0'; LFM2.5-350M, Apple M5 Pro). Without it the same export ran on that "
    "GPU, and so did one with --apply_gpu_composites=True, which turns this flag on with the "
    "others"
)

# After a Qwen 3.5 name, what may follow it: a Hub snapshot's folder, and a local
# checkpoint's config values (`-qwen3-5-...`); anything else, a -Base build among them,
# is not the checkpoint whose template was read.
_QWEN35_TAIL = r"(?:-snapshots-[0-9a-f]{40})?(?:$|-qwen3-5\b)"

# Sourced from LiteRT-LM v0.20.2 and v0.21.0: a bundle typed `generic_model` gets
# `GenericDataProcessor`, which returns a reply as text unless the bundle's
# LlmMetadata carries a `tool_call_config` (`generic_data_processor.cc`,
# `ToMessageImpl`), and then cuts it at the config's fences and reads each block with
# its regexes (`ParseRegexExpression`, `parser_utils.cc` at v0.20.2,
# `regex_parser_utils.cc:74` at v0.21.0); a value whose property is declared `string` is
# handed over as read, any other read as JSON where it parses (`IsStringParameter`,
# `regex_parser_utils.cc:33`). It does not override `FormatTools`, so the bundle's chat
# template renders the declarations as given, and it has no `CreateConstraint`, so a
# conversation opened with constrained decoding decodes unconstrained. The field is
# new in 0.19.0 (`models/qwen3_5/LlmMetadataProto.pbtext`: "Function calling support
# is added in 0.19.0"), and an older runtime does not read it.
_QWEN35_TOOL_PATH_REASON = (
    "Qwen 3.5's runtime renders tool declarations into the system turn of the prompt through "
    "the bundle's chat template, which LiteRT-LM hands the tools as given, and reads a call "
    "between `<tool_call>` and `</tool_call>` with two regexes: "
    "`<tool_call>` `<function=name>` `<parameter=who>` `ann` `</parameter>` `</function>` "
    "`</tool_call>`, one to a line, a value handed over as written where its property is "
    "declared string and read as JSON otherwise (LiteRT-LM v0.21.0, generic_data_processor.cc, "
    "regex_parser_utils.cc). "
    "It does so only in a bundle whose metadata carries that tool_call_config, which litetune "
    "writes into the bundle, and only on LiteRT-LM 0.19.0 or later. The runtime has no grammar "
    "for it: with constrained decoding on, it decodes unconstrained. Measured on Qwen3.5-0.8B "
    "(MEASUREMENTS.md); recorded too for Qwen3.5-2B, whose chat template is the 0.8B's byte "
    "for byte, and for Qwen3.5-4B, -9B, -27B and -35B-A3B, whose template differs from it in "
    "one line, what an unset enable_thinking renders, and renders as it does with thinking "
    "off, as they are trained; no other Qwen 3.5 checkpoint records one"
)

# Sourced: litert-torch-nightly 0.10.0.dev20260926's `build_llm_metadata` wrote a
# Qwen 3.5 bundle `generic_model` with no `tool_call_config` -- the builder it pinned,
# litert-lm-builder 0.18.0, has no such field (`llm_metadata.proto`) -- and LiteRT-LM
# 0.20.1 then handed back `<tool_call>\n<function=get_weather>...` as text with no
# `tool_calls`; with LiteRT-LM v0.20.2's own Qwen 3.5 config added to the same bundle
# it parsed the call (lora_project/measurements/2026-12-15-qwen35-tools/).
# A newer litert-torch's `qwen3_5` metadata override types the bundle `qwen3`, whose
# reader parses JSON calls, not these.
# Sourced: Qwen/Qwen3.5-0.8B at 2fc0636 ships no generation_config.json, its config.json
# names eos_token_id 248044 (`<|endoftext|>`) and its tokenizer_config.json eos_token
# `<|im_end|>`, which ends every turn its chat template writes. The pinned exporter wrote
# a stop token of 248044 alone (the untuned base's int8 bundle, 2026-12-15), and on
# LiteRT-LM 0.20.0 that bundle went on past `<|im_end|>` into further turns, which the
# runtime then read calls from (lora_project/measurements/2026-12-15-qwen35-tools/).
# LiteRT-LM's own `models/qwen3_5/LlmMetadataProto.pbtext` names `<|im_end|>`.
# Sourced: Qwen/Qwen3.5-4B's chat_template.jinja at 851bf6e (sha256 a4aee8af...), the
# 9B's, 27B's and 35B-A3B's the same bytes (read from the Hub 2026-12-22), and the 0.8B's
# and 2B's (273d8e0e...) other bytes. A model tuned on the 4B's prompt with thinking left
# on wrote its label inside the open block, never closed it, and LiteRT-LM 0.20.0 and
# llama.cpp's chat endpoint both returned an empty reply with the label as reasoning
# (lora_project/measurements/2026-12-22-qwen35-4b-tester-pack).
_QWEN35_THINKING_REASON = (
    "Qwen3.5-4B, -9B, -27B and -35B-A3B think by default: with enable_thinking undefined "
    "their chat template ends the generation prompt by opening a think block, where the "
    "0.8B's and 2B's close an empty one. litetune trains and measures them with thinking "
    "off, the prompt ending in the closed block, as the 0.8B's ends, and their bundles carry "
    "a template that closes it by default; an application that asks for thinking "
    "(enable_thinking true, LiteRT-LM's ThinkingConfig) is served a prompt the model was not "
    "trained on"
)

_QWEN35_STOP_REASON = (
    "the checkpoint ships no generation_config.json and its config.json names <|endoftext|> as "
    "its end, so the exporter litetune pins writes that stop token alone, while every turn its "
    "chat template writes ends at <|im_end|>; without it the runtime runs on past the end of a "
    "turn"
)

# Sourced: litert-torch 0.11.1's Qwen 3.5 extension answers `get_llm_model_type_proto`
# with `qwen3` (`model_ext/qwen3_5/extension.py`), and LiteRT-LM reads a `qwen3` bundle's
# calls as JSON (`_QWEN3_TOOL_PATH_REASON`), which Qwen 3.5 does not write. An override
# is asked before that extension (`build_llm_metadata` in `core/litert_lm_builder.py`),
# and one naming no model it lists packs `generic_model`, its `case _`.
_QWEN35_TYPE_REASON = (
    "the exporter litetune pins types a Qwen 3.5 bundle qwen3, whose reader in LiteRT-LM takes "
    "a tool call as JSON, and Qwen 3.5 writes its calls in another form; typed generic_model, "
    "the bundle has them read by the tool_call_config litetune writes into it"
)

_QWEN35_CALL_CONFIG_REASON = (
    "the exporter litetune pins writes a Qwen 3.5 bundle with no tool_call_config, and "
    "LiteRT-LM then returns a call as text; litetune writes LiteRT-LM's own Qwen 3.5 config "
    "into the bundle's metadata after the export"
)

# LFM2.5-VL-450M's id, a Hub snapshot's folder of it, or a local checkpoint of its type.
_LFM2_VL_PATTERN = r"lfm-?2-5-vl-450m(?:-snapshots-[0-9a-f]{40})?(?:$|-lfm2-vl\b)"

# After a name, what may follow it: a Hub snapshot's folder, and a local
# checkpoint's `-lfm2-lfm2forcausallm` (not `-lfm2-vl`); anything else, a -Base,
# -GGUF or -VL build among them, is not the checkpoint read.
_LFM2_TAIL = r"(?:-snapshots-[0-9a-f]{40})?(?:$|-lfm2(?!-vl)\b)"


def _lfm2_rule(
    *,
    family: str,
    patterns: tuple[str, ...],
    template: str | None,
    template_reason: str,
    prompt_opens_reasoning: bool = False,
    tool_path: tuple[str, ...] = (),
    template_repo: str | None = None,
    template_fixed: bool = False,
    declarations_train_template: str | None = None,
    lora_container: str | None = None,
    lora_container_reason: str = _LFM2_NO_CONTAINER,
    auto_model: str | None = None,
    lora_slots: bool = True,
    no_tool_path_reason: str = "",
    export_extension: tuple[str, str] | None = None,
    export_extension_reason: str = "",
) -> ModelRules:
    """A rule for LFM2-architecture checkpoints whose chat template is `template`'s
    format: everything but the names and the template is the architecture's.

    Every LFM bundle is typed `lfm2` (`_LFM2_MODEL_TYPE_REASON`). `tool_path`
    names the checkpoints of the rule whose runtime tool path it records
    (`_LFM2_TOOL_PATH_REASON`, `ModelRules.tool_path_patterns`): those whose own
    chat template is, byte for byte, one the path was measured with. Their bundle
    of a checkpoint trained with declarations carries `template`, the one their
    other bundles carry, since the composed template a checkpoint trained with
    declarations would otherwise get does not render in MiniJinja.

    `template_repo`, for a checkpoint whose own template the runtime renders as
    transformers does: the repository whose `chat_template.jinja` the bundle
    carries, in place of the canonical-or-composed one, and then no packaged
    template is offered. `template_fixed`, for a rule whose every bundle carries
    `template` itself, packaged, in place of that choice, and
    `declarations_train_template` as `ModelRules` has it. `lora_container` and
    `auto_model` for a vision-language checkpoint (`ModelRules`); `lora_slots`
    False for one whose base with LoRA slots has not been exported.
    `no_tool_path_reason`, for a rule with no `tool_path`: why none is recorded, which
    the refusal of a call target names (`wire_format_for`). `export_extension` and its
    reason as `ModelRules` has them.
    """
    return ModelRules(
        family=family,
        lora_container=lora_container,
        lora_container_reason=lora_container_reason,
        auto_model=auto_model,
        export_extension=export_extension,
        export_extension_reason=export_extension_reason,
        patterns=patterns,
        repack_guard=True,
        required_flags=(
            RequiredFlag(
                name=TEMPLATE_FLAG,
                value=(
                    template_repo
                    or (packaged_template(template) if template_fixed and template else None)
                    or CANONICAL_OR_COMPOSED_TEMPLATE
                ),
                reason=template_reason,
            ),
        ),
        # On its own LiteRT-LM 0.20.0's and 0.21.0's GPU does not open the export; under
        # `--apply_gpu_composites`, which sets it too, it does. litetune's own settings leave
        # both off.
        forbidden_flags=(
            ForbiddenFlag(
                name="--use_short_conv_composite",
                value=None,
                reason=_LFM2_SHORT_CONV_COMPOSITE_REFUSED,
            ),
        ),
        canonical_template=None if template_repo or template_fixed else template,
        lora_targets=LFM2_LORA_TARGETS,
        lora_targets_reason=_LFM2_LORA_TARGETS_REASON,
        # LoRA slots on the attention layers' q, k, v and out_proj, which the
        # runtime's `o` slot carries; the short-convolution layers' in_proj and
        # out_proj and every MLP get none (`kLoRAInputNamePattern`, LiteRT-LM
        # v0.20.0 and v0.21.0 runtime/util/lora_util.cc, names q, k, v and o only).
        lora_slots_exporter="export_hf" if lora_slots else None,
        lora_mlp_refused=_LFM2_MLP_SLOTS_REFUSED if lora_slots else "",
        lora_attention_names=("q_proj", "k_proj", "v_proj", "out_proj") if lora_slots else (),
        rewind_refused_reason=_LFM2_REWIND_REASON,
        prompt_opens_reasoning=prompt_opens_reasoning,
        bundle_model_type="lfm2",
        bundle_model_type_reason=_LFM2_MODEL_TYPE_REASON,
        renders_declarations=bool(tool_path),
        wire_format="lfm2" if tool_path else None,
        tool_path_reason=_LFM2_TOOL_PATH_REASON if tool_path else no_tool_path_reason,
        tool_path_template=template if tool_path else None,
        tool_path_patterns=tool_path,
        declarations_train_template=declarations_train_template,
    )


# Sourced from LiteRT-LM v0.20.0 and v0.21.0. `model_data_processor_factory.cc` picks
# `Lfm2DataProcessor` for a bundle typed `lfm2`; it does not override
# `ModelDataProcessor::FormatTools`, so the bundle's chat template renders the
# declarations as given (`model_data_processor.h`), and it reads a reply's calls
# between `<|tool_call_start|>` and `<|tool_call_end|>` with the `python` syntax
# (`lfm2_data_processor.cc`, `lfm2_data_processor_config.h`). With constrained
# decoding on, v0.21.0's `Create` logs a warning and builds no constraint
# (`lfm2_data_processor.cc:52-55`, commit 4630f51c); v0.20.0's refused it
# (`FAILED_PRECONDITION`).
_LFM2_TOOL_PATH_REASON = (
    "LFM2's runtime renders tool declarations into the system turn of the prompt through the "
    "bundle's chat template, which LiteRT-LM hands the tools as given, and reads the calls of a "
    "reply as a Python list between `<|tool_call_start|>` and `<|tool_call_end|>`: "
    '`<|tool_call_start|>[name(who="ann", n=3)]<|tool_call_end|>`, a string between quotes and '
    "handed back with its escapes as written, a number without an exponent, True, False and "
    "None as Python spells them (LiteRT-LM v0.21.0, lfm2_data_processor.cc, "
    "AntlrPythonParser.g4). It does so only in a bundle typed lfm2, which litetune writes into "
    "every LFM bundle. LiteRT-LM's LFM2 reader has no grammar: with constrained decoding on, "
    "0.21.0 logs a warning and decodes without one. Measured on LFM2.5-350M, LFM2-700M and "
    "LFM2.5-VL-450M's text rows, the last through the template every LFM2.5-VL-450M bundle "
    "carries (MEASUREMENTS.md); "
    "recorded too for LFM2.5-1.2B-Instruct and -1.2B-Thinking, whose chat template is "
    "LFM2.5-350M's byte for byte, and LFM2-2.6B and -2.6B-Exp, whose is LFM2-700M's; no other "
    "LFM checkpoint records one"
)

# Sourced: litert-torch 0.11.1's `build_llm_metadata`
# (`generative/export_hf/core/litert_lm_builder.py`) types an LFM2 bundle `lfm2`, and
# the repack leaves it; litert-torch-nightly 0.10.0.dev20260926 wrote `generic_model`,
# which the repack still types. LiteRT-LM v0.20.0's `GenericDataProcessor` returns a
# reply as text, calls and all (`generic_data_processor.cc`), so a litetune LFM
# bundle on 2026-12-13 handed back `<|tool_call_start|>[get_weather(city="Paris")]
# <|tool_call_end|>` as text with no `tool_calls`
# (lora_project/measurements/2026-12-13-lfm-text/). What is written is `lfm2 {}`
# with no field set, the type litert-community's LFM2.5-1.2B-Instruct bundle
# (`LFM2.5-1.2B-Instruct_int8_v0200`) carries, from which LiteRT-LM 0.20.1 parsed a
# call (lora_project/measurements/2026-12-14-tool-formats-research/). LiteRT-LM's own
# `models/lfm2/LlmMetadataProto.pbtext` sets image-token fields besides, for LFM2-VL.
_LFM2_MODEL_TYPE_REASON = (
    "LiteRT-LM reads LFM2's calls only in a bundle typed lfm2, and the reader of one typed "
    "generic_model returns a call as text; litetune reads the type back after the export and "
    "writes lfm2 into a bundle the exporter typed generic_model"
)


# What a merged LoRA run adapts on an LFM2 checkpoint (`_LFM2_LORA_TARGETS_REASON`).
LFM2_LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "out_proj", "in_proj", "w1", "w2", "w3")


_FUNCTION_TEMPLATE_REASON = (
    "FunctionGemma's own chat template uses `macro` and `dictsort`, and LiteRT-LM renders "
    "with MiniJinja, which supports neither. A bundle carrying it exports cleanly, passes "
    "every liveness check, answers the text path that flutter_gemma uses -- and fails the "
    "native tool path at `send_message_stream`. Measured: with this "
    "override the same checkpoint answers `[tool_call] set_alarm{hour:7}`; without it, "
    "`INTERNAL: Failed to apply template`"
)

# Sourced from the runtime rather than from a description of it. The declaration
# side: `create_conversation(tools=...)` renders a developer turn carrying
# `<start_function_declaration>declaration:...<end_function_declaration>`,
# measured 2026-09-16 against a local bundle, and the declaration text is built
# by `fc_tool_format_utils.cc` before any template runs. The call side:
# LiteRT-LM's own goldens in `function_gemma_data_processor_test.cc` carry
# `call:get_weather{location:<escape>Paris<escape>}` beside `call:tool_name{x:1}`.
_TOOL_PATH_REASON = (
    "FunctionGemma's runtime renders tool declarations into a developer turn of the prompt, and "
    "its calls spell a string between `<escape>` markers and a number, a boolean or a null bare: "
    "`call:name{who:<escape>ann<escape>,n:3}`. Both were read from the runtime -- the declaration "
    "turn measured against a bundle through the Python API, the call spelling from LiteRT-LM's "
    "own goldens -- not from the model card. A family records a call format where its tool path "
    "was measured, or where its chat template is a measured one's byte for byte; every other "
    "entry records none rather than a guess"
)

# Sourced from LiteRT-LM v0.20.0 and v0.21.0. `Gemma4DataProcessor` does not override
# `ModelDataProcessor::FormatTools`, which hands the tools to the chat template
# as given (`model_data_processor.h`), so the bundle's template renders the
# declarations; it reads a reply with the `fc` syntax between `<|tool_call>` and
# `<tool_call|>`, a string between `<|"|>` (`gemma4_data_processor_config.h`,
# `gemma4_data_processor.cc`). The exporter types a Gemma 4 bundle `gemma4` with
# those tokens (litert-torch 0.11.1,
# `model_ext/gemma4/metadata_builder.py`). The templates' bytes: E2B's and
# E4B's `chat_template.jinja` on the Hub (tests/fixtures/README.md), the same
# file for both variants.
_GEMMA4_TOOL_PATH_REASON = (
    "Gemma 4's runtime renders tool declarations into the system turn of the prompt through the "
    "bundle's chat template, which LiteRT-LM hands the tools as given, and reads a call between "
    '`<|tool_call>` and `<tool_call|>`, a string between `<|"|>` markers and a number, a '
    'boolean or a null bare: `<|tool_call>call:name{who:<|"|>ann<|"|>,n:3}<tool_call|>`, with '
    "the parser FunctionGemma's calls are read with (LiteRT-LM v0.21.0, "
    "gemma4_data_processor.cc). A bundle of a checkpoint trained with declarations carries "
    f"LiteRT-LM v0.20.0's own Gemma 4 template ({GEMMA4_TOOL_TEMPLATE}), which renders the "
    "declarations and a call as the checkpoint's own template does; the litert-community "
    "template other Gemma 4 bundles carry puts two more newlines ahead of the declarations. "
    "Measured on E2B (MEASUREMENTS.md). E4B's chat template on the Hub is E2B's byte for byte, "
    "and no E4B run has been made"
)

# Sourced from LiteRT-LM v0.20.0 to v0.21.0. A bundle typed `qwen3` gets
# `Qwen3DataProcessor` (`model_data_processor_factory.cc`), which does not override
# `ModelDataProcessor::FormatTools`, so the bundle's chat template renders the
# declarations, and which reads a reply's calls between `<tool_call>` and `</tool_call>`
# with the `json` syntax (`qwen3_data_processor_config.h`, `qwen3_data_processor.cc`,
# `json_parser.rs`). The pinned exporter types a checkpoint whose config says
# `model_type: "qwen3"` `qwen3` (litert-torch 0.11.1,
# `litert_lm_builder.py`, `case 'qwen3'`). The templates: the fixture
# `qwen3-0.6b-c1899de.chat_template.jinja` and the packaged
# `litert-lm-v0.18.0-qwen3.jinja`, rendered in tests/test_qwen_tools.py.
_QWEN3_TOOL_PATH_REASON = (
    "Qwen 3's runtime renders tool declarations into the system turn of the prompt through "
    "the bundle's chat template, which LiteRT-LM hands the tools as given, each one as JSON "
    "between `<tools>` and `</tools>`, and reads a call as a JSON object between `<tool_call>` "
    'and `</tool_call>`: `<tool_call>\\n{"name": "f", "arguments": {"who": "ann", "n": 3}}'
    "\\n</tool_call>` (LiteRT-LM v0.21.0, qwen3_data_processor.cc, json_parser.rs). It has no "
    "grammar for these calls: with constrained decoding enabled it decodes as without. A "
    "bundle of a checkpoint trained with declarations carries LiteRT-LM v0.18.0's own Qwen 3 "
    f"template ({QWEN3_CANONICAL_TEMPLATE}), which renders the declarations and a call as "
    "the checkpoint's own template does; the composed template such a checkpoint would "
    "otherwise get, LiteRT-LM's being withheld from one trained with declarations, renders a "
    "tool response empty. Declarations reach the prompt in "
    "the order they are written, so the file the application sends has to be the one the "
    "model was trained with"
)

# Sourced as `_QWEN3_TOOL_PATH_REASON`: a bundle typed `qwen2p5` gets the same
# `Qwen3DataProcessor` (`model_data_processor_factory.cc`, LiteRT-LM v0.20.0 and v0.21.0), and the
# pinned exporter types a checkpoint whose config says `model_type: "qwen2"` `qwen2p5`
# (`litert_lm_builder.py`, `case 'qwen2' | 'qwen2p5'`). The templates: the fixtures
# `qwen2.5-0.5b-instruct-7ae5576.chat_template.jinja` and
# `litert-lm-v0.18.0-qwen2_5.chat_template.jinja`, rendered in tests/test_qwen_tools.py.
_QWEN25_TOOL_PATH_REASON = (
    "Qwen 2.5's runtime is Qwen 3's: LiteRT-LM reads a bundle typed qwen2p5 with the same "
    "data processor, so it renders tool declarations into the system turn through the bundle's "
    "chat template, each one as JSON between `<tools>` and `</tools>`, and reads a call as a "
    'JSON object between `<tool_call>` and `</tool_call>`: `<tool_call>\\n{"name": "f", '
    '"arguments": {"who": "ann"}}\\n</tool_call>` (LiteRT-LM v0.21.0, '
    "model_data_processor_factory.cc, qwen3_data_processor.cc). It has no grammar for these "
    "calls. A bundle of a checkpoint trained with declarations carries LiteRT-LM v0.18.0's own "
    f"Qwen 2.5 template with one edit ({QWEN25_TOOL_TEMPLATE}): it writes the checkpoint's "
    "default system message where there is none, so that it renders the declarations and a "
    "call as the checkpoint's own template does; the composed template other Qwen 2.5 bundles "
    "carry would print a tool response as a list of parts. Declarations reach the prompt in "
    "the order they are written, so the file the application sends has to be the one the "
    "model was trained with"
)

_FUNCTION_RESPONSE_REASON = (
    "a FunctionGemma turn does not end at the call: after `<end_function_call>` the "
    "application has to execute the tool and send the result back, and the model must stop "
    "and wait for it. Training cannot reveal this terminator -- the completions end at "
    "`<end_of_turn>`, so a run records that one and nothing else. The .litertlm itself does "
    "carry it, as token id 50 out of generation_config.eos_token_id; this is about the "
    "contract, which a consumer reads without a protobuf parser and which otherwise names "
    "only the terminator the run observed"
)

# Sourced: generation_config.json on `google/gemma-4-E2B-it` declares eos_token_id
# [1, 106, 50]; tokenizer.json names those `<eos>`, `<turn|>` and
# `<|tool_response>`. Measured 2026-09-11 on an A100: all five reference
# generations stopped on their own after 6-17 tokens, each ending `<turn|>`.
# No generation stopping at `<|tool_response>` has been observed here, and the
# reason below says so rather than describing a role taken from its name.
_GEMMA4_STOP_REASON = (
    "Gemma 4 closes a turn with `<turn|>`, not `<end_of_turn>`: generation_config.json declares "
    "eos_token_id [1, 106, 50] and tokenizer.json names 106 `<turn|>`. Measured, all five "
    "reference generations stopped on their own and ended there. Neither marker was in "
    "`metrics.TERMINATORS`, so every Gemma 4 generation ended in one scoring did not recognise "
    "and a 600-row `verify` refused the comparison outright: 600 of 600 reference generations "
    "did not end in a terminator it knew. 50 is `<|tool_response>`, which the chat template "
    "writes after a tool call; on the tool path all 640 reference generations of a tuned E2B "
    "ended there (2026-12-14, MEASUREMENTS.md)"
)

_GEMMA3_TEXT_AMBIGUOUS = (
    "config.json declares model_type 'gemma3_text', which is FunctionGemma and also Gemma 3 "
    "270M/1B -- they need different override values and different prompt templates, and "
    "nothing in the config distinguishes them. transformers 5.x deletes `_name_or_path` on "
    "save, so a trained checkpoint carries no name either. Say which it is: `--base-model "
    "<id>`, or `--train-metrics` from the run that produced it. litetune refuses rather than "
    "guessing, because guessing wrong exports a bundle with no tool-call channel that passes "
    "every check"
)

_MODEL_TYPE_REASON = (
    "config.json declares model_type 'gemma3_text' for FunctionGemma and for Gemma 3 alike, so "
    "the exporter cannot tell them apart and types both gemma3; the runtime gives a tool-call "
    "channel only to a bundle typed function_gemma. litetune names the type for each"
)


# Formats a Hub repack names after the model it repacks, as a whole token of
# the normalised name: FP8, NVFP4, MLX, GGUF, ONNX, AWQ, GPTQ, bitsandbytes
# (`bnb`) and an n-bit build (`4bit`). `_NOT_A_REPACK` refuses a match that continues,
# past any number of other tokens, into one of them.
_REPACK_MARKERS = r"(?:fp8|nvfp4|mlx|gguf|onnx|awq|gptq|bnb|\d+bit)"
_NOT_A_REPACK = rf"(?!(?:-[a-z0-9]+)*?-{_REPACK_MARKERS}(?:-|$))"


# Sourced: NVIDIA's Nemotron 3.5 Bolt E2B and E4B (`nvidia/NVIDIA-Nemotron-3.5-
# Bolt-E2B-BF16` at a72c56a6, `-E4B-BF16` at 45cdd367) name google/gemma-4-E2B-it
# and -E4B-it as their base model, and their config.json and
# generation_config.json are those checkpoints' (at 4adf1574 and 4ecc2ba6) but for
# E4B's max_position_embeddings, 65,536 against 131,072. Their
# chat_template.jinja is one file for both, and against Google's it adds the
# `conversational_mode` block and moves an assistant's text before its tool calls;
# the generation prompt and a turn without tool calls render as Google's do.
# NVIDIA's other Bolt repositories are GGUF files (`-2GB`, `-4GB`, `-4GB-DFlash`)
# and a Qwen3-typed DFlash draft model (`-E4B-BF16-DFlash-NVFP4`), so the patterns
# below claim the two BF16 checkpoints and not the draft model; and, as for the
# Qwen rules, not a repack of either whose name goes on into one of
# `_REPACK_MARKERS` (`repack_guard`).
_BOLT_TEMPLATE_LIMITATION = (
    "the bundle carries a LiteRT-LM template of the Gemma 4 variant this checkpoint was "
    "post-trained from, not the checkpoint's own chat template, which adds a conversational_mode "
    "switch that adds a system instruction; no bundle template has it. Against Google's chat "
    "template for that variant, the checkpoint's own also writes an assistant's text before its "
    "tool calls rather than after: a bundle of a checkpoint trained with tool declarations "
    f"carries {BOLT_TOOL_TEMPLATE}, which writes it before as well, and every other bundle the "
    "litert-community template, which writes it after. verify's rendering check compares the "
    "bundle's template with the checkpoint's own on your rows' prompts, a user turn and the "
    "declarations; the turns after a call are not among them"
)

# The same runtime facts as `_GEMMA4_TOOL_PATH_REASON`: Bolt's bundle is typed
# `gemma4` by the exporter, and Bolt's calls are Gemma 4's syntax
# (`<|tool_call>call:name{...}<tool_call|>` in Bolt's own template).
_BOLT_TOOL_PATH_REASON = (
    "Nemotron 3.5 Bolt's runtime is Gemma 4's: it renders tool declarations into the system turn "
    "of the prompt through the bundle's chat template, which LiteRT-LM hands the tools as given, "
    'and reads a call between `<|tool_call>` and `<tool_call|>`, a string between `<|"|>` '
    "markers and a number, a boolean or a null bare (LiteRT-LM v0.21.0, "
    "gemma4_data_processor.cc); Bolt's own chat template writes its calls the same way. A bundle "
    "of a checkpoint trained with declarations carries LiteRT-LM v0.20.0's own Gemma 4 template "
    f"edited to render as Bolt's own does ({BOLT_TOOL_TEMPLATE}): the declarations, a call, a "
    "tool's response, an assistant's text before its calls and a system message ahead of the "
    "declarations; a null value in a conversation's history it writes `none` where Bolt's "
    "writes `null`. E4B's chat template on the Hub is E2B's byte for byte"
)

# Gemma 3 text records no wire format, and says why. The checkpoint template --
# google/gemma-3-270m-it at ac82b4e and google/gemma-3-1b-it at dcc83ea ship the
# same bytes, sha256
# 7de1c58e208eda46e9c7f86397df37ec49883aeece39fb961e0a6b24088dd3c4 -- renders no
# `tools`, drops `tool_calls` and raises on a `tool` turn, so there is no call format training
# could render. FunctionGemma is Gemma 3 270M trained for calls and is on the
# tool path; for the 1B the families below have one.
_GEMMA3_NO_TOOL_PATH_REASON = (
    "Gemma 3's own chat template has no tool-call format: it renders no tool declarations, "
    "drops an assistant turn's tool calls and refuses a tool turn. For tool calls on a 270M "
    "model use google/functiongemma-270m-it, which is Gemma 3 270M trained for them; otherwise "
    "a family with the runtime's tool path: Gemma 4 E2B/E4B/31B, Nemotron 3.5 Bolt E2B/E4B, "
    "Qwen3.5, "
    "Qwen3, Qwen2.5, LFM2 or LFM2.5"
)


RULES: tuple[ModelRules, ...] = (
    _gemma4(
        "nemotron-3.5-bolt-e2b",
        (r"nemotron-?3-5-bolt-e2b-bf16",),
        "litert-community/gemma-4-E2B-it-litert-lm",
        lora_slots=True,
        tool_path=True,
        limitations=(_BOLT_TEMPLATE_LIMITATION,),
        repack_guard=True,
        tool_template=BOLT_TOOL_TEMPLATE,
        tool_reason=_BOLT_TOOL_PATH_REASON,
    ),
    _gemma4(
        "nemotron-3.5-bolt-e4b",
        (r"nemotron-?3-5-bolt-e4b-bf16(?!-dflash)",),
        "litert-community/gemma-4-E4B-it-litert-lm",
        tool_path=True,
        limitations=(_BOLT_TEMPLATE_LIMITATION,),
        repack_guard=True,
        tool_template=BOLT_TOOL_TEMPLATE,
        tool_reason=_BOLT_TOOL_PATH_REASON,
    ),
    _gemma4(
        "gemma-4-e2b",
        (r"gemma-?4-e2b",),
        "litert-community/gemma-4-E2B-it-litert-lm",
        lora_slots=True,
        tool_path=True,
    ),
    _gemma4(
        "gemma-4-e4b",
        (r"gemma-?4-e4b",),
        "litert-community/gemma-4-E4B-it-litert-lm",
        tool_path=True,
    ),
    # The template is a file this package ships (`GEMMA4_31B_TEMPLATE` says why), not
    # a repository: the one Google's 31B bundle sits in publishes no template file.
    # Claims 31B only, the size run end to end; 26B-A4B and 12B, which LiteRT-LM
    # names the same template for, stay with the family rule below.
    _gemma4(
        "gemma-4-31b",
        (r"gemma-?4-31b",),
        packaged_template(GEMMA4_31B_TEMPLATE),
        tool_path=True,
        tool_template=GEMMA4_31B_TEMPLATE,
    ),
    # `(?![\db])` so that a size suffix is not read as the generation number:
    # `gemma-40m` and a `gemma-4b` are not Gemma 4, and matching them would
    # refuse a perfectly good export for a family these rules say nothing about.
    _gemma4("gemma-4", (r"gemma-?4(?![\db])",), None),
    ModelRules(
        family="functiongemma",
        lora_container_reason=_NO_CONTAINER_UPSTREAM,
        lora_slots_exporter="gemma3",
        tool_path_twin_tolerance=2e-3,
        tool_path_twin_tolerance_reason=_FUNCTIONGEMMA_TOOL_TWIN_REASON,
        patterns=(r"function-?gemma",),
        required_flags=(
            RequiredFlag(
                name="--litert_lm_model_type_override",
                value="function_gemma",
                reason=_MODEL_TYPE_REASON,
            ),
            RequiredFlag(
                name=TEMPLATE_FLAG,
                value=functiongemma_template(),
                reason=_FUNCTION_TEMPLATE_REASON,
            ),
        ),
        extra_stop_tokens=("<start_function_response>",),
        stop_token_reason=_FUNCTION_RESPONSE_REASON,
        renders_declarations=True,
        wire_format="functiongemma",
        tool_path_reason=_TOOL_PATH_REASON,
    ),
    ModelRules(
        family="gemma-3-text",
        lora_container_reason=_NO_CONTAINER_UPSTREAM,
        tool_path_reason=_GEMMA3_NO_TOOL_PATH_REASON,
        lora_slots_exporter="gemma3",
        # After functiongemma, which is also a gemma3_text config and needs a
        # different value. Order in this tuple is the disambiguation.
        #
        # The two text-only sizes by name, not `gemma-?3-\d`. That pattern also
        # claimed 4B, 12B and 27B, which are `Gemma3ForConditionalGeneration`
        # with a vision tower and a `model_type` of plain `gemma3` -- so the
        # override below is both unnecessary for them and asserts a reason
        # ("config.json declares gemma3_text") that is untrue of them. Multimodal export is not
        # something this project has run, and a family rule is a claim to have
        # checked. They fall through to the unknown-family note instead.
        #
        # Both sizes have now been run end to end on banking77, each exported
        # with this override added by litetune and each with a conversion cost
        # in MEASUREMENTS.md; the 1B on 2026-09-19, which is the run that first
        # exercised the flag at that size. The rule had claimed the 1B on the
        # strength of the 270M until then. What the 1B run adds is that the
        # claim held, and that the two sizes answer differently at four bits --
        # 8.83 points against 34.83 -- which is a fact about the model rather
        # than about this rule.
        patterns=(r"gemma-?3-270m", r"gemma-?3-1b"),
        required_flags=(
            RequiredFlag(
                name="--litert_lm_model_type_override",
                value="gemma3",
                reason=_MODEL_TYPE_REASON,
            ),
        ),
    ),
    ModelRules(
        family="qwen-3.5",
        lora_container_reason=_NO_CONTAINER_NOT_ESTABLISHED,
        # Same guard: `Qwen3-5B` would be a Qwen 3, not a Qwen 3.5.
        patterns=(r"qwen-?3-5(?![\db])",),
        min_transformers="5.0.0",
        min_transformers_reason=_TRANSFORMERS_5_REASON,
        # The template, as for Qwen 3, but LiteRT-LM's with four edits
        # (`CANONICAL_EDITS`): see `_QWEN35_TEMPLATE_REASON`. Every size is
        # claimed, as before; the canonical template is offered without a
        # training record only to the 0.8B's and 2B's bytes (`CANONICAL_UPSTREAM`),
        # and chosen for any checkpoint only when its single turns render as
        # that checkpoint's own template renders them.
        required_flags=(
            RequiredFlag(
                name="--litert_lm_model_type_override",
                value="generic_model",
                reason=_QWEN35_TYPE_REASON,
            ),
            RequiredFlag(
                name=TEMPLATE_FLAG,
                value=CANONICAL_OR_COMPOSED_TEMPLATE,
                reason=_QWEN35_TEMPLATE_REASON,
            ),
        ),
        canonical_template=QWEN35_CANONICAL_TEMPLATE,
        # LoRA slots on the full-attention layers' q, k, v and o, and with
        # `--lora-slot-targets all` on every layer's MLP
        # (lora.AttentionGeometry.attention_layers). The linear-attention layers'
        # in_proj_* and out_proj get none: they would bind (MEASUREMENTS.md), but
        # neither adapter target set `tune` trains includes them, nor does its
        # merged delivery, so the merged model an adapter is held to would not
        # carry them.
        lora_slots_exporter="export_hf",
        engine_per_prompt_reason=_ENGINE_PER_PROMPT_REASON,
        decision_twin_tolerance=5e-2,
        decision_twin_tolerance_reason=_QWEN35_TWIN_REASON,
        # The tool path: the 0.8B, measured, and the 2B, whose chat_template.jinja is
        # the 0.8B's bytes (read from the Hub 2026-12-15: Qwen/Qwen3.5-2B at 15852e8,
        # sha256 273d8e0e...). The 4B's and 9B's are other bytes, so neither is claimed.
        # Its bundle carries the rule's own canonical template, which renders the
        # declarations as the checkpoint's own does (tests/test_qwen35_tools.py).
        renders_declarations=True,
        wire_format="qwen35",
        tool_path_reason=_QWEN35_TOOL_PATH_REASON,
        tool_path_template=QWEN35_CANONICAL_TEMPLATE,
        tool_path_patterns=(r"qwen-?3-5-(?:0-8b|2b|4b|9b|27b|35b-a3b)" + _QWEN35_TAIL,),
        bundle_call_config="qwen35",
        bundle_call_config_reason=_QWEN35_CALL_CONFIG_REASON,
        # The exporter's own case, which LiteRT-LM reads the config in.
        tool_path_model_type="generic_model",
        bundle_stop_tokens=("<|im_end|>",),
        bundle_stop_tokens_reason=_QWEN35_STOP_REASON,
        enable_thinking=False,
        enable_thinking_reason=_QWEN35_THINKING_REASON,
        enable_thinking_patterns=(r"qwen-?3-5-(?:4b|9b|27b|35b-a3b)" + _QWEN35_TAIL,),
        # The 4B's chat template, which the 9B, 27B and 35B-A3B ship too
        # (`CANONICAL_UPSTREAM`): a local copy in a folder named otherwise is claimed by it.
        enable_thinking_templates=(QWEN35_4B_TEMPLATE_SHA256,),
    ),
    ModelRules(
        family="qwen-3",
        lora_container_reason=_NO_CONTAINER_UPSTREAM,
        lora_slots_exporter="export_hf",
        # No type override. `qwen3` is on the exporter's own type list (the
        # model-type trap, above), so a config that says `model_type: "qwen3"`
        # is typed correctly with none. Measured 2026-09-14 on Qwen/Qwen3-0.6B:
        # both int8 recipes exported with no flag from litetune, and the
        # conversion cost is in MEASUREMENTS.md. The template override below is
        # LiteRT-LM 0.18.0's, not the exporter's: see `_QWEN3_TEMPLATE_REASON`,
        # and `_TEXT_PARTS_REASON` for the composed fallback. What
        # the artifact's own `llm_model_type` reads is not recorded here: that
        # observation appears in no manifest or log of any run, and was struck
        # from the documents for the same reason.
        #
        # By size, not `qwen-?3`: that also claims the other sizes and the
        # Qwen 3 models built on other architectures, none of which this
        # project has run. No `min_transformers` either -- none was measured.
        # Sizes are added here as they are.
        #
        # Qwen3-1.7B: Qwen/Qwen3-1.7B at 70d244c declares the same
        # `model_type` (`qwen3`) and architecture (`Qwen3ForCausalLM`) as the
        # 0.6B, and its tokenizer_config.json's chat template is the 0.6B's at
        # c1899de byte for byte (`CANONICAL_UPSTREAM`, read 2026-10-14 and
        # again 2026-10-19), so what this rule adds -- the template choice and
        # its refusals -- is decided on the same bytes. Measured 2026-10-19 on
        # banking77 (MEASUREMENTS.md, "The two Qwen families, one size up"): both
        # int8 recipes exported with this rule's template override and convert's
        # default --externalize_embedder, no other flag, packed the
        # canonical template and verified; the dynamic_wi8_afp32 bundle held a
        # LiteRT-LM conversation (the other was not run in one).
        #
        # Not by organisation, variant or revision, but by name, as every rule
        # here matches: a Hub id is matched on its spelling alone, and
        # `hint_for` reads `config.json` and `tune`'s sidecar only for a local
        # directory. So a name that still contains Qwen3-0.6B is claimed --
        # Qwen3-0.6B-Base, a copy or a fine-tune under another organisation
        # that kept the name, a local snapshot -- and a fine-tune renamed past
        # it is not. Base, which no run here measured, has been claimed since
        # this pattern was first written by size alone. Claiming a checkpoint
        # no longer hands it another's template, as litetune 0.4.0 did when it
        # packed Qwen/Qwen3-0.6B's at c1899de for every checkpoint it claimed,
        # and so narrowed this pattern to the checkpoints that one template had
        # been checked against: `CANONICAL_OR_COMPOSED_TEMPLATE` is chosen
        # against the converted checkpoint's own template, LiteRT-LM's only when
        # it renders single turns as that one does, and
        # `export.compose_chat_template` refuses one the block is not for.
        #
        # Not a repack the exporter cannot load (`repack_guard`). For a Hub id
        # that is read from the name: one that continues past the size into one
        # of `_REPACK_MARKERS` names already-quantized or non-PyTorch weights
        # (`Qwen/Qwen3-0.6B-FP8`, `Qwen/Qwen3-0.6B-MLX-4bit`,
        # `unsloth/Qwen3-0.6B-unsloth-bnb-4bit`, `Qwen/Qwen3-0.6B-GGUF`,
        # `onnx-community/Qwen3-0.6B-ONNX`). The export environment's
        # transformers 5.16.1 loads neither FP8 nor bitsandbytes weights without
        # accelerate, which that environment does not install
        # (`quantizer_finegrained_fp8.py:31-32`, `quantizer_bnb_4bit.py:57-64`),
        # and refuses a quantization config with no `quant_method`, as MLX
        # writes it (`quantizers/auto.py:158-166`). Claiming those would trade
        # the unknown-family note for an exporter error. A name cannot show a
        # format it does not spell after the size: an MLX or ONNX build
        # published under the bare model name is still claimed, whatever its
        # repository holds, and if that is not weights transformers loads the
        # exporter fails at its model load. For a local directory it is read
        # from the checkpoint: a `quantization_config` in its `config.json`. A
        # full-precision merge whose config's `_name_or_path` names the bnb
        # repack it was tuned from is claimed, which a name read would refuse.
        #
        # Qwen3-8B: Qwen/Qwen3-8B at b968826 ships the same template bytes again
        # (`CANONICAL_UPSTREAM`) under the same `model_type`. Measured 2026-12-18 on
        # banking77, 600 held-out rows: dynamic_wi8_afp32 and int4 by GPTQ exported
        # with this rule's template override, rendered the reference's token ids and
        # verified (MEASUREMENTS.md, "A LoRA on a 4-bit base (QLoRA)").
        #
        # Not DeepSeek-R1-0528-Qwen3-8B, which keeps the name and has DeepSeek's chat
        # template.
        patterns=(r"(?<!deepseek-r1-0528-)qwen-?3-(?:0-6b|1-7b|8b)",),
        repack_guard=True,
        required_flags=(
            RequiredFlag(
                name=TEMPLATE_FLAG,
                value=CANONICAL_OR_COMPOSED_TEMPLATE,
                reason=_QWEN3_TEMPLATE_REASON,
            ),
        ),
        canonical_template=QWEN3_CANONICAL_TEMPLATE,
        renders_declarations=True,
        wire_format="qwen3",
        tool_path_reason=_QWEN3_TOOL_PATH_REASON,
        tool_path_template=QWEN3_CANONICAL_TEMPLATE,
        tool_path_model_type="qwen3",
    ),
    ModelRules(
        family="qwen-2.5",
        lora_container_reason=_NO_CONTAINER_UPSTREAM,
        lora_slots_exporter="export_hf",
        # No type override either, and this entry says so with a run behind
        # it. `config.json` declares `model_type: "qwen2"`, which
        # `litert_lm_builder.py` matches as `case 'qwen2' | 'qwen2p5'`, so no
        # override: unlike the gemma3_text families there is no ambiguity for
        # one to resolve. The template override is LiteRT-LM 0.18.0's, as for
        # Qwen 3. Qwen 3 is typed from its own config in the same way,
        # one case up; what is particular here is only that the runtime's type
        # is named for the later generation than the config asks for.
        #
        # Measured 2026-09-20 on Qwen/Qwen2.5-0.5B-Instruct @ 7ae55760: both
        # int8 recipes and all four 4-bit recipes exported with no flag from
        # litetune, six bundles, conversion costs in MEASUREMENTS.md. Before
        # that run `identify` returned None for this checkpoint and `export`
        # printed its unknown-family note on every convert, which was the
        # honest state and is what this rule replaces.
        #
        # By size *and* variant: `Qwen2.5-0.5B-Instruct` was run and
        # `Qwen2.5-0.5B` was not. They are two checkpoints, and this file's own
        # history is that a rule written on the strength of a neighbouring one
        # goes unexercised for weeks -- the gemma-3-text rule claimed the 1B for
        # three weeks before anything exported it. (The qwen-3 rule claims its
        # base model, which it has done since its pattern was first written by
        # size alone; this rule has never claimed this one's.)
        #
        # The tail is what makes that true. `identify` searches rather than
        # matches, so a bare `qwen-?2-5-0-5b-instruct` also claims
        # any id that continues past it -- an `-AWQ`, a `-GPTQ-Int4`, a
        # bnb-4bit repack -- which name already-quantized checkpoints nobody
        # here exported, and for which what this rule records is least likely
        # to hold. The tests pin the regex against those spellings; whether each
        # repository exists is not something this checks. So the
        # pattern ends either at the end of the hint text or at the
        # `model_type` `hint_for` appends for a local checkpoint: this run's
        # merged model read `qwen-qwen2-5-0-5b-instruct-qwen2-qwen2forcausallm`
        # and must keep matching, a repack must not. A Hub id is also held to
        # the qwen-3 rule's `repack_guard` after the tail, because `-qwen2` can
        # begin a repack's own suffix (`someorg/Qwen2.5-0.5B-Instruct-qwen2-GGUF`);
        # a local directory to its own `config.json`, as there. A name cannot show a
        # format it does not spell after the model name: an ONNX export
        # published under the bare name, `onnx-community/Qwen2.5-0.5B-Instruct`,
        # is claimed whatever its repository holds, and if that is not weights
        # transformers loads the exporter fails at its model load.
        #
        # Qwen2.5-1.5B-Instruct, by the same size-and-variant rule:
        # Qwen/Qwen2.5-1.5B-Instruct at 989aa79 declares `model_type: "qwen2"`
        # and `Qwen2ForCausalLM`, as the 0.5B does, and its tokenizer_config.json's
        # chat template is the 0.5B's at 7ae5576 byte for byte (read
        # 2026-10-19), so the composition and the two reasons below for no
        # `canonical_template` rest on the same bytes. The base 1.5B is not
        # claimed, as the base 0.5B is not. Measured 2026-10-19 on banking77
        # (MEASUREMENTS.md, "The two Qwen families, one size up"): both int8
        # recipes exported with this rule's template override and convert's default
        # --externalize_embedder, no other flag, composed and verified; the
        # dynamic_wi8_afp32 bundle held a LiteRT-LM conversation (the other was
        # not run in one).
        #
        # No `min_transformers` -- 5.16.1, the pin then, loaded it, and nothing
        # here establishes a floor, which is not the same as there being none.
        #
        # Under any organisation, as before litetune 0.4.0: the template is
        # composed at export from the checkpoint's own (`COMPOSED_TEMPLATE`), so
        # the same name under another organisation -- a mirror, or a fine-tune
        # that kept it -- keeps its own template, and 0.4.0's reason for
        # claiming only Qwen's repository -- it packed that repository's
        # template at 7ae5576 -- is gone. The optional snapshot
        # segment 0.4.0 added stays: a local snapshot of the Hub repository
        # (`.../models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/<sha>`, which
        # `tune` records verbatim when it trained from one) normalises to the
        # name followed by `-snapshots-<sha>`, which the tail alone refuses.
        #
        # No `canonical_template`, unlike Qwen 3, for two reasons rendered in
        # tests/test_template_checks.py on Qwen2.5-0.5B-Instruct's template at
        # 7ae5576. Composed behind the block it already holds a conversation:
        # every case in `template_checks.CONVERSATIONS`, in every context in
        # `template_checks.CONTEXTS`, renders as a prefix of the next. And
        # LiteRT-LM v0.18.0's `models/qwen2_5/chat_template.jinja` does not
        # render single turns as it does: with no system message the
        # checkpoint's template prints its default one ("You are Qwen, created
        # by Alibaba Cloud. You are a helpful assistant.") and LiteRT-LM's
        # prints none, so 48 of the 96 single-turn renderings differ: exactly
        # those without a system message, in every context.
        patterns=(r"qwen-?2-5-(?:0-5b|1-5b)-instruct(?:-snapshots-[0-9a-f]{40})?(?:$|-qwen2\b)",),
        repack_guard=True,
        required_flags=(
            RequiredFlag(
                name=TEMPLATE_FLAG,
                value=COMPOSED_TEMPLATE,
                reason=_TEXT_PARTS_REASON,
            ),
        ),
        renders_declarations=True,
        wire_format="qwen3",
        tool_path_reason=_QWEN25_TOOL_PATH_REASON,
        tool_path_template=QWEN25_TOOL_TEMPLATE,
        tool_path_model_type="qwen2p5",
    ),
    ModelRules(
        family="granite-4.1",
        lora_container_reason=_NO_CONTAINER_GRANITE,
        # No type override. `config.json` at c065040 declares `model_type: "granite"`
        # and `GraniteForCausalLM`, a dense decoder with no hybrid layers, which
        # the pinned exporter takes on its generic path and packs as
        # `generic_model`: there is no granite type in litert_lm_builder 0.21.0
        # to override to. The checkpoint's own chat template (chat_template.jinja
        # at c065040, `tests/fixtures/granite-4.1-3b-c065040.chat_template.jinja`)
        # reads a list of parts itself but joins the text parts with a newline,
        # so through the runtime's renderer it prints the two-part cases in
        # `template_checks.SINGLE_TURNS` otherwise than transformers prints the
        # string; behind the text-parts block it prints every case as
        # transformers does, and both hold every conversation in
        # `template_checks.CONVERSATIONS` (tests/test_template_checks.py). So the
        # composed template, as for Qwen2.5, and no `canonical_template`: LiteRT-LM
        # v0.18.0 publishes none for Granite. Its BOS is its EOS,
        # `<|end_of_text|>`, and the template prints neither at the start.
        #
        # By size and with the tail the qwen-2.5 rule uses, for its reasons: the
        # 3B is the one size this project has read, and a bare
        # `granite-?4-1-3b` would also claim `granite-4.1-3b-base`, whose
        # template nothing here has read, and any repack named after it. A
        # local checkpoint's hint ends in `-granite-graniteforcausallm`.
        patterns=(r"granite-?4-1-3b(?:-snapshots-[0-9a-f]{40})?(?:$|-granite\b)",),
        repack_guard=True,
        required_flags=(
            RequiredFlag(
                name=TEMPLATE_FLAG,
                value=COMPOSED_TEMPLATE,
                reason=_GRANITE_TEMPLATE_REASON,
            ),
        ),
    ),
    ModelRules(
        family="minicpm5",
        lora_container_reason=_NO_CONTAINER_UPSTREAM,
        lora_slots_exporter="export_hf",
        # No type override. `config.json` at 87179e5 declares `model_type:
        # "llama"` and `LlamaForCausalLM`, which the pinned exporter takes on its
        # generic path and packs as `generic_model`. LiteRT-LM 0.18.0 has a
        # `minicpm5` type, reachable only by a metadata override, which litetune
        # refuses, or a repack; what it adds is a tool-call parser litetune's text
        # path does not use. The template is LiteRT-LM's with two edits: see
        # `_MINICPM5_TEMPLATE_REASON`.
        #
        # By size and with the qwen-2.5 rule's tail, for its reasons: openbmb
        # publishes -1B-Base, -1B-SFT, -1B-MLX and -1B-GGUF beside -1B (the Hub's
        # listing, 2026-10-20), whose templates nothing here has read. A local
        # checkpoint's hint ends in `-llama-llamaforcausallm`.
        patterns=(r"minicpm-?5-1b(?:-snapshots-[0-9a-f]{40})?(?:$|-llama\b)",),
        repack_guard=True,
        required_flags=(
            RequiredFlag(
                name=TEMPLATE_FLAG,
                value=CANONICAL_OR_COMPOSED_TEMPLATE,
                reason=_MINICPM5_TEMPLATE_REASON,
            ),
        ),
        canonical_template=MINICPM5_CANONICAL_TEMPLATE,
    ),
    # Three rules for LiquidAI's LFM2 architecture (`Lfm2ForCausalLM`), one per chat
    # template a checkpoint ships, each claiming its checkpoints by name; what they
    # share beside the template is `_lfm2_rule`'s, and the comments on this first
    # one are theirs too.
    _lfm2_rule(
        family="lfm2.5",
        # No type override. `config.json` at 9921cd4d declares `model_type: "lfm2"`
        # and `Lfm2ForCausalLM`, which the pinned exporter types `lfm2`
        # (`build_llm_metadata` in `litert_lm_builder.py`, litert-torch 0.11.1) and
        # exports through its own `model_ext/lfm2` (the short-convolution state as cache
        # inputs). That type carries LiteRT-LM 0.21.0's tool-call parser
        # (`lfm2_data_processor.cc`), and `convert litertlm` holds the bundle to it, writing
        # it after the export where it is missing (`bundle_model_type`,
        # `_LFM2_MODEL_TYPE_REASON`). Text-path verifies on the typed bundles:
        # MEASUREMENTS.md, "LFM2 and LFM2.5 through the runtime's tool path".
        #
        # No `engine_per_prompt_reason`, unlike qwen-3.5, though LFM2's short-
        # convolution layers carry state from token to token as Qwen 3.5's
        # gated-delta-net layers do (google-ai-edge/LiteRT-LM#3165; its fix,
        # e1f86b05, is in LiteRT-LM v0.20.0 and v0.21.0). Measured 2026-12-10 on litert-lm
        # 0.20.0's CPU backend: `verify` of a banking77 fine-tune of LFM2.5-350M at
        # int8, on one Engine for all 600 held-out prompts and on an Engine per
        # prompt, gave the same text on every prompt (MEASUREMENTS.md, "LiquidAI
        # LFM2.5").
        #
        # By size and variant, with the qwen-2.5 rule's tail, for its reasons: the
        # checkpoints this project has read, each at the revision
        # `CANONICAL_UPSTREAM` names. LiquidAI publishes -Base, -DSpark, -ONNX, -GGUF
        # and -MLX builds beside them, and -VL and -Audio models (the Hub's
        # listing, 2026-12-13), which no rule claims. A local checkpoint's hint ends
        # in `-lfm2-lfm2forcausallm`.
        patterns=(r"lfm-?2-5-(?:230m|350m|1-2b-(?:instruct|thinking|jp))" + _LFM2_TAIL,),
        template=LFM2_CANONICAL_TEMPLATE,
        template_reason=_LFM2_TEMPLATE_REASON,
        # The tool path: LFM2.5-350M, measured, and the two whose chat_template.jinja
        # is its bytes (`CANONICAL_UPSTREAM`). LFM2.5-230M's own writes a string
        # argument unescaped, and LFM2.5-1.2B-JP's writes no tool calls at all
        # (`_LFM2_TEMPLATE_REASON`), so neither is claimed.
        tool_path=(r"lfm-?2-5-(?:350m|1-2b-(?:instruct|thinking))" + _LFM2_TAIL,),
    ),
    _lfm2_rule(
        family="lfm2",
        # LFM2's own checkpoints, and LFM2.5-1.2B-JP-202606, whose template writes
        # the list of tools as theirs do (`CANONICAL_EDITS`).
        patterns=(
            r"lfm-?2-(?:700m|2-6b(?:-exp)?)" + _LFM2_TAIL,
            r"lfm-?2-5-1-2b-jp-202606" + _LFM2_TAIL,
        ),
        template=LFM2_TOOL_LIST_CANONICAL_TEMPLATE,
        template_reason=_LFM2_TOOL_LIST_TEMPLATE_REASON,
        # The tool path: LFM2-700M, measured, and -2.6B and -2.6B-Exp, whose
        # chat_template.jinja is its bytes. LFM2.5-1.2B-JP-202606's own writes no tool
        # calls at all (`_LFM2_TOOL_LIST_TEMPLATE_REASON`), so it is not claimed.
        tool_path=(r"lfm-?2-(?:700m|2-6b(?:-exp)?)" + _LFM2_TAIL,),
    ),
    _lfm2_rule(
        family="lfm2.5-2.6b",
        patterns=(r"lfm-?2-5-2-6b" + _LFM2_TAIL,),
        template=LFM2_THINK_CANONICAL_TEMPLATE,
        template_reason=_LFM2_THINK_TEMPLATE_REASON,
        prompt_opens_reasoning=True,
        # Typed lfm2 like every LFM bundle, but no tool path recorded: its prompt
        # opens a think block, and a call trained after one has not been measured.
    ),
    # LiquidAI/LFM2.5-VL-450M: an LFM2 text decoder (`text_config.model_type` "lfm2",
    # LFM2-350M's architecture) behind a SigLIP2 vision tower, `Lfm2VlForConditionalGeneration`
    # (`config.json` at fc6221ca). Its rows with a picture are `llm_images.LFM25_VL_450M`'s;
    # its text rows are an LFM2 checkpoint's, typed `lfm2` like every LFM bundle: the
    # pinned exporter types an `lfm2_vl` checkpoint so (`build_llm_metadata`, `case 'lfm2' |
    # 'lfm2_vl'`, litert-torch 0.11.1 `core/litert_lm_builder.py`) and exports its text
    # alone through `AutoModelForImageTextToText` (`model_ext/lfm2_vl/extension.py`,
    # `get_export_defaults`). The id alone, with LFM2's local tail for this architecture:
    # LiquidAI publishes LFM2.5-VL-450M-Extract, -1.6B and -3B beside it, which nothing
    # here has read. No base with LoRA slots: none has been exported for it. Every bundle
    # carries `LFM2_VL_CANONICAL_TEMPLATE` (`_LFM2_VL_TEMPLATE_REASON`), and its text rows'
    # tool path is LFM2's (`_LFM2_TOOL_PATH_REASON`), trained through that template. Its text
    # rows export through `lfm2_vl_export.TEXT_EXTENSION_SOURCE`
    # (`_LFM2_VL_TEXT_EXTENSION_REASON`).
    _lfm2_rule(
        family="lfm2.5-vl",
        patterns=(_LFM2_VL_PATTERN,),
        template=LFM2_VL_CANONICAL_TEMPLATE,
        template_fixed=True,
        template_reason=_LFM2_VL_TEMPLATE_REASON,
        tool_path=(_LFM2_VL_PATTERN,),
        declarations_train_template=LFM2_VL_CANONICAL_TEMPLATE,
        lora_container="language_model",
        lora_container_reason=_LFM2_VL_LORA_CONTAINER_REASON,
        auto_model="AutoModelForImageTextToText",
        lora_slots=False,
        export_extension=(TEXT_EXTENSION_FILE, TEXT_EXTENSION_SOURCE),
        export_extension_reason=_LFM2_VL_TEXT_EXTENSION_REASON,
    ),
    # HuggingFaceTB/SmolVLM2-500M-Video-Instruct: a Llama text decoder behind a SigLIP vision
    # tower, `SmolVLMForConditionalGeneration` (`config.json` at 4cde9d20). Its rows with a
    # picture are `llm_images.SMOLVLM2_500M`'s; its text rows a text bundle's. The id alone,
    # with a local checkpoint's tail for its type: HuggingFaceTB publishes -256M, -2.2B and
    # the image-only SmolVLM-* beside it, which nothing here has read. No base with LoRA
    # slots and no tool path (`_SMOLVLM2_NO_TOOL_PATH_REASON`).
    ModelRules(
        family="smolvlm2",
        patterns=(r"smolvlm-?2-500m-video-instruct(?:-snapshots-[0-9a-f]{40})?(?:$|-smolvlm\b)",),
        repack_guard=True,
        required_flags=(
            RequiredFlag(
                name=TEMPLATE_FLAG,
                value=packaged_template(SMOLVLM2_TEMPLATE_FILE),
                reason=_SMOLVLM2_TEMPLATE_REASON,
            ),
            RequiredFlag(
                name="--cache_length", value=SMOLVLM2_CACHE_LENGTH, reason=_SMOLVLM2_CACHE_REASON
            ),
        ),
        lora_container="text_model",
        lora_container_reason=_SMOLVLM2_LORA_CONTAINER_REASON,
        auto_model="AutoModelForImageTextToText",
        tool_path_reason=_SMOLVLM2_NO_TOOL_PATH_REASON,
        export_extension=(SMOLVLM2_FILE, SMOLVLM2_SOURCE),
        export_extension_reason=_SMOLVLM2_TEXT_EXTENSION_REASON,
    ),
    # OpenGVLab/InternVL3-1B-hf: a Qwen2 text decoder behind an InternViT vision tower,
    # `InternVLForConditionalGeneration` (`config.json` at 014c0583, transformers-native). Its
    # rows with a picture are `llm_images.INTERNVL3_1B`'s; its text rows a text bundle's. The
    # `-hf` id alone, with a local checkpoint's tail for its type: OpenGVLab/InternVL3-1B
    # beside it loads only with remote code, and the other sizes nothing here has read. No
    # base with LoRA slots and no tool path (`_INTERNVL3_NO_TOOL_PATH_REASON`).
    ModelRules(
        family="internvl3",
        patterns=(r"internvl-?3-1b-hf(?:-snapshots-[0-9a-f]{40})?(?:$|-internvl\b)",),
        repack_guard=True,
        required_flags=(
            RequiredFlag(
                name=TEMPLATE_FLAG,
                value=packaged_template(INTERNVL3_TEMPLATE_FILE),
                reason=_INTERNVL3_TEMPLATE_REASON,
            ),
        ),
        lora_container="language_model",
        lora_container_reason=_INTERNVL3_LORA_CONTAINER_REASON,
        auto_model="AutoModelForImageTextToText",
        tool_path_reason=_INTERNVL3_NO_TOOL_PATH_REASON,
        export_extension=(INTERNVL3_FILE, INTERNVL3_SOURCE),
        export_extension_reason=_INTERNVL3_TEXT_EXTENSION_REASON,
    ),
    ModelRules(
        family="gemma3-text-unidentified",
        lora_container_reason=_NO_CONTAINER_UPSTREAM,
        # Last, so a checkpoint that names its family is matched by name first.
        # This is the fallback for one that does not: `config.json` establishes
        # with certainty that an override is *required*, and cannot establish
        # what it should be. FunctionGemma and Gemma 3 270M/1B all declare
        # `gemma3_text` and need different values -- and different templates.
        #
        # So the plan is unusable and the export refuses, rather than producing
        # a bundle typed `gemma3` with no tool-call channel while every
        # check stays green. Any other architecture -- llama, phi3, mistral --
        # matches nothing here and is a note and exit 0, by path or by id alike:
        # about those litetune knows nothing, which is not the same as knowing
        # the artifact will be wrong.
        # `hint_for` folds `model_type` into the match text as `gemma3-text`.
        # Ordered last in RULES, so `functiongemma` and `gemma-3-270m` claim a
        # checkpoint that names itself and only an unnamed one reaches here.
        patterns=(r"^gemma3-text$",),
        config_only=True,
        required_flags=(
            RequiredFlag(
                name="--litert_lm_model_type_override",
                reason=_MODEL_TYPE_REASON,
                value_unknown=_GEMMA3_TEXT_AMBIGUOUS,
            ),
        ),
    ),
)


# ---------------------------------------------------------------------------
# Identifying a model
# ---------------------------------------------------------------------------


def _normalise(text: str) -> str:
    """Lower-case, with every run of non-alphanumerics collapsed to a hyphen.

    So `google/gemma-4-E2B-it`, `Gemma4_E2B` and `/models/gemma-4-e2b/` all
    reduce to the same shape before matching.
    """
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


@dataclass(frozen=True)
class ModelHint:
    """What the family was matched against, and where it came from.

    A local checkpoint directory is the case this exists for: `runs/out/model`
    names no family, and the answer is in its `config.json`. When that file
    cannot be read the failure is recorded rather than swallowed -- an unmatched
    model means no rules were applied, and a reader has to be able to tell "this
    family has no rules" from "litetune could not tell what this is".
    """

    model: str
    text: str
    from_config: tuple[str, ...] = ()
    config_error: str | None = None
    # True when `tune` recorded what this checkpoint came from. Without it, a
    # match can only have come from the path or the architecture -- and a folder
    # name is what the user called a directory, not what is inside it.
    recorded: bool = False
    # Why the sidecar could not be used, when there was one. Distinct from
    # `recorded=False` with no error: one is a fault to fix, the other is just a
    # checkpoint from before this existed.
    provenance_error: str | None = None
    # A directory on this machine, whose own files say what it holds; a Hub id
    # has only its name. `quantized` is what the directory's `config.json` says:
    # a `quantization_config`, which is what makes transformers load the weights
    # as pre-quantized (`quantizers/auto.py:350-355`, transformers 5.27.1).
    local: bool = False
    quantized: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "matched_against": self.text,
            "from_config": list(self.from_config),
            "config_error": self.config_error,
            "identity_recorded": self.recorded,
            "provenance_error": self.provenance_error,
            "local": self.local,
            "quantized": self.quantized,
        }


PROVENANCE_NAME = "litetune.json"
"""What `tune` leaves beside a checkpoint so `convert` knows what it is.

`config.json` was meant to carry this: `ModelHint` was written around
`_name_or_path`, which `from_pretrained` sets to the id you loaded. transformers
5.x deletes that key on save -- `to_diff_dict` drops it before serialising -- so
a checkpoint this package produces names nothing, matches no family rule, and
exports without the flags its family requires. Silently: the file is the right
size and every check is green.

The same shape as `tokenizer.model`, which `carry_back_sentencepiece` restores
for the same reason. A sidecar rather than writing `_name_or_path` back, because
that is a vendor-format file and `from_pretrained` overwrites the field with the
load path on the next load anyway.
"""


def read_training_record(reference: str) -> tuple[dict, Path] | None:
    """The checkpoint's own record and where it was read from, or `None` for no record.

    One reader for every question asked of `litetune.json`: the base model
    here (`_provenance`), the mode and declarations in `verify`, and in
    `export` whether a canonical chat template is offered on a record's
    absence. None of them may mistake an unreadable record for none, and the
    distinction below is subtle enough that a second copy would drift from it,
    and the two copies would then disagree about whether a checkpoint said
    anything. Here rather than in `verify`, which imports this module.

    `None` -- no record -- in two cases only: the reference is not a
    directory, links followed (a Hugging Face id, a file, a path that is not
    there); or it is one, and holds no `litetune.json` entry. Everything else
    raises: a link on the way to the reference that no longer resolves
    (`_refuse_a_broken_link_in`), and a `litetune.json` entry that cannot be
    read -- a link going nowhere, or through a file, one that is not a regular
    file, a FIFO or a device, without being opened, as far as
    `_read_regular_file` says it can, one that cannot be opened, or text that
    is not a JSON object.
    """
    reference_path = Path(reference)
    sidecar = reference_path / PROVENANCE_NAME
    if not _is_a_directory(reference_path):
        return None
    try:
        os.lstat(sidecar)
    except FileNotFoundError:
        return None
    # The entry is there, so every failure from here on propagates -- a
    # permission, a stale mount, a link that no longer reaches a file --
    # because falling through to the contract, to inference, to "no
    # declarations recorded" or to a family guessed from the path would
    # silently replace what the checkpoint wrote down.
    text = _read_regular_file(sidecar).decode("utf-8")
    try:
        data = json.loads(text)
    except RecursionError as exc:
        # Nested past the interpreter's recursion limit: as unreadable as text
        # that is not JSON, and said the same way, so that every reader's
        # `ValueError` covers it.
        raise ValueError(f"{sidecar} is nested too deeply to read") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{sidecar} does not contain a JSON object")
    return data, sidecar


def trained_spelling(checkpoint: str) -> str | None:
    """How a checkpoint's structured-output completions were spelled, or `None` if unrecorded.

    `tune` records it beside the schema's digest from the version that wrote them compact;
    a checkpoint with the digest alone was trained on `structured.SPACED`.
    """
    try:
        read = read_training_record(checkpoint)
    except (OSError, ValueError):
        # Unknown, and not this reader's to report: `verify`'s prompt-mode check reads the
        # same record of its reference, and fails on one it cannot read.
        logger.warning("could not read the training record of %s", checkpoint, exc_info=True)
        return None
    if read is None or read[0].get("structured_output_sha256") is None:
        return None
    recorded = read[0].get("structured_output_spelling", structured.SPACED)
    return recorded if isinstance(recorded, str) else None


def _is_a_directory(path: Path) -> bool:
    """Whether `path`, links followed, is a directory; an error for a broken link on the way."""
    try:
        return stat.S_ISDIR(os.stat(path).st_mode)
    except (FileNotFoundError, NotADirectoryError):
        _refuse_a_broken_link_in(path)
        return False


# Python defines `stat.IO_REPARSE_TAG_MOUNT_POINT` on Windows alone; the value
# is Windows' own for a directory junction (winnt.h), and nothing else reports
# an `st_reparse_tag`, so on another system nothing matches it.
_MOUNT_POINT_TAG = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003)


def _is_link(entry: os.stat_result) -> bool:
    # A symbolic link, or on Windows a directory junction, which `os.lstat`
    # opens itself rather than its target (Python 3.8 and later) and reports by
    # its reparse tag.
    return stat.S_ISLNK(entry.st_mode) or getattr(entry, "st_reparse_tag", 0) == _MOUNT_POINT_TAG


def _refuse_a_broken_link_in(path: Path) -> None:
    """Raise if a link on the way to `path` -- `path` itself included -- no longer resolves.

    Called once `path` is known not to be there. Each of its prefixes is looked
    at in turn, without following it: the first that is not there, or that
    lies under a file, ends the path, which is then simply absent. A prefix
    that is a link (`_is_link`) and does not resolve is something that once
    led to a checkpoint and no longer does: an error, not an absence.
    """
    for prefix in (*reversed(path.parents), path):
        try:
            entry = os.lstat(prefix)
        except (FileNotFoundError, NotADirectoryError):
            return
        if _is_link(entry):
            try:
                os.stat(prefix)
            except (FileNotFoundError, NotADirectoryError) as exc:
                raise FileNotFoundError(
                    f"{prefix}, a link on the way to {path}, no longer resolves"
                ) from exc


_NOT_REGULAR = (
    (stat.S_ISDIR, "a directory"),
    (stat.S_ISFIFO, "a FIFO"),
    (stat.S_ISCHR, "a character device"),
    (stat.S_ISBLK, "a block device"),
    (stat.S_ISSOCK, "a socket"),
)


def _refuse_unless_regular(path: Path, mode: int) -> None:
    if stat.S_ISREG(mode):
        return
    kind = next((name for test, name in _NOT_REGULAR if test(mode)), "not a file")
    raise OSError(f"{path} is not a regular file: it is {kind}")


def _read_regular_file(path: Path) -> bytes:
    """The bytes of `path`, a regular file once its links are followed, or `OSError`.

    Looked at before it is opened, because opening a FIFO waits for a writer
    and reading a device need not end; and looked at again through the
    descriptor once open. On POSIX the open does not wait (`O_NONBLOCK`), so the
    second look closes the gap in which the entry could be replaced after the
    first. Windows has neither `O_NONBLOCK` nor `os.mkfifo` (both Unix-only in
    Python's `os` documentation), so there the guard is the first look alone:
    an entry replaced between the look and the open is not caught before the
    open.
    """
    _refuse_unless_regular(path, os.stat(path).st_mode)
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(path, flags), "rb") as handle:
        _refuse_unless_regular(path, os.fstat(handle.fileno()).st_mode)
        return handle.read()


def own_template_sha256(model: str) -> str | None:
    """The sha256 of a local checkpoint's own chat template, as transformers reads it:
    `chat_template.jinja`, else `tokenizer_config.json`'s `chat_template` string. `None`
    for a Hub id, a folder without one, or one that cannot be read."""
    path = Path(model)
    if not path.is_dir():
        return None
    try:
        jinja = path / "chat_template.jinja"
        if jinja.is_file():
            return hashlib.sha256(jinja.read_bytes()).hexdigest()
        config = path / "tokenizer_config.json"
        if config.is_file():
            template = json.loads(config.read_text(encoding="utf-8")).get("chat_template")
            if isinstance(template, str):
                return hashlib.sha256(template.encode("utf-8")).hexdigest()
    except (OSError, ValueError, AttributeError):
        return None
    return None


def trained_thinking(model: str, base_model: str | None = None) -> bool | None:
    """The `enable_thinking` `model`'s prompts are rendered with (`ModelRules.enable_thinking`).

    For a checkpoint `tune` wrote, what its `litetune.json` records it trained with, and
    `None` where it records nothing: a checkpoint tuned before litetune handed the template
    the setting was trained on the prompt rendered without it. For any other checkpoint --
    a Hub id, a base -- what the family's rule renders it with, read from `base_model` where
    one is given (`--base-model`: a local folder's path need not name its size). A record that
    cannot be read is the rule's too; `identify` and `verify` say why it could not be.
    """
    try:
        read = read_training_record(model)
    except (OSError, ValueError):
        read = None
    if read is not None:
        value = read[0].get("enable_thinking")
        return value if isinstance(value, bool) else None
    identity = base_model or model
    rules = identify(identity)
    return rules.thinking_for(identity) if rules is not None else None


def _provenance(path: Path) -> tuple[str | None, str | None]:
    """The base model `tune` recorded beside this checkpoint. Returns (id, error).

    An unreadable sidecar is not the same as an absent one, and returning `None`
    for both was the one place in this module that failed to say which. A file
    truncated by a full disk or half-copied by an interrupted `rsync` would then
    look like a checkpoint that never recorded anything -- and be guessed at from
    the path, which is the fault this sidecar exists to remove.

    Absent is what `read_training_record` says is absent, and nothing else: a
    `litetune.json` that is there and is a directory, a link going nowhere, a
    FIFO or a device, or that cannot be opened or parsed, or holds no JSON
    object, is an error here, as it is to `verify` and `export`.
    """
    sidecar = path / PROVENANCE_NAME
    try:
        read = read_training_record(str(path))
    except (OSError, ValueError) as exc:
        return None, f"{sidecar} could not be read: {type(exc).__name__}: {exc}"
    if read is None:
        return None, None
    data = read[0]
    base = data.get("base_model")
    if base is None:
        return None, f"{sidecar} records no 'base_model'"
    if not isinstance(base, str) or not base.strip():
        # A list or a dict here would `str()` into something that matches a
        # family regex by accident, which is a confident answer from nonsense.
        return None, f"{sidecar} records a non-string 'base_model': {base!r}"
    return base, None


def recorded_identity(model: str) -> str | None:
    """What the checkpoint at `model` says it came from, if it says anything.

    Asked of every reference: `read_training_record` tells a Hugging Face id
    and anything else that is not a directory from a checkpoint.
    """
    return _provenance(Path(model))[0]


def provenance_error(model: str) -> str | None:
    """Why the checkpoint's own record could not be used, if there was one.

    Read from the path rather than from a plan's hint: when `--base-model` names
    an id, the plan is built from that string and never opens the directory --
    which is exactly when a broken record most needs saying out loud.
    """
    return _provenance(Path(model))[1]


def lora_slot_families() -> tuple[str, ...]:
    """The families whose base `convert litertlm --lora-slots` exports, in rule order."""
    return tuple(r.family for r in RULES if r.lora_slots_exporter is not None)


def lora_vision_base_families() -> tuple[str, ...]:
    """The families whose base with LoRA slots keeps a vision encoder, in rule order."""
    return tuple(
        r.family for r in RULES if r.lora_slots_exporter is not None and r.lora_base_vision
    )


def lora_audio_base_families() -> tuple[str, ...]:
    """The families whose base with LoRA slots keeps an audio encoder, in rule order."""
    return tuple(r.family for r in RULES if r.lora_slots_exporter is not None and r.lora_base_audio)


# The families a checkpoint whose config.json says `gemma3_text` can be, and the shape
# (hidden_size, num_hidden_layers) of each size litetune names, from config.json of
# google/gemma-3-270m-it and google/functiongemma-270m-it (both 640, 18, read from the Hub
# cache 2026-12-17) and google/gemma-3-1b-it (1152, 26, `onnx_convert.SIZES`).
GEMMA3_TEXT_FAMILIES = ("gemma-3-text", "functiongemma")
GEMMA3_TEXT_SHAPES = (
    (r"(?:functiongemma|gemma-?3)-270m", 640, 18),
    (r"gemma-?3-1b", 1152, 26),
)


def _read_config(folder: Path) -> dict[str, Any] | None:
    """A folder's config.json as an object, or None when there is none to read."""
    try:
        config = json.loads((folder / CONFIG_NAME).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    return config if isinstance(config, dict) else None


def _shape(config: Mapping[str, Any]) -> tuple[Any, Any, Any]:
    return config.get("model_type"), config.get("hidden_size"), config.get("num_hidden_layers")


def config_conflict(model: str, identity: str) -> str | None:
    """Why the local checkpoint `model` cannot be `identity`, by what its config.json says, or
    None. Only what can be settled is compared, and every fact about `identity` is taken from
    one source:

    - `identity` a local checkpoint with a config.json: the two configs, by model_type,
      hidden_size and num_hidden_layers, where both give them. Its name, its folder's name,
      and the family its record names settle nothing more than its own config.json does.
    - `identity` a name (a Hub id, or a local folder with no config.json, by what its record
      names): its family by the rules; a `gemma3_text` checkpoint is Gemma 3 or FunctionGemma
      and a Gemma 3 or FunctionGemma identity needs `gemma3_text`, and the size is the one the
      name carries (`GEMMA3_TEXT_SHAPES`). A name that is a local path is never read for a size.

    An identity litetune has no rule for, or cannot tell apart (`gemma3-text-unidentified`),
    is not compared by family; nor is a field config.json does not give."""
    config = _read_config(Path(model))
    if config is None or config.get("model_type") is None:
        return None
    mine = _shape(config)
    if Path(identity).is_dir():
        theirs_config = _read_config(Path(identity))
        if theirs_config is not None:
            theirs = _shape(theirs_config)
            for field, left, right in zip(
                ("model_type", "hidden_size", "num_hidden_layers"), mine, theirs, strict=True
            ):
                if left is not None and right is not None and left != right:
                    return (
                        f"{identity}'s config.json says {field} {right!r}, and the "
                        f"checkpoint's says {left!r}: it is not that model"
                    )
            return None
        name = recorded_identity(identity)
        if not name:
            return None  # a local path names nothing; its folder's name is no evidence
    else:
        name = identity
    rules = identify(name)
    family = rules.family if rules is not None and not rules.config_only else None
    if family is None:
        return None
    model_type = mine[0]
    if model_type != "gemma3_text":
        if family in GEMMA3_TEXT_FAMILIES:
            return (
                f"{name!r} is {family}, whose config.json says model_type 'gemma3_text', "
                f"and the checkpoint's says {model_type!r}: it is not that model"
            )
        return None
    if family not in GEMMA3_TEXT_FAMILIES:
        return (
            f"the checkpoint's config.json says model_type 'gemma3_text', which only "
            f"{' and '.join(GEMMA3_TEXT_FAMILIES)} declare, and {name!r} is {family}: it is "
            "not that model"
        )
    shape = mine[1:]
    for pattern, hidden, layers in GEMMA3_TEXT_SHAPES:
        if re.search(pattern, _normalise(name)) and None not in shape and shape != (hidden, layers):
            return (
                f"{name!r} has hidden_size {hidden} and {layers} layers, and the "
                f"checkpoint's config.json says {shape[0]!r} and {shape[1]!r}: it is not that "
                "model"
            )
    return None


def same_family(a: str | None, b: str | None) -> bool:
    """Whether two identities resolve to the same rules. Unknown counts as same.

    Two names litetune has no rules for cannot disagree about which rules apply,
    so a conflict between them is not worth refusing over.
    """
    if not a or not b:
        return True
    left, right = identify(a), identify(b)
    if left is None and right is None:
        return True
    return left is not None and right is not None and left.family == right.family


# transformers 5.27.1's `AUTO_QUANTIZATION_CONFIG_MAPPING` (`quantizers/auto.py:
# 110-138`): the methods it loads as pre-quantized.
_PRE_QUANTIZED_METHODS = frozenset(
    {
        "gguf",
        "awq",
        "bitsandbytes_4bit",
        "bitsandbytes_8bit",
        "eetq",
        "gptq",
        "aqlm",
        "quanto",
        "quark",
        "fouroversix",
        "fp_quant",
        "hqq",
        "compressed-tensors",
        "fbgemm_fp8",
        "higgs",
        "torchao",
        "bitnet",
        "vptq",
        "spqr",
        "fp8",
        "nvfp4",
        "mxfp8",
        "auto-round",
        "mxfp4",
        "metal",
        "sinq",
        "gemma",
    }
)


def _pre_quantized(config: dict[str, Any]) -> bool:
    """Whether transformers 5.27.1 loads this `config.json`'s weights as pre-quantized.

    `get_hf_quantizer` (`quantizers/auto.py:350-355`) takes the config's
    `quantization_config`, or else its text config's -- the config itself when
    it has no sub-config -- and counts it only when `supports_quant_method`
    (`:286-303`) knows its method: `load_in_4bit`/`load_in_8bit` name
    bitsandbytes, an unknown method is skipped with a warning and the weights
    load as they are. A config with no method -- `{}` among them, since an empty
    one falls through to the text config, which for a plain config is itself,
    and is then not None -- makes transformers raise, which is the exporter's
    failure to report, not a repack to turn away.
    """
    text_config = config.get("text_config")
    params = config.get("quantization_config") or (
        text_config.get("quantization_config") if isinstance(text_config, dict) else None
    )
    if not isinstance(params, dict) or not params:
        return False
    method: object = params.get("quant_method")
    if params.get("load_in_8bit", False) or params.get("load_in_4bit", False):
        method = "bitsandbytes_4bit" if params.get("load_in_4bit", False) else "bitsandbytes_8bit"
    return isinstance(method, str) and method in _PRE_QUANTIZED_METHODS


def hint_for(model: str) -> ModelHint:
    """The text `identify` matches against: the model id, plus a local checkpoint."""
    path = Path(model)
    normalised = _normalise(model)
    config = path / CONFIG_NAME
    # Read first, whatever the checkpoint holds: a record that cannot be read
    # is said even where there is no config.json to identify by.
    recorded_base, provenance_error = _provenance(path)
    if not (path.is_dir() and config.is_file()):
        return ModelHint(
            model=model, text=normalised, local=path.is_dir(), provenance_error=provenance_error
        )

    # Before config.json: what produced the checkpoint knows what it was, and
    # config.json only knows what architecture it is -- which is not enough,
    # since FunctionGemma and Gemma 3 declare the same `model_type` and need
    # different overrides.
    if recorded_base:
        normalised = _normalise(recorded_base)

    try:
        data = json.loads(config.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        # A checkpoint whose config cannot be read is one whose family is
        # unknown, which is a different statement from "it has no rules".
        logger.warning("could not read %s to identify %s: %s", config, model, exc)
        return ModelHint(
            model=model,
            text=normalised,
            config_error=f"{type(exc).__name__}: {exc}",
            recorded=bool(recorded_base),
            provenance_error=provenance_error,
            local=True,
        )
    if not isinstance(data, dict):
        return ModelHint(
            model=model,
            text=normalised,
            config_error=f"{config} does not contain a JSON object",
            recorded=bool(recorded_base),
            provenance_error=provenance_error,
            local=True,
        )

    values: list[str] = []
    for key in _CONFIG_KEYS:
        value = data.get(key)
        if isinstance(value, str):
            values.append(value)
        elif isinstance(value, list):
            values.extend(str(item) for item in value)
    extra = tuple(values)
    text = "-".join([normalised, *(_normalise(v) for v in extra)])
    quantized = _pre_quantized(data)
    return ModelHint(
        model=model,
        text=text,
        from_config=extra,
        recorded=bool(recorded_base),
        provenance_error=provenance_error,
        local=True,
        quantized=quantized,
    )


# A Hugging Face cache snapshot directory: `<cache>/models--<org>--<name>/snapshots/<commit>`,
# the layout `huggingface_hub` writes, the folder named after the repository with `/` spelled
# `--` and the snapshot after the full commit it holds.
_HUB_CACHE_REPO = re.compile(r"models--(?P<repo>.+)")
_HUB_COMMIT = re.compile(r"[0-9a-f]{40}")


def hub_snapshot(model: str | os.PathLike[str]) -> tuple[str, str] | None:
    """The Hub id and commit a Hugging Face cache snapshot directory holds, or `None`.

    Read from the path alone, as `huggingface_hub` names it: a directory named by a full
    commit, under `snapshots`, under `models--<org>--<name>`. Any other path -- a directory
    of one's own, a Hub id -- is `None`: it names no commit.
    """
    path = Path(os.path.abspath(os.fspath(model)))
    if not _HUB_COMMIT.fullmatch(path.name) or path.parent.name != "snapshots":
        return None
    repo = _HUB_CACHE_REPO.fullmatch(path.parent.parent.name)
    if repo is None:
        return None
    parts = repo.group("repo").split("--")
    if not 1 <= len(parts) <= 2 or not all(parts):
        return None
    return "/".join(parts), path.name


def canonical_model_id(model: str) -> str:
    """`model`, or the Hub id a cache snapshot directory holds (`hub_snapshot`).

    So that a model trained from `.../models--google--gemma-3-270m/snapshots/<commit>` and one
    exported from `google/gemma-3-270m` are recognised as the same model.
    """
    found = hub_snapshot(model) if model else None
    return found[0] if found is not None else model


def hub_snapshot_path(repo: str, commit: str) -> str:
    """Where `huggingface_hub` keeps `repo` at `commit` on this machine, as its cache names it.

    `HF_HUB_CACHE` (or its older name `HUGGINGFACE_HUB_CACHE`), else `HF_HOME/hub`, else
    `huggingface/hub` under `XDG_CACHE_HOME` or `~/.cache` (the variables
    `huggingface_hub.constants` reads). The path need not exist.
    """
    home = os.environ.get("HF_HOME") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"),
        "huggingface",
    )
    cache = (
        os.environ.get("HF_HUB_CACHE")
        or os.environ.get("HUGGINGFACE_HUB_CACHE")
        or os.path.join(home, "hub")
    )
    return os.path.join(
        os.path.expanduser(cache), "models--" + repo.replace("/", "--"), "snapshots", commit
    )


def identify(model: str) -> ModelRules | None:
    """The rules for this model, or None when litetune knows of none.

    None is not "no rules apply" -- it is "litetune has no entry for this". The
    difference is reported by every caller.
    """
    hint = hint_for(model)
    return rules_for_hint(hint)


def identify_name(name: str) -> ModelRules | None:
    """`identify` of `name` as a name alone, never read as a local folder: what the rules say
    of a Hub id whatever the working directory holds."""
    return rules_for_hint(ModelHint(model=name, text=_normalise(name)))


def identify_trained_from(base: str) -> ModelRules | None:
    """What `identify` makes of a checkpoint `tune` trains from `base`.

    Its `config.json` is the base's, and its record names `base` as it was
    given (`PROVENANCE_NAME`): for a local base that is the directory's path,
    which is matched as a name, and not any record the base directory holds.
    """
    hint = hint_for(base)
    if not hint.local or hint.config_error is not None:
        return rules_for_hint(hint)
    text = "-".join([_normalise(base), *(_normalise(value) for value in hint.from_config)])
    return rules_for_hint(replace(hint, text=text, recorded=True))


def rules_for_hint(hint: ModelHint) -> ModelRules | None:
    # An ambiguous config outranks a match from the path. `config.json` saying
    # `gemma3_text` is a fact about the weights; `runs/gemma-3-270m-tools/model`
    # is what somebody called a folder, and a FunctionGemma checkpoint sitting in
    # one would otherwise be claimed by the wrong family and exported with the
    # wrong flags -- successfully, and with a passed check vouching for it.
    #
    # Only when the identity was not recorded: a sidecar settles the question,
    # and then the ordinary name rules apply as they should.
    if not hint.recorded:
        for rules in RULES:
            if rules.config_only and rules.matches_hint(hint):
                return rules
    for rules in RULES:
        if rules.matches_hint(hint):
            return rules
    return None


# The second sentence is LiteRT-LM v0.18.0's, not a rule's: #3544 took the
# string unwrapping out of the generic processor as well as the Qwen one
# (`generic_data_processor.cc` in v0.17.1; `NormalizeMessageContent` in v0.18.0),
# so it reaches a family no rule names.
UNKNOWN_FAMILY = (
    "litetune has no per-model rules for this checkpoint. That is not a statement that none apply: "
    "the rules it does hold were paid for one model family at a time, and a family it has not met "
    "is a family whose required export flags and minimum toolchain versions are simply unknown "
    "here. One change applies to every family: from LiteRT-LM 0.18.0 the runtime hands the "
    "bundle's template each message's content as a list of parts, and a template written for a "
    "string may render the prompt wrongly or fail -- run verify, whose rendering check is what "
    "shows it"
)


def report(model: str) -> dict[str, Any]:
    """The rules for one model, in a shape a manifest can carry."""
    hint = hint_for(model)
    rules = rules_for_hint(hint)
    record: dict[str, Any] = {
        "schema": MODELS_SCHEMA,
        "hint": hint.as_dict(),
        "known": rules is not None,
    }
    if rules is None:
        record["family"] = None
        record["reason"] = UNKNOWN_FAMILY
        return record
    return record | rules_for_model(rules, model)


def rules_for_model(rules: ModelRules, model: str) -> dict[str, Any]:
    """`rules.as_dict()` with the `enable_thinking` this model is rendered with
    (`trained_thinking`): the family's setting covers only the sizes its patterns name,
    and a checkpoint renders as its record says it trained, so neither Qwen3.5-0.8B nor
    a 4B tuned before the setting existed is reported with one."""
    said = rules.as_dict()
    thinking = trained_thinking(model)
    if thinking is None:
        said.pop("enable_thinking", None)
        said.pop("enable_thinking_reason", None)
    else:
        said["enable_thinking"] = thinking
        said.setdefault("enable_thinking_reason", rules.enable_thinking_reason)
    return said


def limitations_for(model: str) -> list[str]:
    """Recorded limitations for this model. Empty when litetune knows of none."""
    rules = identify(model)
    return list(rules.limitations) if rules is not None else []


def stop_tokens_for(model: str) -> tuple[tuple[str, ...], str]:
    """Terminators this family needs beyond the one training recorded, and why.

    Read with `litertlm_peek`, Google's bundle names `<end_of_turn>` and
    `<start_function_response>` as strings; ours names the same two as token ids
    106 and 50, taken from `generation_config.eos_token_id`, plus `<eos>` and a
    set of punctuation-prefixed string variants the exporter adds deliberately
    to catch SentencePiece merging `.` and the terminator into one token. The
    two bundles agree; a first reading of the peek grepped for `token_str` and
    reported a difference that was an encoding.

    What did differ is the contract. `bundle` named only the terminator the
    training run observed, so a consumer reading `contract.json` -- rather than
    parsing the bundle's protobuf -- was not told where the application has to
    take over.
    """
    rules = identify(model)
    if rules is None:
        return (), ""
    return rules.extra_stop_tokens, rules.stop_token_reason


@dataclass(frozen=True)
class WireFormat:
    """How a family spells a tool call, or why litetune cannot say.

    Three answers, not two, because they need three different messages. `family`
    is `None` when litetune has no entry for this model at all -- knowing nothing
    about Llama is not knowing it is wrong, and
    `test_an_architecture_with_no_rules_is_a_note_not_a_refusal` pins that. A
    named family with `name` `None` is the live case: Qwen 3.5 has an entry that
    deliberately records no format, and under a single "is it known" question it
    would read as fine.
    """

    family: str | None
    name: str | None
    reason: str

    @property
    def known(self) -> bool:
        return self.name is not None


_NO_ENTRY = (
    "litetune has no entry for this model, so it records neither a wire format for its calls "
    "nor the absence of one. Name a model it knows with `--base-model`, or supply each row's "
    "completion text, which is trained exactly as written"
)
_NO_FORMAT = (
    "litetune has an entry for {family} but records no wire format for its calls: nothing in "
    "this project has measured how that family's runtime spells one, and rendering "
    "FunctionGemma's spelling for it would train a format its runtime does not read. Supply "
    "each row's completion text instead, which is trained exactly as written"
)


_UNMEASURED_TEMPLATE = (
    "litetune records {family}'s tool path only for the checkpoints whose own chat template is, "
    "byte for byte, one it was measured with, and this one's is not: the call format training "
    "would write and the prompt it would render are unmeasured for it. Supply each row's "
    "completion text instead, which is trained exactly as written"
)


def wire_format_for(model: str) -> WireFormat:
    """The spelling this family's calls use, with the reason it was recorded."""
    rules = identify(model)
    if rules is None:
        return WireFormat(family=None, name=None, reason=_NO_ENTRY)
    if rules.wire_format is None:
        reason = _NO_FORMAT.format(family=rules.family)
        if rules.tool_path_reason:
            reason = f"{reason}. {rules.tool_path_reason}"
        return WireFormat(family=rules.family, name=None, reason=reason)
    if not rules.claims_tool_path(model):
        return WireFormat(
            family=rules.family, name=None, reason=_UNMEASURED_TEMPLATE.format(family=rules.family)
        )
    return WireFormat(family=rules.family, name=rules.wire_format, reason=rules.tool_path_reason)


def declarations_train_template_text(model: str) -> str | None:
    """The packaged template a `runtime_rendered` run of `model` with tool declarations renders
    its rows with (`ModelRules.declarations_train_template`), its text checked against its
    pin; `None` where the checkpoint's own template renders them."""
    rules = identify(model)
    if rules is None or rules.declarations_train_template is None:
        return None
    return canonical_template_text(rules.declarations_train_template)


def renders_declarations_for(model: str) -> tuple[bool, str]:
    """Whether this family's runtime puts tool declarations in the prompt, and why.

    A separate question from `wire_format_for` on purpose: a family could render
    declarations and spell its calls in a way nobody here has measured, and
    answering both from one flag would make the second a guess dressed as the
    first.
    """
    rules = identify(model)
    if rules is None:
        return False, ""
    if rules.wire_format is not None and not rules.claims_tool_path(model):
        return False, _UNMEASURED_TEMPLATE.format(family=rules.family)
    return rules.renders_declarations, rules.tool_path_reason


# ---------------------------------------------------------------------------
# Planning an export
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExportPlan:
    """The flags an export will actually carry, and how each one got there.

    `checks` is three-valued and is the point of the whole object: a required
    flag litetune could not resolve is `could not check`, and the caller must
    refuse to export rather than produce an artifact that fails silently.
    """

    model: str
    hint: ModelHint
    rules: ModelRules | None
    flags: tuple[str, ...] = ()
    added: tuple[str, ...] = ()
    checks: tuple[Check, ...] = ()
    notes: tuple[str, ...] = ()
    recommendations: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    # What `flags` set, keyword by keyword, as `parse_exporter_flags` reads them.
    table: tuple[ExporterFlag, ...] = ()

    def setting(self, name: str) -> ExporterFlag | None:
        """What the exporter will get for this flag, if the plan sets it."""
        return next((f for f in self.table if f.name == flag_key(name)), None)

    @property
    def outcome(self) -> Outcome:
        # Ranked as `checks.worst` ranks them, failed above could-not-check, except
        # that a plan with no checks is a plan nothing was required of: passed.
        return worst(c.outcome for c in self.checks) if self.checks else Outcome.PASSED

    @property
    def usable(self) -> bool:
        """Whether an export built on this plan may be attempted at all.

        Not read off `outcome`: one required flag litetune could not resolve
        refuses the export whatever else the plan holds, a failed check included.
        """
        return not any(c.outcome is Outcome.UNCHECKED for c in self.checks)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": MODELS_SCHEMA,
            "model": self.model,
            "family": self.rules.family if self.rules else None,
            "hint": self.hint.as_dict(),
            "flags": list(self.flags),
            "added_by_litetune": list(self.added),
            "checks": [c.as_dict() for c in self.checks],
            "notes": list(self.notes),
            "recommendations": list(self.recommendations),
            "limitations": list(self.limitations),
            "rules": rules_for_model(self.rules, self.model) if self.rules else None,
        }


def plan_export(
    model: str,
    requested_flags: Sequence[str] = (),
    recipes: Sequence[str] = (),
    litetune_flags: Mapping[str, str] | None = None,
) -> ExportPlan:
    """Work out the flags this model's export must carry.

    Raises `FlagRefused` for a flag that must never be passed, or that the
    exporter would read otherwise than litetune can say (`parse_exporter_flags`).
    Everything else is reported: a flag litetune added is named with its reason,
    and a required flag whose value it cannot determine makes the plan unusable
    rather than guessed at. Every decision reads the parsed table, and `flags`
    is that table, one token per keyword: what the exporter is given.

    `litetune_flags` are tokens among `requested_flags` that litetune itself
    set, each with its reason: a required flag they satisfy is reported as set
    by litetune, not by the caller.
    """
    hint = hint_for(model)
    rules = rules_for_hint(hint)
    table = parse_exporter_flags(model, requested_flags)

    if rules is None:
        return ExportPlan(
            model=model,
            hint=hint,
            rules=None,
            flags=tuple(f.token for f in table.values()),
            notes=(UNKNOWN_FAMILY,),
            table=tuple(table.values()),
        )

    for forbidden in rules.forbidden_flags:
        setting = table.get(flag_key(forbidden.name))
        if setting is not None and forbidden.matches(setting):
            raise FlagRefused(f"{model}: litetune refuses {setting.token!r}. {forbidden.reason}")

    added: list[str] = []
    notes: list[str] = []
    checks: list[Check] = []
    limitations = list(rules.limitations)
    composes = False
    for required in rules.required_flags:
        supplied = required.satisfied_by(table)
        if supplied is not None and required.takes_value:
            _refuse_unusable_value(model, supplied, required.name)
        if supplied is not None and not required.takes_value and not supplied.value:
            # A switch the family cannot export without, turned off by the
            # caller: their value would win below, and the export would fail or
            # be wrong for the reason the rule gives.
            raise FlagRefused(
                f"{model}: litetune refuses {supplied.token!r}: this family needs "
                f"{required.name}. {required.reason}"
            )
        if supplied is not None and supplied.token in (litetune_flags or {}):
            reason = (litetune_flags or {})[supplied.token]
            checks.append(
                Check.passed(
                    EXPORT_FLAGS_CHECK,
                    f"{rules.family}: {supplied.shown} was set by litetune: {reason}",
                    observed={
                        "flag": supplied.shown,
                        "token": supplied.token,
                        "family": rules.family,
                        "added": True,
                    },
                )
            )
            continue
        if supplied is not None and required.value in WRITTEN_AT_EXPORT:
            # The caller's own template. One litetune set for this checkpoint (a
            # family's `tool_path_template`) is a packaged file pinned by its sha256.
            limitations.append(_CALLER_TEMPLATE.format(flag=supplied.shown))
        if supplied is not None:
            wanted = required.rendered
            detail = f"{supplied.shown} was supplied by the caller"
            if wanted is not None and supplied.shown != wanted:
                # Their value, not litetune's: the caller may have trained
                # against a template litetune has never seen. Recorded, because
                # a difference here is invisible in the artifact.
                detail = (
                    f"{supplied.shown} was supplied by the caller; litetune would have used "
                    f"{wanted}. The caller's value was kept"
                )
            checks.append(
                Check.passed(
                    EXPORT_FLAGS_CHECK,
                    f"{rules.family}: {detail}",
                    observed={
                        "flag": supplied.shown,
                        "token": supplied.token,
                        "family": rules.family,
                    },
                )
            )
            continue

        rendered = required.rendered
        if rendered is None:
            checks.append(
                Check.unchecked(
                    EXPORT_FLAGS_CHECK,
                    f"{rules.family} requires {required.name} and litetune cannot determine its "
                    f"value for {model!r}: {required.value_unknown}",
                    observed={"flag": required.name, "family": rules.family},
                )
            )
            continue

        composes = composes or required.value in WRITTEN_AT_EXPORT
        table.update(parse_exporter_flags(model, [rendered]))
        added.append(rendered)
        notes.append(f"added {rendered}: {required.reason}")
        checks.append(
            Check.passed(
                EXPORT_FLAGS_CHECK,
                f"{rules.family}: {rendered} was added by litetune — {required.reason}",
                observed={"flag": rendered, "family": rules.family, "added": True},
            )
        )

    # On a rule that composes, whether it did or the caller brought a template:
    # either way the template reaches the bundle only through the metadata the
    # exporter builds, and an override of its own takes that metadata's place.
    if any(required.value in WRITTEN_AT_EXPORT for required in rules.required_flags):
        override = table.get(flag_key(METADATA_OVERRIDE_FLAG))
        if override is not None and metadata_override_in_effect(override):
            reason = _METADATA_OVERRIDE_REASON if composes else _METADATA_OVERRIDE_OWN_REASON
            raise FlagRefused(f"{model}: litetune refuses {override.token!r}. {reason}")

    if rules.bundle_model_type:
        notes.append(
            f"the bundle is typed {rules.bundle_model_type} after the export: "
            f"{rules.bundle_model_type_reason}"
        )
    if rules.bundle_stop_tokens:
        notes.append(
            f"the bundle names {', '.join(rules.bundle_stop_tokens)} as a stop token after the "
            f"export: {rules.bundle_stop_tokens_reason}"
        )
    if rules.bundle_call_config:
        notes.append(
            "the bundle's tool_call_config is written after the export: "
            f"{rules.bundle_call_config_reason}"
        )

    # By the recipe a name stands for: `int4` is an alias of a refused recipe.
    from litetune.recipes import resolve as _resolve_recipe

    refused = [r for r in recipes if _resolve_recipe(r) in rules.unloadable_recipes]
    if refused:
        raise FlagRefused(
            f"{model}: litetune refuses the recipe(s) {refused} for {rules.family}: "
            f"{rules.unloadable_recipes_reason}"
        )

    recommendations: list[str] = []
    if rules.recommended_recipes and recipes:
        # By the recipe a name stands for, as above: `int4` is `dynamic_wi4b32_emb8_afp32`.
        overlap = [r for r in recipes if _resolve_recipe(r) in rules.recommended_recipes]
        if not overlap:
            recommendations.append(
                f"{rules.family}: none of the requested recipes {list(recipes)} is one of the "
                f"recommended {list(rules.recommended_recipes)}. {rules.recipe_reason}"
            )

    return ExportPlan(
        model=model,
        hint=hint,
        rules=rules,
        flags=tuple(f.token for f in table.values()),
        added=tuple(added),
        checks=tuple(checks),
        notes=tuple(notes),
        recommendations=tuple(recommendations),
        limitations=tuple(limitations),
        table=tuple(table.values()),
    )


def _refuse_unusable_value(model: str, flag: ExporterFlag, name: str) -> None:
    """Raise `FlagRefused` for a value-bearing flag the exporter would get no value from."""
    if not (isinstance(flag.value, str) and flag.value):
        raise FlagRefused(
            f"{model}: litetune refuses {flag.token!r}. The exporter reads its value as "
            f"{flag.value!r}, {_UNUSABLE_VALUE.format(name=name)}"
        )


def _split_value(model: str, flag: str, name: str) -> str:
    return (
        f"{model}: litetune refuses {flag!r} without a value in the same argument. Fire, which "
        "reads the exporter's command line, takes the next argument as its value when that "
        "argument is not a flag (`fire/core.py:876-921`), and litetune passes each flag on as "
        f"one argument: pass --flag={name}=<value>"
    )


# The exporter tests both value-bearing overrides litetune requires for truth
# and proceeds as if they were absent when falsy (`package_model` and
# `build_llm_metadata` in `litert_lm_builder.py`). A value that is not a
# string is no path, repository or model type either.
_UNUSABLE_VALUE = (
    "which is not a value {name} can take: the exporter would read a falsy one as no override "
    "at all, so the rule would be satisfied in name only. Give it a value, or leave it out for "
    "litetune to add"
)

_CALLER_TEMPLATE = (
    "{flag} was passed by the caller and used as given: litetune put no text-parts block in front "
    "of it. From LiteRT-LM 0.18.0 the runtime hands the template each message's content as a list "
    "of parts, and a template that reads it as a string loses the prompt or fails every send; "
    "verify's rendering check is what shows it"
)


# `package_model` takes a metadata override in place of the LlmMetadata it
# would build (`litert_lm_builder.py`), and `build_llm_metadata` is the only place a
# chat template is written into it.
def metadata_override_in_effect(override: Any) -> bool:
    """Whether a caller's `--litert_lm_llm_metadata_override` (`override`, its parsed flag or
    None) replaces the metadata the exporter builds: a value that is neither empty nor `none`
    in any case, as the pinned exporter reads it (litert-torch 0.11.1
    `core/litert_lm_builder.py`, `if override and str(override).lower() != 'none'`)."""
    if override is None or not override.value:
        return False
    return str(override.value).lower() != "none"


_METADATA_OVERRIDE_REASON = (
    "The exporter puts a metadata override in the bundle in place of the LlmMetadata it builds, "
    "and the chat template litetune writes at export reaches the bundle only through the "
    "metadata it builds: the bundle would carry the override's template, or none, and not the "
    "one litetune checked. Leave the override out; a template of your own goes in "
    f"--flag={TEMPLATE_FLAG}=<file>, and on LiteRT-LM 0.18.0 it has to read a list of parts itself"
)

_METADATA_OVERRIDE_OWN_REASON = (
    "The exporter puts a metadata override in the bundle in place of the LlmMetadata it builds, "
    f"and the template given with {TEMPLATE_FLAG} reaches the bundle only through the metadata it "
    "builds: the bundle would carry the override's template, or none, and not the one passed. "
    "Pass one or the other; a template written into the override has to read LiteRT-LM 0.18.0's "
    "list of parts itself"
)


def refuse_forbidden_flags(model: str, flags: Sequence[str]) -> None:
    """Raise `FlagRefused` if any flag must never be passed for this model."""
    table = parse_exporter_flags(model, flags)
    rules = identify(model)
    if rules is None:
        return
    for forbidden in rules.forbidden_flags:
        setting = table.get(flag_key(forbidden.name))
        if setting is not None and forbidden.matches(setting):
            raise FlagRefused(f"{model}: litetune refuses {setting.token!r}. {forbidden.reason}")


# ---------------------------------------------------------------------------
# Toolchain versions
# ---------------------------------------------------------------------------


_RELEASE_RE = re.compile(r"^\s*v?(\d+(?:\.\d+)*)")


def version_tuple(text: str) -> tuple[int, ...] | None:
    """The numeric release part of a version, or None if there is not one.

    Pre-release ordering is deliberately not modelled: `5.0.0.dev0` reads as
    `5.0.0` here. The comparison this feeds is "does this build contain the fix",
    and a dev build of 5.0.0 does.
    """
    match = _RELEASE_RE.match(text or "")
    if match is None:
        return None
    return tuple(int(part) for part in match.group(1).split("."))


def transformers_check(
    model: str,
    rules: ModelRules,
    installed: str | None,
    source: str,
    unknown_reason: str = "",
) -> Check:
    """Three-valued: does the environment's transformers support this model.

    The failure this replaces is a traceback ending in `AttributeError: 'list'
    object has no attribute 'keys'` from inside a tokenizer load, six hours into
    a training run or twenty minutes into an export. The message here names the
    model, the version that is installed and the version that is needed.
    """
    minimum = rules.min_transformers
    if minimum is None:
        raise ValueError(f"{rules.family} declares no minimum transformers version")

    observed: dict[str, Any] = {
        "model": model,
        "family": rules.family,
        "minimum": minimum,
        "installed": installed,
        "source": source,
    }
    if not installed:
        return Check.unchecked(
            TRANSFORMERS_CHECK,
            f"{model} needs transformers>={minimum}, and the version installed in {source} could "
            f"not be read{f': {unknown_reason}' if unknown_reason else ''}. "
            f"{rules.min_transformers_reason}",
            observed=observed,
        )

    have, want = version_tuple(installed), version_tuple(minimum)
    if have is None or want is None:
        return Check.unchecked(
            TRANSFORMERS_CHECK,
            f"{model} needs transformers>={minimum} and {source} reports {installed!r}, which is "
            "not a version this can compare. The requirement stands and was not checked",
            observed=observed,
        )

    if have < want:
        return Check.failed(
            TRANSFORMERS_CHECK,
            f"{model} needs transformers>={minimum}; {source} has {installed}. "
            f"{rules.min_transformers_reason}. Pin transformers=={minimum} (or later) in that "
            "environment before running this stage",
            observed=observed,
        )
    return Check.passed(
        TRANSFORMERS_CHECK,
        f"{source} has transformers {installed}, at or above the {minimum} {rules.family} needs",
        observed=observed,
    )


def declared_version(requirements: Sequence[str], distribution: str = "transformers") -> str | None:
    """The pinned version of one distribution from a requirement list, if it is pinned.

    The *declaration*, which is what is available before an environment is
    built. `export.resolve_toolchain` reads what is actually installed and is
    strictly better when a run has one.
    """
    wanted = wheels.canonical(distribution)
    environment = wheels.marker_environment()
    for requirement in requirements:
        # Read as pip reads it, and only where it applies: a marker is not
        # part of the version, and a pin for another Python is not this one's.
        pinned = wheels.pin(requirement)
        if pinned and wheels.applies(requirement, environment):
            if wheels.canonical(pinned[0]) == wanted:
                return pinned[1]
    return None
